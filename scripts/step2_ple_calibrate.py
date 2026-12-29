from __future__ import annotations
import argparse, gc, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import novel_ids_experimental.stage10_ple.run_stage10_ple_experiment_recovery as r
from novel_ids.fusion.stage7 import AdaptiveResidualFusion
from novel_ids.alignment.stage8 import Stage8SelectiveAlignment, NSL_KDD, UNSW_NB15
from novel_ids.fusion.stage9 import UnifiedRepresentation
from novel_ids.classification.stage11 import Stage11Classifier, compute_class_weights
from novel_ids.taxonomy.stage11 import load_taxonomy
from novel_ids.calibration.temperature import TemperatureScaler, expected_calibration_error
from novel_ids.ood.stage11 import ClassConditionalMahalanobis, OODScoreCombiner, energy_score

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def emit(log,msg):
    line=f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line,flush=True)
    with Path(log).open("a",encoding="utf-8") as f:f.write(line+"\n")

def infer_rows(ds,split,indices,helper,branches,stage7,stage8,stage9,stage10,classifier,
               labels,level,confidence,group_only,level3_mask,aug_cfg,log_path,collect_zs=False):
    out_z=[]; out_l=[]; out_y=[]; out_s=[]
    for st in range(0,len(indices),256):
        if r.free_ram_gb()<2.0: raise RuntimeError(f"HARD STOP free RAM below 2 GiB: {r.free_ram_gb():.2f}")
        ix=np.asarray(indices[st:st+256],dtype=np.int64)
        b=r.source_batch(helper,branches,ds,split,ix,False,
            torch.Generator(device=r.DEVICE).manual_seed(4300+(0 if ds=="nsl_kdd" else 1)),
            level3_mask,aug_cfg)
        sid=torch.full((len(ix),),NSL_KDD if ds=="nsl_kdd" else UNSW_NB15,device=r.DEVICE,dtype=torch.long)
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.float16):
            logits,_,_,fused=r.batch_forward(b,stage7,stage8,stage9,stage10,classifier,sid,
                level,confidence,group_only,1.0)
        out_z.append(fused["Z_u"].detach().float().cpu())
        out_l.append(logits.detach().float().cpu())
        out_y.append(np.asarray(labels[ds][split][ix],dtype=np.int64))
        if collect_zs: out_s.append(b["Z_s"].detach().float().cpu())
        if st==0 or (st//256)%50==0:
            emit(log_path,f"EMBED {ds} {split} rows={min(len(indices),st+256)}/{len(indices)} free_ram_gb={r.free_ram_gb():.2f}")
    return torch.cat(out_z),torch.cat(out_l),np.concatenate(out_y),(torch.cat(out_s) if collect_zs else None)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-dir",required=True)
    ap.add_argument("--checkpoint",required=True)
    args=ap.parse_args()
    out=Path(args.run_dir)
    out.mkdir(parents=True,exist_ok=False)
    log=out/"progress.log"
    r.RUN_DIR=out; r.DEVICE=torch.device("cuda"); r.ABLATION_MODE="full"
    r.HEAD_MODE="unified"; r.BATCH_PER_DATASET=256; r.CACHE_ROOT=None
    r.verify_protected()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    free,total=torch.cuda.mem_get_info()
    if free<5*1024**3: raise RuntimeError(f"Preflight GPU free below 5 GiB: {free/1024**3:.2f}")
    if r.free_ram_gb()<3.0: raise RuntimeError(f"Preflight free RAM below 3 GiB: {r.free_ram_gb():.2f}")
    torch.set_num_threads(2); torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(43); np.random.seed(43)
    r.taxonomy=load_taxonomy(r.TAXONOMY,purpose="training")
    ck_path=Path(args.checkpoint)
    cfg_path=ck_path.parent/"run_config.json"
    ple_path=ck_path.parent/"ple_fit_metadata.json"
    cfg=json.loads(cfg_path.read_text(encoding="utf-8"))
    ple_meta=json.loads(ple_path.read_text(encoding="utf-8"))
    if cfg.get("ple_variant")!="C" or cfg.get("seed")!=43 or cfg.get("head_mode")!="unified":
        raise RuntimeError("Selected checkpoint config is not the approved C seed43 unified run")
    if ple_meta.get("fit_source")!="source_training_rows_only" or ple_meta.get("pooled_training_rows")!=241051:
        raise RuntimeError("PLE metadata does not confirm the approved training-only edge fit")
    ck_sha=sha(ck_path); cfg_sha=sha(cfg_path); ple_sha=sha(ple_path); tax_sha=sha(r.TAXONOMY)
    helper,branches=r.read_data(); r.helper=helper
    r.memmap_dataset_inputs(helper,out,log)
    labels=r.load_labels(r.taxonomy)
    ck5=torch.load(r.STAGE5,map_location="cpu",weights_only=False); aug_cfg=ck5["config"]; del ck5
    level,confidence,group_only,level3_mask=r.make_metadata()
    r.COMMON_MASK=(level==1)
    with torch.no_grad():
        ii=helper.stage5._source_indices(78,None,r.DEVICE)
        r.PLE_FEATURE_IDENTITIES,_=helper.stage5._identity_tokens(78,ii,helper.stage5.source_descriptors,r.DEVICE)
        r.PLE_FEATURE_IDENTITIES=r.PLE_FEATURE_IDENTITIES.detach()
    stage7=AdaptiveResidualFusion().to(r.DEVICE).eval()
    stage8=Stage8SelectiveAlignment(coral_lambda=0.05,mode="compatibility").to(r.DEVICE).eval()
    stage9=UnifiedRepresentation()
    from novel_ids_experimental.stage10_ple.ple_tokenizer import Stage10PLETransformer
    stage10=Stage10PLETransformer("C",num_features=78,initialize_ple=False).to(r.DEVICE)
    stage10.initialize_ple(); stage10.to(r.DEVICE); stage10.eval()
    pooled=np.concatenate([labels[d]["train"] for d in r.DATASETS])
    cw,_=compute_class_weights([r.taxonomy.classes[int(i)] for i in pooled],r.taxonomy.classes,clip_ratio=15.0)
    classifier=Stage11Classifier(len(r.taxonomy.classes),class_weights=cw).to(r.DEVICE).eval()
    ck=torch.load(ck_path,map_location=r.DEVICE,weights_only=False)
    for key,expected in (("stage5_sha256",r.STAGE5_SHA),("stage6_sha256",r.STAGE6_SHA),("taxonomy_sha256",tax_sha)):
        if ck.get(key)!=expected: raise RuntimeError(f"Checkpoint provenance mismatch: {key}")
    stage7.load_state_dict(ck["stage7"],strict=True)
    stage8.load_state_dict(ck["stage8"],strict=True)
    stage10.load_state_dict(ck["stage10"],strict=True)
    classifier.load_state_dict(ck["classifier"],strict=True)
    step=int(ck["step"]); seed=int(ck["seed"])
    del ck; gc.collect(); torch.cuda.empty_cache()
    if seed!=43 or step!=5000: raise RuntimeError(f"Unexpected selected checkpoint seed/step: {seed}/{step}")
    if not bool(stage8.compatibility.references_fitted.item()):
        raise RuntimeError("Selected checkpoint is missing frozen Stage8 source-training references")
    edges_sha=hashlib.sha256(stage10.ple.edges.detach().cpu().numpy().tobytes()).hexdigest()
    if edges_sha!=ple_meta.get("edge_sha256"): raise RuntimeError("Checkpoint PLE edges do not match training metadata")
    emit(log,f"CALIBRATION_START seed={seed} step={step} checkpoint_sha={ck_sha} cfg_sha={cfg_sha} ple_sha={ple_sha} edge_sha={edges_sha}")
    train_z=[]; train_logits=[]; train_y=[]; train_zs=[]; train_ids=[]
    val_z={}; val_logits={}; val_y={}; val_zs={}
    for di,ds in enumerate(r.DATASETS):
        n=len(labels[ds]["train"])
        rg=np.random.default_rng(4300+di)
        cal_idx=np.sort(rg.choice(n,min(20000,n),replace=False))
        probe_idx=np.sort(np.random.default_rng(5300+di).choice(n,min(10000,n),replace=False))
        z,l,y,_=infer_rows(ds,"train",cal_idx,helper,branches,stage7,stage8,stage9,stage10,
                           classifier,labels,level,confidence,group_only,level3_mask,aug_cfg,log)
        train_z.append(z); train_logits.append(l); train_y.append(y)
        train_ids.append(np.full(len(y),di,dtype=np.int64))
        _,_,_,zs=infer_rows(ds,"train",probe_idx,helper,branches,stage7,stage8,stage9,stage10,
                            classifier,labels,level,confidence,group_only,level3_mask,aug_cfg,log,collect_zs=True)
        train_zs.append(zs)
        nv=len(labels[ds]["validation"])
        zi,li,yi,zsi=infer_rows(ds,"validation",np.arange(nv),helper,branches,stage7,stage8,stage9,stage10,
                               classifier,labels,level,confidence,group_only,level3_mask,aug_cfg,log,collect_zs=True)
        val_z[ds]=zi; val_logits[ds]=li; val_y[ds]=yi; val_zs[ds]=zsi
        emit(log,f"EMBED_COMPLETE {ds} train_cal={len(y)} train_probe={len(probe_idx)} validation={len(yi)}")
    tr_z=torch.cat(train_z); tr_l=torch.cat(train_logits)
    tr_y=torch.as_tensor(np.concatenate(train_y),dtype=torch.long)
    va_l=torch.cat([val_logits[d] for d in r.DATASETS])
    va_y=torch.as_tensor(np.concatenate([val_y[d] for d in r.DATASETS]),dtype=torch.long)
    scaler=TemperatureScaler().fit(va_l,va_y); temperature=float(scaler.temperature)
    mahal=ClassConditionalMahalanobis(min_class_samples=20,shrinkage=0.1,ridge=1e-4).fit(tr_z,tr_y)
    tr_m=mahal.score(tr_z); tr_e=energy_score(tr_l,temperature=temperature)
    comb=OODScoreCombiner(weights=(0.5,0.5)).fit(tr_m,tr_e)
    va_m=mahal.score(va_z:=torch.cat([val_z[d] for d in r.DATASETS]))
    va_e=energy_score(va_l,temperature=temperature); va_score=comb.score(va_m,va_e)
    tau_ood=float(torch.quantile(va_score,0.95).item())
    va_prob=torch.softmax(va_l/temperature,dim=1)
    va_conf=va_prob.max(1).values.detach().cpu().numpy()
    va_score_np=va_score.detach().cpu().numpy()
    va_correct=(va_prob.argmax(1).detach().cpu().numpy()==va_y.numpy())
    tau_conf=float(np.quantile(va_conf,0.10))
    known_for_selective=va_score_np<=tau_ood
    frozen_accept=known_for_selective & (va_conf>=tau_conf)
    frozen_op={"tau_conf":tau_conf,"tau_ood":tau_ood,
        "coverage":float(frozen_accept.mean()),
        "selective_accuracy":float(va_correct[frozen_accept].mean()) if frozen_accept.any() else None,
        "selective_risk":float(1.0-va_correct[frozen_accept].mean()) if frozen_accept.any() else None,
        "accepted_rows":int(frozen_accept.sum()),"total_rows":int(len(va_conf))}
    eligible_conf=va_conf[known_for_selective]; eligible_correct=va_correct[known_for_selective]
    order=np.argsort(-eligible_conf,kind="mergesort")
    sorted_conf=eligible_conf[order]; sorted_correct=eligible_correct[order]
    group_ends=np.flatnonzero(np.r_[sorted_conf[1:]!=sorted_conf[:-1],True])
    group_k=group_ends+1; group_acc=np.cumsum(sorted_correct)[group_ends]/group_k
    acceptable=np.flatnonzero(group_acc>=0.90)
    if len(acceptable):
        k=int(group_k[acceptable[-1]]); tau_conf_90=float(sorted_conf[k-1])
        op_mask=known_for_selective & (va_conf>=tau_conf_90)
        operating_point_90={"available":True,"tau_conf":tau_conf_90,"tau_ood":tau_ood,
            "coverage":float(op_mask.mean()),"selective_accuracy":float(va_correct[op_mask].mean()),
            "selective_risk":float(1.0-va_correct[op_mask].mean()),
            "accepted_rows":int(op_mask.sum()),"total_rows":int(len(va_conf)),"accuracy_target":0.90}
    else:
        operating_point_90={"available":False,"tau_conf":None,"tau_ood":tau_ood,
            "coverage":0.0,"selective_accuracy":None,"selective_risk":None,
            "accepted_rows":0,"total_rows":int(len(va_conf)),"accuracy_target":0.90}
    risk_coverage=[]
    for q in np.linspace(0.0,1.0,11):
        threshold=float(np.quantile(va_conf,q)); mask=known_for_selective & (va_conf>=threshold)
        risk_coverage.append({"confidence_quantile":float(q),"tau_conf":threshold,
            "coverage":float(mask.mean()),"selective_accuracy":float(va_correct[mask].mean()) if mask.any() else None,
            "accepted_rows":int(mask.sum())})
    probe=LogisticRegression(max_iter=1000,solver="lbfgs",n_jobs=2,random_state=43)
    xtr=np.concatenate([x.numpy() for x in train_zs]); ytr=np.concatenate([np.full(len(train_zs[i]),i) for i in range(2)])
    xva=np.concatenate([val_zs[d].numpy() for d in r.DATASETS]); yva=np.concatenate([np.full(len(val_zs[d]),i) for i,d in enumerate(r.DATASETS)])
    probe.fit(xtr,ytr); probe_pred=probe.predict(xva); probe_prob=probe.predict_proba(xva)[:,1]
    probe_metrics={"balanced_train_rows_per_dataset":int(min(len(x) for x in train_zs)),
        "validation_accuracy":float(accuracy_score(yva,probe_pred)),
        "validation_balanced_accuracy":float(balanced_accuracy_score(yva,probe_pred)),
        "validation_roc_auc":float(roc_auc_score(yva,probe_prob)),"random_baseline_accuracy":0.5}
    per={}
    for ds in r.DATASETS:
        lo=val_logits[ds]; y=val_y[ds]
        probs=torch.softmax(lo/temperature,dim=1); pred=probs.argmax(1).numpy()
        m=mahal.score(val_z[ds]); e=energy_score(lo,temperature=temperature); score=comb.score(m,e)
        per[ds]={"rows":int(len(y)),"accuracy":float(accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,labels=np.unique(y),average="macro",zero_division=0)),
            "weighted_f1":float(f1_score(y,pred,average="weighted",zero_division=0)),
            "ece_15_bins":expected_calibration_error(lo/temperature,torch.as_tensor(y)),
            "ood_score_mean":float(score.mean()),"ood_score_p95":float(torch.quantile(score,0.95)),
            "uncertain_rate":float((probs.max(1).values<tau_conf).float().mean()),
            "unfamiliar_rate":float((score>tau_ood).float().mean())}
    payload={"phase":"STEP2_PLE_C","ple_variant":"C","seed_selected":seed,"best_step":step,
        "checkpoint":str(ck_path),"checkpoint_sha256":ck_sha,"run_config_sha256":cfg_sha,
        "ple_fit_metadata_sha256":ple_sha,"ple_edge_sha256":edges_sha,
        "stage5_sha256":r.STAGE5_SHA,"stage6_sha256":r.STAGE6_SHA,"taxonomy_sha256":tax_sha,
        "temperature":temperature,"tau_ood_validation_p95":tau_ood,"tau_conf_validation_p10":tau_conf,
        "frozen_threshold_validation_metrics":frozen_op,"operating_point_90pct_validation":operating_point_90,
        "risk_coverage_validation":risk_coverage,
        "ood_combiner":{"weights":[0.5,0.5],"train_mahal_mean":comb.mean_mahalanobis,
            "train_mahal_std":comb.std_mahalanobis,"train_energy_mean":comb.mean_energy,
            "train_energy_std":comb.std_energy,"mahal_min_class_samples":20,
            "mahal_shrinkage":0.1,"mahal_ridge":1e-4,
            "excluded_classes":{r.taxonomy.classes[k]:v for k,v in (mahal.excluded_classes or {}).items()},
            "included_counts":{r.taxonomy.classes[k]:v for k,v in (mahal.included_counts or {}).items()}},
        "validation_metrics":per,"dataset_identity_probe_Z_s":probe_metrics,
        "data_access":"source train and validation only; no independent test or unseen data accessed",
        "training_sample_scope":"20,000 rows per dataset for Mahalanobis/energy; 10,000 per dataset for identity probe; all source validation rows retained"}
    cal_path=out/"step2_ple_calibration.json"
    cal_path.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
    frozen={"model_family":"Stage10 PLE additive variant C","seed":seed,"best_step":step,
        "checkpoint":str(ck_path),"checkpoint_sha256":ck_sha,"run_config_sha256":cfg_sha,
        "ple_fit_metadata_sha256":ple_sha,"ple_edge_sha256":edges_sha,
        "stage5_sha256":r.STAGE5_SHA,"stage6_sha256":r.STAGE6_SHA,"taxonomy_sha256":tax_sha,
        "temperature":temperature,"tau_ood":tau_ood,"tau_conf":tau_conf,
        "tau_conf_90pct_validation":operating_point_90["tau_conf"],
        "operating_point_90pct_validation":operating_point_90,
        "risk_coverage_validation":risk_coverage,
        "ood_combiner":payload["ood_combiner"],
        "mahalanobis":{"means":{r.taxonomy.classes[k]:v.detach().cpu().tolist() for k,v in mahal.means.items()},
            "precision":mahal.precision.detach().cpu().tolist(),
            "included_counts":{r.taxonomy.classes[k]:v for k,v in (mahal.included_counts or {}).items()},
            "excluded_classes":{r.taxonomy.classes[k]:v for k,v in (mahal.excluded_classes or {}).items()}},
        "classes":list(r.taxonomy.classes),
        "calibration_data":"source training and validation only"}
    frozen_path=out/"step2_ple_frozen_config.json"
    frozen_path.write_text(json.dumps(frozen,indent=2,allow_nan=False),encoding="utf-8")
    payload["frozen_config_sha256"]=sha(frozen_path)
    cal_path.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
    emit(log,f"CALIBRATION_COMPLETE T={temperature:.8f} tau_ood={tau_ood:.8f} tau_conf={tau_conf:.8f} frozen_config_sha={sha(frozen_path)}")
    print(json.dumps(payload,indent=2),flush=True)
    del helper,branches,train_z,train_logits,train_y,train_zs,val_z,val_logits,val_y,val_zs
    gc.collect(); torch.cuda.empty_cache()

if __name__=="__main__": main()
