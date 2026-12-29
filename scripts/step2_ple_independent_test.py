from __future__ import annotations
import argparse, gc, hashlib, json, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, torch, yaml
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score, roc_curve)
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))
import novel_ids_experimental.stage10_ple.run_stage10_ple_experiment_recovery as r
from novel_ids.fusion.stage7 import AdaptiveResidualFusion
from novel_ids.alignment.stage8 import Stage8SelectiveAlignment,NSL_KDD,UNSW_NB15
from novel_ids.fusion.stage9 import UnifiedRepresentation
from novel_ids.classification.stage11 import Stage11Classifier,compute_class_weights
from novel_ids.taxonomy.stage11 import load_taxonomy
from novel_ids.calibration.temperature import expected_calibration_error
from novel_ids.ood.stage11 import ClassConditionalMahalanobis,OODScoreCombiner,energy_score

CKPT=Path(r"C:\NOVEL_IDS_runs\step2_ple_C_seed43_full\best.pt")
CAL_DIR=Path(r"C:\NOVEL_IDS_runs\step2_ple_C_seed43_calibration_final2")
CAL_JSON=CAL_DIR/"step2_ple_calibration.json"
FROZEN=CAL_DIR/"step2_ple_frozen_config.json"
MAP_PATH=ROOT/"config"/"phaseC_label_map.yaml"
DATA_ART={
 "nsl_kdd":ROOT/"data"/"processed"/"unified_representation"/"nsl_kdd_unified_v2_no_kddtest_feature_overlap.joblib",
 "unsw_nb15":ROOT/"data"/"processed"/"unified_representation"/"unsw_nb15_unified_v2_no_test_feature_overlap.joblib",
}
EXPECTED={"nsl_kdd":21880,"unsw_nb15":73791}
LOCKED={
 "checkpoint":"65d86592ccdc7967bf71dad62b5f5f25834b40e12fdc601a6ab9a4b9cf090991",
 "run_config":"ad67cc5fea44f59f07dbba9e1597fb4bac1db44a99eb4929f66f8defb0cb39f2",
 "ple_metadata":"872bd2ea9bc05b2a136fa13be3711561cceb0f3e9e3653953038947b14c784b3",
 "taxonomy":"374b5ca004933e794a798ff83bc2219538b3b2623d01fdd3e3c30dc413d2227e",
 "calibration":"6eab358dda1eb85ae09b05b6d5bb1cb17cf1ed6086259f9ab162d1b515f9596c",
 "frozen_config":"ef41dc83708a5b9b9c8dd9e02b65ba6f306a8d9c2a2bdfb126359d4f5beea799",
}
DISCLOSURE=("This model was developed after the primary model's test results were seen; "
            "its test numbers are not an unbiased estimate and are shown beside the original, pre-registered result.")

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
def emit(log,msg):
 line=f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
 print(line,flush=True)
 with Path(log).open("a",encoding="utf-8") as f:f.write(line+"\n")
def norm(x): return str(x).strip().casefold()
def metric_block(y,pred,class_names):
 y=np.asarray(y,dtype=np.int64); pred=np.asarray(pred,dtype=np.int64)
 ids=np.arange(len(class_names))
 p,rec,f,s=precision_recall_fscore_support(y,pred,labels=ids,zero_division=0)
 return {"rows":int(len(y)),"accuracy":float(accuracy_score(y,pred)),
   "macro_precision":float(np.mean(p)),"macro_recall":float(np.mean(rec)),
   "macro_f1":float(np.mean(f)),"weighted_f1":float(f1_score(y,pred,labels=ids,average="weighted",zero_division=0)),
   "per_class":{class_names[i]:{"precision":float(p[i]),"recall":float(rec[i]),
       "per_class_accuracy":float(rec[i]),"f1":float(f[i]),"support":int(s[i])} for i in ids},
   "confusion_matrix":confusion_matrix(y,pred,labels=ids).tolist(),"class_order":list(class_names)}
def binary_block(true_attack,pred_attack):
 yt=np.asarray(true_attack,dtype=np.int64); yp=np.asarray(pred_attack,dtype=np.int64)
 cm=confusion_matrix(yt,yp,labels=[0,1]); tn,fp,fn,tp=[int(x) for x in cm.ravel()]
 return {"rows":int(len(yt)),"accuracy":float(accuracy_score(yt,yp)),
   "precision":float(tp/max(tp+fp,1)),"recall":float(tp/max(tp+fn,1)),
   "f1":float(2*tp/max(2*tp+fp+fn,1)),"specificity":float(tn/max(tn+fp,1)),
   "false_alarm_rate":float(fp/max(fp+tn,1)),"false_negative_rate":float(fn/max(fn+tp,1)),
   "confusion_matrix":[[tn,fp],[fn,tp]],"class_order":["Normal","Attack"]}
def selective_block(correct,confidence,ood_score,tau_conf,tau_ood,predicted=None):
 unfamiliar=ood_score>float(tau_ood)
 uncertain=(confidence<float(tau_conf))&(~unfamiliar)
 accepted=(~unfamiliar)&(~uncertain)
 n=len(confidence)
 acc=float(correct[accepted].mean()) if accepted.any() else None
 counts={"Unfamiliar":int(unfamiliar.sum()),"Uncertain":int(uncertain.sum()),"Accepted":int(accepted.sum())}
 if predicted is not None:
  pred=np.asarray(predicted,dtype=object)
  counts["Normal"]=int(((accepted)&(pred=="Normal")).sum())
  counts["Known attack"]=int(((accepted)&(pred!="Normal")).sum())
 return {"tau_conf":float(tau_conf),"tau_ood":float(tau_ood),
   "coverage":float(accepted.mean()),"selective_accuracy":acc,
   "selective_risk":float(1-acc) if acc is not None else None,
   "accepted_rows":int(accepted.sum()),"rejected_rows":int(n-accepted.sum()),
   "unfamiliar_rows":int(unfamiliar.sum()),"uncertain_rows":int(uncertain.sum()),
   "decision_counts":counts}
def count_values(values):
 u,c=np.unique(np.asarray(values,dtype=object),return_counts=True)
 return {str(k):int(v) for k,v in zip(u,c)}
def ood_block(positive,score):
 y=np.asarray(positive,dtype=np.int64); s=np.asarray(score,dtype=np.float64)
 if len(np.unique(y))<2:
  return {"auroc":None,"average_precision":None,"fpr_at_95_tpr":None,
          "positive_rows":int(y.sum()),"negative_rows":int((1-y).sum()),
          "note":"OOD ranking metric undefined because both positive and negative groups are not present."}
 fpr,tpr,_=roc_curve(y,s)
 valid=np.flatnonzero(tpr>=0.95)
 return {"auroc":float(roc_auc_score(y,s)),"average_precision":float(average_precision_score(y,s)),
   "fpr_at_95_tpr":float(np.min(fpr[valid])) if len(valid) else None,
   "positive_rows":int(y.sum()),"negative_rows":int((1-y).sum())}
def map_labels_from_config():
 cfg=yaml.safe_load(MAP_PATH.read_text(encoding="utf-8"))
 nsl={norm(x):fam for fam,names in cfg["nsl_kdd"]["families"].items() for x in names}
 nsl["normal"]="Normal"
 unsw={norm(k):v for k,v in cfg["unsw_nb15"]["mappings"].items()}
 for alias,target in cfg["unsw_nb15"].get("aliases",{}).items(): unsw[norm(alias)]=unsw[norm(target)]
 def map_one(ds,raw):
  key=norm(raw)
  if ds=="nsl_kdd":
   if key=="Normal".casefold(): return "Normal"
   fam=nsl.get(key)
   return cfg["nsl_kdd"]["unified"].get(fam,"UNSUPPORTED_"+str(raw)) if fam else "UNSUPPORTED_"+str(raw)
  return unsw.get(key,"UNSUPPORTED_"+str(raw))
 return cfg,map_one,nsl
def native_label_names(ds,raw,train_classes,nsl_map):
 if ds=="nsl_kdd":
  key=norm(raw)
  if key=="normal": return "Normal"
  return nsl_map.get(key,"UNSUPPORTED_"+str(raw))
 key=norm(raw)
 if key=="backdoors": key="backdoor"
 native_map={norm(x):x for x in train_classes}
 if "backdoor" not in native_map and "backdoors" in native_map: native_map["backdoor"]=native_map["backdoors"]
 return native_map.get(key,"UNSUPPORTED_"+str(raw))
def native_prediction_names(ds,predicted,train_classes):
 if ds=="nsl_kdd":
  return {"Normal":"Normal","DoS":"DoS","Probe_Recon":"Probe",
          "NSL_R2L":"R2L","NSL_U2R":"U2R"}.get(predicted,"Other")
 mapping={"Normal":"normal","DoS":"dos","Probe_Recon":"reconnaissance",
   "UNSW_Exploits":"exploits","UNSW_Fuzzers":"fuzzers","UNSW_Generic":"generic",
   "UNSW_Analysis":"analysis","UNSW_Backdoor":"backdoor","UNSW_Shellcode":"shellcode",
   "UNSW_Worms":"worms"}
 native_map={norm(x):x for x in train_classes}
 if "backdoor" not in native_map and "backdoors" in native_map: native_map["backdoor"]=native_map["backdoors"]
 key=mapping.get(predicted)
 return native_map.get(key,"Other") if key else "Other"
def native_block(ds,true_raw,pred_names,train_classes,nsl_map):
 true_names=[native_label_names(ds,x,train_classes,nsl_map) for x in true_raw]
 pred_native=[native_prediction_names(ds,x,train_classes) for x in pred_names]
 classes=(["Normal","DoS","Probe","R2L","U2R"] if ds=="nsl_kdd" else list(train_classes))
 idx={norm(x):i for i,x in enumerate(classes)}
 other=len(classes)
 valid=np.asarray([not x.startswith("UNSUPPORTED_") for x in true_names],dtype=bool)
 yt=np.asarray([idx.get(norm(x),-1) for x in true_names],dtype=np.int64)
 yp=np.asarray([idx.get(norm(x),other) for x in pred_native],dtype=np.int64)
 valid &= yt>=0
 cm=confusion_matrix(yt[valid],yp[valid],labels=list(range(len(classes)))+[other])
 p,rec,f,s=precision_recall_fscore_support(yt[valid],yp[valid],labels=np.arange(len(classes)),zero_division=0)
 return {"rows":int(valid.sum()),"excluded_unsupported_rows":int((~valid).sum()),
   "accuracy":float(np.mean(yt[valid]==yp[valid])),
   "macro_f1":float(np.mean(f)),"weighted_f1":float(f1_score(yt[valid],yp[valid],
        labels=np.arange(len(classes)),average="weighted",zero_division=0)),
   "per_class":{classes[i]:{"precision":float(p[i]),"recall":float(rec[i]),
      "per_class_accuracy":float(rec[i]),"f1":float(f[i]),"support":int(s[i])} for i in range(len(classes))},
   "confusion_matrix":cm.tolist(),"class_order":classes+["Other_prediction"]}
def prepare_model(run_dir,log):
 r.RUN_DIR=Path(run_dir); r.DEVICE=torch.device("cuda"); r.ABLATION_MODE="full"
 r.HEAD_MODE="unified"; r.BATCH_PER_DATASET=256; r.CACHE_ROOT=None
 r.verify_protected()
 for p,k in ((CKPT,"checkpoint"),(CKPT.parent/"run_config.json","run_config"),
             (CKPT.parent/"ple_fit_metadata.json","ple_metadata"),(r.TAXONOMY,"taxonomy"),
             (CAL_JSON,"calibration"),(FROZEN,"frozen_config")):
  if sha(p).lower()!=LOCKED[k]: raise RuntimeError(f"Locked artifact hash mismatch: {k}")
 cal=json.loads(CAL_JSON.read_text(encoding="utf-8"))
 frozen=json.loads(FROZEN.read_text(encoding="utf-8"))
 if cal["checkpoint_sha256"].lower()!=LOCKED["checkpoint"] or frozen["checkpoint_sha256"].lower()!=LOCKED["checkpoint"]:
  raise RuntimeError("Calibration/checkpoint provenance mismatch")
 if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
 free,total=torch.cuda.mem_get_info()
 if free<5*1024**3: raise RuntimeError(f"GPU free below 5 GiB: {free/1024**3:.2f}")
 if r.free_ram_gb()<3.0: raise RuntimeError(f"Free RAM below 3 GiB: {r.free_ram_gb():.2f}")
 torch.set_num_threads(2); torch.set_num_interop_threads(2)
 torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
 r.taxonomy=load_taxonomy(r.TAXONOMY,purpose="evaluation")
 helper,branches=r.read_data(); r.helper=helper
 # Reuse the already-created read-only train/validation memmaps from final calibration.
 # This avoids writing another multi-GB copy immediately before the one-shot test.
 for ds in r.DATASETS:
  for split in ("train","validation"):
   mp=CAL_DIR/f"{ds}_{split}_input_memmap.joblib"
   if not mp.is_file(): raise RuntimeError(f"Required frozen train/validation memmap missing: {mp}")
   helper.datasets[ds][split]=joblib.load(mp,mmap_mode="r")
  emit(log,f"REUSED_FROZEN_INPUT_MEMMAPS {ds}")
 gc.collect()
 labels=r.load_labels(r.taxonomy)
 ck5=torch.load(r.STAGE5,map_location="cpu",weights_only=False); aug_cfg=ck5["config"]; del ck5
 level,confidence,group_only,level3_mask=r.make_metadata(); r.COMMON_MASK=(level==1)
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
 ck=torch.load(CKPT,map_location=r.DEVICE,weights_only=False)
 for key,expected in (("stage5_sha256",r.STAGE5_SHA),("stage6_sha256",r.STAGE6_SHA),("taxonomy_sha256",sha(r.TAXONOMY))):
  if ck.get(key)!=expected: raise RuntimeError(f"Checkpoint provenance mismatch: {key}")
 stage7.load_state_dict(ck["stage7"],strict=True); stage8.load_state_dict(ck["stage8"],strict=True)
 stage10.load_state_dict(ck["stage10"],strict=True); classifier.load_state_dict(ck["classifier"],strict=True)
 step=int(ck["step"]); seed=int(ck["seed"]); del ck; gc.collect(); torch.cuda.empty_cache()
 if (seed,step)!=(43,5000): raise RuntimeError(f"Wrong selected checkpoint seed/step: {seed}/{step}")
 if not bool(stage8.compatibility.references_fitted.item()): raise RuntimeError("Stage8 references missing")
 edge_sha=hashlib.sha256(stage10.ple.edges.detach().cpu().numpy().tobytes()).hexdigest()
 if edge_sha!=frozen["ple_edge_sha256"]: raise RuntimeError("PLE edge hash mismatch")
 # Restore frozen training-fitted OOD references from the calibration artifact.
 mcfg=frozen["mahalanobis"]; classes=list(frozen["classes"]); class_index={x:i for i,x in enumerate(classes)}
 mahal=ClassConditionalMahalanobis(min_class_samples=20,shrinkage=0.1,ridge=1e-4)
 mahal.means={class_index[name]:torch.as_tensor(v,device=r.DEVICE,dtype=torch.float32) for name,v in mcfg["means"].items()}
 mahal.precision=torch.as_tensor(mcfg["precision"],device=r.DEVICE,dtype=torch.float32)
 mahal.included_counts={class_index[name]:int(v) for name,v in mcfg["included_counts"].items()}
 mahal.excluded_classes={class_index[name]:int(v) for name,v in mcfg["excluded_classes"].items()}
 ocfg=frozen["ood_combiner"]
 comb=OODScoreCombiner(weights=tuple(ocfg["weights"]),mean_mahalanobis=float(ocfg["train_mahal_mean"]),
     std_mahalanobis=float(ocfg["train_mahal_std"]),mean_energy=float(ocfg["train_energy_mean"]),
     std_energy=float(ocfg["train_energy_std"]))
 emit(log,f"MODEL_READY seed={seed} step={step} checkpoint_sha={LOCKED['checkpoint']} edge_sha={edge_sha} ram_gb={r.free_ram_gb():.2f}")
 return helper,branches,labels,aug_cfg,level,confidence,group_only,level3_mask,stage7,stage8,stage9,stage10,classifier,mahal,comb,cal,frozen
def infer_validation_preflight(ds,helper,branches,stage7,stage8,stage9,stage10,classifier,level,confidence,group_only,level3_mask,aug_cfg):
 ix=np.arange(32)
 b=r.source_batch(helper,branches,ds,"validation",ix,False,torch.Generator(device=r.DEVICE),level3_mask,aug_cfg)
 sid=torch.full((len(ix),),NSL_KDD if ds=="nsl_kdd" else UNSW_NB15,device=r.DEVICE,dtype=torch.long)
 with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.float16):
  logits,_,_,fused=r.batch_forward(b,stage7,stage8,stage9,stage10,classifier,sid,level,confidence,group_only,1.0)
 if logits.shape!=(32,12) or not torch.isfinite(logits).all() or not torch.isfinite(fused["Z_u"]).all():
  raise RuntimeError(f"Validation preflight failed for {ds}")
 return float(logits.float().abs().mean().item())
def execute_test(run_dir,helper,branches,native_train,native_classes,aug_cfg,level,confidence,group_only,
                 level3_mask,stage7,stage8,stage9,stage10,classifier,mahal,comb,cal,frozen,log):
 cfg,map_one,nsl_family_map=map_labels_from_config()
 classes=list(r.taxonomy.classes); class_index={x:i for i,x in enumerate(classes)}
 tau_ood=float(cal["tau_ood_validation_p95"]); tau_conf=float(cal["tau_conf_validation_p10"])
 tau_conf_90=frozen["operating_point_90pct_validation"]["tau_conf"]
 if tau_conf_90 is None: tau_conf_90=tau_conf
 risk_thresholds=[float(x["tau_conf"]) for x in cal["risk_coverage_validation"]]
 datasets={}; pooled_arrays=[]
 test_manifest={"selected_checkpoint_sha256":LOCKED["checkpoint"],
   "calibration_sha256":LOCKED["calibration"],"frozen_config_sha256":LOCKED["frozen_config"],
   "label_map_sha256":sha(MAP_PATH),"splits_evaluated":["test_independent"],
   "splits_not_evaluated":["test_full"],"expected_rows":EXPECTED,"test_artifacts":{}}
 emit(log,"ONE_SHOT_TEST_OPENING independent partition only; no tuning or reruns")
 for ds in r.DATASETS:
  artifact_path=DATA_ART[ds]
  artifact_sha=sha(artifact_path)
  test_manifest["test_artifacts"][ds]={"path":str(artifact_path),"sha256":artifact_sha}
  (Path(run_dir)/"test_opening_manifest.json").write_text(json.dumps(test_manifest,indent=2),encoding="utf-8")
  art=joblib.load(artifact_path,mmap_mode="r")
  test=art["test_independent"]
  n=len(test["labels"])
  if n!=EXPECTED[ds]: raise RuntimeError(f"HARD STOP {ds} independent test rows {n} != {EXPECTED[ds]}")
  helper.datasets[ds]["test_independent"]=test
  raw=np.asarray(test["labels"]).astype(str)
  true_names=np.asarray([map_one(ds,x) for x in raw],dtype=object)
  known=np.asarray([not x.startswith("UNSUPPORTED_") for x in true_names],dtype=bool)
  if not known.all(): emit(log,f"WARNING unsupported_labels ds={ds} rows={int((~known).sum())}")
  y=np.asarray([class_index.get(x,-1) for x in true_names],dtype=np.int64)
  if np.any(known & (y<0)): raise RuntimeError(f"{ds}: mapped label missing from taxonomy")
  pred_logits=[]; pred_probs=[]; pred_names=[]; confs=[]; scores=[]
  start=time.time()
  for st in range(0,n,256):
   if r.free_ram_gb()<2.0: raise RuntimeError("HARD STOP free RAM below 2 GiB during independent test")
   if torch.cuda.max_memory_allocated()>6*1024**3: raise RuntimeError("HARD STOP GPU allocation above 6 GiB")
   ix=np.arange(st,min(n,st+256))
   b=r.source_batch(helper,branches,ds,"test_independent",ix,False,
       torch.Generator(device=r.DEVICE).manual_seed(4300+(0 if ds=="nsl_kdd" else 1)),level3_mask,aug_cfg)
   sid=torch.full((len(ix),),NSL_KDD if ds=="nsl_kdd" else UNSW_NB15,device=r.DEVICE,dtype=torch.long)
   with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.float16):
    logits,_,_,fused=r.batch_forward(b,stage7,stage8,stage9,stage10,classifier,sid,level,confidence,group_only,1.0)
    probs=torch.softmax(logits.float()/float(cal["temperature"]),dim=1)
    ood=comb.score(mahal.score(fused["Z_u"]),energy_score(logits.float(),temperature=float(cal["temperature"])))
   pred_logits.append(logits.float().cpu()); pred_probs.append(probs.cpu())
   pred_names.extend(np.asarray(classes,dtype=object)[probs.argmax(1).cpu().numpy()].tolist())
   confs.append(probs.max(1).values.cpu().numpy()); scores.append(ood.cpu().numpy())
   if st==0 or (st//256)%50==0:
    emit(log,f"TEST_PROGRESS ds={ds} rows={min(n,st+256)}/{n} free_ram_gb={r.free_ram_gb():.2f} elapsed_s={time.time()-start:.1f}")
  logits=torch.cat(pred_logits); probs=torch.cat(pred_probs).numpy()
  pred=np.argmax(probs,axis=1); pred_names=np.asarray(classes,dtype=object)[pred]
  conf=np.concatenate(confs); score=np.concatenate(scores)
  correct=known & (pred==y)
  attack_true=(true_names!="Normal")
  attack_pred=(pred_names!="Normal")
  multiclass=metric_block(y[known],pred[known],classes)
  binary=binary_block(attack_true,attack_pred)
  native=native_block(ds,raw,pred_names,native_classes[ds],nsl_family_map)
  selective_p10=selective_block(correct,conf,score,tau_conf,tau_ood,pred_names)
  selective_90=selective_block(correct,conf,score,tau_conf_90,tau_ood,pred_names)
  risk=[]
  for q,t in zip([x["confidence_quantile"] for x in cal["risk_coverage_validation"]],risk_thresholds):
   z=selective_block(correct,conf,score,t,tau_ood)
   risk.append({"validation_confidence_quantile":q,"tau_conf":t,"coverage":z["coverage"],
      "selective_accuracy":z["selective_accuracy"],"selective_risk":z["selective_risk"]})
  train_names=set(map(norm,native_train[ds]))
  test_only=np.asarray([(norm(x) not in train_names and norm(x)!="normal") for x in raw],dtype=bool) if ds=="nsl_kdd" else np.zeros(n,dtype=bool)
  ood_positive=(~known)|test_only
  ood_metrics=ood_block(ood_positive,score)
  ece=expected_calibration_error(torch.as_tensor(np.log(np.clip(probs,1e-8,1.0)),dtype=torch.float32),
       torch.as_tensor(y[known],dtype=torch.long)) if known.all() else None
  decisions_p10=np.where(score>tau_ood,"Unfamiliar",np.where(conf<tau_conf,"Uncertain",np.where(pred_names=="Normal","Normal","Known attack")))
  decisions_90=np.where(score>tau_ood,"Unfamiliar",np.where(conf<tau_conf_90,"Uncertain",np.where(pred_names=="Normal","Normal","Known attack")))
  outdir=Path(run_dir)/"predictions"; outdir.mkdir(parents=True,exist_ok=True)
  pred_path=outdir/f"{ds}_test_independent_predictions.csv"
  frame=pd.DataFrame({"row_index":np.arange(n),"true_raw":raw,"true_family":true_names,
      "predicted_family":pred_names,"confidence":conf,"ood_score":score,
      "decision_tau_conf_p10":decisions_p10,"decision_tau_conf_90pct_validation":decisions_90,
      "test_only_attack":test_only})
  frame.to_csv(pred_path,index=False)
  ds_result={"rows":n,"known_label_rows":int(known.sum()),"unsupported_label_rows":int((~known).sum()),
      "test_only_attack_rows":int(test_only.sum()),"multiclass_12":multiclass,"binary_attack_vs_normal":binary,
      "native_source_classes":native,"selective_at_frozen_p10":selective_p10,
      "selective_at_validation_90pct_operating_point":selective_90,"risk_coverage_test":risk,
      "ood_test_only_proxy":ood_metrics,"test_ece_15_bins":ece,
      "ood_score_summary":{"mean":float(score.mean()),"median":float(np.median(score)),
          "p95":float(np.quantile(score,.95)),"p99":float(np.quantile(score,.99))},
      "decision_counts_tau_conf_p10":count_values(decisions_p10),
      "decision_counts_validation_90pct_threshold":count_values(decisions_90),
      "prediction_file":str(pred_path),"prediction_sha256":sha(pred_path)}
  datasets[ds]=ds_result
  pooled_arrays.append({"y":y,"pred":pred,"known":known,"true_names":true_names,"pred_names":pred_names,
      "raw":raw,"conf":conf,"score":score,"test_only":test_only})
  partial={"selected_model":"Stage10 PLE additive C seed43","data_access":"test_independent only; test_full not evaluated",
      "posthoc_disclosure":DISCLOSURE,"test_manifest":test_manifest,"datasets":datasets,"pooled":None}
  (Path(run_dir)/"results.partial.json").write_text(json.dumps(partial,indent=2,allow_nan=False),encoding="utf-8")
  helper.datasets[ds].pop("test_independent",None); del test,art,frame
  gc.collect(); torch.cuda.empty_cache()
  emit(log,f"DATASET_TEST_COMPLETE ds={ds} rows={n} free_ram_gb={r.free_ram_gb():.2f}")
 # Pooled metrics across the two independent source test partitions.
 py=np.concatenate([x["y"][x["known"]] for x in pooled_arrays])
 pp=np.concatenate([x["pred"][x["known"]] for x in pooled_arrays])
 pknown=np.concatenate([x["known"] for x in pooled_arrays])
 ptrue=np.concatenate([x["true_names"] for x in pooled_arrays])
 ppnames=np.concatenate([x["pred_names"] for x in pooled_arrays])
 pconf=np.concatenate([x["conf"] for x in pooled_arrays]); pscore=np.concatenate([x["score"] for x in pooled_arrays])
 pcorrect=pknown & (np.concatenate([x["pred"] for x in pooled_arrays])==np.concatenate([x["y"] for x in pooled_arrays]))
 patt_true=(ptrue!="Normal"); patt_pred=(ppnames!="Normal")
 pooled={"rows":int(len(pconf)),"known_label_rows":int(pknown.sum()),
    "multiclass_12":metric_block(py,pp,classes),"binary_attack_vs_normal":binary_block(patt_true,patt_pred),
    "selective_at_frozen_p10":selective_block(pcorrect,pconf,pscore,tau_conf,tau_ood,ppnames),
    "selective_at_validation_90pct_operating_point":selective_block(pcorrect,pconf,pscore,tau_conf_90,tau_ood,ppnames),
    "risk_coverage_test":[{"validation_confidence_quantile":q,"tau_conf":t,
        "coverage":selective_block(pcorrect,pconf,pscore,t,tau_ood)["coverage"],
        "selective_accuracy":selective_block(pcorrect,pconf,pscore,t,tau_ood)["selective_accuracy"],
        "selective_risk":selective_block(pcorrect,pconf,pscore,t,tau_ood)["selective_risk"]}
        for q,t in zip([x["confidence_quantile"] for x in cal["risk_coverage_validation"]],risk_thresholds)],
    "ood_test_only_proxy":ood_block(np.concatenate([(~x["known"])|x["test_only"] for x in pooled_arrays]),pscore),
    "ood_score_summary":{"mean":float(pscore.mean()),"median":float(np.median(pscore)),
        "p95":float(np.quantile(pscore,.95)),"p99":float(np.quantile(pscore,.99))}}
 results={"selected_model":"Stage10 PLE additive C seed43","selected_checkpoint_sha256":LOCKED["checkpoint"],
    "calibration_sha256":LOCKED["calibration"],"frozen_config_sha256":LOCKED["frozen_config"],
    "posthoc_disclosure":DISCLOSURE,"data_access":"only test_independent; test_full was not evaluated",
    "test_manifest":test_manifest,"thresholds":{"temperature":float(cal["temperature"]),
      "tau_ood_validation_p95":tau_ood,"tau_conf_validation_p10":tau_conf,
      "tau_conf_90pct_validation":tau_conf_90},
    "validation_operating_point_90pct":frozen["operating_point_90pct_validation"],
    "original_pre_registered_primary_test":{"rows":95671,"accuracy":0.7681,
      "macro_f1":0.4767,"weighted_f1":0.7768,
      "note":"Original primary test result; PLE results below are post-hoc and not an unbiased estimate."},
    "datasets":datasets,"pooled":pooled}
 (Path(run_dir)/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
 emit(log,f"ONE_SHOT_TEST_COMPLETE pooled_rows={pooled['rows']} accuracy={pooled['multiclass_12']['accuracy']:.6f} macro_f1={pooled['multiclass_12']['macro_f1']:.6f}")
 return results

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--mode",choices=["preflight","execute"],required=True)
 ap.add_argument("--run-dir",required=True)
 args=ap.parse_args()
 out=Path(args.run_dir)
 if not out.is_absolute() or out.parent!=Path(r"C:\NOVEL_IDS_runs"): raise SystemExit("run-dir must be direct child of C:\\NOVEL_IDS_runs")
 if out.exists(): raise SystemExit(f"Refusing existing run directory: {out}")
 out.mkdir(parents=True,exist_ok=False)
 log=out/"progress.log"
 emit(log,f"START mode={args.mode}")
 setup=prepare_model(out,log)
 (helper,branches,labels,aug_cfg,level,confidence,group_only,level3_mask,stage7,stage8,stage9,stage10,classifier,mahal,comb,cal,frozen)=setup
 native_train={d:np.asarray(labels[d]["native_train"]).copy() for d in r.DATASETS}
 native_classes={d:tuple(labels[d]["native_classes"]) for d in r.DATASETS}
 if args.mode=="preflight":
  scores={}
  cfg,map_one,nsl_family_map=map_labels_from_config()
  for ds in r.DATASETS:
   scores[ds]=infer_validation_preflight(ds,helper,branches,stage7,stage8,stage9,stage10,classifier,
       level,confidence,group_only,level3_mask,aug_cfg)
   mapped=[map_one(ds,x) for x in native_train[ds][:64]]
   if any(str(x).startswith("UNSUPPORTED_") for x in mapped): raise RuntimeError(f"Training label mapping failed for {ds}")
   native_check=native_block(ds,native_train[ds][:64],np.asarray(mapped,dtype=object),native_classes[ds],nsl_family_map)
   if native_check["rows"]==0: raise RuntimeError(f"Native label mapping preflight failed for {ds}")
  # Validate pure metrics/decision routines on synthetic arrays without touching test data.
  assert metric_block(np.array([0,1]),np.array([0,1]),["Normal","Attack"])["accuracy"]==1.0
  assert binary_block(np.array([0,1]),np.array([0,1]))["f1"]==1.0
  decision_check=selective_block(np.array([True,False]),np.array([0.9,0.1]),np.array([0.1,2.0]),0.5,1.0,np.array(["Normal","DoS"]))
  assert decision_check["decision_counts"]["Normal"]==1 and decision_check["decision_counts"]["Unfamiliar"]==1
  assert ood_block(np.array([0,1]),np.array([0.1,0.9]))["auroc"]==1.0
  for path in DATA_ART.values():
   if not path.is_file(): raise RuntimeError(f"Independent test artifact path missing: {path}")
  emit(log,f"PREFLIGHT_PASS validation_logits_abs_mean={scores} label_mapping_and_metrics=PASS test_artifacts_opened=False")
  return
 # Free source train/validation arrays and labels before opening the independent test partitions.
 for ds in r.DATASETS: helper.datasets[ds].clear()
 helper.datasets={ds:{} for ds in r.DATASETS}; del labels
 gc.collect(); torch.cuda.empty_cache()
 if r.free_ram_gb()<3.0: raise RuntimeError(f"HARD STOP free RAM below 3 GiB before test opening: {r.free_ram_gb():.2f}")
 if __import__("shutil").disk_usage("C:\\").free<10*1024**3: raise RuntimeError("HARD STOP disk free below 10 GiB")
 if torch.cuda.max_memory_allocated()>6*1024**3: raise RuntimeError("HARD STOP GPU allocation above 6 GiB")
 (out/"test_opening_manifest.json").write_text(json.dumps({
    "test_split":"test_independent","test_full_evaluated":False,
    "selected_checkpoint_sha256":LOCKED["checkpoint"],"calibration_sha256":LOCKED["calibration"],
    "frozen_config_sha256":LOCKED["frozen_config"],"label_map_sha256":sha(MAP_PATH),
    "expected_rows":EXPECTED,"test_artifact_paths":{k:str(v) for k,v in DATA_ART.items()},
    "resource_preflight_free_ram_gib":r.free_ram_gb(),
    "data_access_statement":"Only test_independent will be forwarded; test_full will not be evaluated."},indent=2),encoding="utf-8")
 execute_test(out,helper,branches,native_train,native_classes,aug_cfg,level,confidence,group_only,
    level3_mask,stage7,stage8,stage9,stage10,classifier,mahal,comb,cal,frozen,log)

if __name__=="__main__": main()
