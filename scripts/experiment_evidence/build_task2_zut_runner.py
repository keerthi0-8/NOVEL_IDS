from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "run_task7_heldout_ood.py"
TARGET = ROOT / "scripts" / "run_task7_heldout_ood_zut.py"

COLLECT_OLD = '''def _collect_task7_split(helper,branches,stage7,stage8,stage9,stage10,classifier,ds,split,
                         source_indices,level,confidence,group_only,level3_mask,aug_cfg,seed):
    z_parts=[]; logit_parts=[]
    n=len(source_indices)
    rng=torch.Generator(device=DEVICE); rng.manual_seed(seed+(0 if ds=="nsl_kdd" else 1)+(0 if split=="train" else 1000))
    stage7.eval(); stage8.eval(); stage10.eval(); classifier.eval()
    for st in range(0,n,VAL_BATCH):
        idx=np.asarray(source_indices[st:min(n,st+VAL_BATCH)],dtype=np.int64)
        b=source_batch(helper,branches,ds,split,idx,False,rng,level3_mask,aug_cfg)
        sid=torch.full((len(idx),),NSL_KDD if ds=="nsl_kdd" else UNSW_NB15,device=DEVICE,dtype=torch.long)
        with torch.no_grad(),autocast_context():
            logits,_,_,fused=batch_forward(b,stage7,stage8,stage9,stage10,classifier,sid,
                level,confidence,group_only,1.0)
        z_parts.append(fused["Z_t"].float().cpu())
        logit_parts.append(logits.float().cpu())
    return torch.cat(z_parts),torch.cat(logit_parts)
'''

COLLECT_NEW = '''def _collect_task7_split(helper,branches,stage7,stage8,stage9,stage10,classifier,ds,split,
                         source_indices,level,confidence,group_only,level3_mask,aug_cfg,seed):
    z_u_parts=[]; z_t_parts=[]; logit_parts=[]
    n=len(source_indices)
    rng=torch.Generator(device=DEVICE); rng.manual_seed(seed+(0 if ds=="nsl_kdd" else 1)+(0 if split=="train" else 1000))
    stage7.eval(); stage8.eval(); stage10.eval(); classifier.eval()
    for st in range(0,n,VAL_BATCH):
        idx=np.asarray(source_indices[st:min(n,st+VAL_BATCH)],dtype=np.int64)
        b=source_batch(helper,branches,ds,split,idx,False,rng,level3_mask,aug_cfg)
        sid=torch.full((len(idx),),NSL_KDD if ds=="nsl_kdd" else UNSW_NB15,device=DEVICE,dtype=torch.long)
        with torch.no_grad(),autocast_context():
            logits,_,_,fused=batch_forward(b,stage7,stage8,stage9,stage10,classifier,sid,
                level,confidence,group_only,1.0)
        z_u_parts.append(fused["Z_u"].float().cpu())
        z_t_parts.append(fused["Z_t"].float().cpu())
        logit_parts.append(logits.float().cpu())
    return torch.cat(z_u_parts),torch.cat(z_t_parts),torch.cat(logit_parts)
'''

EVAL_NEW = '''def evaluate_heldout_ood(helper,branches,stage7,stage8,stage9,stage10,classifier,labels,
                         level,confidence,group_only,level3_mask,aug_cfg,run_dir,seed):
    target_ds=next(iter(HOLDOUT_CLASS_IDS))
    heldout_id=int(HOLDOUT_CLASS_IDS[target_ds])
    train_zu=[]; train_zt=[]; train_logits=[]; train_y=[]
    val_by_ds={}
    for ds in DATASETS:
        tr_idx=labels[ds]["train_source_indices"]
        zu,zt,lo=_collect_task7_split(helper,branches,stage7,stage8,stage9,stage10,classifier,ds,
            "train",tr_idx,level,confidence,group_only,level3_mask,aug_cfg,seed)
        train_zu.append(zu); train_zt.append(zt); train_logits.append(lo)
        train_y.append(torch.as_tensor(labels[ds]["train"],dtype=torch.long))
        va_idx=np.arange(len(labels[ds]["validation"]),dtype=np.int64)
        vzu,vzt,vlo=_collect_task7_split(helper,branches,stage7,stage8,stage9,stage10,classifier,ds,
            "validation",va_idx,level,confidence,group_only,level3_mask,aug_cfg,seed)
        val_by_ds[ds]={"z_u":vzu,"z_t":vzt,"logits":vlo,
            "labels":torch.as_tensor(labels[ds]["validation"],dtype=torch.long),
            "known_mask":torch.as_tensor(labels[ds]["validation_known_mask"],dtype=torch.bool),
            "heldout_mask":torch.as_tensor(labels[ds]["validation_heldout_mask"],dtype=torch.bool)}
    train_zu=torch.cat(train_zu); train_zt=torch.cat(train_zt)
    train_logits=torch.cat(train_logits); train_y=torch.cat(train_y)
    known_val_logits=torch.cat([val_by_ds[d]["logits"][val_by_ds[d]["known_mask"]] for d in DATASETS])
    known_val_y=torch.cat([val_by_ds[d]["labels"][val_by_ds[d]["known_mask"]] for d in DATASETS])
    scaler=TemperatureScaler().fit(known_val_logits,known_val_y)
    temperature=float(scaler.temperature)
    mahal_u=ClassConditionalMahalanobis(min_class_samples=20,shrinkage=0.1,ridge=1e-4).fit(train_zu,train_y)
    mahal_t=ClassConditionalMahalanobis(min_class_samples=20,shrinkage=0.1,ridge=1e-4).fit(train_zt,train_y)
    train_energy=energy_score(train_logits,temperature=temperature)
    combiner_u=OODScoreCombiner(weights=(0.5,0.5)).fit(mahal_u.score(train_zu),train_energy)
    combiner_t=OODScoreCombiner(weights=(0.5,0.5)).fit(mahal_t.score(train_zt),train_energy)

    calibration={"Z_u_mahalanobis":[],"Z_u_combined":[],"Z_t_mahalanobis":[],"Z_t_combined":[]}
    known_val_conf=[]
    for ds in DATASETS:
        item=val_by_ds[ds]; km=item["known_mask"]
        energy=energy_score(item["logits"],temperature=temperature)
        mu=mahal_u.score(item["z_u"]); mt=mahal_t.score(item["z_t"])
        cu=combiner_u.score(mu,energy); ct=combiner_t.score(mt,energy)
        calibration["Z_u_mahalanobis"].append(mu[km])
        calibration["Z_u_combined"].append(cu[km])
        calibration["Z_t_mahalanobis"].append(mt[km])
        calibration["Z_t_combined"].append(ct[km])
        known_val_conf.append(scaler.probabilities(item["logits"]).max(1).values[km])
    thresholds={name:float(torch.quantile(torch.cat(parts),0.95).item())
                for name,parts in calibration.items()}
    tau_conf=float(torch.quantile(torch.cat(known_val_conf),0.10).item())

    item=val_by_ds[target_ds]
    logits=item["logits"]; known=item["known_mask"]; held=item["heldout_mask"]
    probs=scaler.probabilities(logits); confidence_max=probs.max(1).values
    energy=energy_score(logits,temperature=temperature)
    score_map={
        "Z_u_mahalanobis":mahal_u.score(item["z_u"]).numpy(),
        "Z_u_combined":combiner_u.score(mahal_u.score(item["z_u"]),energy).numpy(),
        "Z_t_mahalanobis":mahal_t.score(item["z_t"]).numpy(),
        "Z_t_combined":combiner_t.score(mahal_t.score(item["z_t"]),energy).numpy(),
        "confidence_1_minus_max_probability":(1.0-confidence_max).numpy(),
        "energy":energy.numpy(),
    }
    truth=held.numpy().astype(int); known_np=known.numpy(); held_np=held.numpy()
    score_metrics={}
    for name,score in score_map.items():
        if int(truth.sum())==0 or int((truth==0).sum())==0:
            raise RuntimeError("Held-out validation split must contain both held-out and known rows")
        auc=float(roc_auc_score(truth,score)); ap=float(average_precision_score(truth,score))
        fpr,tpr,_=roc_curve(truth,score); idx=np.flatnonzero(tpr>=0.95)
        fpr95=float(fpr[idx[0]]) if len(idx) else 1.0
        threshold=thresholds.get(name)
        if threshold is None:
            # Non-embedding auxiliary scores also receive a known-validation-only threshold.
            if name=="energy":
                known_scores=[]
                for ds in DATASETS:
                    v=val_by_ds[ds]; known_scores.append(energy_score(v["logits"],temperature=temperature)[v["known_mask"]])
                threshold=float(torch.quantile(torch.cat(known_scores),0.95).item())
            else:
                threshold=float(torch.quantile(torch.cat(known_val_conf),0.05).item())
        score_metrics[name]={"auroc":auc,"aupr":ap,"fpr_at_95_tpr":fpr95,
            "threshold_known_validation_p95":threshold,
            "known_fpr":float(np.mean(score[known_np]>threshold)),
            "heldout_rejection_rate":float(np.mean(score[held_np]>threshold))}
    score_comb=score_map["Z_t_combined"]
    tau_ood=thresholds["Z_t_combined"]
    is_unfamiliar=score_comb>tau_ood
    is_uncertain=(~is_unfamiliar)&(confidence_max.numpy()<tau_conf)
    known_accept=known_np&(~is_unfamiliar)&(~is_uncertain)
    known_pred=probs.argmax(1).numpy(); known_true=item["labels"].numpy()
    known_conf=confidence_max.numpy()[known_np]
    known_correct=(known_pred[known_np]==known_true[known_np])
    confidence_order=np.argsort(-known_conf)
    coverage_accuracy=[]
    for coverage in (0.1,0.2,0.5,0.75,1.0):
        take=max(1,int(np.ceil(len(confidence_order)*coverage)))
        selected=confidence_order[:take]
        coverage_accuracy.append({"coverage":float(coverage),"accuracy":float(np.mean(known_correct[selected]))})
    held_unfamiliar=held_np&is_unfamiliar
    held_uncertain=held_np&is_uncertain
    held_accepted=held_np&(~is_unfamiliar)&(~is_uncertain)
    original_train_rows=len(helper.datasets[target_ds]["train"]["numeric_values"])
    result={"protocol":"Task 2: collect Z_u and Z_t; separate Mahalanobis and combined scores; thresholds from known validation only",
      "heldout_dataset":target_ds,"heldout_class":taxonomy.classes[heldout_id],
      "train_rows_excluded":int(original_train_rows-len(labels[target_ds]["train"])),
      "known_validation_rows":int(known_np.sum()),"heldout_validation_rows":int(held_np.sum()),
      "temperature_validation_known_only":temperature,
      "score_thresholds_known_validation_p95":thresholds,
      "tau_conf_validation_known_p10":tau_conf,
      "mahalanobis":{"min_class_samples":20,"shrinkage":0.1,"ridge":1e-4,
        "Z_u_excluded_classes":{taxonomy.classes[int(k)]:int(v) for k,v in (mahal_u.excluded_classes or {}).items()},
        "Z_t_excluded_classes":{taxonomy.classes[int(k)]:int(v) for k,v in (mahal_t.excluded_classes or {}).items()}},
      "combined_score_weights":[0.5,0.5],"score_comparison":score_metrics,
      "known_coverage_accuracy_curve":coverage_accuracy,
      "final_decision":{"known_coverage":float(known_accept.sum()/max(known_np.sum(),1)),
        "known_unfamiliar_false_rejection_rate":float((known_np&is_unfamiliar).sum()/max(known_np.sum(),1)),
        "known_uncertain_rate":float((known_np&is_uncertain).sum()/max(known_np.sum(),1)),
        "heldout_correct_unfamiliar_rejection_rate":float(held_unfamiliar.sum()/max(held_np.sum(),1)),
        "heldout_uncertain_rate":float(held_uncertain.sum()/max(held_np.sum(),1)),
        "heldout_false_accept_rate":float(held_accepted.sum()/max(held_np.sum(),1))},
      "data_access":"source train and known source validation used for fitting/calibration; held-out validation rows used only for final development evaluation; no test/unseen rows loaded"}
    atomic_json(run_dir/"heldout_ood_results.json",result)
    return result
'''

def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    if COLLECT_OLD not in text:
        raise SystemExit("Source _collect_task7_split body changed; refusing to generate an unverified copy.")
    text = text.replace(COLLECT_OLD, COLLECT_NEW, 1)
    start = text.index("def evaluate_heldout_ood(")
    end = text.index("\ndef main(args):", start)
    text = text[:start] + EVAL_NEW + text[end:]
    text = text.replace('ap.add_argument("--heldout-class",default=None)',
                        'ap.add_argument("--heldout-class",default=None)\n    ap.add_argument("--stage5-checkpoint",default=None)\n    ap.add_argument("--stage6-checkpoint",default=None)\n    ap.add_argument("--stage5-sha256",default=None)\n    ap.add_argument("--stage6-sha256",default=None)', 1)
    text = text.replace('global RUN_DIR,DEVICE,taxonomy,helper,ABLATION_MODE,HEAD_MODE,NATIVE_CLASSES,NATIVE_WEIGHTS,COMMON_MASK,BATCH_PER_DATASET,CACHE_ROOT,CACHE_ARRAYS,CACHE_MANIFEST_SHA,HOLDOUT_CLASS_IDS',
                        'global RUN_DIR,DEVICE,taxonomy,helper,ABLATION_MODE,HEAD_MODE,NATIVE_CLASSES,NATIVE_WEIGHTS,COMMON_MASK,BATCH_PER_DATASET,CACHE_ROOT,CACHE_ARRAYS,CACHE_MANIFEST_SHA,HOLDOUT_CLASS_IDS,STAGE5,STAGE6,STAGE5_SHA,STAGE6_SHA', 1)
    text = text.replace('    ABLATION_MODE=args.ablation\n',
                        '    if args.stage5_checkpoint: STAGE5=Path(args.stage5_checkpoint)\n    if args.stage6_checkpoint: STAGE6=Path(args.stage6_checkpoint)\n    if args.stage5_sha256: STAGE5_SHA=args.stage5_sha256.lower()\n    if args.stage6_sha256: STAGE6_SHA=args.stage6_sha256.lower()\n    ABLATION_MODE=args.ablation\n', 1)
    TARGET.write_text(text, encoding="utf-8")
    print(f"Created {TARGET}")


if __name__ == "__main__":
    main()
