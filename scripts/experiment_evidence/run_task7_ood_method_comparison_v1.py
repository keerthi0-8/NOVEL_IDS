from pathlib import Path
import sys,json,joblib,hashlib,math
import numpy as np,pandas as pd,yaml,torch
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(r"C:\Users\VaishnaviP\OneDrive\Desktop\Documents\NOVEL_IDS_Project")
RUNS=Path(r"C:\NOVEL_IDS_runs")
AUD=RUNS/"TASK1_TASK2_AUDIT_20261224"
HOLD=RUNS/"TASK7_HELDOUT_INJECTION_20261224"
OUT=HOLD/"evaluation_v1"
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/"src"))
from novel_ids.inference.api import load_model,onboard_csv,predict_csv

taxonomy=yaml.safe_load((ROOT/"config"/"taxonomy_unified.yaml").read_text(encoding="utf-8"))
classes=list(taxonomy["classes"])
def mapping_for(ds):
 return {str(x["original_label"]):x["unified_class"] for x in taxonomy["datasets"][ds]["mappings"]}

def build_known_csv(ds):
 art=ROOT/"data"/"interim"/"stage6_trainval_only"
 inputs=joblib.load(art/f"{ds}_inputs.joblib")
 labels=joblib.load(art/f"{ds}_labels.joblib")
 source_split=joblib.load(Path(inputs["metadata"]["source_validation_split_path"]))
 X=source_split["X_validation"].reset_index(drop=True)
 processor=joblib.load(ROOT/"data"/"processed"/"unified_representation"/f"{ds}_preprocessor.joblib")
 if len(X.columns)!=len(processor.feature_names): raise RuntimeError(f"{ds} validation feature count differs from stored preprocessor")
 X.columns=list(processor.feature_names)
 raw=np.asarray(labels["validation"]["labels"]).astype(str)
 if len(X)!=len(raw): raise RuntimeError(f"{ds} validation row/label mismatch")
 mp=mapping_for(ds)
 unknown=sorted(set(raw)-set(mp))
 if unknown: raise RuntimeError(f"{ds} validation labels absent from taxonomy map: {unknown[:10]}")
 y=np.asarray([mp[x] for x in raw],dtype=object)
 if "label" in X.columns: X=X.drop(columns=["label"])
 X=X.copy(); X["label"]=raw
 csv=OUT/f"{ds}_known_validation.csv"
 side=OUT/f"{ds}_known_validation_labels.csv"
 X.to_csv(csv,index=False)
 pd.DataFrame({"row_index":np.arange(len(y)),"source_dataset":ds,"original_label":raw,"true_class":y}).to_csv(side,index=False)
 return csv,side

def as_np(x):
 if torch.is_tensor(x): return x.detach().cpu().numpy().reshape(-1).astype(np.float64)
 return np.asarray(x).reshape(-1).astype(np.float64)

model=load_model(RUNS/"stage7_11"/"coral_screen_lambda0p05_seed43"/"best.pt",device="cpu")
original_score=model.ood_combiner.score

def infer_with_raw_scores(csv,sidecar,kind,metadata=None):
 if kind=="source":
  side=pd.read_csv(sidecar)
  report=onboard_csv(csv,model=model,label_column="label",chunksize=2048,calibration_rows=50000)
  expected_dataset=str(side["source_dataset"].iloc[0])
  if report.source_dataset!=expected_dataset: raise RuntimeError(f"Expected recognized source schema {expected_dataset}, got {report.source_dataset}")
 else:
  side=pd.read_csv(sidecar)
  side.insert(0,"row_index",np.arange(len(side)))
  report=onboard_csv(csv,model=model,feature_metadata_path=str(metadata),chunksize=2048,calibration_rows=50000)
 captured=[]
 def wrapped(mahal,energy):
  captured.append((as_np(mahal),as_np(energy)))
  return original_score(mahal,energy)
 model.ood_combiner.score=wrapped
 try:
  pred,meta=predict_csv(csv,model,onboarding=report,label_column="label" if kind=="source" else None,batch_size=256,chunk_size=2048,disk_backed=False)
 finally:
  model.ood_combiner.score=original_score
 if not isinstance(pred,pd.DataFrame): pred=pred.to_dataframe()
 pred=pred.reset_index(drop=True)
 if len(pred)!=len(side): raise RuntimeError(f"Prediction/sidecar mismatch {csv}: {len(pred)} vs {len(side)}")
 if kind=="source":
  if len(captured)!=math.ceil(len(pred)/256): raise RuntimeError(f"Expected one OOD call per source batch, got {len(captured)} for {len(pred)} rows")
  mahal=np.concatenate([x[0] for x in captured]); energy=np.concatenate([x[1] for x in captured])
 else:
  if len(captured)%2: raise RuntimeError(f"Unpaired branch score captures: {len(captured)}")
  nsl=np.concatenate([captured[i][0] for i in range(0,len(captured),2)])
  nsl_e=np.concatenate([captured[i][1] for i in range(0,len(captured),2)])
  unsw=np.concatenate([captured[i+1][0] for i in range(0,len(captured),2)])
  unsw_e=np.concatenate([captured[i+1][1] for i in range(0,len(captured),2)])
  branch=pred["source_branch"].astype(str).to_numpy()
  mahal=np.where(branch=="nsl_kdd",nsl,unsw)
  energy=np.where(branch=="nsl_kdd",nsl_e,unsw_e)
  if len(mahal)!=len(pred): raise RuntimeError("Unseen branch score row alignment failure")
 # Recompute combined score for the selected branch and verify API output.
 combined=as_np(original_score(torch.as_tensor(mahal,dtype=torch.float32),torch.as_tensor(energy,dtype=torch.float32)))
 api_combined=pd.to_numeric(pred["ood_score"],errors="coerce").to_numpy(dtype=np.float64)
 if not np.allclose(combined,api_combined,rtol=1e-4,atol=1e-4):
  raise RuntimeError(f"Combined-score parity failure: max abs delta {np.nanmax(np.abs(combined-api_combined))}")
 result=pd.DataFrame({
  "row_index":pred["row_index"].to_numpy(),
  "true_class":side["true_class"].astype(str).to_numpy() if "true_class" in side else "__UNKNOWN__",
  "source_dataset":side["source_dataset"].astype(str).to_numpy() if "source_dataset" in side else "ToN-IoT",
  "group":np.where(side["true_class"].astype(str).to_numpy()=="Normal","benign","known_attack") if "true_class" in side else "withheld_unknown",
  "best_guess_class":pred["best_guess_class"].astype(str).to_numpy(),
  "max_softmax_confidence":pd.to_numeric(pred["best_guess_probability"],errors="coerce").to_numpy(),
  "energy_score":energy,"mahalanobis_distance":mahal,"combined_ood_score":combined,
  "source_branch":pred["source_branch"].astype(str).to_numpy(),
 })
 return result,{"onboarding":report.to_dict(),"prediction_meta":meta,"score_capture_calls":len(captured)}

# Known validation is sourced only from the two frozen source validation partitions.
known_parts=[]; provenance={}
for ds in ("nsl_kdd","unsw_nb15"):
 csv,side=build_known_csv(ds)
 part,prov=infer_with_raw_scores(csv,side,"source")
 known_parts.append(part); provenance[ds]=prov
known=pd.concat(known_parts,ignore_index=True)
if known.true_class.isin(["__UNKNOWN__"]).any(): raise RuntimeError("Known validation unexpectedly contains unknown labels")
# Unknown family is one complete ToN-IoT injection type, absent from the 12-class taxonomy.
inj_csv=HOLD/"ton_iot_injection_unknown_features_v1.csv"
inj_side=HOLD/"ton_iot_injection_unknown_labels_v1.csv"
inj,injprov=infer_with_raw_scores(inj_csv,inj_side,"unseen",RUNS/"ToN_IoT_recovery"/"ton_iot_feature_metadata_V2_20261224.yaml")
if len(inj)!=20000 or not (inj.group=="withheld_unknown").all(): raise RuntimeError("Heldout injection group integrity failed")
allrows=pd.concat([known,inj],ignore_index=True)
knownmask=allrows.group.ne("withheld_unknown").to_numpy()
unknownmask=~knownmask
conf=known.max_softmax_confidence.to_numpy(dtype=float)
thresholds={
 "max_softmax_unfamiliar_p05":float(np.quantile(conf,0.05)),
 "max_softmax_uncertain_p10":float(np.quantile(conf,0.10)),
 "confidence_uncertain_p10":float(np.quantile(conf,0.10)),
 "energy_unfamiliar_p95":float(np.quantile(known.energy_score,0.95)),
 "mahalanobis_unfamiliar_p95":float(np.quantile(known.mahalanobis_distance,0.95)),
 "combined_unfamiliar_p95":float(np.quantile(known.combined_ood_score,0.95)),
 "known_validation_rows":int(len(known)),
 "heldout_injection_rows":int(len(inj)),
 "threshold_fit_scope":"pooled NSL-KDD + UNSW-NB15 source validation only"
}
methods={
 "max_softmax":{"score":"max_softmax_confidence","direction":"lower_is_ood"},
 "energy":{"score":"energy_score","direction":"higher_is_ood"},
 "mahalanobis":{"score":"mahalanobis_distance","direction":"higher_is_ood"},
 "combined":{"score":"combined_ood_score","direction":"higher_is_ood"}
}
for method,info in methods.items():
 dec=[]
 for row in allrows.itertuples(index=False):
  if method=="max_softmax":
   s=row.max_softmax_confidence
   if s < thresholds["max_softmax_unfamiliar_p05"]: d="Unfamiliar"
   elif s < thresholds["max_softmax_uncertain_p10"]: d="Uncertain"
   else: d="Normal" if row.best_guess_class=="Normal" else "Known attack"
  else:
   s=getattr(row,info["score"])
   tau=thresholds[f"{method}_unfamiliar_p95"]
   if s > tau: d="Unfamiliar"
   elif row.max_softmax_confidence < thresholds["confidence_uncertain_p10"]: d="Uncertain"
   else: d="Normal" if row.best_guess_class=="Normal" else "Known attack"
  dec.append(d)
 allrows[f"decision_{method}"]=dec
# Decision counts by truth group.
decisions=["Normal","Known attack","Uncertain","Unfamiliar"]
groups=["benign","known_attack","withheld_unknown"]
counts={}
metrics={}
for method in methods:
 counts[method]={}
 for group in groups:
  sub=allrows[allrows.group==group]
  counts[method][group]={d:int((sub[f"decision_{method}"]==d).sum()) for d in decisions}
 unknown=allrows[unknownmask]
 benign=allrows[allrows.group=="benign"]
 known_only=allrows[knownmask]
 score=allrows[methods[method]["score"]].to_numpy(dtype=float)
 auc_score=-score if methods[method]["direction"]=="lower_is_ood" else score
 y_unknown=unknownmask.astype(int)
 metrics[method]={
  "unknown_unfamiliar_detection_rate":float((unknown[f"decision_{method}"]=="Unfamiliar").mean()),
  "unknown_total_rejection_rate":float(unknown[f"decision_{method}"].isin(["Unfamiliar","Uncertain"]).mean()),
  "known_unfamiliar_false_positive_rate":float((known_only[f"decision_{method}"]=="Unfamiliar").mean()),
  "benign_false_rejection_count":int(benign[f"decision_{method}"].isin(["Unfamiliar","Uncertain"]).sum()),
  "benign_false_rejection_rate":float(benign[f"decision_{method}"].isin(["Unfamiliar","Uncertain"]).mean()),
  "benign_unfamiliar_count":int((benign[f"decision_{method}"]=="Unfamiliar").sum()),
  "benign_uncertain_count":int((benign[f"decision_{method}"]=="Uncertain").sum()),
  "unknown_auroc":float(roc_auc_score(y_unknown,auc_score))
 }
# Open-set risk/coverage curve: unknown-family records accepted as known count as errors.
curve=[]
for method,info in methods.items():
 s=allrows[info["score"]].to_numpy(dtype=float)
 anomaly=-s if info["direction"]=="lower_is_ood" else s
 order=np.argsort(anomaly,kind="stable")
 truth=allrows.true_class.astype(str).to_numpy()
 pred=allrows.best_guess_class.astype(str).to_numpy()
 err=np.where(unknownmask,True,pred!=truth)
 for cov in np.linspace(0.05,1.0,20):
  k=max(1,int(np.ceil(cov*len(allrows))))
  chosen=order[:k]
  curve.append({"method":method,"target_coverage":float(cov),"actual_coverage":float(k/len(allrows)),"accepted_rows":k,"errors":int(err[chosen].sum()),"risk":float(err[chosen].mean())})
curve_df=pd.DataFrame(curve)
curve_df.to_csv(OUT/"TASK7_RISK_COVERAGE_CURVE_V1.csv",index=False)
allrows.to_csv(OUT/"TASK7_ALL_GROUP_SCORES_AND_DECISIONS_V1.csv",index=False)
plt.figure(figsize=(8,6))
for method in methods:
 z=curve_df[curve_df.method==method]
 plt.plot(z.actual_coverage,z.risk,label=method)
plt.xlabel("Coverage (accepted fraction)")
plt.ylabel("Risk (error among accepted)")
plt.title("Task 7 — open-set risk vs coverage")
plt.legend(); plt.grid(True,alpha=0.25); plt.tight_layout()
plt.savefig(OUT/"TASK7_RISK_COVERAGE_V1.png",dpi=160); plt.close()
summary={"status":"complete","model":model.model_info(),"thresholds":thresholds,
 "known_validation_rows":len(known),"known_benign_rows":int((known.group=="benign").sum()),
 "known_attack_rows":int((known.group=="known_attack").sum()),
 "withheld_family":"ToN-IoT injection","withheld_rows":len(inj),
 "withheld_unique_model_profiles":19849,"methods":metrics,"decision_counts":counts,
 "source_validation_provenance":provenance,"withheld_onboarding":injprov,
 "protocol":{"max_softmax_unfamiliar":"known validation confidence p05; uncertain between p05 and p10",
 "energy_mahalanobis_combined_unfamiliar":"known validation score p95; uncertain if confidence below known validation p10",
 "thresholds_fit_on":"pooled source validation only","unknown_family_rows_used_for_thresholds":0,
 "external_test_loaded":False,"known_prediction_errors":"best_guess_class != true_class",
 "unknown_prediction_errors":"any accepted unknown-family row is an error",
 "normalization":"ToN unknown rows use the documented zero-shot Option A unsupervised target normalization; labels are not used for normalization or thresholds"}}
(OUT/"TASK7_OOD_METHOD_COMPARISON_RESULTS_V1.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
report=["# Task 7 — unknown-family OOD method comparison","",
"Status: DEVELOPMENT EVALUATION COMPLETE for the ToN-IoT Injection family. This is not the Task 2 raw-PCAP external test.",
f"- Known validation: {len(known):,} pooled NSL-KDD and UNSW-NB15 source validation rows ({int((known.group=='benign').sum()):,} benign; {int((known.group=='known_attack').sum()):,} known attack).",
f"- Withheld unknown family: ToN-IoT injection, {len(inj):,} rows, 19,849 unique model-input profiles.",
"- The complete injection family is absent from the 12-class taxonomy and all source training/model-selection/threshold-fitting inputs. It is used only for unknown-family development evaluation.",
"- Thresholds for every score are fitted on known source validation only. No injection labels/features were used to set thresholds.",
"",
"## Known-validation thresholds"]
for k,v in thresholds.items():
 if isinstance(v,float): report.append(f"- {k}: {v:.7g}")
report += ["","## Method results"]
for method,mx in metrics.items():
 report.append(f"### {method}")
 report.append(f"- Unknown-family AUROC: {mx['unknown_auroc']:.4f}")
 report.append(f"- Unknown Unfamiliar detection: {mx['unknown_unfamiliar_detection_rate']:.2%}; total rejection including Uncertain: {mx['unknown_total_rejection_rate']:.2%}")
 report.append(f"- Known-traffic Unfamiliar FPR: {mx['known_unfamiliar_false_positive_rate']:.2%}")
 report.append(f"- Benign false rejections: {mx['benign_false_rejection_count']}/{int((known.group=='benign').sum())} ({mx['benign_false_rejection_rate']:.2%})")
 report.append("")
report += ["## Decision counts by group"]
for method in methods:
 report.append(f"### {method}")
 for group in groups:
  report.append(f"- {group}: "+", ".join(f"{d}={counts[method][group][d]}" for d in decisions))
 report.append("")
report += ["## Protocol limitations and provenance",
"- ToN-IoT input is a processed network-flow sample without timestamp or capture ID. This is family-level development evidence, not whole-capture test provenance.",
"- The inference API reports a combined OOD score; the evaluation wrapped its existing combiner during prediction to capture the exact selected-branch energy and Mahalanobis inputs, then checked recomputed combined-score parity.",
"- The 38 documented ToN feature columns were used. Endpoint IP/port identifiers and labels were excluded from model input.",
"- All ToN rows were normalized using the API's documented unsupervised Option A target normalization. The family labels were not used in normalization or threshold fitting.",
"- The frozen primary checkpoint and all Stage5/Stage6 protected files were read-only. No external test partition was loaded.",
"",
"## Outputs",
"- TASK7_OOD_METHOD_COMPARISON_RESULTS_V1.json",
"- TASK7_ALL_GROUP_SCORES_AND_DECISIONS_V1.csv",
"- TASK7_RISK_COVERAGE_CURVE_V1.csv",
"- TASK7_RISK_COVERAGE_V1.png"]
(OUT/"TASK7_OOD_METHOD_COMPARISON_REPORT_V1.md").write_text("\n".join(report),encoding="utf-8")
print(json.dumps({"status":"complete","known_rows":len(known),"unknown_rows":len(inj),"results":str(OUT/"TASK7_OOD_METHOD_COMPARISON_RESULTS_V1.json"),"report":str(OUT/"TASK7_OOD_METHOD_COMPARISON_REPORT_V1.md"),"risk_coverage_plot":str(OUT/"TASK7_RISK_COVERAGE_V1.png"),"metrics":metrics},indent=2))
