from __future__ import annotations
import gzip, hashlib, json, time, gc, ctypes, shutil
from pathlib import Path
import joblib, numpy as np, pandas as pd, yaml, torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
import novel_ids.inference.api as api

ROOT=Path(r"C:\Users\VaishnaviP\OneDrive\Desktop\Documents\NOVEL_IDS_Project")
ART=ROOT/"data"/"interim"/"stage6_trainval_only"
TAX=ROOT/"config"/"taxonomy_unified.yaml"
CIC=Path(r"C:\NOVEL_IDS_runs\CIC_IDS2017_download\validation\CIC_IDS2017_dev_sample_features.csv.gz")
MANIFEST=Path(r"C:\NOVEL_IDS_runs\CIC_IDS2017_download\validation\CIC_IDS2017_dev_sample_manifest.csv")
META=Path(r"C:\NOVEL_IDS_runs\CIC_IDS2017_download\validation\cic_ids2017_inference_metadata_candidate.yaml")
LABEL_MAP=Path(r"C:\NOVEL_IDS_runs\CIC_IDS2017_download\validation\cic_ids2017_label_map_candidate.yaml")
OUT=Path(r"C:\NOVEL_IDS_runs\CIC_IDS2017_download\validation\task3_task4_comparisons\task3_mlp_all78_sparse_recovery3")
SEEDS=(42,43,44)
SHARED=("Normal","DoS","Probe_Recon")

def resource_gate():
 class M(ctypes.Structure):
  _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
 m=M(); m.dwLength=ctypes.sizeof(M)
 if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): raise OSError("GlobalMemoryStatusEx failed")
 ram=m.ullAvailPhys/1024**3; disk=shutil.disk_usage(Path("C:/")).free/1024**3
 if ram<3.0: raise RuntimeError(f"SAFETY STOP free RAM below 3 GiB recovery margin: {ram:.2f}")
 if disk<10.0: raise RuntimeError(f"HARD STOP C: free disk below 10 GiB: {disk:.2f}")
 if torch.cuda.is_available() and torch.cuda.max_memory_allocated()>6*1024**3: raise RuntimeError("HARD STOP GPU allocation exceeded 6 GiB")
 return {"free_ram_gib":round(ram,2),"free_disk_gib":round(disk,2)}
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()

def arr(d,k):
 if k in d: return np.asarray(d[k])
 raise KeyError(f"Required input field missing: {k}; available={list(d.keys())}")

def map_source_labels(ds, raw, taxonomy, classes):
 mapping={str(x["original_label"]):str(x["unified_class"]) for x in taxonomy["datasets"][ds]["mappings"]}
 out=np.full(len(raw),-1,dtype=np.int64)
 for i,v in enumerate(np.asarray(raw).astype(str)):
  if v in mapping and mapping[v] in classes: out[i]=classes.index(mapping[v])
 if np.any(out<0):
  bad=np.unique(np.asarray(raw).astype(str)[out<0])[:10].tolist()
  raise RuntimeError(f"{ds}: unmapped source labels {bad}")
 return out

def metric_full(y,proba,classes):
 pred=proba.argmax(1)
 p,r,f,s=precision_recall_fscore_support(y,pred,labels=np.arange(len(classes)),zero_division=0)
 return {"rows":int(len(y)),"accuracy":float(accuracy_score(y,pred)),
         "macro_f1":float(f1_score(y,pred,labels=np.arange(len(classes)),average="macro",zero_division=0)),
         "weighted_f1":float(f1_score(y,pred,labels=np.arange(len(classes)),average="weighted",zero_division=0)),
         "per_class":{classes[i]:{"precision":float(p[i]),"recall":float(r[i]),"f1":float(f[i]),"support":int(s[i])} for i in range(len(classes))}}

def metric_shared(true_family,proba,classes):
 pred_idx=proba.argmax(1)
 pred_class=np.asarray([classes[i] for i in pred_idx],dtype=object)
 pred_family=np.where(np.isin(pred_class,SHARED),pred_class,"NonsharedPrediction")
 mask=np.isin(true_family,SHARED)
 yt=np.asarray(true_family,dtype=object)[mask]
 yp=pred_family[mask]
 p,r,f,s=precision_recall_fscore_support(yt,yp,labels=list(SHARED),zero_division=0)
 return {"shared_rows":int(mask.sum()),"nonshared_rows":int((~mask).sum()),
         "accuracy":float(accuracy_score(yt,yp)) if len(yt) else None,
         "macro_f1":float(f1_score(yt,yp,labels=list(SHARED),average="macro",zero_division=0)) if len(yt) else None,
         "per_class":{SHARED[i]:{"precision":float(p[i]),"recall":float(r[i]),"f1":float(f[i]),"support":int(s[i])} for i in range(len(SHARED))},
         "accepted_coverage":None,"decision_policy":"No_OOD_Gate; coverage not applicable"}

def category_text(cat,avail,ds,slots):
 out=np.empty((len(cat),len(slots)),dtype=object)
 for j,slot in enumerate(slots):
  ids=np.asarray(cat[:,slot]).astype(np.int64)
  present=np.asarray(avail[:,slot])>0.5
  out[:,j]=np.where(present,np.char.add(f"{ds}::slot{slot}::id",ids.astype(str)),"__UNAVAILABLE__")
 return out

def encode_cat(train_text, val_text, target_text):
 if train_text.shape[1]==0:
  return np.zeros((len(train_text),0),np.float32),np.zeros((len(val_text),0),np.float32),np.zeros((len(target_text),0),np.float32),None
 enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
 a=enc.fit_transform(train_text).astype(np.float32,copy=False)
 b=enc.transform(val_text).astype(np.float32,copy=False)
 c=enc.transform(target_text).astype(np.float32,copy=False)
 return a,b,c,enc

def build_feature_matrix(num,cat,avail,miss,ds,cat_slots,encoder,mode,common_slots=None,common_numeric=None):
 txt=category_text(cat,avail,ds,cat_slots)
 oh=encoder.transform(txt).astype(np.float32,copy=False) if encoder is not None else np.zeros((len(num),0),np.float32)
 if mode=="common":
  numeric=np.asarray(num[:,common_numeric],dtype=np.float32)
  masks=np.concatenate([avail[:,common_slots],miss[:,common_slots]],axis=1).astype(np.float32)
 else:
  numeric=np.asarray(num,dtype=np.float32)
  masks=np.concatenate([avail,miss],axis=1).astype(np.float32)
 return np.concatenate([numeric,oh,masks],axis=1).astype(np.float32,copy=False)

class MLP(nn.Module):
 def __init__(self,d,k):
  super().__init__()
  self.net=nn.Sequential(nn.Linear(d,256),nn.GELU(),nn.LayerNorm(256),nn.Dropout(.2),
                         nn.Linear(256,128),nn.GELU(),nn.LayerNorm(128),nn.Dropout(.1),
                         nn.Linear(128,k))
 def forward(self,x): return self.net(x)

def train_mlp(Xtr,ytr,Xv,yv,Xt,classes,seed,device,model_id,true_family):
 torch.manual_seed(seed); np.random.seed(seed); rng=np.random.default_rng(seed)
 if device.type=="cuda": torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
 model=MLP(Xtr.shape[1],len(classes)).to(device)
 counts=np.bincount(ytr,minlength=len(classes)).astype(np.float64)
 w=np.power(np.maximum(counts,1),-.5); w=w/w.mean(); w=np.maximum(w,w.max()/15); w=w/w.mean()
 weights=torch.as_tensor(w,dtype=torch.float32,device=device)
 xt=torch.as_tensor(Xtr,dtype=torch.float32,device=device); yt=torch.as_tensor(ytr,dtype=torch.long,device=device)
 xv=torch.as_tensor(Xv,dtype=torch.float32,device=device); yv_t=torch.as_tensor(yv,dtype=torch.long,device=device)
 xtarget=torch.as_tensor(Xt,dtype=torch.float32,device=device)
 opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
 best=-1.0; best_state=None; best_epoch=0; stale=0; history=[]; start=time.perf_counter()
 for epoch in range(1,26):
  resource_gate()
  model.train(); order=rng.permutation(len(yt)); losses=[]
  for st in range(0,len(order),2048):
   ix=torch.as_tensor(order[st:st+2048],device=device)
   opt.zero_grad(set_to_none=True)
   loss=F.cross_entropy(model(xt[ix]),yt[ix],weight=weights)
   if not torch.isfinite(loss): raise FloatingPointError(f"{model_id} seed{seed}: nonfinite loss")
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
   losses.append(float(loss.detach().cpu()))
  model.eval()
  with torch.no_grad(): pred=model(xv).argmax(1).cpu().numpy()
  score=float(f1_score(yv,pred,labels=np.arange(len(classes)),average="macro",zero_division=0))
  history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"source_validation_macro_f1":score})
  if score>best+1e-6:
   best=score; best_epoch=epoch; stale=0
   best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  else: stale+=1
  if stale>=5: break
 model.load_state_dict(best_state); model.eval()
 with torch.no_grad():
  pv=torch.softmax(model(xv),dim=1).cpu().numpy()
  pt=torch.softmax(model(xtarget),dim=1).cpu().numpy()
 elapsed=time.perf_counter()-start
 ck={"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"classes":classes,"seed":seed,"input_dim":int(Xtr.shape[1]),"best_epoch":best_epoch,"best_source_validation_macro_f1":best,"model_id":model_id}
 torch.save(ck,OUT/f"{model_id}_seed{seed}.pt")
 result={"model_id":model_id,"seed":seed,"best_epoch":best_epoch,"elapsed_seconds":elapsed,
         "source_validation":metric_full(yv,pv,classes),"cic_shared_evaluation":metric_shared(true_family,pt,classes),
         "history":history,"gpu_peak_allocated_bytes":int(torch.cuda.max_memory_allocated()) if device.type=="cuda" else 0}
 del model,opt,xt,yt,xv,yv_t,xtarget,weights; gc.collect()
 if device.type=="cuda": torch.cuda.empty_cache()
 return result,pv,pt

def sparse_predict(model,X,device,probabilities=False,chunk=4096):
 model.eval(); outputs=[]
 with torch.no_grad():
  for st in range(0,X.shape[0],chunk):
   xb=torch.as_tensor(X[st:st+chunk].toarray(),dtype=torch.float32,device=device)
   z=model(xb)
   outputs.append((torch.softmax(z,dim=1) if probabilities else z.argmax(1)).cpu().numpy())
 return np.concatenate(outputs,axis=0) if outputs else np.empty((0,len(model.net[-1].weight)))

def train_mlp_sparse(Xtr,ytr,Xv,yv,Xt,classes,seed,device,model_id,true_family):
 torch.manual_seed(seed); np.random.seed(seed); rng=np.random.default_rng(seed)
 if device.type=="cuda": torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
 model=MLP(Xtr.shape[1],len(classes)).to(device)
 counts=np.bincount(ytr,minlength=len(classes)).astype(np.float64)
 w=np.power(np.maximum(counts,1),-.5); w=w/w.mean(); w=np.maximum(w,w.max()/15); w=w/w.mean()
 weights=torch.as_tensor(w,dtype=torch.float32,device=device)
 yt=torch.as_tensor(ytr,dtype=torch.long,device=device)
 opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
 best=-1.0; best_state=None; best_epoch=0; stale=0; history=[]; start=time.perf_counter()
 for epoch in range(1,26):
  resource_gate()
  model.train(); order=rng.permutation(len(ytr)); losses=[]
  for st in range(0,len(order),2048):
   ids=order[st:st+2048]
   xb=torch.as_tensor(Xtr[ids].toarray(),dtype=torch.float32,device=device)
   ix=torch.as_tensor(ids,dtype=torch.long,device=device)
   opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(xb),yt[ix],weight=weights)
   if not torch.isfinite(loss): raise FloatingPointError(f"{model_id} seed{seed}: nonfinite sparse loss")
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(float(loss.detach().cpu()))
   del xb,ix,loss
  pred=sparse_predict(model,Xv,device,probabilities=False)
  score=float(f1_score(yv,pred,labels=np.arange(len(classes)),average="macro",zero_division=0))
  history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"source_validation_macro_f1":score})
  if score>best+1e-6:
   best=score; best_epoch=epoch; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  else: stale+=1
  if stale>=5: break
 model.load_state_dict(best_state); model.eval()
 pv=sparse_predict(model,Xv,device,probabilities=True); pt=sparse_predict(model,Xt,device,probabilities=True)
 elapsed=time.perf_counter()-start
 ck={"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"classes":classes,"seed":seed,"input_dim":int(Xtr.shape[1]),"best_epoch":best_epoch,"best_source_validation_macro_f1":best,"model_id":model_id,"sparse_input":True}
 torch.save(ck,OUT/f"{model_id}_seed{seed}.pt")
 result={"model_id":model_id,"seed":seed,"best_epoch":best_epoch,"elapsed_seconds":elapsed,"source_validation":metric_full(yv,pv,classes),"cic_shared_evaluation":metric_shared(true_family,pt,classes),"history":history,"sparse_input":True,"gpu_peak_allocated_bytes":int(torch.cuda.max_memory_allocated()) if device.type=="cuda" else 0}
 del model,opt,yt,weights; gc.collect()
 if device.type=="cuda": torch.cuda.empty_cache()
 return result,pv,pt
def make_row_predictions(model_id,seed,proba,classes,manifest,true_raw,true_family):
 idx=proba.argmax(1); best=np.asarray([classes[i] for i in idx],dtype=object)
 pred_family=np.where(np.isin(best,SHARED),best,"NonsharedPrediction")
 df=manifest.copy()
 df["model_id"]=model_id; df["seed"]=seed; df["best_guess_class"]=best
 df["best_guess_probability"]=proba.max(1); df["predicted_shared_family"]=pred_family
 df["true_raw_label"]=true_raw; df["true_shared_family"]=true_family
 df["decision"]="No_OOD_Gate"; df["accepted"]=pd.NA
 for i,c in enumerate(classes): df[f"p_{c}"]=proba[:,i]
 return df

def main():
 resource_gate()
 if OUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUT}")
 if not all(p.is_file() for p in (CIC,MANIFEST,META,LABEL_MAP,TAX)): raise FileNotFoundError("Missing CIC/task3 input artifact")
 OUT.mkdir(parents=True,exist_ok=False)
 taxonomy=yaml.safe_load(TAX.read_text(encoding="utf-8")); classes=list(taxonomy["classes"])
 label_map=yaml.safe_load(LABEL_MAP.read_text(encoding="utf-8"))
 shared_map={raw:fam for fam,raws in label_map["shared_families"].items() for raw in raws}
 true_raw=None
 true_family=None
 manifest=None
 # Manifest and labels are loaded only after target feature mapping.
 _, source_desc, _ = api._registry()
 semantic_slots={str(d.get("semantic_id")):i for i,d in enumerate(source_desc) if d.get("semantic_id")}
 required={"flow_duration","transport_protocol","network_service","source_to_destination_bytes","destination_to_source_bytes"}
 if not required.issubset(semantic_slots): raise RuntimeError(f"Source schema missing common slots: {required-set(semantic_slots)}")
 common_slots=[semantic_slots[x] for x in ("flow_duration","transport_protocol","network_service","source_to_destination_bytes","destination_to_source_bytes")]
 common_numeric=[semantic_slots[x] for x in ("flow_duration","source_to_destination_bytes","destination_to_source_bytes")]
 common_cat=[semantic_slots[x] for x in ("transport_protocol","network_service")]
 cat_slots=[i for i,d in enumerate(source_desc) if str(d.get("data_type",d.get("feature_type",""))).lower() in ("categorical","symbolic")]
 if not cat_slots: raise RuntimeError("Could not identify categorical source token slots from source descriptors")
 if not set(common_cat).issubset(set(cat_slots)): raise RuntimeError(f"Common categorical slots {common_cat} missing from categorical schema {cat_slots}")
 # Build target input using the same candidate metadata and target-only unlabeled normalization as the existing CIC inference path.
 onboarding=api.onboard_csv(CIC,model=None,label_column="Label",chunksize=8192,calibration_rows=93407,
                            feature_metadata_path=META,normalization_mode="option_a_target")
 mi=onboarding.model_inputs
 if mi is None: raise RuntimeError("onboarding did not return model_inputs")
 # Labels are excluded from onboarding and loaded only for evaluation after feature mapping.
 true_raw=pd.read_csv(CIC,usecols=["Label"])["Label"].astype(str).str.strip().to_numpy()
 true_family=np.asarray([shared_map.get(x,None) for x in true_raw],dtype=object)
 manifest=pd.read_csv(MANIFEST)
 if len(manifest)!=len(true_raw): raise RuntimeError("Sample manifest/feature row count mismatch")
 tn=np.asarray(mi["numeric_values"],dtype=np.float32); tc=np.asarray(mi["categorical_values"],dtype=np.int64)
 ta=np.asarray(mi["M_avail"],dtype=np.float32); tm=np.asarray(mi["M_miss"],dtype=np.float32)
 desc=mi["feature_descriptors"]
 if len(desc)!=tn.shape[1]: raise RuntimeError("feature_descriptors/numeric_values shape mismatch")
 target={"numeric_values":np.zeros((len(true_raw),78),np.float32),
         "categorical_values":np.zeros((len(true_raw),78),np.int64),
         "M_avail":np.zeros((len(true_raw),78),np.float32),
         "M_miss":np.zeros((len(true_raw),78),np.float32)}
 mapped={}
 for j,d in enumerate(desc):
  if j<78: continue
  mapping=(d.get("mapping") or {}) if isinstance(d,dict) else {}
  level=int(d.get("level",mapping.get("level",3)))
  semantic=d.get("semantic_id") or d.get("target_semantic_id") or mapping.get("target_semantic_id")
  if level==1 and semantic in semantic_slots:
   slot=semantic_slots[semantic]
   if slot in mapped: raise RuntimeError(f"Duplicate exact target mapping for source slot {slot}")
   mapped[slot]=str(semantic)
   target["numeric_values"][:,slot]=tn[:,j]
   target["categorical_values"][:,slot]=tc[:,j]
   target["M_avail"][:,slot]=ta[:,j]
   target["M_miss"][:,slot]=tm[:,j]
 expected_sem={"flow_duration","source_to_destination_bytes","destination_to_source_bytes"}
 if set(mapped.values())!=expected_sem: raise RuntimeError(f"Expected 3 exact CIC mappings, got {mapped}")
 if not np.all(target["M_avail"][:,common_cat]==0): raise RuntimeError("CIC protocol/service must remain unavailable; Destination Port is not a substitute")
 if not np.all(target["M_avail"][:,common_numeric]==1): raise RuntimeError("One of the three exact numeric matches is not available")
 del onboarding, mi, tn, tc, ta, tm, desc
 gc.collect(); resource_gate()
 # Load only train/validation source partitions. No independent test partition is opened.
 src={}
 for ds in ("nsl_kdd","unsw_nb15"):
  inp=joblib.load(ART/f"{ds}_inputs.joblib"); lab=joblib.load(ART/f"{ds}_labels.joblib")
  src[ds]={}
  for split in ("train","validation"):
   d=inp[split]
   src[ds][split]={"numeric_values":arr(d,"numeric_values").astype(np.float32),
                   "categorical_values":arr(d,"categorical_values").astype(np.int64),
                   "M_avail":arr(d,"M_avail").astype(np.float32),
                   "M_miss":arr(d,"M_miss").astype(np.float32),
                   "y":map_source_labels(ds,lab[split]["labels"],taxonomy,classes)}
 # Combine sources, retaining dataset-specific categorical vocabulary namespaces.
 def stack(split):
  ns=[src[d][split]["numeric_values"] for d in ("nsl_kdd","unsw_nb15")]
  cs=[src[d][split]["categorical_values"] for d in ("nsl_kdd","unsw_nb15")]
  av=[src[d][split]["M_avail"] for d in ("nsl_kdd","unsw_nb15")]
  mi2=[src[d][split]["M_miss"] for d in ("nsl_kdd","unsw_nb15")]
  ys=[src[d][split]["y"] for d in ("nsl_kdd","unsw_nb15")]
  texts=[category_text(src[d][split]["categorical_values"],src[d][split]["M_avail"],d,cat_slots) for d in ("nsl_kdd","unsw_nb15")]
  text=np.concatenate(texts,axis=0)
  return {"numeric_values":np.concatenate(ns),
          "M_avail":np.concatenate(av),"M_miss":np.concatenate(mi2),"y":np.concatenate(ys),"cat_text":text}
 train=stack("train"); val=stack("validation")
 del src
 gc.collect(); resource_gate()
 target_cat=np.full((len(true_raw),len(cat_slots)),"__UNAVAILABLE__",dtype=object)
 target_cat_common=np.full((len(true_raw),len(common_cat)),"__UNAVAILABLE__",dtype=object)
 # All-78 sparse representation only in this recovery. Earlier HGB/common-feature
 # results are preserved in their original output folders; avoid rebuilding dense copies.
 enc_all=OneHotEncoder(handle_unknown="ignore",sparse_output=True,dtype=np.float32)
 train_all_cat=enc_all.fit_transform(train["cat_text"]).astype(np.float32)
 val_all_cat=enc_all.transform(val["cat_text"]).astype(np.float32)
 target_all_cat=enc_all.transform(target_cat).astype(np.float32)
 def all_X(a,cat_oh):
  numeric=np.nan_to_num(a["numeric_values"],nan=0.0,posinf=0.0,neginf=0.0)
  if not np.isfinite(numeric).all(): raise FloatingPointError("Non-finite numeric values remain after sanitization")
  return sparse.hstack([sparse.csr_matrix(numeric),cat_oh,sparse.csr_matrix(a["M_avail"]),sparse.csr_matrix(a["M_miss"])],format="csr",dtype=np.float32)
 Xtr_all=all_X(train,train_all_cat); Xv_all=all_X(val,val_all_cat); Xt_all=all_X(target,target_all_cat)
 del train_all_cat, val_all_cat, target_all_cat
 gc.collect(); resource_gate()
 # Source class weights for HGB.
 counts=np.bincount(train["y"],minlength=len(classes)).astype(np.float64)
 sw=np.power(np.maximum(counts,1),-.5); sw=sw/sw.mean(); sw=np.maximum(sw,sw.max()/15); sw=sw/sw.mean()
 results=[]; pred_path=OUT/"task3_baseline_predictions.csv.gz"
 first=True
 with gzip.open(pred_path,"wt",encoding="utf-8",newline="") as gz:
  # HGB on the same five source-common slots (3 exact CIC features + 2 explicit unavailable masks).
  for seed in ():
   model_id=f"HGB_common5_seed{seed}"
   model=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.1,max_leaf_nodes=31,min_samples_leaf=20,
       l2_regularization=1.0,early_stopping=True,validation_fraction=0.1,n_iter_no_change=20,random_state=seed)
   t0=time.perf_counter(); model.fit(Xtr_common,train["y"],sample_weight=sw[train["y"]]); elapsed=time.perf_counter()-t0
   pv0=model.predict_proba(Xv_common); pt0=model.predict_proba(Xt_common)
   pv=np.zeros((len(Xv_common),len(classes)),np.float32); pt=np.zeros((len(Xt_common),len(classes)),np.float32)
   for j,c in enumerate(model.classes_): pv[:,int(c)]=pv0[:,j]; pt[:,int(c)]=pt0[:,j]
   joblib.dump({"model":model,"encoder":enc_common,"classes":classes,"common_slots":common_slots,"common_numeric":common_numeric,"common_categorical":common_cat},
               OUT/f"{model_id}.joblib",compress=3)
   res={"model_id":model_id,"family":"HGB","feature_set":"five_source_common_slots_with_masks","seed":seed,"elapsed_seconds":elapsed,
        "source_validation":metric_full(val["y"],pv,classes),"cic_shared_evaluation":metric_shared(true_family,pt,classes),
        "best_iteration":int(model.n_iter_),"cic_mapping_status":"candidate_not_approved; only 3 exact of 5 common features"}
   results.append(res)
   make_row_predictions(model_id,seed,pt,classes,manifest,true_raw,true_family).to_csv(gz,index=False,header=first); first=False
   print("TASK3_HGB_COMPLETE",model_id,"cic_macro_f1",res["cic_shared_evaluation"]["macro_f1"],"elapsed",round(elapsed,1),flush=True)
  # MLP on the same common-feature representation.
  device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
  torch.set_num_threads(2)
  for seed in ():
   model_id=f"MLP_common5_seed{seed}"
   res,pv,pt=train_mlp(Xtr_common,train["y"],Xv_common,val["y"],Xt_common,classes,seed,device,model_id,true_family)
   res.update({"family":"MLP","feature_set":"five_source_common_slots_with_masks","cic_mapping_status":"candidate_not_approved; only 3 exact of 5 common features"})
   results.append(res)
   make_row_predictions(model_id,seed,pt,classes,manifest,true_raw,true_family).to_csv(gz,index=False,header=first); first=False
   print("TASK3_MLP_COMMON_COMPLETE",model_id,"cic_macro_f1",res["cic_shared_evaluation"]["macro_f1"],flush=True)
  # MLP using all 78 approved source feature slots with explicit availability and missingness masks.
  for seed in SEEDS:
   model_id=f"MLP_all78_masks_seed{seed}"
   res,pv,pt=train_mlp_sparse(Xtr_all,train["y"],Xv_all,val["y"],Xt_all,classes,seed,device,model_id,true_family)
   res.update({"family":"MLP","feature_set":"all_78_source_slots_plus_categorical_onehot_M_avail_M_miss",
               "cic_mapping_status":"candidate_not_approved; only 3 exact slots populated; all other source slots unavailable"})
   results.append(res)
   make_row_predictions(model_id,seed,pt,classes,manifest,true_raw,true_family).to_csv(gz,index=False,header=first); first=False
   print("TASK3_MLP_ALL_COMPLETE",model_id,"cic_macro_f1",res["cic_shared_evaluation"]["macro_f1"],flush=True)
 (OUT/"metrics.json").write_text(json.dumps({"status":"COMPLETE","rows":len(true_raw),"shared_support":int(np.isin(true_family,SHARED).sum()),
    "nonshared_support":int((~np.isin(true_family,SHARED)).sum()),"mapped_exact_features":mapped,"source_common_slots":common_slots,
    "missing_common_slots":common_cat,"target_available_source_slots":np.flatnonzero(target["M_avail"].mean(0)>0).tolist(),
    "source_train_rows":len(train["y"]),"source_validation_rows":len(val["y"]),"classes":classes,"results":results,
    "inputs":{"cic_sha256":sha(CIC),"manifest_sha256":sha(MANIFEST),"metadata_sha256":sha(META),"label_map_sha256":sha(LABEL_MAP),
              "stage6_trainval_manifest_sha256":sha(ART/"manifest.json")},
    "numeric_nonfinite_policy":"Replace non-finite numeric feature values with 0.0; availability and missingness masks are retained, so unavailable features remain explicitly marked.",
    "note":"CIC mapping is explicitly candidate, not approved. Target labels were excluded from onboarding and used only for evaluation; no independent source test partition was loaded. Baselines have no OOD gate; accepted coverage is not applicable."},
    indent=2,allow_nan=False),encoding="utf-8")
 joblib.dump({"common_encoder":enc_common,"all_encoder":enc_all,"source_semantic_slots":semantic_slots,"common_slots":common_slots,
              "common_numeric":common_numeric,"common_cat":common_cat,"all_cat_slots":cat_slots},OUT/"baseline_encoders_and_schema.joblib",compress=3)
 print("TASK3_CIC_BASELINES_COMPLETE",len(results),"models","predictions",str(pred_path),"out",str(OUT),flush=True)

if __name__=="__main__":
 torch.set_num_threads(2)
 main()
