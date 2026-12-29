from __future__ import annotations
import gc, json, os, random, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "interim" / "stage6_trainval_only"
FEATURES = Path(r"C:\NOVEL_IDS_runs\improve_20261223\phase1\features\nsl_kdd")
OUT = Path(r"C:\NOVEL_IDS_runs\phase4_subtype_auxiliary_20261229")
TAXONOMY_PATH = ROOT / "config" / "taxonomy_unified.yaml"
sys.path.insert(0, str(ROOT / "scripts"))
from resource_guard import ResourceGuard, atomic_json_write, preflight

SEEDS = (42, 43, 44)
EPOCHS, PATIENCE, BATCH_SIZE, HIDDEN = 25, 5, 1024, 128
AUX_WEIGHT = 0.20
R2L_SUBTYPES = ("ftp_write","guess_passwd","imap","multihop","phf","spy","warezclient","warezmaster")
FAMILY_MAP = {
 "normal":"Normal",
 "back":"DoS","land":"DoS","neptune":"DoS","pod":"DoS","smurf":"DoS","teardrop":"DoS",
 "ipsweep":"Probe_Recon","nmap":"Probe_Recon","portsweep":"Probe_Recon","satan":"Probe_Recon",
 "ftp_write":"NSL_R2L","guess_passwd":"NSL_R2L","imap":"NSL_R2L","multihop":"NSL_R2L",
 "phf":"NSL_R2L","spy":"NSL_R2L","warezclient":"NSL_R2L","warezmaster":"NSL_R2L",
 "buffer_overflow":"NSL_U2R","loadmodule":"NSL_U2R","perl":"NSL_U2R","rootkit":"NSL_U2R"
}
GUARD = None

class Model(nn.Module):
 def __init__(self, n_in, n_family, n_subtype):
  super().__init__()
  self.trunk = nn.Sequential(nn.Linear(n_in,HIDDEN),nn.ReLU(),nn.Dropout(.1),
                             nn.Linear(HIDDEN,HIDDEN),nn.ReLU(),nn.Dropout(.1))
  self.family = nn.Linear(HIDDEN,n_family)
  self.subtype = nn.Linear(HIDDEN,n_subtype)
 def forward(self,x):
  h=self.trunk(x)
  return self.family(h),self.subtype(h)

def class_weights(y,n):
 counts=np.bincount(y,minlength=n).astype(np.float64); present=counts>0
 w=np.ones(n,dtype=np.float32); w[present]=np.sqrt(len(y)/(int(present.sum())*counts[present]))
 w[present]=np.minimum(w[present],10.0); w[present]/=max(float(w[present].mean()),1e-12)
 return torch.tensor(w)

def metric(y,pred,names):
 labels=sorted(np.unique(y).tolist())
 p,r,f,s=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
 return {"rows":int(len(y)),"accuracy":float(accuracy_score(y,pred)),
  "macro_precision":float(np.mean(p)),"macro_recall":float(np.mean(r)),
  "macro_f1":float(np.mean(f)),"weighted_f1":float(np.average(f,weights=s)),
  "per_class":{names[int(k)]:{"precision":float(p[i]),"recall":float(r[i]),
   "f1":float(f[i]),"support":int(s[i])} for i,k in enumerate(labels)}}

def evaluate(model,x,y,raw_val,family_names,active,subtype_to_id):
 model.eval()
 with torch.no_grad():
  fl,sl=model(x)
  inactive=[i for i in range(len(family_names)) if i not in active]
  if inactive: fl[:,inactive]=-1e9
  pred=fl.argmax(1).cpu().numpy(); y_np=y.cpu().numpy()
  family=metric(y_np,pred,family_names); r2l=family_names.index("NSL_R2L")
  rmask=y_np==r2l
  st=np.asarray([subtype_to_id.get(str(v),-1) for v in raw_val])
  seen=rmask&(st>=0); sp=sl.argmax(1).cpu().numpy()
  subtype_acc=float(np.mean(sp[seen]==st[seen])) if seen.any() else None
  held=np.asarray([str(v)=="warezclient" for v in raw_val])&rmask
  held_recall=float(np.mean(pred[held]==r2l)) if held.any() else None
 return family,subtype_acc,held_recall

def train_one(xtr_np,ytr_np,rawtr,xv_np,yv_np,rawv,families,seed,variant,aux,heldout):
 global GUARD
 random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(4)
 keep=np.ones(len(ytr_np),dtype=bool)
 if heldout: keep &= rawtr!="warezclient"
 xtr=torch.from_numpy(np.asarray(xtr_np[keep],dtype=np.float32).copy())
 ytr=torch.from_numpy(ytr_np[keep].astype(np.int64,copy=True))
 raw_kept=rawtr[keep]
 xv=torch.from_numpy(np.asarray(xv_np,dtype=np.float32).copy())
 yv=torch.from_numpy(yv_np.astype(np.int64,copy=True))
 active=sorted(np.unique(ytr_np[keep]).tolist())
 fw=class_weights(ytr_np[keep],len(families))
 subtype_seen=[s for s in R2L_SUBTYPES if np.any(raw_kept==s)]
 submap={s:i for i,s in enumerate(subtype_seen)}
 rmask=np.asarray([str(v) in submap for v in raw_kept])
 sy=np.full(len(raw_kept),-1,dtype=np.int64)
 for name,i in submap.items(): sy[raw_kept==name]=i
 sw=class_weights(sy[rmask],len(subtype_seen))
 model=Model(xtr.shape[1],len(families),len(subtype_seen))
 opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
 best=-1.; best_epoch=0; best_state=None; wait=0; history=[]
 sy_t=torch.from_numpy(sy); start_time=time.perf_counter()
 for epoch in range(1,EPOCHS+1):
  model.train(); order=torch.randperm(len(xtr)); total=0.; batches=0
  for start in range(0,len(order),BATCH_SIZE):
   GUARD.check_stop()
   idx=order[start:start+BATCH_SIZE]; xb=xtr[idx]; yb=ytr[idx]
   fl,sl=model(xb); inactive=[i for i in range(len(families)) if i not in active]
   if inactive: fl[:,inactive]=-1e9
   loss=F.cross_entropy(fl,yb,weight=fw)
   if aux:
    mask=rmask[idx.numpy()]
    if mask.any():
     local=torch.from_numpy(np.flatnonzero(mask))
     target=sy_t[idx[local]]
     loss=loss+AUX_WEIGHT*F.cross_entropy(sl[local],target,weight=sw)
   opt.zero_grad(set_to_none=True); loss.backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
   total+=float(loss.detach()); batches+=1
  vm,sa,wr=evaluate(model,xv,yv,rawv,families,active,submap)
  score=vm["macro_f1"]
  history.append({"epoch":epoch,"train_loss":total/max(batches,1),
   "validation_macro_f1":score,"validation_r2l_recall":vm["per_class"].get("NSL_R2L",{}).get("recall"),
   "validation_subtype_accuracy_seen":sa,"validation_warezclient_family_recall":wr})
  if score>best+1e-7:
   best=score; best_epoch=epoch
   best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait=0
  else:
   wait+=1
   if wait>=PATIENCE: break
 if best_state is None: raise RuntimeError("No best checkpoint")
 model.load_state_dict(best_state)
 final,sa,wr=evaluate(model,xv,yv,rawv,families,active,submap)
 result={"variant":variant,"seed":seed,"auxiliary_subtype_loss":bool(aux),
  "auxiliary_loss_weight":AUX_WEIGHT if aux else 0.0,
  "warezclient_training_rows_excluded":int(np.sum(rawtr=="warezclient")) if heldout else 0,
  "training_rows":int(len(xtr)),"validation_rows":int(len(xv)),
  "best_epoch":best_epoch,"epochs_run":len(history),
  "training_seconds":float(time.perf_counter()-start_time),
  "validation":final,"validation_subtype_accuracy_on_seen_R2L_subtypes":sa,
  "validation_warezclient_family_recall":wr,"history":history,
  "subtype_classes_seen_by_aux_head":subtype_seen}
 path=OUT/"models"/f"{variant}_seed{seed}.pt"; path.parent.mkdir(parents=True,exist_ok=True)
 torch.save({"state_dict":best_state,"family_classes":families,"subtype_classes":subtype_seen,
  "seed":seed,"auxiliary_loss_weight":AUX_WEIGHT if aux else 0.0,"variant":variant},path)
 result["checkpoint"]=str(path)
 del model,opt,xtr,ytr,xv,yv,best_state; gc.collect()
 return result

def main():
 global GUARD
 OUT.mkdir(parents=True,exist_ok=True)
 if any(OUT.iterdir()): raise FileExistsError(f"Refusing to overwrite non-empty output folder: {OUT}")
 log=OUT/"experiment.log"
 preflight(log,disk_path="C:\\",min_start_ram_gib=2.5,min_disk_gib=12.0,max_gpu_used_gib=5.5)
 GUARD=ResourceGuard(log_path=log,resume_path=OUT/"RESUME.md",
  resume_command=f'"{ROOT / ".venv" / "Scripts" / "python.exe"}" "{Path(__file__)}"',
  interval_seconds=30,min_running_ram_gib=2.0,min_disk_gib=10.0,max_gpu_used_gib=6.0)
 GUARD.start()
 try:
  tax=yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8")); families=list(tax["classes"])
  family_ids={v:i for i,v in enumerate(families)}
  labels=joblib.load(INPUT/"nsl_kdd_labels.joblib")
  rawtr=np.asarray(labels["train"]["labels"]).astype(str); rawv=np.asarray(labels["validation"]["labels"]).astype(str)
  unknown=sorted((set(rawtr)|set(rawv))-set(FAMILY_MAP))
  if unknown: raise RuntimeError(f"Unmapped raw labels: {unknown}")
  ytr=np.asarray([family_ids[FAMILY_MAP[v]] for v in rawtr],dtype=np.int64)
  yv=np.asarray([family_ids[FAMILY_MAP[v]] for v in rawv],dtype=np.int64)
  xtr=np.load(FEATURES/"train"/"raw_numeric.npy",mmap_mode="r")
  xv=np.load(FEATURES/"validation"/"raw_numeric.npy",mmap_mode="r")
  if xtr.shape!=(len(ytr),38) or xv.shape!=(len(yv),38): raise RuntimeError("Unexpected feature shape")
  if not np.isfinite(xtr).all() or not np.isfinite(xv).all(): raise RuntimeError("Non-finite features")
  results=[]
  variants=(("full_family_only",False,False),("full_auxiliary",True,False),
            ("warezclient_heldout_family_only",False,True),("warezclient_heldout_auxiliary",True,True))
  for seed in SEEDS:
   for variant,aux,held in variants:
    GUARD.check_stop(); print(f"START {variant} seed={seed}",flush=True)
    r=train_one(xtr,ytr,rawtr,xv,yv,rawv,families,seed,variant,aux,held)
    results.append(r)
    atomic_json_write({"status":"RUNNING","completed_runs":len(results),"total_runs":len(SEEDS)*4,
      "results":results},OUT/"progress.json")
    print(f"COMPLETE {variant} seed={seed} macro_f1={r['validation']['macro_f1']:.6f} "
      f"R2L_recall={r['validation']['per_class'].get('NSL_R2L',{}).get('recall',0):.6f} "
      f"warezclient_recall={r['validation_warezclient_family_recall']}",flush=True)
  summary={}
  for v in sorted({r["variant"] for r in results}):
   sub=[r for r in results if r["variant"]==v]; summary[v]={}
   for key in ("accuracy","macro_f1","macro_recall","weighted_f1"):
    vals=[r["validation"][key] for r in sub]
    summary[v][key]={"mean":float(np.mean(vals)),"std":float(np.std(vals,ddof=1)),"per_seed":vals}
   for key,vals in (
    ("NSL_R2L_recall",[r["validation"]["per_class"].get("NSL_R2L",{}).get("recall",0.) for r in sub]),
    ("warezclient_validation_family_recall",[r["validation_warezclient_family_recall"] for r in sub])):
    summary[v][key]={"mean":float(np.mean(vals)),"std":float(np.std(vals,ddof=1)),"per_seed":vals}
  payload={"status":"PHASE4_SUBTYPE_AUXILIARY_COMPLETE",
   "protocol":"NSL-KDD train/validation only; raw numeric 38 features; 12-taxonomy indices; family head plus optional R2L subtype auxiliary head; auxiliary head is training-only.",
   "seeds":list(SEEDS),"epochs_max":EPOCHS,"patience":PATIENCE,"batch_size":BATCH_SIZE,
   "hidden_dim":HIDDEN,"auxiliary_loss_weight":AUX_WEIGHT,"family_mapping":FAMILY_MAP,
   "r2l_subtypes":list(R2L_SUBTYPES),"test_data_accessed":False,"model_selection_on_test":False,
   "results":results,"summary":summary}
  atomic_json_write(payload,OUT/"subtype_auxiliary_results.json")
  lines=["# Phase 4 — R2L Auxiliary Subtype Supervision","","## Protocol",
   "- Train/validation only; no independent-test files loaded.",
   "- 38 raw numeric features; official 12-class taxonomy indices retained.",
   "- Shared two-layer MLP; optional R2L subtype auxiliary head used only during training.",
   "- Four paired variants per seed: full-data family-only/auxiliary and warezclient-held-out family-only/auxiliary.",
   "- Seeds 42, 43, 44; max 25 epochs; early stopping by validation macro-F1; auxiliary loss weight 0.20.",
   "- Auxiliary head does not add classes to the official taxonomy.","",
   "## Three-seed mean ± standard deviation","","| Variant | Accuracy | Macro-F1 | Macro-recall | R2L recall | Warezclient family recall |",
   "|---|---:|---:|---:|---:|---:|"]
  for v,s in sorted(summary.items()):
   fmt=lambda k:f"{s[k]['mean']*100:.2f} ± {s[k]['std']*100:.2f}%"
   lines.append(f"| {v} | {fmt('accuracy')} | {fmt('macro_f1')} | {fmt('macro_recall')} | {fmt('NSL_R2L_recall')} | {fmt('warezclient_validation_family_recall')} |")
  lines += ["","## Interpretation guardrails",
   "- Compare family-only versus auxiliary within identical protocol and seed.",
   "- Warezclient-held-out variants exclude its 712 training rows; validation includes 178 warezclient rows.",
   "- Auxiliary subtype accuracy for the held-out variant excludes the unseen subtype.",
   "- Diagnostic only, not a production candidate or an explanation of Phase9 test errors.",
   "- Phase9 metrics are not used for tuning.","","## Files",
   "- subtype_auxiliary_results.json: per-seed metrics and histories.",
   "- models/: diagnostic checkpoints only.",
   "- experiment.log and progress.json: run record.",
   "",
   "No production source, Stage5/6 checkpoint, inference path, raw dataset, split, or Phase9 output was modified. No package installed. No Git commit or push."]
  (OUT/"PHASE4_SUBTYPE_AUXILIARY_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
  atomic_json_write({**payload,"summary":summary},OUT/"progress.json")
  print("PHASE4_SUBTYPE_AUXILIARY_COMPLETE",flush=True)
 finally:
  if GUARD is not None: GUARD.stop()

if __name__=="__main__": main()
