from pathlib import Path
import sys,json,time,gc,hashlib
import numpy as np, torch
ROOT=Path(r"C:\Users\VaishnaviP\OneDrive\Desktop\Documents\NOVEL_IDS_Project")
sys.path.insert(0,str(ROOT/"scripts"))
import improve_phase2_train_heads as m
OUT=Path(r"C:\NOVEL_IDS_runs\TASK6_CONTROLLED_FOCAL_MATCHED_WEIGHTS_20261224")
OUT.mkdir(parents=True,exist_ok=True)
m.LOG=OUT/"controlled_loss_training.log"
m.PROGRESS=OUT/"progress.json"
m.RESUME=OUT/"RESOURCE_RESUME.md"
m.preflight(m.LOG,disk_path="C:\\",min_start_ram_gib=2.5,min_disk_gib=10.0,max_gpu_used_gib=5.5)
torch.set_num_threads(4)
try: torch.set_num_interop_threads(4)
except RuntimeError: pass
if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
device=torch.device("cuda")
m.TRAIN_LABELS=m.load_taxonomy_labels()
run_cfg=json.loads(m.RUN_CONFIG.read_text(encoding="utf-8"))
m.CURRENT_WEIGHTS=np.asarray(run_cfg["class_weights"],dtype=np.float32)
m.SQRT_WEIGHTS={}
m.LOG_PRIORS={}
m.SAMPLING_PROBS={}
for ds in m.DATASETS:
 y,_=m.TRAIN_LABELS[ds]
 w,_=m.sqrt_balanced_weights(y); m.SQRT_WEIGHTS[ds]=w
 m.LOG_PRIORS[ds]=m.make_log_prior(y)
 for p in (0.5,0.75): m.SAMPLING_PROBS[(ds,p)]=m.make_sampling_probs(y,p)
m.load_feature_views()
m.CURRENT_WEIGHTS_T=torch.tensor(m.CURRENT_WEIGHTS,dtype=torch.float32,device=device)
m.SQRT_WEIGHTS_T={d:torch.tensor(m.SQRT_WEIGHTS[d],dtype=torch.float32,device=device) for d in m.DATASETS}
m.LOG_PRIORS_T={d:torch.tensor(m.LOG_PRIORS[d],dtype=torch.float32,device=device) for d in m.DATASETS}
primary=torch.load(m.PRIMARY,map_location="cpu",weights_only=False)
primary_state=primary["classifier"]; del primary
m.GUARD=m.ResourceGuard(log_path=m.LOG,resume_path=m.RESUME,resume_command=f'"{ROOT / ".venv" / "Scripts" / "python.exe"}" "{Path(__file__)}"',checkpoint_callback=m.save_current_checkpoint,interval_seconds=30,min_running_ram_gib=2.0,min_disk_gib=10.0,max_gpu_used_gib=6.0)
m.GUARD.start()
results={}
try:
 for seed in (42,43,44):
  for variant in ("H0_sameweights","H3_gamma2_sameweights"):
   run_dir=OUT/variant/f"seed{seed}"; run_dir.mkdir(parents=True,exist_ok=True)
   metrics_path=run_dir/"metrics.json"
   if metrics_path.exists(): raise FileExistsError(f"Refusing to overwrite {metrics_path}")
   torch.manual_seed(seed); np.random.seed(seed)
   model=m.build_model(primary_state,m.CURRENT_WEIGHTS,device)
   with torch.no_grad(): model.class_weights.copy_(torch.tensor(m.CURRENT_WEIGHTS,dtype=torch.float32,device=device))
   optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-4)
   ckpt=run_dir/"checkpoint.pt"
   m.CURRENT={"model":model,"optimizer":optimizer,"step":0,"seed":seed,"variant":variant,
     "config":{"kind":"H0" if variant=="H0_sameweights" else "H3_matched_weights","gamma":0.0 if variant=="H0_sameweights" else 2.0},
     "steps":5000,"checkpoint":ckpt,"resource_samples":[],"nonfinite_retries":[]}
   start=time.perf_counter()
   for step in range(5000):
    m.GUARD.check_stop()
    optimizer.zero_grad(set_to_none=True); losses=[]
    for ds in m.DATASETS:
     x_np,y_np=m.sample_batch(ds,step,seed,None)
     x=torch.from_numpy(x_np).to(device); y=torch.from_numpy(y_np).to(device)
     logits=model(x)
     if variant=="H0_sameweights":
      loss=torch.nn.functional.cross_entropy(logits,y,weight=m.CURRENT_WEIGHTS_T)
     else:
      logp=torch.nn.functional.log_softmax(logits,dim=1)
      logpt=logp.gather(1,y[:,None]).squeeze(1)
      pt=logpt.exp(); w=m.CURRENT_WEIGHTS_T[y]
      loss=(w*(1.0-pt).pow(2.0)*(-logpt)).sum()/w.sum().clamp_min(1e-12)
     losses.append(loss)
    loss=torch.stack(losses).mean()
    if not torch.isfinite(loss): raise FloatingPointError(f"Nonfinite loss {variant} seed{seed} step{step}")
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
    m.CURRENT["step"]=step+1
    if (step+1)%500==0 or step==4999:
     m.save_current_checkpoint()
     m.atomic_json_write({"variant":variant,"seed":seed,"step":step+1,"steps":5000},run_dir/"progress.json")
   cfg={"kind":"H0" if variant=="H0_sameweights" else "H3_matched_weights","gamma":0.0 if variant=="H0_sameweights" else 2.0}
   metrics=m.validation_metrics(model,cfg,seed,run_dir,device)
   metrics["steps"]=5000; metrics["training_seconds"]=time.perf_counter()-start
   metrics["class_weight_sha256"]=hashlib.sha256(m.CURRENT_WEIGHTS.tobytes()).hexdigest()
   metrics["loss_reduction"]="sum(w_y * (1-p_t)^gamma * CE) / sum(w_y)" if variant!="H0_sameweights" else "PyTorch weighted cross_entropy normalized by sum(target weights)"
   metrics_path.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
   results[f"{variant}_seed{seed}"]={"training_seconds":metrics["training_seconds"],"unsw_nb15":metrics["datasets"]["unsw_nb15"]["full_validation"],"temperature":metrics["temperature"]}
   m.atomic_json_write({"status":"running","completed_runs":results},m.PROGRESS)
   m.CURRENT=None; del model,optimizer; gc.collect(); torch.cuda.empty_cache()
 m.atomic_json_write({"status":"complete","steps_per_run":5000,"runs":results,
  "validation_only":True,"independent_test_loaded":False,
  "class_weight_sha256":hashlib.sha256(m.CURRENT_WEIGHTS.tobytes()).hexdigest()},OUT/"CONTROLLED_FOCAL_MATCHED_WEIGHTS_RESULTS_V1.json")
 print(json.dumps({"status":"complete","runs":list(results),"output":str(OUT)},indent=2))
finally:
 m.CURRENT=None
 if m.GUARD is not None: m.GUARD.stop()
