from __future__ import annotations
import ctypes, gc, hashlib, json, shutil, time
from dataclasses import asdict
from pathlib import Path
import torch
from novel_ids.residual.stage6_training import Stage6Trainer, Stage6TrainingConfig

ROOT=Path(r"C:\Users\VaishnaviP\OneDrive\Desktop\Documents\NOVEL_IDS_Project")
STAGE5=Path(r"C:\NOVEL_IDS_runs\stage6\stage5_input_snapshot\best.pt")
STAGE5_SHA="9c4655286d6866e245320adc770dac7662d83b04afa2aedb3c9712e406dcf02b"
OUT=Path(r"C:\NOVEL_IDS_runs\CIC_IDS2017_download\validation\task3_task4_comparisons\task4_stage6_variants")
SEEDS=(43,44,45,46)
ARMS=(
 {"name":"decorr_off","residual_dim":128,"projection_mode":"identity","lambda_red":1.0,"decorr_enabled":False,"lambda_decorr":0.0},
 {"name":"decorr_on","residual_dim":128,"projection_mode":"identity","lambda_red":1.0,"decorr_enabled":True,"lambda_decorr":1.0},
 {"name":"projection_trainable","residual_dim":64,"projection_mode":"trainable","lambda_red":0.1,"decorr_enabled":False,"lambda_decorr":0.0},
 {"name":"projection_fixed_semi_orthogonal","residual_dim":64,"projection_mode":"fixed_semi_orthogonal","lambda_red":0.1,"decorr_enabled":False,"lambda_decorr":0.0},
)

def free_ram_gb():
 class M(ctypes.Structure):
  _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
 x=M(); x.dwLength=ctypes.sizeof(M)
 if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)): raise OSError("GlobalMemoryStatusEx failed")
 return x.ullAvailPhys/1024**3

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()

def resource_gate(preflight=False):
 ram=free_ram_gb(); disk=shutil.disk_usage("C:\\").free/1024**3
 gpu_free,gpu_total=torch.cuda.mem_get_info()
 if ram<2.2: raise RuntimeError(f"HARD STOP RAM {ram:.2f} GiB")
 if disk<10: raise RuntimeError(f"HARD STOP disk {disk:.2f} GiB")
 if preflight and gpu_free<5.0*1024**3: raise RuntimeError(f"PRE-FLIGHT STOP GPU free {gpu_free/1024**3:.2f} GiB; require >=5 GiB")
 if (not preflight) and gpu_free<0.5*1024**3: raise RuntimeError(f"HARD STOP GPU free {gpu_free/1024**3:.2f} GiB")
 return {"free_ram_gib":round(ram,2),"free_disk_gib":round(disk,2),"gpu_free_gib":round(gpu_free/1024**3,2),"gpu_total_gib":round(gpu_total/1024**3,2)}

def run_one(arm,seed):
 name=f"{arm['name']}_seed{seed}"
 run_dir=OUT/name
 if run_dir.exists(): raise FileExistsError(f"Refusing to overwrite {run_dir}")
 gate=resource_gate(preflight=True)
 cfg=Stage6TrainingConfig(
  residual_dim=arm["residual_dim"],lambda_red=arm["lambda_red"],variance_floor=1e-4,
  projection_mode=arm["projection_mode"],predictor_hidden_dim=128,residual_hidden_dim=128,decoder_hidden_dim=128,
  sub_batch_size=256,validation_batch_size=512,max_steps=10000,validation_interval=500,
  early_stop_patience=5,min_relative_improvement=0.005,warmup_fraction=0.1,
  learning_rate=1e-3,weight_decay=1e-4,gradient_clip=1.0,
  lambda_pred=1.0,lambda_info=1.0,lambda_mag=1.0,lambda_proj=1.0,
  decorr_enabled=arm["decorr_enabled"],lambda_decorr=arm["lambda_decorr"],seed=seed,device="cuda")
 trainer=Stage6Trainer.from_project(stage5_snapshot=STAGE5,expected_stage5_sha256=STAGE5_SHA,run_dir=run_dir,config=cfg)
 if any(p.requires_grad for p in trainer.stage5.parameters()): raise RuntimeError("Stage5 must remain frozen")
 start=time.perf_counter(); history=[]; best=float("inf"); stale=0
 warmup_steps=max(1,int(round(cfg.max_steps*cfg.warmup_fraction)))
 for _ in range(cfg.max_steps):
  gate=resource_gate(preflight=False)
  train_metrics=trainer.train_step()
  if trainer.global_step%cfg.validation_interval!=0: continue
  if trainer.global_step<warmup_steps: continue
  val=trainer.validate(); val["step"]=trainer.global_step; history.append(val)
  objective=float(val["mean_validation_objective"])
  improved=(objective <= best*(1.0-cfg.min_relative_improvement)) if best<float("inf") else True
  if improved:
   best=objective; stale=0; trainer.best_validation_objective=objective; trainer.best_step=trainer.global_step
   trainer.save_checkpoint(best=True)
  else:
   stale+=1; trainer.non_improving_evaluations=stale
  if trainer.global_step%1000==0:
   print("STAGE6_PROGRESS",name,"step",trainer.global_step,"objective",objective,"best",best,"stale",stale,"resources",resource_gate(),flush=True)
  if stale>=cfg.early_stop_patience: break
 trainer.save_checkpoint(best=False)
 elapsed=time.perf_counter()-start
 best_path=run_dir/"best.pt"
 if not best_path.exists(): raise RuntimeError(f"No best checkpoint produced: {name}")
 payload={"arm":arm,"seed":seed,"config":asdict(cfg),"global_step":trainer.global_step,
          "best_step":trainer.best_step,"best_validation_objective":trainer.best_validation_objective,
          "elapsed_seconds":elapsed,"best_checkpoint":str(best_path),"best_checkpoint_sha256":sha(best_path),
          "stage5_sha256":STAGE5_SHA,"validation_history":history,"resource_start":gate,"resource_end":resource_gate()}
 (run_dir/"task4_stage6_run_summary.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
 del trainer; gc.collect(); torch.cuda.empty_cache()
 print("STAGE6_COMPLETE",name,"steps",payload["global_step"],"seconds",round(elapsed,1),"sha256",payload["best_checkpoint_sha256"],"resources",resource_gate(),flush=True)
 return payload

def main():
 if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
 if sha(STAGE5)!=STAGE5_SHA: raise RuntimeError("Stage5 snapshot hash mismatch")
 if OUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUT}")
 OUT.mkdir(parents=True,exist_ok=False)
 (OUT/"plan.json").write_text(json.dumps({"seeds":SEEDS,"arms":ARMS,"stage5_sha256":STAGE5_SHA,"max_steps":10000,"validation_interval":500,"trainval_only":True},indent=2),encoding="utf-8")
 results=[]
 for arm in ARMS:
  for seed in SEEDS:
   result=run_one(arm,seed); results.append(result)
   (OUT/"partial_results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
 (OUT/"results.json").write_text(json.dumps({"status":"COMPLETE","results":results},indent=2,allow_nan=False),encoding="utf-8")
 print("TASK4_STAGE6_VARIANTS_COMPLETE",len(results),flush=True)

if __name__=="__main__":
 torch.set_num_threads(2)
 main()
