from pathlib import Path
from pathlib import Path
import sys,time,json,hashlib,gc,threading,shutil,platform
import numpy as np,pandas as pd,joblib,yaml,torch,ctypes,ctypes.wintypes as wintypes
from sklearn.preprocessing import OneHotEncoder
ROOT=Path(r"C:\Users\VaishnaviP\OneDrive\Desktop\Documents\NOVEL_IDS_Project")
RUNS=Path(r"C:\NOVEL_IDS_runs")
TASK3=RUNS/"CIC_IDS2017_download"/"validation"/"task3_task4_comparisons"
CIC=RUNS/"CIC_IDS2017_download"/"validation"/"CIC_IDS2017_dev_sample_features.csv.gz"
META=RUNS/"CIC_IDS2017_download"/"validation"/"cic_ids2017_inference_metadata_candidate.yaml"
ART=ROOT/"data"/"interim"/"stage6_trainval_only"
OUT=RUNS/"TASK8_PERFORMANCE_BENCHMARK_20261224_V2"
OUT.mkdir(parents=True,exist_ok=False)
class MEMORYSTATUSEX(ctypes.Structure):
 _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
 _fields_=[("cb",ctypes.c_ulong),("PageFaultCount",ctypes.c_ulong),("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t)]
KERNEL32=ctypes.WinDLL("kernel32",use_last_error=True)
PSAPI=ctypes.WinDLL("psapi",use_last_error=True)
KERNEL32.GetCurrentProcess.restype=wintypes.HANDLE
KERNEL32.GlobalMemoryStatusEx.argtypes=[ctypes.POINTER(MEMORYSTATUSEX)]
KERNEL32.GlobalMemoryStatusEx.restype=wintypes.BOOL
PSAPI.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PROCESS_MEMORY_COUNTERS),wintypes.DWORD]
PSAPI.GetProcessMemoryInfo.restype=wintypes.BOOL
def available_ram_bytes():
 x=MEMORYSTATUSEX(); x.dwLength=ctypes.sizeof(x)
 if not KERNEL32.GlobalMemoryStatusEx(ctypes.byref(x)): raise ctypes.WinError(ctypes.get_last_error())
 return int(x.ullAvailPhys)
def current_rss_bytes():
 x=PROCESS_MEMORY_COUNTERS(); x.cb=ctypes.sizeof(x)
 if not PSAPI.GetProcessMemoryInfo(KERNEL32.GetCurrentProcess(),ctypes.byref(x),ctypes.sizeof(x)): raise ctypes.WinError(ctypes.get_last_error())
 return int(x.WorkingSetSize)
SAMPLE=OUT/"CIC_TASK8_BENCHMARK_INPUT_5000.csv"
ONE=OUT/"CIC_TASK8_BENCHMARK_INPUT_1ROW.csv"
if available_ram_bytes() < 2.5*1024**3: raise RuntimeError("Preflight blocked: free RAM below 2.5 GiB")
if shutil.disk_usage("C:\\").free < 10*1024**3: raise RuntimeError("Preflight blocked: C: free space below 10 GiB")
torch.set_num_threads(2)
try: torch.set_num_interop_threads(2)
except RuntimeError: pass
sys.path.insert(0,str(ROOT/"src"))
from novel_ids.inference import api
# Import the exact Task 3 preprocessing/model definitions without executing its training main.
import importlib.util
spec=importlib.util.spec_from_file_location("task3_baselines",TASK3/"run_task3_cic_baselines_recovery.py")
t3=importlib.util.module_from_spec(spec); spec.loader.exec_module(t3)

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
def resource_guard():
 if available_ram_bytes() < 2.0*1024**3: raise RuntimeError("Hard stop: available RAM below 2 GiB")
 if shutil.disk_usage("C:\\").free < 10*1024**3: raise RuntimeError("Hard stop: C: free space below 10 GiB")

def monitor_start():
 base=current_rss_bytes(); peak=[base]; stop=threading.Event()
 def sample():
  while not stop.wait(0.025):
   try: peak[0]=max(peak[0],current_rss_bytes())
   except Exception: break
 th=threading.Thread(target=sample,daemon=True); th.start()
 return base,peak,stop,th
def monitor_stop(m):
 base,peak,stop,th=m; peak[0]=max(peak[0],current_rss_bytes()); stop.set(); th.join(timeout=1)
 return {"baseline_rss_bytes":int(base),"peak_rss_bytes":int(peak[0]),"peak_delta_bytes":int(max(0,peak[0]-base))}
def aggregate(times):
 return {"runs_seconds":[float(x) for x in times],"mean_seconds":float(np.mean(times)),"median_seconds":float(np.median(times)),"min_seconds":float(np.min(times)),"max_seconds":float(np.max(times))}

# Prepare a single, fixed 5,000-row input file and a one-row slice.
source_sha=sha(CIC)
sample_df=pd.read_csv(CIC,nrows=5000)
if len(sample_df)!=5000 or "Label" not in sample_df.columns: raise RuntimeError("CIC benchmark input does not have the expected 5,000 rows/Label")
sample_df.to_csv(SAMPLE,index=False)
sample_df.iloc[:1].to_csv(ONE,index=False)
sample_sha=sha(SAMPLE)

# Recover the same source categorical schema used by Task 3.
_,source_desc,_=api._registry()
semantic_slots={str(d.get("semantic_id")):i for i,d in enumerate(source_desc) if d.get("semantic_id")}
common_names=("flow_duration","transport_protocol","network_service","source_to_destination_bytes","destination_to_source_bytes")
common_slots=[semantic_slots[x] for x in common_names]
common_numeric=[semantic_slots[x] for x in ("flow_duration","source_to_destination_bytes","destination_to_source_bytes")]
common_cat=[semantic_slots[x] for x in ("transport_protocol","network_service")]
cat_slots=[i for i,d in enumerate(source_desc) if str(d.get("data_type",d.get("feature_type",""))).lower() in ("categorical","symbolic")]
# Load HGB artifact (which includes the common-feature encoder) and recover the all-78 encoder from training-only data.
hgb_path=TASK3/"task3_cic_baselines"/"HGB_common5_seed43.joblib"
hgb_art=joblib.load(hgb_path)
encoder_common=hgb_art["encoder"]
t0=time.perf_counter()
texts=[]
for ds in ("nsl_kdd","unsw_nb15"):
 inp=joblib.load(ART/f"{ds}_inputs.joblib")
 d=inp["train"]
 texts.append(t3.category_text(np.asarray(d["categorical_values"]),np.asarray(d["M_avail"]),ds,cat_slots))
train_text=np.concatenate(texts,axis=0)
encoder_all=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
encoder_all.fit(train_text)
encoder_fit_seconds=time.perf_counter()-t0
del texts,train_text,inp,d; gc.collect()
encoder_common_path=OUT/"encoder_common5_recovered.joblib"
encoder_all_path=OUT/"encoder_all78_recovered.joblib"
joblib.dump(encoder_common,encoder_common_path,compress=3)
del hgb_art; gc.collect()
joblib.dump(encoder_all,encoder_all_path,compress=3)
t_enc_load=time.perf_counter()
encoder_common_live=joblib.load(encoder_common_path)
encoder_all_live=joblib.load(encoder_all_path)
encoder_artifact_load_seconds=time.perf_counter()-t_enc_load
del encoder_common,encoder_all; gc.collect()

def make_target_matrix(report,mode,encoder):
 mi=report.model_inputs
 tn=np.asarray(mi["numeric_values"],dtype=np.float32); tc=np.asarray(mi["categorical_values"],dtype=np.int64)
 ta=np.asarray(mi["M_avail"],dtype=np.float32); tm=np.asarray(mi["M_miss"],dtype=np.float32)
 desc=mi["feature_descriptors"]
 target={"numeric_values":np.zeros((len(tn),78),np.float32),"categorical_values":np.zeros((len(tn),78),np.int64),
         "M_avail":np.zeros((len(tn),78),np.float32),"M_miss":np.zeros((len(tn),78),np.float32)}
 mapped={}
 for j,d in enumerate(desc):
  if j<78: continue
  mp=(d.get("mapping") or {}) if isinstance(d,dict) else {}
  level=int(d.get("level",mp.get("level",3)))
  sem=d.get("semantic_id") or d.get("target_semantic_id") or mp.get("target_semantic_id")
  if level==1 and sem in semantic_slots:
   slot=semantic_slots[sem]
   if slot in mapped: raise RuntimeError(f"duplicate mapping slot {slot}")
   mapped[slot]=sem
   target["numeric_values"][:,slot]=tn[:,j]; target["categorical_values"][:,slot]=tc[:,j]
   target["M_avail"][:,slot]=ta[:,j]; target["M_miss"][:,slot]=tm[:,j]
 if set(mapped.values())!={"flow_duration","source_to_destination_bytes","destination_to_source_bytes"}:
  raise RuntimeError(f"unexpected exact CIC feature map: {mapped}")
 if not np.all(target["M_avail"][:,common_cat]==0): raise RuntimeError("CIC protocol/service must remain unavailable")
 if mode=="common":
  tcats=np.full((len(tn),len(common_cat)),"__UNAVAILABLE__",dtype=object)
  oh=encoder.transform(tcats).astype(np.float32,copy=False)
  return np.concatenate([np.nan_to_num(target["numeric_values"][:,common_numeric],nan=0,posinf=0,neginf=0),oh,
                         target["M_avail"][:,common_slots],target["M_miss"][:,common_slots]],axis=1).astype(np.float32,copy=False)
 tall=np.full((len(tn),len(cat_slots)),"__UNAVAILABLE__",dtype=object)
 oh=encoder.transform(tall).astype(np.float32,copy=False)
 return np.concatenate([np.nan_to_num(target["numeric_values"],nan=0,posinf=0,neginf=0),oh,
                        target["M_avail"],target["M_miss"]],axis=1).astype(np.float32,copy=False)
def predict_baseline(model,kind,X,batch_size=512):
 if kind=="HGB":
  out=[]
  for i in range(0,len(X),batch_size): out.append(model.predict_proba(X[i:i+batch_size]))
  return np.concatenate(out,axis=0)
 out=[]
 with torch.inference_mode():
  for i in range(0,len(X),batch_size):
   z=torch.from_numpy(np.ascontiguousarray(X[i:i+batch_size])).to("cpu")
   out.append(model(z).cpu().numpy())
 return np.concatenate(out,axis=0)

def onboard_baseline(path,rows):
 return api.onboard_csv(path,model=None,label_column="Label",chunksize=2048,calibration_rows=rows,
                        feature_metadata_path=META,normalization_mode="option_a_target")
def onboard_full(path,rows,model):
 return api.onboard_csv(path,model=model,label_column="Label",chunksize=2048,calibration_rows=rows,
                        feature_metadata_path=META,normalization_mode="option_a_target")
def full_predict(path,report,model,rows):
 pred,meta=api.predict_csv(path,model,onboarding=report,label_column="Label",batch_size=512,chunk_size=2048,disk_backed=False)
 if not isinstance(pred,pd.DataFrame): pred=pred.to_dataframe()
 if len(pred)!=rows: raise RuntimeError(f"full model returned {len(pred)} rows, expected {rows}")
 return pred

def run_baseline_pipeline(path,rows,kind,model,enc_common=None,enc_all=None):
 t0=time.perf_counter(); report=onboard_baseline(path,rows); t1=time.perf_counter()
 mode="common" if kind in ("HGB","MLP_common5") else "all"
 X=make_target_matrix(report,mode,enc_common if mode=="common" else enc_all); t2=time.perf_counter()
 if kind=="HGB": probs=predict_baseline(model,"HGB",X)
 else: probs=predict_baseline(model,"MLP",X)
 t3=time.perf_counter()
 return {"preprocessing_seconds":t2-t0,"onboarding_seconds":t1-t0,"matrix_transform_seconds":t2-t1,
         "prediction_seconds":t3-t2,"total_seconds":t3-t0,"rows":len(probs)}
def run_full_pipeline(path,rows,model):
 t0=time.perf_counter(); report=onboard_full(path,rows,model); t1=time.perf_counter()
 pred=full_predict(path,report,model,rows); t2=time.perf_counter()
 return {"preprocessing_seconds":t1-t0,"onboarding_seconds":t1-t0,"matrix_transform_seconds":0.0,
         "prediction_seconds":t2-t1,"total_seconds":t2-t0,"rows":len(pred)}

# Load and benchmark HGB common5.
results={}
def record_model(name,load_fn,run_fn,model_path,bundle_bytes,training_time,training_note):
 m0=monitor_start();  t0=time.perf_counter()
 model,load_meta=load_fn(); load_seconds=time.perf_counter()-t0
 load_mem=monitor_stop(m0)
 # warm-up
 resource_guard()
 warm=run_fn(model,SAMPLE,5000)
 mon=monitor_start()
 timed=[]
 for _ in range(5):
  resource_guard()
  timed.append(run_fn(model,SAMPLE,5000))
 mem=monitor_stop(mon)
 # single-row warmup and five measurements
 resource_guard()
 run_fn(model,ONE,1)
 single=[]
 for _ in range(5):
  resource_guard()
  single.append(run_fn(model,ONE,1)["total_seconds"])
 totals=[x["total_seconds"] for x in timed]
 results[name]={"device":"CPU","cpu_threads":2,"batch_size":512,"input_file":str(SAMPLE),"input_rows":5000,
  "model_path":str(model_path),"model_file_bytes":int(model_path.stat().st_size),"deployable_bundle_bytes":int(bundle_bytes),
  "model_load_seconds":float(load_seconds),"load_peak_rss":load_mem,"inference_peak_rss":mem,
  "warmup_total_seconds":float(warm["total_seconds"]),"timing_runs":[{k:float(v) if isinstance(v,(int,float,np.floating)) else v for k,v in x.items()} for x in timed],
  "preprocessing_seconds":aggregate([x["preprocessing_seconds"] for x in timed]),
  "prediction_seconds":aggregate([x["prediction_seconds"] for x in timed]),
  "end_to_end_seconds":aggregate(totals),"throughput_rows_per_second_median":float(5000/np.median(totals)),
  "single_row_end_to_end_seconds":aggregate(single),"single_row_latency_ms_median":float(np.median(single)*1000),
  "training_time_seconds":training_time,"training_time_note":training_note,"load_metadata":load_meta}
 return model

# HGB model: its artifact contains the encoder and classifier.
def load_hgb():
 a=joblib.load(hgb_path); return a["model"],{"artifact_keys":list(a.keys()),"n_iter":int(a["model"].n_iter_)}
hgb=record_model("HGB_common5_seed43",load_hgb,
 lambda m,p,n: run_baseline_pipeline(p,n,"HGB",m,encoder_common_live,encoder_all_live),
 hgb_path,hgb_path.stat().st_size,89.4,"Recorded in task3_cic_baselines_fixed_stdout.log for seed 43.")
# Keep only the common encoder for common5; the all78 encoder is loaded separately for all78 MLP.
del hgb; gc.collect()

# MLP common5.
mlp_common_path=TASK3/"task3_cic_baselines"/"MLP_common5_seed43_seed43.pt"
def load_mlp_common():
 ck=torch.load(mlp_common_path,map_location="cpu",weights_only=False)
 net=t3.MLP(int(ck["input_dim"]),len(ck["classes"])); net.load_state_dict(ck["state_dict"]); net.eval()
 if int(ck["input_dim"])!=232: raise RuntimeError("Unexpected MLP common5 input dimension")
 return net,{"input_dim":int(ck["input_dim"]),"best_epoch":int(ck["best_epoch"]),"encoder_file":str(encoder_common_path)}
# Reuse the already loaded, source-training-only encoders for the MLP inference calls.
mlp_common=record_model("MLP_common5_seed43",load_mlp_common,
 lambda m,p,n: run_baseline_pipeline(p,n,"MLP_common5",m,encoder_common_live,encoder_all_live),
 mlp_common_path,mlp_common_path.stat().st_size+encoder_common_path.stat().st_size,None,
 "Exact elapsed training time was not preserved in the available common5 MLP run log.")
del mlp_common; gc.collect()

# MLP all78.
mlp_all_path=TASK3/"task3_mlp_all78_sparse_recovery3"/"MLP_all78_masks_seed43_seed43.pt"
def load_mlp_all():
 ck=torch.load(mlp_all_path,map_location="cpu",weights_only=False)
 net=t3.MLP(int(ck["input_dim"]),len(ck["classes"])); net.load_state_dict(ck["state_dict"]); net.eval()
 if int(ck["input_dim"])!=465: raise RuntimeError("Unexpected MLP all78 input dimension")
 return net,{"input_dim":int(ck["input_dim"]),"best_epoch":int(ck["best_epoch"]),"encoder_file":str(encoder_all_path)}
metrics_all=json.loads((TASK3/"task3_mlp_all78_sparse_recovery3"/"metrics.json").read_text(encoding="utf-8"))
all_train_seconds=next(x["elapsed_seconds"] for x in metrics_all["results"] if x.get("model_id")=="MLP_all78_masks_seed43")
mlp_all=record_model("MLP_all78_seed43",load_mlp_all,
 lambda m,p,n: run_baseline_pipeline(p,n,"MLP_all78",m,encoder_common_live,encoder_all_live),
 mlp_all_path,mlp_all_path.stat().st_size+encoder_all_path.stat().st_size,float(all_train_seconds),
 "Recorded in task3_mlp_all78_sparse_recovery3/metrics.json.")
del mlp_all,encoder_common_live,encoder_all_live; gc.collect()

# Full NOVEL-IDS model. The Stage5 and Stage6 dependencies are included in bundle size.
full_path=RUNS/"stage7_11"/"coral_screen_lambda0p05_seed43"/"best.pt"
stage5_path=RUNS/"stage6"/"stage5_input_snapshot"/"best.pt"
stage6_path=RUNS/"stage6"/"accepted_candidate09_lambda1_seed42"/"best.pt"
def load_full():
 model=api.load_model(full_path,device="cpu")
 return model,{"model_info":model.model_info(),"stage5_bytes":stage5_path.stat().st_size,"stage6_bytes":stage6_path.stat().st_size}
full_result=record_model("NOVEL_IDS_full_seed43",load_full,
 lambda m,p,n: run_full_pipeline(p,n,m),
 full_path,full_path.stat().st_size+stage5_path.stat().st_size+stage6_path.stat().st_size,
 790.6356408,"Stage7-11 elapsed_seconds from result.json; Stage5/6 training occurred in separate prior stages.")
# Close references before report.
del full_result; gc.collect()

# Record incomplete shared-only/plain-transformer run as excluded, not a completed model.
plain_log=TASK3/"task3_plain_transformer_seed43_20k_retry1"/"progress.log"
plain_note="Not benchmarked: progress log stops at step 1,500 of 20,000; this is an incomplete shared_only ablation checkpoint, not a completed Task3 baseline."
hardware={"cpu":"13th Gen Intel Core i7-13700HX","ram_total_gib":15.7,"gpu":"NVIDIA GeForce RTX 3050 6GB Laptop GPU",
 "gpu_used_for_benchmark":False,"gpu_total_mib":6144,"python":"3.13.2","torch":"2.11.0+cu128","cuda_available":True,
 "scikit_learn":"1.9.1","pandas":"3.1.1","numpy":"2.5.5","cpu_threads":2}
train_times={"HGB_common5_seed43":89.4,"MLP_common5_seed43":None,"MLP_all78_seed43":float(all_train_seconds),
 "NOVEL_IDS_full_seed43":790.6356408}
summary={"status":"complete","benchmark_date":"2026-12-24","hardware":hardware,
 "input":{"source":str(CIC),"source_sha256":source_sha,"sample":str(SAMPLE),"sample_sha256":sample_sha,"rows":5000,
 "one_row_sample":str(ONE),"same_input_for_all_models":True,"target_dataset":"CIC-IDS2017 development sample",
 "mapping_status":"candidate, not approved; benchmark is runtime-only, not an accuracy claim"},
 "protocol":{"device":"CPU for every model","batch_size":512,"warmup_runs_per_model":1,"timed_runs_per_model":5,
 "single_row_timed_runs_per_model":5,"timed_scope":"preprocessing/onboarding plus prediction","single_row_scope":"one-row onboarding plus prediction",
 "gpu_used":False,"torch_threads":2,"independent_test_loaded":False},
 "encoder_all_reconstruction_seconds":float(encoder_fit_seconds),"encoder_artifact_load_seconds":float(encoder_artifact_load_seconds),
 "training_time_seconds":train_times,"models":results,
 "excluded_models":{"plain_transformer_shared_only":plain_note},
 "notes":["HGB common5, MLP common5, MLP all78 and full NOVEL-IDS were benchmarked on the exact same 5,000-row CIC CSV and CPU device.",
 "MLP encoders were reconstructed from source training features because the optional baseline_encoders_and_schema.joblib bundle was not produced by the recovery run; reconstruction time and encoder sizes are reported separately.",
 "The full NOVEL-IDS model bundle size includes Stage5 and Stage6 dependencies plus the Stage7-11 checkpoint. Its training time is Stage7-11 only.",
 "MLP common5 training time was not recorded in the available source run artifacts and is left null rather than estimated.",
 plain_note]}
(OUT/"TASK8_PERFORMANCE_BENCHMARK_RESULTS_V2.json").write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
rows=[]
for name,x in results.items():
 rows.append({"model":name,"device":x["device"],"batch_size":x["batch_size"],"rows":x["input_rows"],
 "load_seconds":x["model_load_seconds"],"preprocess_median_seconds":x["preprocessing_seconds"]["median_seconds"],
 "prediction_median_seconds":x["prediction_seconds"]["median_seconds"],"end_to_end_median_seconds":x["end_to_end_seconds"]["median_seconds"],
 "throughput_rows_per_second":x["throughput_rows_per_second_median"],"single_row_latency_ms":x["single_row_latency_ms_median"],
 "peak_rss_delta_mib":x["inference_peak_rss"]["peak_delta_bytes"]/1024**2,"bundle_bytes":x["deployable_bundle_bytes"],
 "training_seconds":x["training_time_seconds"]})
pd.DataFrame(rows).to_csv(OUT/"TASK8_PERFORMANCE_BENCHMARK_SUMMARY_V2.csv",index=False)
lines=["# Task 8 — performance benchmark (V1)","",
"All completed candidate models were benchmarked on the same CPU device and the same 5,000-row CIC-IDS2017 development input. Each model received one warm-up run and five timed end-to-end runs. Single-row end-to-end latency was also repeated five times. GPU was intentionally not used because HGB is CPU-only.",
"",
"## Hardware/software","- CPU: 13th Gen Intel Core i7-13700HX; RAM: 15.7 GiB; GPU present: NVIDIA RTX 3050 6GB (not used).",
"- Python 3.13.2; PyTorch 2.11.0+cu128; scikit-learn 1.9.1; pandas 3.1.1; NumPy 2.5.5.",
"",
"## Input and protocol",
"- Input: first 5,000 rows of CIC-IDS2017 development sample; same CSV for every model.",
"- Device: CPU; batch size: 512; CPU threads: 2.",
"- Timed scope: onboarding/preprocessing plus prediction; five repeats after one warm-up per model.",
"- Single-row scope: one-row onboarding plus prediction; five repeats.",
"- CIC feature mapping remains candidate/not approved; these are runtime measurements, not performance/accuracy claims.",
"",
"## Results"]
for name,x in results.items():
 lines += [f"### {name}",
 f"- Model load: {x['model_load_seconds']:.4f}s; model bundle: {x['deployable_bundle_bytes']:,} bytes.",
 f"- Preprocessing median: {x['preprocessing_seconds']['median_seconds']:.4f}s; prediction median: {x['prediction_seconds']['median_seconds']:.4f}s.",
 f"- End-to-end median: {x['end_to_end_seconds']['median_seconds']:.4f}s; throughput: {x['throughput_rows_per_second_median']:.1f} rows/s.",
 f"- Single-row end-to-end latency median: {x['single_row_latency_ms_median']:.3f}ms.",
 f"- Peak process RSS delta during inference: {x['inference_peak_rss']['peak_delta_bytes']/1024**2:.1f} MiB.",
 f"- Recorded training time: {x['training_time_seconds'] if x['training_time_seconds'] is not None else 'not preserved in source artifacts'} seconds.",""]
lines += ["## Training-time provenance",
"- HGB common5 seed43: 89.4s from the saved Task3 stdout log.",
"- MLP common5 seed43: no elapsed time in saved run artifacts; not estimated.",
"- MLP all78 seed43: recorded in Task3 metrics.json.",
"- Full NOVEL-IDS seed43: Stage7-11 training elapsed time from result.json; Stage5/6 dependencies were trained separately.",
"",
"## Excluded incomplete model",
plain_note,
"",
"## Artifacts",
"- TASK8_PERFORMANCE_BENCHMARK_RESULTS_V2.json",
"- TASK8_PERFORMANCE_BENCHMARK_SUMMARY_V2.csv",
"- CIC_TASK8_BENCHMARK_INPUT_5000.csv",
"- encoder_common5_recovered.joblib",
"- encoder_all78_recovered.joblib"]
(OUT/"TASK8_PERFORMANCE_BENCHMARK_REPORT_V2.md").write_text("\n".join(lines),encoding="utf-8")
print(json.dumps({"status":"complete","output":str(OUT),"models":list(results),"report":str(OUT/"TASK8_PERFORMANCE_BENCHMARK_REPORT_V2.md"),"results":{k:{"load_s":v["model_load_seconds"],"end_to_end_median_s":v["end_to_end_seconds"]["median_seconds"],"throughput":v["throughput_rows_per_second_median"],"single_row_ms":v["single_row_latency_ms_median"]} for k,v in results.items()}},indent=2))
