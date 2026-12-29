from __future__ import annotations
import argparse, gc, hashlib, json, os, sys, time, shutil
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
    f1_score, confusion_matrix, roc_auc_score, average_precision_score)

ROOT=Path(__file__).resolve().parents[2]
RUNS=Path(r'C:\NOVEL_IDS_runs')
FREEZE=RUNS/'phase3_frozen_20261229'
FREEZE_MANIFEST=FREEZE/'phase3_freeze_manifest_20261229.json'
SELECTION=FREEZE/'phase3_selection_manifest.json'
REPORT=FREEZE/'phase3_ensemble_report.json'
PHASE1=RUNS/'improve_20261223'/'phase1'
VAL_NPZ=RUNS/'phaseE_validation_repro_20261126'/'validation_distributions.npz'
CAL=RUNS/'phaseA_primary_seed43_final_retry2'/'phaseA_calibration.json'
PRIMARY_CFG=RUNS/'phaseA_primary_seed43_final_retry2'/'primary_frozen_config.json'
PRIMARY=RUNS/'stage7_11'/'coral_screen_lambda0p05_seed43'/'best.pt'
STAGE5=RUNS/'stage6'/'stage5_input_snapshot'/'best.pt'
STAGE6=RUNS/'stage6'/'accepted_candidate09_lambda1_seed42'/'best.pt'
TAXONOMY=ROOT/'config'/'taxonomy_unified.yaml'
LABEL_MAP=ROOT/'config'/'phaseC_label_map.yaml'
PHASEC_LABEL_AUDIT=RUNS/'phaseC_recovery_20261126'/'raw_label_vocabulary_audit.json'
PHASEC_RECOVERY_MANIFEST=RUNS/'phaseC_recovery_20261126'/'freeze_manifest.json'
PHASEC_ORIGINAL_MANIFEST=RUNS/'phaseC_one_shot_20261126'/'freeze_manifest.json'
DATA_ART={
 'nsl_kdd':ROOT/'data/processed/unified_representation/nsl_kdd_unified_v2_no_kddtest_feature_overlap.joblib',
 'unsw_nb15':ROOT/'data/processed/unified_representation/unsw_nb15_unified_v2_no_test_feature_overlap.joblib'
}
OUT=RUNS/'phase9_eval_20261229'
DATASETS=('nsl_kdd','unsw_nb15')
SEEDS=(43,44,45)
CHUNK=512


def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def write_json(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str),encoding='utf-8')
 os.replace(tmp,p)

def resources():
 import ctypes
 class MEMORYSTATUSEX(ctypes.Structure):
  _fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
 m=MEMORYSTATUSEX(); m.dwLength=ctypes.sizeof(MEMORYSTATUSEX)
 if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): raise OSError('GlobalMemoryStatusEx failed')
 ram=m.ullAvailPhys/1024**3
 disk=shutil.disk_usage('C:\\').free/1024**3
 gpu_used=0.0
 try:
  import torch
  if torch.cuda.is_available(): free,total=torch.cuda.mem_get_info(); gpu_used=(total-free)/1024**3
 except Exception: pass
 if ram<2.5: raise RuntimeError(f'HARD STOP H6 preflight RAM below 2.5 GiB: {ram:.2f}')
 if disk<10.0: raise RuntimeError(f'HARD STOP H6 disk below 10 GiB: {disk:.2f}')
 if gpu_used>=6.0: raise RuntimeError(f'HARD STOP H6 GPU allocation at/above 6 GiB: {gpu_used:.2f}')
 return {'free_ram_gib':ram,'free_disk_gib':disk,'gpu_allocated_gib':gpu_used}

def load_constants():
 freeze=json.loads(FREEZE_MANIFEST.read_text(encoding='utf-8-sig'))
 selection=json.loads(SELECTION.read_text(encoding='utf-8-sig'))
 report=json.loads(REPORT.read_text(encoding='utf-8-sig'))
 cal=json.loads(CAL.read_text(encoding='utf-8-sig'))
 return freeze,selection,report,cal

def verify_frozen():
 freeze,selection,report,cal=load_constants()
 checked=[]
 phase3root=RUNS/'improve_20261223'/'phase3'
 for item in freeze['files']:
  src=Path(item['path'])
  rel=src.relative_to(phase3root)
  dst=FREEZE/rel
  if not dst.is_file(): raise RuntimeError(f'H1 frozen copy missing: {dst}')
  got=sha(dst)
  if got!=item['sha256'] or dst.stat().st_size!=item['bytes']:
   raise RuntimeError(f'H1 frozen copy mismatch: {dst}; expected={item["sha256"]}; actual={got}')
  checked.append({'path':str(dst),'sha256':got,'bytes':dst.stat().st_size})
 required={
  'primary_checkpoint':(PRIMARY,cal['checkpoint_sha256']),
  'stage5_snapshot':(STAGE5,cal['stage5_sha256']),
  'stage6_snapshot':(STAGE6,cal['stage6_sha256']),
  'taxonomy':(TAXONOMY,cal['taxonomy_sha256']),
 }
 for name,(p,expected) in required.items():
  got=sha(p)
  if got!=expected: raise RuntimeError(f'H1 {name} hash mismatch expected={expected} actual={got}')
  checked.append({'name':name,'path':str(p),'sha256':got,'bytes':p.stat().st_size})
 if sha(SELECTION)!=sha(FREEZE/'phase3_selection_manifest.json'):
  raise RuntimeError('Selection manifest copy mismatch')
 if selection['selected_candidate']!='G1': raise RuntimeError('Frozen selection is not G1')
 if abs(float(cal['temperature'])-0.9438661932945251)>1e-12: raise RuntimeError('Primary temperature differs from frozen calibration')
 if abs(float(selection['temperature'])-0.9838156478918523)>1e-12: raise RuntimeError('G1 temperature differs from frozen selection')
 if len(selection['class_bias'])!=12: raise RuntimeError('G1 class bias dimension mismatch')
 for ds in DATASETS:
  for seed in SEEDS:
   key=f'{ds}/G1/seed{seed}'
   p=FREEZE/'models'/ds/'G1'/f'seed{seed}'/'model.joblib'
   got=sha(p); expected=selection['hgb_model_hashes'][key]
   if got!=expected: raise RuntimeError(f'H1 G1 model hash mismatch {key}: {got}')
 if sha(PRIMARY_CFG)!= '55f8373490743e0eaf4776818aa826f3b26af51a27d4a4041fbfb40f66495759':
  raise RuntimeError('Primary config hash mismatch')
 return {'frozen_artifacts_verified':len(checked),'checks':checked,
         'primary_checkpoint_sha256':sha(PRIMARY),'stage5_sha256':sha(STAGE5),
         'stage6_sha256':sha(STAGE6),'taxonomy_sha256':sha(TAXONOMY),
         'selection_manifest_sha256':sha(SELECTION),'phase3_freeze_manifest_sha256':sha(FREEZE_MANIFEST)}

def load_label_maps():
 cfg=yaml.safe_load(LABEL_MAP.read_text(encoding='utf-8'))
 maps={}
 for ds in DATASETS:
  if ds=='nsl_kdd':
   mp={str(raw).strip().casefold():cfg[ds]['unified'][fam]
       for fam,names in cfg[ds]['families'].items() for raw in names}
   mp['normal']='Normal'
  else:
   mp={str(k).strip().casefold():v for k,v in cfg[ds]['mappings'].items()}
   for alias,target in cfg[ds].get('aliases',{}).items(): mp[str(alias).strip().casefold()]=mp[str(target).strip().casefold()]
  maps[ds]=mp
 return cfg,maps

def label_audit_check():
 if not PHASEC_LABEL_AUDIT.is_file(): raise RuntimeError('H10 prior raw-label audit missing')
 audit=json.loads(PHASEC_LABEL_AUDIT.read_text(encoding='utf-8-sig'))
 expected={'nsl_kdd':(22544,38),'unsw_nb15':(82332,10)}
 for ds,(rows,nlabels) in expected.items():
  d=audit['datasets'][ds]
  if d['rows']!=rows or d['unique_label_count']!=nlabels or d.get('unsupported_labels'):
   raise RuntimeError(f'H10 raw label audit does not pass for {ds}')
 return {'audit_path':str(PHASEC_LABEL_AUDIT),'audit_sha256':sha(PHASEC_LABEL_AUDIT),
         'nsl_kdd_rows':22544,'nsl_kdd_unique_labels':38,
         'unsw_nb15_rows':82332,'unsw_nb15_unique_labels':10,'unsupported_labels':0,
         'source':'verified existing label-only audit; no test feature arrays loaded'}

def metrics_block(y,probs,classes):
 pred=np.asarray(probs).argmax(1); present=np.unique(y)
 p,r,f,s=precision_recall_fscore_support(y,pred,labels=present,zero_division=0)
 per={classes[int(c)]:{'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),'support':int(s[i])} for i,c in enumerate(present)}
 return {'rows':int(len(y)),'accuracy':float(accuracy_score(y,pred)),
  'macro_precision':float(np.mean(p)),'macro_recall':float(np.mean(r)),
  'macro_f1':float(np.mean(f)),'weighted_f1':float(f1_score(y,pred,labels=present,average='weighted',zero_division=0)),
  'per_class':per,'accuracy_at_least_90_percent':bool(100*accuracy_score(y,pred)>=90.0),'macro_f1_at_least_90_percent':bool(100*np.mean(f)>=90.0)}

def g1_validation_probs(ds,zt,selection):
 out=[]; names=yaml.safe_load(TAXONOMY.read_text(encoding='utf-8'))['classes']
 for seed in SEEDS:
  model=joblib.load(FREEZE/'models'/ds/'G1'/f'seed{seed}'/'model.joblib')
  raw=np.asarray(model.predict_proba(zt),dtype=np.float64)
  aligned=np.zeros((len(zt),len(names)),dtype=np.float64)
  for j,c in enumerate(model.classes_):
   idx=int(c) if isinstance(c,(int,np.integer)) else names.index(str(c))
   aligned[:,idx]=raw[:,j]
  if not np.isfinite(aligned).all(): raise FloatingPointError(f'H3 nonfinite G1 probabilities {ds}/seed{seed}')
  out.append(aligned)
  del model,raw,aligned
  gc.collect()
 mean=np.mean(out,axis=0)
 calibrated=softmax(np.log(np.clip(mean,1e-8,1.0))/float(selection['temperature'])+np.asarray(selection['class_bias'])[None,:],axis=1)
 return calibrated

def validation_mode():
 res=resources(); frozen=verify_frozen(); audit=label_audit_check()
 if not VAL_NPZ.is_file(): raise FileNotFoundError(VAL_NPZ)
 npz=np.load(VAL_NPZ,allow_pickle=False)
 classes=yaml.safe_load(TAXONOMY.read_text(encoding='utf-8'))['classes']
 selection=json.loads(SELECTION.read_text(encoding='utf-8'))
 report=json.loads(REPORT.read_text(encoding='utf-8'))
 outdir=OUT/'validation_v4'
 if outdir.exists(): raise FileExistsError(f'Refusing to overwrite {outdir}')
 outdir.mkdir(parents=True)
 dataset_results={}; g1_far_f1=[]; g1_far_recall=[]; primary_checks=[]
 for ds in DATASETS:
  y=np.asarray(npz[f'{ds}_labels'],dtype=np.int64)
  primary=np.asarray(npz[f'{ds}_probabilities'],dtype=np.float64)
  far=np.load(PHASE1/'features'/ds/'validation'/'far_subset_indices.npy',allow_pickle=False)
  zt=np.load(PHASE1/'features'/ds/'validation'/'Z_t.npy',mmap_mode='r')
  if zt.shape!=(len(y),128): raise RuntimeError(f'{ds} validation Z_t shape mismatch {zt.shape}')
  g1=g1_validation_probs(ds,zt,selection)
  pfull=metrics_block(y,primary,classes); pfar=metrics_block(y[far],primary[far],classes)
  gfull=metrics_block(y,g1,classes); gfar=metrics_block(y[far],g1[far],classes)
  expectedp=report['baseline_primary']['metrics'][ds]
  expectedg=report['final_metrics'][ds]
  for got,expected,label in [(pfull,expectedp['full_validation'],'primary full'),(pfar,expectedp['far_validation'],'primary FAR'),(gfull,expectedg['full_validation'],'G1 full'),(gfar,expectedg['far_validation'],'G1 FAR')]:
   for metric in ('accuracy','macro_precision','macro_recall','macro_f1','weighted_f1'):
    if abs(got[metric]-expected[metric])>1e-6: raise RuntimeError(f'H4 {ds} {label} {metric}: got {got[metric]} expected {expected[metric]}')
  dataset_results[ds]={'primary':{'full':pfull,'far':pfar},'G1':{'full':gfull,'far':gfar},'rows':len(y),'far_rows':len(far)}
  g1_far_f1.append(gfar['macro_f1']); g1_far_recall.append(gfar['macro_recall'])
  primary_checks.append({'dataset':ds,'primary_full_pass':True,'primary_far_pass':True,'G1_full_pass':True,'G1_far_pass':True})
  del zt,g1,primary; gc.collect()
 mean_f1=float(np.mean(g1_far_f1)); mean_recall=float(np.mean(g1_far_recall))
 expected_f1=0.787307681761747; expected_recall=0.7867125105741353
 if abs(mean_f1-expected_f1)>1e-6 or abs(mean_recall-expected_recall)>1e-6:
  raise RuntimeError(f'H4 G1 aggregate validation mismatch: {mean_f1}, {mean_recall}')
 synthetic=[]
 x=softmax(np.asarray([[0.,1.,2.],[2.,1.,0.]]),axis=1); synthetic.append(bool(np.allclose(x.sum(1),1.0)))
 synthetic.append(bool(np.isfinite(x).all()))
 synthetic.append(bool(np.asarray(selection['class_bias']).shape==(12,)))
 synthetic.append(bool(all(v['rows']>0 for v in dataset_results.values())))
 synthetic.append(bool(all(v['G1']['full']['macro_f1']>=0 for v in dataset_results.values())))
 synthetic.append(bool(all(v['primary']['full']['macro_f1']>=0 for v in dataset_results.values())))
 if not all(synthetic): raise RuntimeError('Synthetic checks failed')
 result={'status':'VALIDATION_GATE_PASS','timestamp_local':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
  'resources':res,'frozen_verification':frozen,'raw_label_audit':audit,
  'synthetic_checks':{'passed':sum(synthetic),'expected':6,'individual':synthetic},
  'primary_validation_checks':primary_checks,'datasets':dataset_results,
  'G1_mean_far_macro_f1':mean_f1,'G1_mean_far_macro_recall':mean_recall,
  'expected_G1_mean_far_macro_f1':expected_f1,'expected_G1_mean_far_macro_recall':expected_recall,
  'tolerance':1e-6,'test_feature_arrays_loaded':False,'test_metrics_computed':False,
  'disclosure':'Phase C test results and primary prediction CSVs were opened on 2026-12-23; not a blind or untouched holdout.'}
 write_json(outdir/'validation_gate.json',result)
 print(json.dumps(result,indent=2))

def map_test_labels(ds,raw,maps,classes):
 names=[maps[ds].get(str(x).strip().casefold(),'UNSUPPORTED_'+str(x).strip()) for x in np.asarray(raw).astype(str)]
 bad=sorted(set(x for x in names if x.startswith('UNSUPPORTED_')))
 if bad: raise RuntimeError(f'H10 unsupported test labels for {ds}: {bad}')
 index={x:i for i,x in enumerate(classes)}
 y=np.asarray([index[x] for x in names],dtype=np.int64)
 return y,names

def custom_forward(batch,ds,stage7,stage8,stage9,stage10,classifier,level,confidence,group_only,device):
 import torch
 from novel_ids.alignment.stage8 import NSL_KDD,UNSW_NB15
 zs=batch['Z_s']; zd=batch['Z_d']; r=batch['R']; rp=batch['R_proj']
 sid=torch.full((len(zs),),NSL_KDD if ds=='nsl_kdd' else UNSW_NB15,device=device,dtype=torch.long)
 with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.float16):
  gout=stage7(zs,rp)
  ao=stage8(gout['Z_f'],zd,sid,batch['available'],level.expand(len(zs),-1),confidence.expand(len(zs),-1),group_only.expand(len(zs),-1))
  fused=stage9(z_s=zs,r=r,r_proj=rp,gate=gout['G'],a=ao['A'],u=ao['U'],c=ao['C'],z_f=gout['Z_f'])
  trans=stage10(batch['tokens'],fused['Z_u'],batch['available'])
  logits=classifier(trans['Z_t'])
 return logits.float(),fused['Z_u'].float(),trans['Z_t'].float(),gout['G'].float()

def test_mode():
 import torch
 from novel_ids.fusion.stage7 import AdaptiveResidualFusion
 from novel_ids.alignment.stage8 import Stage8SelectiveAlignment
 from novel_ids.fusion.stage9 import UnifiedRepresentation
 from novel_ids.transformer.stage10 import Stage10Transformer
 from novel_ids.classification.stage11 import Stage11Classifier,compute_class_weights
 from novel_ids.taxonomy.stage11 import load_taxonomy
 from novel_ids.ood.stage11 import ClassConditionalMahalanobis,OODScoreCombiner,energy_score
 import run_stage7_11_experiment as r
 res=resources(); frozen=verify_frozen(); audit=label_audit_check()
 gatepath=OUT/'validation_v4'/'validation_gate.json'
 if not gatepath.is_file() or json.loads(gatepath.read_text())['status']!='VALIDATION_GATE_PASS':
  raise RuntimeError('Validation gate has not passed; refusing test feature access')
 outdir=OUT/'test_retry3'
 if outdir.exists(): raise FileExistsError(f'Refusing a second test run or overwrite: {outdir}')
 outdir.mkdir(parents=True)
 torch.set_num_threads(2); torch.set_num_interop_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
 if not torch.cuda.is_available(): raise RuntimeError('H6 CUDA unavailable')
 device=torch.device('cuda'); torch.cuda.reset_peak_memory_stats()
 r.ROOT=ROOT; r.RUN_DIR=outdir/'loader'; r.RUN_DIR.mkdir(); r.DEVICE=device; r.taxonomy=load_taxonomy(TAXONOMY,purpose='evaluation')
 r.ABLATION_MODE='full'; r.HEAD_MODE='unified'; r.CACHE_ROOT=None; r.CACHE_ARRAYS={}
 helper,branches=r.read_data(); r.helper=helper
 helper.stage5.to(device).eval()
 for param in helper.stage5.parameters(): param.requires_grad_(False)
 # Use the approved label map for training labels and all independent-test labels.
 cfg,maps=load_label_maps(); classes=yaml.safe_load(TAXONOMY.read_text(encoding='utf-8'))['classes']; ci={x:i for i,x in enumerate(classes)}
 def mapper(self,ds,labels):
  names=[maps[ds].get(str(x).strip().casefold(),'UNSUPPORTED_'+str(x).strip()) for x in np.asarray(labels).astype(str)]
  bad=[x for x in names if x.startswith('UNSUPPORTED_')]
  if bad: raise RuntimeError(f'Unsupported train/validation label in {ds}: {sorted(set(bad))}')
  return np.asarray([ci[x] for x in names],dtype=np.int64)
 type(r.taxonomy).map_labels=mapper
 labels=r.load_labels(r.taxonomy)
 ck5=torch.load(STAGE5,map_location='cpu',weights_only=False); aug_cfg=ck5['config']; del ck5
 level,confidence,group_only,level3_mask=r.make_metadata(); r.COMMON_MASK=(level==1)
 mapped=np.concatenate([labels[d]['train'] for d in DATASETS])
 cw,_=compute_class_weights([classes[int(i)] for i in mapped],classes,clip_ratio=15.0)
 stage7=AdaptiveResidualFusion().to(device).eval(); stage8=Stage8SelectiveAlignment(coral_lambda=0.05,mode='compatibility').to(device).eval()
 stage9=UnifiedRepresentation(); stage10=Stage10Transformer().to(device).eval(); classifier=Stage11Classifier(len(classes),class_weights=cw).to(device).eval()
 ck=torch.load(PRIMARY,map_location=device,weights_only=False)
 if ck.get('stage5_sha256')!=sha(STAGE5) or ck.get('stage6_sha256')!=sha(STAGE6): raise RuntimeError('Primary checkpoint Stage5/6 provenance mismatch')
 stage7.load_state_dict(ck['stage7'],strict=True); stage8.load_state_dict(ck['stage8'],strict=True); stage10.load_state_dict(ck['stage10'],strict=True); classifier.load_state_dict(ck['classifier'],strict=True); del ck; gc.collect(); torch.cuda.empty_cache()
 if not bool(stage8.compatibility.references_fitted.item()): raise RuntimeError('Frozen primary Stage8 references not fitted')
 cal=json.loads(CAL.read_text()); selection=json.loads(SELECTION.read_text())
 # Fit the frozen primary OOD reference using the exact seeded source-training sample.
 zparts=[]; lparts=[]; yparts=[]
 for di,ds in enumerate(DATASETS):
  n=len(helper.datasets[ds]['train']['numeric_values']); ix=np.sort(np.random.default_rng(4300+di).choice(n,min(20000,n),replace=False))
  for st in range(0,len(ix),CHUNK):
   ids=ix[st:st+CHUNK]; batch=r.source_batch(helper,branches,ds,'train',ids,False,torch.Generator(device=device).manual_seed(431+di),level3_mask,aug_cfg)
   lo,z,zt,g=custom_forward(batch,ds,stage7,stage8,stage9,stage10,classifier,level,confidence,group_only,device)
   zparts.append(z.cpu()); lparts.append(lo.cpu()); yparts.append(labels[ds]['train'][ids])
 mahal=ClassConditionalMahalanobis(min_class_samples=20,shrinkage=0.1,ridge=1e-4).fit(torch.cat(zparts),torch.as_tensor(np.concatenate(yparts),dtype=torch.long))
 comb=OODScoreCombiner(weights=(0.5,0.5)); oc=cal['ood_combiner']; comb.mean_mahalanobis=float(oc['train_mahal_mean']); comb.std_mahalanobis=float(oc['train_mahal_std']); comb.mean_energy=float(oc['train_energy_mean']); comb.std_energy=float(oc['train_energy_std'])
 del zparts,lparts,yparts; gc.collect(); torch.cuda.empty_cache()
 # Predictions and probabilities are persisted before any test metric is calculated.
 saved={}; row_counts={}
 for di,ds in enumerate(DATASETS):
  artifact=joblib.load(DATA_ART[ds]); arr=artifact['test_independent']; helper.datasets[ds]['test']=arr
  raw=np.asarray(arr['labels']).astype(str); y,names=map_test_labels(ds,raw,maps,classes); row_counts[ds]=len(y)
  if len(y)!=(21880 if ds=='nsl_kdd' else 73791): raise RuntimeError(f'H1/H10 independent-test row count mismatch for {ds}: {len(y)}')
  lp=[]; zp=[]; tp=[]
  for st in range(0,len(y),CHUNK):
   if r.free_ram_gb()<2.0: raise RuntimeError(f'H6 RAM below 2 GiB in {ds} at {st}')
   if shutil.disk_usage('C:\\').free<10*1024**3: raise RuntimeError(f'H6 disk below 10 GiB in {ds} at {st}')
   if torch.cuda.max_memory_allocated()>6*1024**3: raise RuntimeError(f'H6 GPU above 6 GiB in {ds} at {st}')
   ids=np.arange(st,min(len(y),st+CHUNK)); batch=r.source_batch(helper,branches,ds,'test',ids,False,torch.Generator(device=device).manual_seed(431+di),level3_mask,aug_cfg)
   lo,z,zt,g=custom_forward(batch,ds,stage7,stage8,stage9,stage10,classifier,level,confidence,group_only,device)
   lp.append(lo.cpu().numpy()); zp.append(z.cpu().numpy()); tp.append(zt.cpu().numpy())
  logits=np.concatenate(lp); zu=np.concatenate(zp); zt=np.concatenate(tp)
  primary_probs=softmax(logits/float(cal['temperature']),axis=1)
  g1_seed=[]
  for seed in SEEDS:
   model=joblib.load(FREEZE/'models'/ds/'G1'/f'seed{seed}'/'model.joblib'); rawp=np.asarray(model.predict_proba(zt),dtype=np.float64)
   aligned=np.zeros((len(y),len(classes)),dtype=np.float64)
   for j,c in enumerate(model.classes_):
    idx=int(c) if isinstance(c,(int,np.integer)) else classes.index(str(c)); aligned[:,idx]=rawp[:,j]
   g1_seed.append(aligned); del model,rawp,aligned; gc.collect()
  g1_raw=np.mean(g1_seed,axis=0); g1_probs=softmax(np.log(np.clip(g1_raw,1e-8,1.0))/float(selection['temperature'])+np.asarray(selection['class_bias'])[None,:],axis=1)
  primary_pred=primary_probs.argmax(1); g1_pred=g1_probs.argmax(1)
  ood=comb.score(mahal.score(torch.as_tensor(zu)),energy_score(torch.as_tensor(logits),temperature=float(cal['temperature'])))
  ood=np.asarray(ood.detach().cpu() if hasattr(ood,'detach') else ood,dtype=np.float64).reshape(-1)
  # Save each raw array now. Metrics are deliberately not computed until all predictions are durable.
  for name,value in [('y_true',y),('primary_logits',logits),('primary_probabilities',primary_probs),('primary_predictions',primary_pred),('G1_raw_probabilities',g1_raw),('G1_probabilities',g1_probs),('G1_predictions',g1_pred),('ood_scores',ood),('Z_u',zu)]:
   np.save(outdir/f'{ds}_{name}.npy',value,allow_pickle=False)
  saved[ds]={'y':y,'primary_probs':primary_probs,'primary_pred':primary_pred,'g1_probs':g1_probs,'g1_pred':g1_pred,'ood':ood,'primary_logits':logits}
  del artifact,arr,lp,zp,tp,logits,zu,zt,g1_seed,g1_raw; gc.collect(); torch.cuda.empty_cache()
 # Durable prediction manifest is written before metrics.
 pred_manifest={'status':'RAW_PREDICTIONS_SAVED_BEFORE_METRICS','row_counts':row_counts,'files':{str(p.name):sha(p) for p in outdir.glob('*.npy')},'model_hashes':{'primary':sha(PRIMARY),'stage5':sha(STAGE5),'stage6':sha(STAGE6),'taxonomy':sha(TAXONOMY)},'G1_model_hashes':selection['hgb_model_hashes'],'evaluator_sha256':sha(Path(__file__))}
 write_json(outdir/'raw_predictions_manifest.json',pred_manifest)
 # Metrics phase begins only after all prediction arrays and manifest exist.
 def ece(y,p,bins=15):
  conf=p.max(1); pred=p.argmax(1); edges=np.linspace(0,1,bins+1); total=0.0
  for i in range(bins):
   mask=(conf>edges[i])&(conf<=edges[i+1])
   if mask.any(): total+=float(mask.mean())*abs(float((pred[mask]==y[mask]).mean())-float(conf[mask].mean()))
  return total
 def calibration(y,p):
  one=np.eye(p.shape[1])[y]; return {'ECE_15':ece(y,p),'Brier_multiclass':float(np.mean(np.sum((p-one)**2,axis=1))),'NLL':float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean())}
 def binary_metrics(y,p):
  yt=(y!=0).astype(int); pred=(p.argmax(1)!=0).astype(int); score=1-p[:,0]
  tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
  return {'accuracy':float((tn+tp)/(tn+fp+fn+tp)),'precision':float(tp/(tp+fp)) if tp+fp else None,'recall':float(tp/(tp+fn)) if tp+fn else None,'F1':float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None,'FPR':float(fp/(fp+tn)) if fp+tn else None,'FNR':float(fn/(fn+tp)) if fn+tp else None,'ROC_AUC':float(roc_auc_score(yt,score)) if len(np.unique(yt))==2 else None,'PR_AUC':float(average_precision_score(yt,score)) if len(np.unique(yt))==2 else None}
 def save_cm(name,y,p):
  cm=confusion_matrix(y,p.argmax(1),labels=np.arange(len(classes)))
  pd.DataFrame(cm,index=classes,columns=classes).to_csv(outdir/f'{name}_confusion_matrix.csv')
  import matplotlib.pyplot as plt
  fig,ax=plt.subplots(figsize=(12,10)); im=ax.imshow(cm,interpolation='nearest'); ax.set_xticks(range(len(classes)),classes,rotation=90); ax.set_yticks(range(len(classes)),classes); ax.set_xlabel('Predicted'); ax.set_ylabel('True'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(outdir/f'{name}_confusion_matrix.png',dpi=160); plt.close(fig)
 def evaluate_one(y,p,ood,kind,ds):
  pred=p.argmax(1); tau= float(selection['tau_conf'] if kind=='G1' else cal['tau_conf_validation_p10']); tau_ood=float(selection['tau_ood'] if kind=='G1' else cal['tau_ood_validation_p95'])
  unfamiliar=ood>tau_ood; uncertain=(p.max(1)<tau)&(~unfamiliar); accepted=~(unfamiliar|uncertain)
  result=metrics_block(y,p,classes); result.update({'calibration':calibration(y,p),'binary_attack_vs_normal':binary_metrics(y,p),
   'selective':{'coverage':float(accepted.mean()),'selective_accuracy':float((pred[accepted]==y[accepted]).mean()) if accepted.any() else None,'accepted_rows':int(accepted.sum()),'threshold_confidence':tau,'threshold_ood':tau_ood},
   'OOD':{'score_mean':float(ood.mean()),'score_p95':float(np.quantile(ood,.95)),'score_p99':float(np.quantile(ood,.99)),'unfamiliar_rate':float(unfamiliar.mean()),'uncertain_rate':float(uncertain.mean()),'OOD_threshold':tau_ood}})
  save_cm(f'{ds}_{kind}',y,p)
  return result
 metrics={}; pooled={}
 for ds in DATASETS:
  d=saved[ds]; metrics[ds]={kind:evaluate_one(d['y'],d[f'{kind.lower()}_probs'] if kind=='primary' else d['g1_probs'],d['ood'],kind,ds) for kind in ('primary','G1')}
  # For NSL-KDD the native unified taxonomy is exactly the five requested families.
  if ds=='nsl_kdd': metrics[ds]['NSL_KDD_5_family']={kind:metrics[ds][kind] for kind in ('primary','G1')}
 for kind in ('primary','G1'):
  yy=np.concatenate([saved[d]['y'] for d in DATASETS]); pp=np.concatenate([saved[d][f'{kind.lower()}_probs'] if kind=='primary' else saved[d]['g1_probs'] for d in DATASETS]); oo=np.concatenate([saved[d]['ood'] for d in DATASETS])
  pooled[kind]=evaluate_one(yy,pp,oo,kind,'pooled')
  if kind=='primary':
   pooled[kind]['baseline_saved_result_file']={'accuracy_percent':76.8091,'macro_f1_percent':47.6658,'provenance':'from saved result files, evaluator provenance not fully reconciled'}
   pooled[kind]['difference_from_saved_baseline_percentage_points']={'accuracy':100*pooled[kind]['accuracy']-76.8091,'macro_f1':100*pooled[kind]['macro_f1']-47.6658}
  del yy,pp,oo
 caveat='This candidate was developed after the primary model\'s test results were seen; its test numbers are not an unbiased estimate and are shown beside the original result. The headline model is the one selected by the Section 8 validation rules.'
 result={'status':'PHASE9_TEST_EVALUATION_COMPLETE','timestamp_local':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'resources_start':res,'resources_end':resources(),'frozen_verification':frozen,'raw_label_audit':audit,'datasets':metrics,'pooled':pooled,'G1_caveat':caveat,'G1_training_caveat':'G1 was trained on in-sample Z_t; training-feature scores are not unseen-data performance.','test_protocol':'Not a blind or untouched holdout. No thresholds, weights, temperature or calibration changed after test predictions.','prediction_manifest_sha256':sha(outdir/'raw_predictions_manifest.json'),'evaluator_sha256':sha(Path(__file__))}
 write_json(outdir/'phase9_metrics.json',result); print(json.dumps(result,indent=2))

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['validation','test'],required=True); args=ap.parse_args()
 os.chdir(ROOT); sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'scripts'))
 if args.mode=='validation': validation_mode()
 else: test_mode()
if __name__=='__main__': main()
