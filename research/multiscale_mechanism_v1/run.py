"""Frozen three-scale interface diagnostics, bounded and patient-resumable."""
import os,sys,time,json,gc,hashlib,signal,fcntl,itertools,traceback
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;B=P.parent
sys.path.insert(0,str(B/'joint_working_v1'))
import joint_model as jm
from joint_model import torch,F
from operators import SCALES,regions,masks,bank,change,statistics,seed,conditions,test,cnorm
r=jm.r;START=time.monotonic();STOP=False
def stop(*args):
 global STOP;STOP=True
def check():
 if STOP or time.monotonic()-START>21000:raise InterruptedError('Bounded stop; verified completed conditions retained')
def status(phase,**kw):r.save(P/'status.json',{'status':phase,'pid':os.getpid(),'elapsed_seconds':time.monotonic()-START,'unix_time':time.time(),'optimizer_updates':0,**kw})
def td(t):return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
def digest(m):
 h=hashlib.sha256()
 for name,v in sorted(m.state_dict().items()):h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def npz(path,**arrays):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial.npz');np.savez_compressed(tmp,**arrays);tmp.replace(path)
def average(a,mask):return float(a[mask].mean()) if mask.any() else None
def slices(a,planes):return {str(axis):np.take(a,planes[axis],axis=axis) for axis in range(3)}
@torch.inference_mode()
def outputs(m,known,features=None):
 handles=[];cap={}
 if features is not None:handles.append(m.encoder.register_forward_hook(lambda mod,args,out:features))
 for name in ['base_head','correction']:
  handles.append(getattr(m,name).register_forward_hook(lambda mod,args,out,n=name:cap.update({n:out.detach().float().cpu()})))
 try:
  with torch.autocast('cuda',dtype=torch.bfloat16):
   logits=m(known,'seg')[...,:155];assert torch.isfinite(logits).all()
   sh=td(logits);pred=logits.argmax(1)[0].byte().cpu().numpy();del logits
   z=m(known,'gen').float().cpu();assert torch.isfinite(z).all()
  return pred,z,{'seg_logits':sh,'gen_latent':td(z)},cap
 finally:
  for h in handles:h.remove()
def load_model(p):
 m=jm.JointModel(jm.initial_model(r.read(B/'spatial_synthesis_v1r2/protocol.json')))
 assert r.sha(B/p['checkpoint']['path'])==p['checkpoint']['sha256']
 q=torch.load(B/p['checkpoint']['path'],map_location='cpu',weights_only=False);m.load_state_dict(q['model']);del q
 m=m.cuda().eval().requires_grad_(False);assert not any(v.requires_grad for v in m.parameters());return m
def build_changes(features,a,pid):
 selected={};audits={};sources={};dirs={};means={}
 for site,f in zip(SCALES,features):
  grid=tuple(f.shape[2:]);x=f[0].float().cpu().numpy().reshape(f.shape[1],-1)
  sel,info=regions(a['label'],a['observed_brain_mask'].astype(bool),grid,pid,site)
  selected[site]=sel;sources[site]=x;audits[site]={'grid':list(grid),'regions':info}
  for region,ids in sel.items():
   if len(ids)<2:continue
   ds,detail=bank(x,grid,ids,seed(pid,site,region));dirs[(site,region)]=ds
   info[region]['operator']=detail;info[region]['clean_statistics']=statistics(x,grid,ids)
  li=sel['lesion'];ni=sel['remote_normal']
  if len(li)>=2 and len(ni)>=2:
   d=x[:,ni].mean(1)-x[:,li].mean(1)
   means[site]={'mean_transfer':d[:,None],'mean_random_sign':(np.abs(d)*np.random.default_rng(seed(pid,site,'mean_sign')).choice([-1,1],len(d)))[:,None]}
 return selected,audits,sources,dirs,means
def modified(condition,features,selected,audits,sources,dirs,means):
 out=list(features);details={}
 for site in condition['sites']:
  i=SCALES.index(site);region=condition['region'];kind=condition['kind'];ids=selected[site][region]
  if len(ids)<2 or (kind.startswith('mean_') and site not in means):return None,{'skip_reason':'insufficient native-grid region cells','site':site}
  x=sources[site];dose=condition['dose'];f=features[i];grid=tuple(f.shape[2:])
  if kind.startswith('mean_'):
   y=x.copy();y[:,ids]+=dose*means[site][kind]
  else:y=change(x,ids,dirs[(site,region)],kind,dose)
  t=torch.from_numpy(y.reshape(f.shape)).to('cuda',dtype=f.dtype)
  actual=t[0].float().cpu().numpy().reshape(x.shape)
  outside=np.ones(x.shape[1],bool);outside[ids]=False
  assert np.array_equal(actual[:,outside],x[:,outside]),'Intervention escaped ROI'
  delta=actual[:,ids]-x[:,ids];energy=float(np.linalg.norm(delta.astype(np.float64)))
  norm_before=float(np.linalg.norm((y[:,ids]-x[:,ids]).astype(np.float64)))
  mismatch=abs(energy/max(norm_before,1e-30)-1) if norm_before>1e-10 else 0.
  assert mismatch<.05,'BF16 intervention energy differs >5% from intended'
  details[site]={'region':region,'kind':kind,'dose':dose,'cells':len(ids),'actual_l2':energy,
   'relative_roi_l2':energy/max(float(np.linalg.norm(x[:,ids].astype(np.float64))),1e-30),
   'relative_whole_feature_l2':energy/max(float(np.linalg.norm(x.astype(np.float64))),1e-30),
   'rounding_energy_relative_error':mismatch,'channel_delta_l2':cnorm(delta).tolist(),
   'feature_sha256':td(t),'statistics':statistics(actual,grid,ids)}
  if kind in ['mixed','iid','correlated','shrink']:
   target=.75 if kind=='shrink' else dose
   requested=target*np.array(audits[site]['regions'][region]['operator']['target_per_channel_l2'])
   details[site]['requested_permutation_l2']=float(np.linalg.norm(requested))
   details[site]['relative_energy_to_permutation']=energy/max(float(np.linalg.norm(requested)),1e-30)
   if kind in ['iid','correlated']:assert abs(details[site]['relative_energy_to_permutation']-1)<.05
  out[i]=t
 return tuple(out),details
@torch.inference_mode()
def inference(p,ids,rows,stats):
 m=load_model(p);before=digest(m);ph=r.sha(P/'protocol.json');durations=[]
 for pid in ids:
  check();start=time.monotonic();dest=P/'cases'/pid;dest.mkdir(parents=True,exist_ok=True)
  if (dest/'inference.json').exists():
   old=r.read(dest/'inference.json');assert old['protocol_sha256']==ph
   for v in old['conditions']:
    if 'latent_sha256' in v:assert r.sha(dest/'latents'/(v['name']+'.npz'))==v['latent_sha256']
   continue
  a=r.load_case(rows[pid],True);brain=a['observed_brain_mask'].astype(bool);ms=masks(a['label'],brain)
  coords=np.argwhere(a['label']>0);planes=np.rint(coords.mean(0)).astype(int).tolist() if len(coords) else [120,120,77]
  known=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda()
  with torch.autocast('cuda',dtype=torch.bfloat16):clean=tuple(t.detach().clone() for t in m.encoder(known))
  baseline,bz,bhash,bc=outputs(m,known)
  selected,audit,sources,dirs,means=build_changes(clean,a,pid)
  r.save(dest/'feature_audit.json',{'protocol_sha256':ph,'patient':pid,'scales':audit})
  npz(dest/'clean_features.npz',**{s:x for s,x in sources.items()})
  config=conditions(rows[pid]['role']);records=[]
  for j,c in enumerate(config):
   check();name=c['name'];record_file=dest/'conditions'/(name+'.json');record_file.parent.mkdir(exist_ok=True)
   if record_file.exists():
    old=r.read(record_file);assert old['protocol_sha256']==ph
    if 'latent_sha256' in old:assert r.sha(dest/'latents'/(name+'.npz'))==old['latent_sha256']
    records.append(old);continue
   t0=time.monotonic();details={}
   if name=='clean':pred,z,hs,cap=baseline,bz,bhash,bc
   elif name in ['noop','replay']:
    pred,z,hs,cap=outputs(m,known,clean if name=='noop' else None)
    assert hs==bhash,'Exact cached-feature/no-op replay failed'
   else:
    inject,details=modified(c,clean,selected,audit,sources,dirs,means)
    if inject is None:
     rec={**c,**details,'status':'skipped','protocol_sha256':ph};r.save(record_file,rec);records.append(rec);continue
    pred,z,hs,cap=outputs(m,known,inject);del inject
   seg=r.segscore(pred,a['label'])
   regional={n:{'voxels':int(mask.sum()),'error_rate':average(pred!=a['label'],mask),'prediction_change_rate':average(pred!=baseline,mask)} for n,mask in ms.items()}
   lf=dest/'latents'/(name+'.npz');npz(lf,z=z.numpy())
   rec={**c,'status':'complete','protocol_sha256':ph,'output_hashes':hs,'exact_replay':name in ['noop','replay'],
    'seg':seg,'seg_regions':regional,'feature_intervention':details,'latent_sha256':r.sha(lf),
    'latent_change_rms':float((z-bz).square().mean().sqrt()),
    'base_change_rms':float((cap['base_head']-bc['base_head']).square().mean().sqrt()),
    'correction_change_rms':float((cap['correction']-bc['correction']).square().mean().sqrt()),'seconds':time.monotonic()-t0}
   if pid in p['visual_patients']:
    pics={}
    for key,arr in [('label',a['label']),('truth',a['flair']),('seg',pred),('seg_error',(pred!=a['label']).astype(np.uint8))]:
     pics.update({key+'_'+axis:value for axis,value in slices(arr,planes).items()})
    npz(dest/'visuals'/(name+'_seg.npz'),**pics)
   r.save(record_file,rec);records.append(rec)
   status('inference',patient=pid,role=rows[pid]['role'],condition=name,completed_conditions=j+1,total_conditions=len(config))
   print(json.dumps({'phase':'inference','patient':pid,'condition':name,'seconds':rec['seconds']}),flush=True)
   del pred,z,cap;gc.collect()
  result={'patient':pid,'role':rows[pid]['role'],'conditions':records,'protocol_sha256':ph,'planes':planes,'input_hash':hashlib.sha256(r.normalize_known(a['latent'][:3],stats).tobytes()).hexdigest(),'seconds':time.monotonic()-start}
  r.save(dest/'inference.json',result);durations.append(result['seconds'])
  del a,known,clean,baseline,bz,bc,sources,dirs,means;gc.collect();torch.cuda.empty_cache()
 assert digest(m)==before,'Frozen joint model changed'
 r.save(P/('model_integrity_'+rows[ids[0]]['role']+'.json'),{'before':before,'after':digest(m),'optimizer_updates':0})
 del m;gc.collect();torch.cuda.empty_cache();return durations
@torch.inference_mode()
def decode(p,ids,rows,stats):
 vae=r.vae_model();before=digest(vae);ph=r.sha(P/'protocol.json');durations=[]
 for pid in ids:
  check();start=time.monotonic();dest=P/'cases'/pid
  if (dest/'evaluation.json').exists():
   assert r.read(dest/'evaluation.json')['protocol_sha256']==ph;continue
  inf=r.read(dest/'inference.json');a=r.load_case(rows[pid],True);brain=a['observed_brain_mask'].astype(bool);y=a['label'];truth=a['flair'];ms=masks(y,brain)
  rec=r.decode_flair(vae,torch.from_numpy(r.normalize_target(a['latent'][3],stats)),stats)[0,0].numpy()
  gradient_truth=np.sqrt(sum(g*g for g in np.gradient(truth)));baseline=None;records=[]
  for j,old in enumerate(inf['conditions']):
   check();name=old['name']
   if old['status']=='skipped':records.append(old);continue
   f=dest/'latents'/(name+'.npz');assert r.sha(f)==old['latent_sha256']
   if old['exact_replay']:pred=baseline.copy()
   else:
    with np.load(f) as z:pred=r.decode_flair(vae,torch.from_numpy(z['z']),stats)[0,0].numpy()
   if name=='clean':baseline=pred.copy()
   error=np.abs(pred-truth);grad=np.sqrt(sum(g*g for g in np.gradient(pred)))
   region={n:{'voxels':int(mask.sum()),'mae':average(error,mask),'bias':average(pred-truth,mask),'prediction_change_mae':average(np.abs(pred-baseline),mask),'gradient_magnitude_mae':average(np.abs(grad-gradient_truth),mask)} for n,mask in ms.items()}
   out={**old,'gen':{'vs_raw':r.genscore(pred,truth,brain,y),'vs_vae':r.genscore(pred,rec,brain,y),'regions':region,'classes':{str(c):average(error,y==c) for c in range(1,5)}}}
   records.append(out)
   # Atomic per-condition evaluation survives timeout during a patient.
   r.save(dest/'conditions'/(name+'_decoded.json'),out)
   if pid in p['visual_patients']:
    pics={}
    for key,arr in [('flair',pred),('error',error),('change',pred-baseline),('gradient_error',np.abs(grad-gradient_truth))]:pics.update({key+'_'+axis:value for axis,value in slices(arr,inf['planes']).items()})
    npz(dest/'visuals'/(name+'_gen.npz'),**pics)
   status('decoding',patient=pid,role=rows[pid]['role'],condition=name,completed_conditions=j+1,total_conditions=len(inf['conditions']))
   del pred,error,grad;gc.collect();torch.cuda.empty_cache()
  result={**inf,'conditions':records,'vae_reference':r.genscore(rec,truth,brain,y),'decode_seconds':time.monotonic()-start}
  r.save(dest/'evaluation.json',result);durations.append(result['decode_seconds'])
  print(json.dumps({'phase':'decoded','patient':pid,'seconds':result['decode_seconds']}),flush=True)
  del a,rec,baseline,gradient_truth;gc.collect();torch.cuda.empty_cache()
 assert digest(vae)==before,'Frozen VAE changed'
 r.save(P/('vae_integrity_'+rows[ids[0]]['role']+'.json'),{'before':before,'after':digest(vae),'optimizer_updates':0})
 del vae;gc.collect();torch.cuda.empty_cache();return durations
def main():
 P.mkdir(exist_ok=True);(P/'results').mkdir(exist_ok=True)
 # Instance-local GPU lock does not contend with BrainFM on a different host.
 lock=Path('/root/autodl-tmp/multiscale_mechanism.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 shared=(P/'run.lock').open('a');fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 p=r.read(P/'protocol.json');manifest=r.read(P/'manifest.json')
 for n,h in manifest.items():assert r.sha(P/n)==h,n
 for n,h in p['dependencies'].items():assert r.sha(B/n)==h,n
 parent,_,rows,stats=r.setup()
 assert set(p['calibration_train'])<=set(parent['training_patients'])
 assert set(p['discovery_dev'])<=set(parent['final_dev']) and len(p['discovery_dev'])==12
 assert all(rows[i]['role']=='train' for i in p['calibration_train'])
 assert all(rows[i]['role']=='discovery' for i in p['discovery_dev'])
 r.save(P/'operator_checks.json',test());status('starting')
 inf=inference(p,p['calibration_train'],rows,stats);dec=decode(p,p['calibration_train'],rows,stats)
 spent=time.monotonic()-START
 estimate=(sum(inf)+sum(dec))/max(len(inf),1)/10*49*12 if inf else None
 r.save(P/'engineering_verified.json',{'status':'passed','patients':p['calibration_train'],'maximum_train_configurations':80,'exact_noop_and_replay':True,'frozen_model_and_vae':True,'operators_checked':True,'elapsed_seconds':spent,'estimated_remaining_seconds':estimate,'note':'Runtime estimate only, no dose/ROI/model selection from scores. Controls have fixed strengths.'})
 if estimate is not None:assert spent+estimate<20500,'Estimated first-round runtime exceeds fixed six-hour cap; do not extend automatically'
 status('engineering_passed',estimated_remaining_seconds=estimate)
 inference(p,p['discovery_dev'],rows,stats);decode(p,p['discovery_dev'],rows,stats)
 data=[r.read(P/'cases'/pid/'evaluation.json') for pid in p['calibration_train']+p['discovery_dev']]
 r.save(P/'results/patient_metrics.json',data)
 import analyze;analyze.make(P,data)
 hashes={str(f.relative_to(P)):r.sha(f) for f in P.rglob('*') if f.is_file() and f.suffix in ['.json','.npz','.png','.pdf','.txt'] and f.name not in ['integrity.json','status.json']}
 r.save(P/'integrity.json',{'protocol_sha256':r.sha(P/'protocol.json'),'files':hashes,'optimizer_updates':0,'scored_locked_patients':0,'maximum_configurations':668})
 status('complete',patients=len(data),next='Review first-round controls and interactions before any path-restoration extension; no automatic training or heartbeat.')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  r.save(P/'failure.json',{'type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc(),'time':time.time()});status('failed',error=repr(e));raise
