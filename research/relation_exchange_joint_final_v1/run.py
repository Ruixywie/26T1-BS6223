"""FINAL matched full MRI-network joint fine-tuning; VAE alone frozen."""
import sys,os,time,gc,json,random,signal,fcntl,traceback,importlib.util,shutil
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent;B=P.parent;START=time.time();STOP=False;PH=None
def mod(n,p):
 sp=importlib.util.spec_from_file_location(n,p);q=importlib.util.module_from_spec(sp);sp.loader.exec_module(q);return q
MatchedExchange=mod('final_joint_exchange',P/'model.py').MatchedExchange
import base_interface as bi
sys.path.insert(0,str(B/'path_calibration_v1'))
cal=mod('final_joint_calibration',B/'path_calibration_v1/run.py');r=cal.r
def stop(*_):
 global STOP;STOP=True
def check():
 if STOP or time.time()-START>PROTO['bound_seconds']-180:raise InterruptedError('Final fixed budget/stop requested; preserve checkpoints then write, no automatic extension')
def status(phase,**kw):r.save(P/'status.json',dict(status=phase,pid=os.getpid(),seconds=time.time()-START,protocol_sha256=PH,**kw))
def load_case(pid):
 assert pid in PROTO['operator_train']+PROTO['operator_check']+PROTO['dev']
 assert ROWS[pid]['role']==('discovery' if pid in PROTO['dev'] else 'train')
 return r.load_case(ROWS[pid],True)
def known(a):return torch.from_numpy(r.normalize_known(a['latent'][:3],STATS)).cuda()
def context(x):
 with torch.autocast('cuda',dtype=torch.bfloat16):return bi.make_context(OLD,x,cal.jm.patchify)
def tail(m,c,t,arm,mode='aligned',gates=None,disabled=False,restore=None):
 with torch.autocast('cuda',dtype=torch.bfloat16):
  if m is None:w=torch.zeros_like(c[t])
  else:
   s,g,_=m(c['seg'],c['gen'],arm,mode=mode,gates=gates,disabled=disabled,restore=restore);w=s if t=='seg' else g
  return bi.continue_task(OLD,c,t,w)
def predict(m,x,t,arm,**kw):return tail(m,context(x),t,arm,**kw)
def gradnorm(params):return float(sum((v.grad.float().square().sum() for v in params if v.grad is not None),torch.zeros((),device='cuda')).sqrt())
def gradients(m):
 g={}
 for kind in ['relation','router']:
  for t in ['seg','gen']:g[kind+'_'+t]=gradnorm(getattr(m,kind)[t].parameters())
 for kind in ['value','write']:
  for t in ['seg','gen']:g[kind+'_'+t]=gradnorm(getattr(m.recipient[t],kind).parameters())
 g['encoder']=gradnorm(OLD.encoder.parameters())
 g['seg_prefix']=gradnorm(v for n,v in OLD.named_parameters() if n.startswith(('up1.','fuse1.','up0.','fuse0.')))
 g['seg_tail']=gradnorm(OLD.seg_decoder.parameters())
 g['gen_prefix']=gradnorm(v for n,v in OLD.named_parameters() if n.startswith('base_head.') and not n.startswith('base_head.output.'))
 g['gen_tail']=gradnorm(v for n,v in OLD.named_parameters() if n.startswith(('base_head.output.','correction.','gen_condition.')))
 return g
def update(m,opt,a,t,arm,exact=False):
 check();OLD.train();m.train();opt.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.time();x=known(a)
 if t=='seg':
  y=torch.from_numpy(a['label'].astype(np.int64)[None]).cuda()
  with torch.autograd.graph.save_on_cpu(pin_memory=True):out=predict(m,x,t,arm);loss=r.full_seg_loss(out,y)
  assert torch.isfinite(loss);rec={'loss':float(loss.detach())};loss.backward();del out,loss,y
 else:
  with torch.no_grad():z=predict(m,x,t,arm)
  gz,rec=cal.decoded_vjp(VAE,z,a,exact)
  with torch.autograd.graph.save_on_cpu(pin_memory=True):out=predict(m,x,t,arm)
  assert torch.equal(z,out.detach()),'Differentiable recomputation changed synthesis output'
  out.backward(gz);del out,z,gz
 g=gradients(m);source='gen' if t=='seg' else 'seg'
 assert all(v.requires_grad for v in OLD.parameters()) and all(v.requires_grad for v in m.parameters())
 assert g['encoder']>0 and g[t+'_prefix']>0 and g[t+'_tail']>0 and g['write_'+t]>0
 assert g[source+'_tail']==0 and g['write_'+source]==0 and g['router_'+source]==0
 if arm=='self':assert g[source+'_prefix']==0 and g['relation_'+source]==0 and g['value_'+source]==0
 if arm=='relation':assert g['value_'+source]==0
 pars=list(OLD.parameters())+list(m.parameters())
 assert all(v.grad is None or torch.isfinite(v.grad).all() for v in pars)
 assert all(v.grad is None and not v.requires_grad for v in VAE.parameters())
 gn=torch.nn.utils.clip_grad_norm_(pars,PROTO['clip']);assert torch.isfinite(gn)
 opt.step();assert all(torch.isfinite(v).all() for v in pars)
 opt.zero_grad(set_to_none=True);del x;torch.cuda.synchronize()
 rec.update(gradient_l2=g,gradient_norm=float(gn),seconds=time.time()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
 return rec
def reset():
 OLD.load_state_dict(SOURCE);OLD.requires_grad_(True).train()
 m=MatchedExchange().cuda();m.load_state_dict(WARM['model']);m.requires_grad_(True).train()
 opt=torch.optim.AdamW([{'params':list(OLD.parameters()),'lr':PROTO['original_lr'],'name':'original_mri'},{'params':list(m.parameters()),'lr':PROTO['exchange_lr'],'name':'exchange'}],weight_decay=PROTO['weight_decay'])
 r.restore_rng(WARM)
 return m,opt
def hashes(m):return {'original':cal.digest(OLD),'exchange':cal.digest(m),'vae':cal.digest(VAE)}
def preflight():
 status('preflight');a=load_case(PROTO['monitor_train'][0]);records=[];replays=[]
 for arm in PROTO['arms']:
  for t in ['seg','gen']:
   m,opt=reset();before=hashes(m)
   with torch.no_grad():
    x=known(a);out=predict(m,x,t,'self')
    ref=r.read(B/'relation_exchange_cohort_v1/warmup/eval_600'/(PROTO['monitor_train'][0]+'.json'))
    assert cal.tensor_sha(out[...,:155] if t=='seg' else out)==ref['seg_hash' if t=='seg' else 'latent_hash']
    del x,out
   for k in range(2):
    rec=update(m,opt,a,t,arm,exact=(arm=='self' and t=='gen' and k==0));gr=rec['gradient_l2'];source='gen' if t=='seg' else 'seg'
    assert gr['relation_'+t]>0 and gr['value_'+t]>0 and gr['router_'+t]>0
    if arm!='self':assert gr['relation_'+source]>0 and gr[source+'_prefix']>0
    if arm=='feature':assert gr['value_'+source]>0
    rec.update(arm=arm,task=t,discarded_update=k+1);records.append(rec)
   after=hashes(m);assert after['original']!=before['original'] and after['exchange']!=before['exchange'] and after['vae']==before['vae']
   with torch.no_grad():
    x=known(a);c=context(x);plain=tail(None,c,t,arm);disabled=tail(m,c,t,arm,disabled=True);assert torch.equal(plain,disabled);del x,c,plain,disabled
   replays.append([arm,t]);status('preflight',arm=arm,task=t,discarded_updates=len(records));del m,opt;gc.collect();torch.cuda.empty_cache()
 rates={t:max(q['seconds'] for q in records if q['task']==t and q['discarded_update']==2) for t in ['seg','gen']}
 estimate=1.3*3*PROTO['steps_per_task']*(sum(rates.values())+.5)+2400
 result=dict(passed=estimate<PROTO['max_estimated_seconds'],discarded_updates=records,disabled_exact_replays=replays,initial_warmup_replays=6,steady_update_seconds=rates,estimated_seconds_with_margin=estimate,protocol_sha256=PH,full_network_trainable=True,vae_frozen_sha256=VAE_HASH)
 r.save(P/'preflight_result.json',result);assert result['passed'],'Final full-network budget exceeded; no reduced scientific run or automatic extension'
 status('preflight_complete',estimated_hours=estimate/3600);del a;gc.collect();torch.cuda.empty_cache()
def save(f,q):cal.save_checkpoint(f,q,immutable=f.name!='latest.pt')
@torch.no_grad()
def evaluate(m,arm,step,ids,archives=False):
 OLD.eval();m.eval();dest=P/arm/f'eval_{step}';dest.mkdir(parents=True,exist_ok=True);records={}
 for pid in ids:
  check();f=dest/(pid+'.json')
  if f.exists():
   row=r.read(f);assert row['protocol_sha256']==PH
   if archives:assert r.sha(dest/(pid+'.npz'))==row['archive_sha256']
   records[pid]=row;continue
  a=load_case(pid);x=known(a);start=time.time();c=context(x);torch.cuda.reset_peak_memory_stats()
  out=tail(m,c,'seg',arm);sh=cal.tensor_sha(out[...,:155]);seg=out[...,:155].argmax(1)[0].byte().cpu().numpy();del out
  z=tail(m,c,'gen',arm);zh=cal.tensor_sha(z);im=r.decode_flair(VAE,z,STATS)[0,0].numpy();torch.cuda.synchronize()
  row=dict(patient=pid,arm=arm,step=step,role=ROWS[pid]['role'],seg=r.segscore(seg,a['label']),gen=cal.score(im,a),seg_hash=sh,latent_hash=zh,protocol_sha256=PH,both_tasks_seconds=time.time()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
  if archives:
   arrays=dict(seg=seg,latent=z.float().cpu().numpy())
   if pid in PROTO['visual_patients']:
    plane=int((a['label']>0).sum((0,1)).argmax());arrays.update(flair=im[:,:,plane],truth=a['flair'][:,:,plane],label=a['label'][:,:,plane],plane=np.array(plane))
   target=dest/(pid+'.npz');np.savez_compressed(target,**arrays);row['archive_sha256']=r.sha(target)
  r.save(f,row);records[pid]=row;status('evaluating',arm=arm,step=step,completed=len(records),total=len(ids))
  del a,x,c,seg,z,im;gc.collect();torch.cuda.empty_cache()
 OLD.train();m.train();return records
@torch.no_grad()
def endpoint_interventions(m):
 OLD.eval();m.eval();spec=PROTO['final_fixed_interventions'];dest=P/'endpoint_interventions';dest.mkdir(exist_ok=True)
 for pid in spec['patients']:
  check();f=dest/(pid+'.json')
  if f.exists():assert r.read(f)['protocol_sha256']==PH;continue
  a=load_case(pid);x=known(a);c=context(x)
  with torch.autocast('cuda',dtype=torch.bfloat16):_,_,trace=m(c['seg'],c['gen'],'relation')
  restore={t:{'relation':trace[t]['candidate_relation'],'value':trace[t]['candidate_value']} for t in ['seg','gen']}
  out={}
  for mode in ['aligned']+spec['modes']:
   opts={'gates':{'seg':0.,'gen':0.}} if mode=='off' else ({'mode':'misaligned','restore':restore} if mode=='restored' else ({'mode':'misaligned'} if mode=='misaligned' else {}))
   s=tail(m,c,'seg','relation',**opts);sh=cal.tensor_sha(s[...,:155]);seg=s[...,:155].argmax(1)[0].byte().cpu().numpy();del s
   z=tail(m,c,'gen','relation',**opts);zh=cal.tensor_sha(z);im=r.decode_flair(VAE,z,STATS)[0,0].numpy()
   out[mode]=dict(seg=r.segscore(seg,a['label']),gen=cal.score(im,a),seg_hash=sh,latent_hash=zh);del seg,z,im
  assert out['aligned']==out['restored']
  endpoint=r.read(P/'relation/eval_1800'/(pid+'.json'));assert all(out['aligned'][k]==endpoint[k] for k in ['seg','gen','seg_hash','latent_hash'])
  r.save(f,dict(patient=pid,protocol_sha256=PH,conditions=out,restoration_exact=True,endpoint_replay_exact=True));del a,x,c,trace,restore;gc.collect();torch.cuda.empty_cache()
def train(arm):
 check();dest=P/arm;dest.mkdir(exist_ok=True);m,opt=reset();done=0;records=[];latest=dest/'latest.pt'
 if latest.exists():
  q=cal.load_checkpoint(latest);assert q['patient_order']==PROTO['patient_order'] and q['arm']==arm
  OLD.load_state_dict(q['base_model']);m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);r.restore_rng(q);done=q['step'];records=q['records'];del q
 def state():return dict(arm=arm,step=done,task_steps={'seg':(done+1)//2,'gen':done//2},base_model=OLD.state_dict(),model=m.state_dict(),optimizer=opt.state_dict(),rng=cal.rng(),records=records,patient_order=PROTO['patient_order'],protocol_sha256=PH,hashes=hashes(m),initial_source_hash=SOURCE_HASH,vae_frozen=True,original_model_frozen=False,manifest=r.read(P/'manifest.json'))
 if not latest.exists():save(dest/'checkpoint_0.pt',state());save(latest,state())
 a=None;active=None
 try:
  for k in range(done,2*PROTO['steps_per_task']):
   if STOP or time.time()-START>PROTO['bound_seconds']-180:
    save(latest,state());raise InterruptedError('Saved last completed update; final experiment stopped')
   t='seg' if k%2==0 else 'gen';pid=PROTO['patient_order'][k//2];assert pid in PROTO['operator_train']
   if pid!=active:
    del a;gc.collect();torch.cuda.empty_cache();a=load_case(pid);active=pid
   # Recompute BOTH task states for EACH task update; no stale/detached cached contexts.
   rec=update(m,opt,a,t,arm);done=k+1;rec.update(step=done,task=t,task_step=k//2+1,patient=pid);records.append(rec)
   if done%50==0 or done in PROTO['anchors']:save(latest,state())
   if done in PROTO['anchors']:save(dest/f'checkpoint_{done}.pt',state())
   if done%10==0:status('training',arm=arm,step=done,total=1800,last=rec)
   if done%50==0:print(json.dumps(dict(arm=arm,step=done,last=rec)),flush=True)
   if done in PROTO['early_eval_anchors']:
    del a;a=None;active=None;gc.collect();torch.cuda.empty_cache();rng=cal.rng()
    try:evaluate(m,arm,done,PROTO['monitor_train']+PROTO['early_dev'])
    finally:r.restore_rng({'rng':rng})
 except BaseException:
  r.save(dest/'interruption.json',dict(last_successful_step=done,retained='atomic latest and immutable full-network checkpoints; failed in-flight update not promoted'))
  raise
 del a;gc.collect();torch.cuda.empty_cache()
 for t in ['seg','gen']:assert [x['patient'] for x in records if x['task']==t]==PROTO['patient_order']
 assert cal.digest(VAE)==VAE_HASH and cal.digest(OLD)!=SOURCE_HASH
 evaluate(m,arm,done,PROTO['monitor_train']+PROTO['operator_check']+PROTO['dev'],archives=True)
 if arm=='relation':endpoint_interventions(m)
 r.save(dest/'complete.json',dict(step=done,task_steps={'seg':900,'gen':900},checkpoint_sha256=r.sha(dest/f'checkpoint_{done}.pt'),hashes=hashes(m),protocol_sha256=PH))
 del m,opt;gc.collect();torch.cuda.empty_cache()
def main():
 global PROTO,PH,ROWS,STATS,OLD,VAE,VAE_HASH,SOURCE,SOURCE_HASH,WARM
 lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 PROTO=r.read(P/'protocol.json');PH=r.sha(P/'protocol.json');cal.PH=PH
 for n,h in r.read(P/'manifest.json').items():assert r.sha(P/n)==h,n
 for n,h in PROTO['dependencies'].items():assert r.sha(B/n)==h,n
 parent,_,ROWS,STATS=r.setup();cal.STATS=STATS;torch.cuda.set_per_process_memory_fraction(.97)
 assert len(PROTO['patient_order'])==900 and set(PROTO['operator_train'])<=set(parent['training_patients'])
 assert set(PROTO['dev'])==set(parent['final_dev']) and not set(PROTO['dev'])&set(PROTO['operator_train'])
 assert all(set(PROTO['patient_order'][i*300:(i+1)*300])==set(PROTO['operator_train']) for i in range(3))
 assert not set(PROTO['operator_train'])&set(PROTO['operator_check']) and len(PROTO['operator_check'])==25
 assert shutil.disk_usage(P).free>20*2**30
 r.save(P/'resources.json',dict(disk_free_gib=shutil.disk_usage(P).free/2**30,memory=Path('/proc/meminfo').read_text().splitlines()[:3],gpu=torch.cuda.get_device_name()))
 status('loading');f=B/PROTO['checkpoint']['path'];assert r.sha(f)==PROTO['checkpoint']['sha256'];SOURCE=torch.load(f,map_location='cpu',weights_only=False)['model']
 OLD=cal.jm.JointModel(cal.jm.initial_model(r.read(B/'spatial_synthesis_v1r2/protocol.json'))).cuda();OLD.load_state_dict(SOURCE);OLD.requires_grad_(True).train();SOURCE_HASH=cal.digest(OLD)
 VAE=r.vae_model();VAE.eval().requires_grad_(False);VAE_HASH=cal.digest(VAE)
 f=B/PROTO['warmup_checkpoint']['path'];rc=r.read(f.with_suffix('.sha256.json'));assert r.sha(f)==rc['sha256']==PROTO['warmup_checkpoint']['sha256'] and rc['protocol_sha256']==PROTO['warmup_checkpoint']['protocol_sha256']
 WARM=torch.load(f,map_location='cpu',weights_only=False);assert WARM['step']==600 and WARM['frozen_hashes']=={'old':SOURCE_HASH,'vae':VAE_HASH}
 assert WARM['patient_order'][300:]==PROTO['patient_order']
 r.save(P/'parameter_inventory.json',dict(original=sum(p.numel() for p in OLD.parameters()),exchange=5474,all_original_trainable=all(p.requires_grad for p in OLD.parameters()),vae_frozen=True))
 if not (P/'preflight_result.json').exists():preflight()
 pf=r.read(P/'preflight_result.json');assert pf['passed'] and pf['protocol_sha256']==PH
 for arm in PROTO['arms']:
  if (P/arm/'complete.json').exists():assert r.read(P/arm/'complete.json')['protocol_sha256']==PH;continue
  train(arm)
 r.save(P/'integrity.json',dict(protocol_sha256=PH,actual_training_updates=5400,completed_arms=PROTO['arms'],vae_frozen_sha256=VAE_HASH,initial_source_hash=SOURCE_HASH,locked_access=False,router_patients_accessed=False,writing_next=True))
 status('complete',next='FINAL experiment complete. Collect, verify, then manuscript writing regardless of outcome. No new architecture/training search.')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  r.save(P/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),next='Preserve negative/failed result. Only bounded proven engineering repair, no scientific search; writing next.'))
  status('stopped' if isinstance(e,InterruptedError) else 'failed',error=repr(e));raise
