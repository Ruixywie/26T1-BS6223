"""Matched full-volume training, resumable formation checkpoints, task-specific evaluation."""
import argparse,gc,hashlib,json,os,random,signal,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from mri_model import MRIModel
from full_volume_runtime import normalize_known,normalize_target,full_seg_loss,decode_flair
from evaluation import segmentation_metrics
P=Path(__file__).resolve().parent;B=P.parent;C=B/'full_cohort_cache_v1/cache';STOP=False
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
def setup():
 torch.set_num_threads(4);random.seed(101);np.random.seed(101);torch.manual_seed(101)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.9)
 p=read(P/'protocol.json');plan=read(P/'training_plan.json')
 for n,h in p['code_sha256'].items():assert sha(P/n)==h,n
 assert sha(P/'training_plan.json')==p['plan_sha256']
 assert sha(C/'index.json')==p['index_sha256'] and sha(C/'latent_stats.json')==p['stats_sha256']
 assert sha(B/'pilot_full_volume_v1/initial.pt')==p['initial_sha256'] and sha(B/'full_vae_check/adapted_vae.pt')==p['vae_sha256']
 idx=read(C/'index.json');rows={r['patient']:r for r in idx['files']};st=read(C/'latent_stats.json')
 assert set(st['fitted_patients'])==set(p['training_patients'])
 return p,plan,rows,st
def load_case(row,full=False):
 assert row['role'] in ['train','discovery'],'Locked-set access prohibited in task runtime'
 f=C/row['path'];assert sha(f)==row['sha256'],str(f)
 with np.load(f,allow_pickle=False) as a:
  return {k:a[k] for k in (['latent','label','flair','observed_brain_mask'] if full else ['latent','label'])}
def counts(regime,k):return {'seg':(k+1)//2,'gen':k//2} if regime=='joint' else {'seg':k if regime=='seg_only' else 0,'gen':k if regime=='gen_only' else 0}
def tasks(regime):return ['seg','gen'] if regime in ['initial','joint'] else ['seg' if regime=='seg_only' else 'gen']
def save_ckpt(path,state,immutable=False):
 if immutable and path.exists():
  receipt=read(path.with_suffix('.sha256.json'));assert sha(path)==receipt['sha256'];assert receipt['step']==state['step'];return
 tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
 save(path.with_suffix('.sha256.json'),{'sha256':sha(path),'step':state['step'],'protocol_sha256':sha(P/'protocol.json')})
def load_ckpt(path):
 r=read(path.with_suffix('.sha256.json'));assert sha(path)==r['sha256'] and r['protocol_sha256']==sha(P/'protocol.json')
 # Only our hashed, trusted, locally-created full-state checkpoints; includes NumPy RNG state.
 q=torch.load(path,map_location='cpu',weights_only=False);assert q['protocol_sha256']==sha(P/'protocol.json');return q
def restore_rng(q):
 random.setstate(q['rng']['python']);np.random.set_state(q['rng']['numpy']);torch.set_rng_state(q['rng']['cpu']);torch.cuda.set_rng_state_all(q['rng']['cuda'])
def stop_handler(*_):
 global STOP;STOP=True
def train(regime,until):
 p,plan,rows,st=setup();dest=P/regime;dest.mkdir(exist_ok=True)
 mult=2 if regime=='joint' else 1;end=until*mult;assert until in [500,2000,5000,10000]
 model=MRIModel().cuda();assert sum(x.numel() for x in model.parameters())==4184965
 initial=torch.load(B/'pilot_full_volume_v1/initial.pt',map_location='cpu',weights_only=True);model.load_state_dict(initial['model']);del initial
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4 if regime=='gen_only' else 1e-3,weight_decay=.01);done=0;records=[]
 candidates=[dest/'latest.pt']+sorted(dest.glob('checkpoint_*.pt'),key=lambda x:int(x.stem.split('_')[1]),reverse=True)
 valid=[]
 for f in candidates:
  if not f.exists() or not f.with_suffix('.sha256.json').exists():continue
  r=read(f.with_suffix('.sha256.json'))
  if sha(f)==r['sha256']:valid.append((r['step'],f))
 if valid:
  _,f=max(valid,key=lambda x:x[0]);q=load_ckpt(f);assert q['regime']==regime
  model.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);done=q['step'];records=q['records'];restore_rng(q);del q
 assert done<=end or done//mult in [500,2000,5000,10000]
 def state(k):
  return {'model':model.state_dict(),'optimizer':opt.state_dict(),'step':k,'task_steps':counts(regime,k),'regime':regime,
   'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},
   'protocol_sha256':sha(P/'protocol.json'),'provenance':p,'records':records}
 if done==0:save_ckpt(dest/'checkpoint_0.pt',state(0),immutable=True)
 if done>=end:return
 # Cached half-precision latents and uint8 labels occupy about7.7GiB, not full float MRI.
 bank={pid:load_case(rows[pid]) for pid in p['training_patients']}
 signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
 start=time.monotonic();model.train();torch.cuda.reset_peak_memory_stats()
 try:
  for k in range(done,end):
   task=('seg' if k%2==0 else 'gen') if regime=='joint' else tasks(regime)[0];j=k//mult
   pid=p['schedule']['patient_order'][task][j];a=bank[pid];z=a['latent'];y=a['label'];t0=time.perf_counter()
   assert rows[pid]['role']=='train';known=torch.from_numpy(normalize_known(z[:3],st)).cuda()
   for group in opt.param_groups:group['lr']=plan['optimization']['learning_rate_by_task'][task]
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    if task=='seg':
     out=model(known,'seg');loss=full_seg_loss(out,torch.from_numpy(y.astype(np.int64)[None]).cuda())
    else:
     target=torch.from_numpy(normalize_target(z[3],st)).cuda();rng=torch.Generator(device='cuda').manual_seed(2000101+j)
     noise=torch.randn(target.shape,device='cuda',generator=rng);t=torch.rand(1,device='cuda',generator=rng);tau=t[:,None,None,None,None]
     out=model(known,'gen',(1-tau)*target+tau*noise,t);loss=F.mse_loss(out.float(),noise-target)
   loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   if not bool(torch.isfinite(loss) & torch.isfinite(gn)):raise FloatingPointError('Nonfinite loss or gradient before optimizer update')
   opt.step();torch.cuda.synchronize();done=k+1
   records.append({'step':done,'task_step':j+1,'task':task,'patient':pid,'lr':opt.param_groups[0]['lr'],'loss':float(loss.detach()),'gradient_norm':float(gn),'seconds':time.perf_counter()-t0})
   del known,out,loss
   anchor=done%mult==0 and done//mult in [100,500,1000,2000,5000,10000]
   if done%250==0 or anchor or done==end or STOP:
    s=state(done);save_ckpt(dest/'latest.pt',s)
    if anchor:save_ckpt(dest/f'checkpoint_{done//mult}.pt',s,immutable=True)
    del s
   if done%25==0 or done==end:
    save(dest/'progress.json',{'status':'training','pid':os.getpid(),'step':done,'total':10000*mult,'task_steps':counts(regime,done),'last':records[-1],'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'elapsed_process':time.monotonic()-start})
    print(json.dumps({'regime':regime,'step':done,'loss':records[-1]['loss']}),flush=True)
   if STOP:raise InterruptedError('Stop requested; complete-update checkpoint saved')
  if until==10000:save(dest/'training_complete.json',{'status':'complete','task_steps':counts(regime,done),'final_sha256':sha(dest/'checkpoint_10000.pt'),'protocol_sha256':sha(P/'protocol.json')})
 except BaseException as e:
  # Latest records reflect only successful updates. Failed-forward RNG is recorded as a failure,
  # never silently treated as an exact resumable state; recover verified prior checkpoint.
  failure={'error':type(e).__name__,'detail':str(e),'last_completed_step':done,'recover_from':'highest verified latest/retained checkpoint','unix_time':time.time()}
  try:
   forensic=state(done);forensic['not_resumable']=True;forensic['failure']=failure
   save_ckpt(dest/f'failure_state_{done}.pt',forensic);del forensic
  except Exception as saving_error:failure['forensic_save_error']=str(saving_error)
  save(dest/'failure.json',failure);raise
def segscore(pred,y):
 cs=segmentation_metrics(pred,y);a=[v['positive_dice'] for v in cs.values() if v['target_present']]
 return {'positive_dice':float(np.mean(a)) if a else None,'predicted_foreground_voxels':int((pred>0).sum()),'classes':cs}
def genscore(pred,truth,brain,y):
 from scipy.ndimage import binary_erosion
 error=np.abs(pred-truth);lesion=y>0;rim=lesion&~binary_erosion(lesion)
 return {name:float(error[mask].mean()) if mask.any() else None for name,mask in [('brain_mae',brain),('lesion_mae',lesion),('boundary_mae',rim)]}
def vae_model():
 from monai.networks.nets import AutoencoderKL
 m=AutoencoderKL(spatial_dims=3,in_channels=1,out_channels=1,latent_channels=8,channels=(64,128,256),num_res_blocks=2,norm_num_groups=32,norm_eps=1e-6,attention_levels=(False,False,False),with_encoder_nonlocal_attn=False,with_decoder_nonlocal_attn=False,include_fc=False)
 m.load_state_dict(torch.load(B/'full_vae_check/adapted_vae.pt',map_location='cpu',weights_only=True));m.requires_grad_(False);return m.cuda().eval()
@torch.inference_mode()
def infer(model,known,seed,taskset):
 result={}
 with torch.autocast('cuda',dtype=torch.bfloat16):
  if 'seg' in taskset:result['seg']=model(known,'seg')[...,:155].argmax(1).to(torch.uint8).cpu().numpy()[0]
  if 'gen' in taskset:
   rng=torch.Generator(device='cuda').manual_seed(seed);z=torch.randn((1,8,60,60,40),device='cuda',generator=rng)
   for k in range(32):z=z-model(known,'gen',z,torch.full((1,),1-k/32,device='cuda')).float()/32
   assert torch.isfinite(z).all();result['generated_latent']=z.cpu().numpy()
 return result
@torch.inference_mode()
def evaluate(regime,anchor):
 p,plan,rows,st=setup();dest=P/regime/f'eval_{anchor}';dest.mkdir(parents=True,exist_ok=True)
 weights=B/'pilot_full_volume_v1/initial.pt' if regime=='initial' else P/regime/f'checkpoint_{anchor}.pt'
 wh=sha(weights);outfile=dest/'evaluation.json'
 if outfile.exists():
  r=read(outfile);assert r['status']=='complete' and r['weights_sha256']==wh and r['protocol_sha256']==sha(P/'protocol.json');return
 q=torch.load(weights,map_location='cpu',weights_only=True) if regime=='initial' else load_ckpt(weights)
 model=MRIModel().cuda().eval();model.load_state_dict(q['model']);del q
 ids=(p['early_train'] if anchor!=10000 else [])+(p['final_dev'] if anchor==10000 or regime=='initial' else p['early_dev'])
 generated=[];metrics=[];start=time.monotonic()
 for pid in ids:
  row=rows[pid];a=load_case(row);known=torch.from_numpy(normalize_known(a['latent'][:3],st)).cuda()
  seed=(p['schedule']['train_inference_seed_by_patient'] if row['role']=='train' else p['schedule']['inference_seed_by_patient'])[pid]
  pred=infer(model,known,seed,tasks(regime));record={'patient':pid,'role':row['role'],'inference_seed':seed}
  if 'seg' in pred:record['seg']=segscore(pred['seg'],a['label'])
  f=dest/(pid+'.npz');np.savez_compressed(f,**pred);record['prediction_path']=f.name;record['prediction_sha256']=sha(f)
  if 'generated_latent' in pred:generated.append((pid,pred['generated_latent']))
  metrics.append(record);save(dest/'progress.json',{'status':'predicting','completed':len(metrics),'total':len(ids)})
 del model,known,pred,a;gc.collect();torch.cuda.empty_cache()
 if generated:
  vae=vae_model();byid={r['patient']:r for r in metrics};manifest=read(B/'full_cohort_cache_v1/input_manifest.json');sources={r['patient']:r for r in manifest['records']}
  for pid,z in generated:
   a=load_case(rows[pid],full=True);pred=decode_flair(vae,torch.from_numpy(z),st)[0,0].numpy()
   byid[pid]['gen']=genscore(pred,a['flair'],a['observed_brain_mask'],a['label'])
   if regime=='initial':
    import nibabel as nib
    relative=sources[pid]['images'][2];path=B/'full_cohort_cache_v1'/relative
    if not path.exists():path=B/'full_volume_cache_v1'/relative
    assert sha(path)==manifest['source_files'][relative]['sha256']
    raw=np.asarray(nib.as_closest_canonical(nib.load(path)).dataobj,dtype=np.float32);lo,hi=np.percentile(raw,[0,99.5]);t2=(raw-lo)/(hi-lo)
    rec=decode_flair(vae,torch.from_numpy(normalize_target(a['latent'][3],st)),st)[0,0].numpy()
    byid[pid]['references']={'background':segscore(np.zeros_like(a['label']),a['label']),'raw_t2':genscore(t2,a['flair'],a['observed_brain_mask'],a['label']),'vae_reconstruction':genscore(rec,a['flair'],a['observed_brain_mask'],a['label'])}
 save(outfile,{'status':'complete','regime':regime,'anchor_per_task':anchor,'weights_sha256':wh,'protocol_sha256':sha(P/'protocol.json'),'patients':metrics,'seconds':time.monotonic()-start,'scope':'Train diagnostics and exposed discovery only; no locked patients'})
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('phase',choices=['train','eval']);a.add_argument('--regime',required=True,choices=['initial','seg_only','gen_only','joint']);a.add_argument('--anchor',type=int,required=True);v=a.parse_args()
 if v.phase=='train':assert v.regime!='initial';train(v.regime,v.anchor)
 else:evaluate(v.regime,v.anchor)
