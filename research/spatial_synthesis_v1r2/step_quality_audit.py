"""Fixed 1/4/8/32-step endpoints, regional and spatial-detail diagnostics."""
import sys,time,fcntl,gc,argparse
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_dilation
P=Path(__file__).resolve().parent;B=P.parent
sys.path.insert(0,str(B/'formal_full_volume_v1'))
import runner as r
from unified_model import initial_model,sample

def spatial(a,b,mask):
 n=0;sa=sb=err=dot=aa=bb=0.
 for axis in range(3):
  lo=[slice(None)]*3;hi=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None)
  valid=mask[tuple(lo)]&mask[tuple(hi)];da=np.diff(a,axis=axis)[valid].astype(np.float64);db=np.diff(b,axis=axis)[valid].astype(np.float64)
  n+=len(da);sa+=np.abs(da).sum();sb+=np.abs(db).sum();err+=np.abs(da-db).sum();dot+=(da*db).sum();aa+=(da*da).sum();bb+=(db*db).sum()
 return {'gradient_mae':float(err/max(n,1)),'gradient_magnitude_ratio':float(sa/max(sb,1e-12)),'gradient_cosine':float(dot/max(np.sqrt(aa*bb),1e-12))}

def metrics(a,gt,rec,brain,y):
 lesion=y==3;ring=binary_dilation(lesion,iterations=5)&~binary_dilation(y>0,iterations=1)&brain
 contrast=float(a[lesion].mean()-a[ring].mean()) if lesion.any() and ring.any() else None
 normal=brain&~binary_dilation(y>0,iterations=2)
 return {'vs_raw':r.genscore(a,gt,brain,y),'vs_reconstruction':r.genscore(a,rec,brain,y),'snfh_contrast':contrast,'brain_bias':float((a-gt)[brain].mean()),'normal_spatial_vs_raw':spatial(a,gt,normal),'normal_spatial_vs_reconstruction':spatial(a,rec,normal)}

@torch.inference_mode()
def main(scope):
 O=P/('step_quality_audit_v1' if scope=='six' else 'step_quality_dev40_v1');O.mkdir(exist_ok=True)
 lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 _,_,rows,stats=r.setup();spec=r.read(P/'protocol.json');ev=r.read(P/'eval_10000/evaluation.json');wh=r.sha(P/'checkpoint_10000.pt');assert wh==ev['checkpoint_sha256']
 records={v['patient']:v for v in ev['patients'] if v['condition']=='correct' and v['role']=='discovery'}
 ids=spec['early_dev']+['UCSF_100022','UCSF_100130'] if scope=='six' else list(records)
 assert len(ids)==(6 if scope=='six' else 40) and all(rows[pid]['role']=='discovery' for pid in ids)
 protocol={'scope':scope,'patients':ids,'steps':[1,4,8,32],'same_noise':'existing per-patient seed','checkpoint_sha256':wh,'code_sha256':r.sha(Path(__file__)),'model_code_sha256':r.sha(P/'unified_model.py'),'no_training':True,'no_heldout':True,'interpretation':'Exposed development data. All endpoints are target-free. MAE,contrast,gradient energy and alignment jointly descriptive;not clinical or perceptual validity. VAE reconstruction has privileged true FLAIR. Gradient energy alone is not quality.','figure_selection':'same six cases;three maximum-lesion-area planes;labels only for scoring/visualization','literature':'DDT noise-stage analysis;CodeBrain spatial observation pathways;REPA-E reconstruction versus generation distinction'}
 r.save(O/'protocol.json',protocol);start=time.time();latents={};replay={}
 m=initial_model(spec).cuda().eval();q=torch.load(P/'checkpoint_10000.pt',map_location='cpu',weights_only=False);m.load_state_dict(q['model']);del q
 for pid in ids:
  a=r.load_case(rows[pid]);known=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda()
  for n in [1,4,8,32]:
   z=sample(m,known,records[pid]['seed'],n).cpu();latents[(pid,n)]=z
   np.savez_compressed(O/f'{pid}_{n}.npz',generated_latent=z.numpy())
  oldpath=P/'eval_10000'/records[pid]['prediction_path'];assert r.sha(oldpath)==records[pid]['prediction_sha256']
  with np.load(oldpath) as f:replay[pid]=float(np.abs(f['generated_latent']-latents[(pid,32)].numpy()).max())
  assert replay[pid]<1e-5
  r.save(O/'progress.json',{'phase':'sampled','patient':pid,'seconds':time.time()-start})
 del m,known;gc.collect();torch.cuda.empty_cache();vae=r.vae_model();results=[];pictures={}
 for pid in ids:
  a=r.load_case(rows[pid],full=True);gt=a['flair'];y=a['label'];brain=a['observed_brain_mask'].astype(bool)
  rec=r.decode_flair(vae,torch.from_numpy(r.normalize_target(a['latent'][3],stats)),stats)[0,0].numpy()
  item={'patient':pid,'seed':records[pid]['seed'],'replay32_max_abs':replay[pid],'truth':metrics(gt,gt,rec,brain,y),'reconstruction':metrics(rec,gt,rec,brain,y),'steps':{}}
  planes=[int((y>0).sum(tuple(i for i in range(3) if i!=axis)).argmax()) for axis in range(3)]
  pic={f'{name}_{axis}':np.take(arr,planes[axis],axis=axis) for name,arr in [('truth',gt),('rec',rec),('label',y)] for axis in range(3)}
  for n in [1,4,8,32]:
   pred=r.decode_flair(vae,latents[(pid,n)],stats)[0,0].numpy();item['steps'][str(n)]=metrics(pred,gt,rec,brain,y)
   for axis in range(3):pic[f'{n}_{axis}']=np.take(pred,planes[axis],axis=axis)
   del pred
  results.append(item)
  if scope=='six':pictures[pid]=pic
  r.save(O/'partial_metrics.json',{'protocol':protocol,'patients':results,'complete':False})
  r.save(O/'progress.json',{'phase':'decoded','done':len(results),'total':len(ids),'seconds':time.time()-start})
 assert r.sha(P/'checkpoint_10000.pt')==wh
 r.save(O/'metrics.json',{'protocol':protocol,'patients':results,'checkpoint_unchanged':True,'seconds':time.time()-start})
 if scope=='six':
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  for axis in range(3):
   fig,axs=plt.subplots(6,6,figsize=(15,14),layout='constrained')
   for i,pid in enumerate(ids):
    pic=pictures[pid]
    for j,key in enumerate(['truth','rec','1','4','8','32']):
     ax=axs[i,j];ax.imshow(pic[f'{key}_{axis}'].T,origin='lower',cmap='gray',vmin=0,vmax=1);ax.contour((pic[f'label_{axis}']>0).T,levels=[.5],colors=['#E69F00'],linewidths=.35);ax.axis('off')
     if i==0:ax.set_title(['True FLAIR','VAE reconstruction','Euler 1','Euler 4','Euler 8','Euler 32'][j])
    axs[i,0].text(-.03,.5,pid,transform=axs[i,0].transAxes,rotation=90,ha='right',va='center',fontsize=8)
   fig.suptitle(f'Fixed weights / input / noise | array axis {axis} | common intensity scale [0,1]\nSix exposed development cases; labels only for display/scoring',fontsize=12)
   fig.savefig(O/f'comparison_axis{axis}.png',dpi=130)
   fig.savefig(O/f'comparison_axis{axis}.jpg',dpi=100,pil_kwargs={'quality':82});plt.close(fig)
 r.save(O/'status.json',{'status':'complete','scope':scope,'seconds':time.time()-start,'no_training':True})

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--scope',choices=['six','dev40'],default='six');args=parser.parse_args()
 try:main(args.scope)
 except BaseException as e:
  O=P/('step_quality_audit_v1' if args.scope=='six' else 'step_quality_dev40_v1');r.save(O/'status.json',{'status':'failed','error':repr(e)});raise
