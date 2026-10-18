"""Bounded four-sequence VAE adaptation. Labels are used only by offline evaluation."""
import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from torch.nn import functional as F
import nibabel as nib
from scipy.ndimage import binary_erosion
from real_data import ROOT,sha
from native_data import normalize_volume

OUT=ROOT/'vae_adaptation_v1'
CACHE=ROOT/'preparation/pilot_native96_ras'
BASE=ROOT.parent
WEIGHTS=BASE/'weights_audit/candidates/c3_nvidia_brats/brats_mri_generative_diffusion/models/model_autoencoder.pt'
MODS=['T1','T1ce','T2','FLAIR']

def save(name,value):
    OUT.mkdir(exist_ok=True);p=OUT/name;t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');t.replace(p)

def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))

def protocol():
    idx=json.loads((CACHE/'index.json').read_text())
    p={'version':'vae-four-sequence-adaptation-v1','seed':41004,'updates':128,'microbatch':1,
       'accumulation':4,'modalities_per_update':MODS,'learning_rate':1e-5,'weight_decay':0.0,
       'loss':'foreground L1 + 0.1 background L1 + 0.1 finite-difference L1 + 1e-6 mean Gaussian KL',
       'sampling':'stochastic posterior during adaptation, posterior mean for evaluation and downstream cache',
       'gradient_clip':1.0,'train_encoder_and_decoder':True,'amp':'bfloat16','checkpoint_activations':True,
       'source_vae_sha256':sha(WEIGHTS),'source_cache_index_sha256':sha(CACHE/'index.json'),
       'data':idx['patients'],'crop_count':4,'grid':'96^3, native 1mm, RAS',
       'input_and_target':'same single MRI sequence; no cross-sequence prediction and no label supervision',
       'normalization':'same full-volume P0/P99.5 as preparation-v2-ras; no clipping',
       'checkpoint_rule':'fixed final update128; no best-development checkpoint selection',
       'max_training_wall_seconds_per_invocation':1800,'save_every_updates':16,
       'evaluation':'all 8 discovery patients, 4 fixed input-selected crops, all four sequences; patient-equal aggregation',
       'acceptance_rule':{'mean_brain_relative_improvement_min':0.05,'mean_lesion_relative_improvement_min':0.05,
                          'max_per_modality_brain_or_lesion_relative_regression':0.05,'mean_boundary_must_not_worsen':True,
                          'scope':'engineering gate for codec pilot, not proof of clinical validity or downstream benefit'},
       'nonlearning_control':'Original VAE with same patch percentile normalization as its documented crop preprocessing, invert output affine scaling; same 1mm/RAS grid',
       'scope':'one-seed bounded adaptation pilot; old source weights immutable, locked retrospective patients untouched'}
    if (OUT/'protocol.json').exists():assert read('protocol.json')==p,'Protocol mismatch'
    else:save('protocol.json',p)
    return p,idx

def model(path=WEIGHTS,train=False):
    sys.dont_write_bytecode=True;sys.path.insert(0,'D:/PROJECT/diffusion')
    from bfmed.data.mu_adapter import FrozenVAE
    vae=FrozenVAE(str(path),'cuda').net
    vae.use_checkpoint=train
    vae.train(train)
    for p in vae.parameters():p.requires_grad_(train)
    return vae

def prepare():
    p,idx=protocol();start=time.perf_counter();rows=[]
    for role,pids in p['data'].items():
        (OUT/'images'/role).mkdir(parents=True,exist_ok=True)
        for pid in pids:
            if time.perf_counter()-start>900:raise TimeoutError('Image preparation bound')
            originals=[r for r in idx['files'] if r['patient']==pid and r['role']==role]
            assert len(originals)==4
            output=[OUT/'images'/role/(Path(r['path']).stem+'.npy') for r in originals]
            if not all(x.exists() for x in output):
                metadata=json.loads((CACHE/originals[0]['path']).with_suffix('.json').read_text())
                arrays=[]
                # Intentionally do not open the fifth source file (segmentation label).
                for rel in metadata['source_files'][:4]:
                    path=BASE/rel;assert sha(path)==metadata['source_sha256'][rel]
                    ni=nib.as_closest_canonical(nib.load(path))
                    assert nib.aff2axcodes(ni.affine)==('R','A','S') and np.allclose(ni.header.get_zooms()[:3],1)
                    x,_=normalize_volume(np.asarray(ni.dataobj,dtype=np.float32));arrays.append(x)
                images=np.stack(arrays)
                for source,dest in zip(originals,output):
                    meta=json.loads((CACHE/source['path']).with_suffix('.json').read_text())
                    sl=tuple(slice(j,j+96) for j in meta['start'])
                    crop=images[(slice(None),)+sl].astype(np.float16)
                    with np.load(CACHE/source['path']) as prior:np.testing.assert_array_equal(crop[3],prior['flair'])
                    tmp=dest.with_suffix('.tmp')
                    with tmp.open('wb') as f:np.save(f,crop,allow_pickle=False)
                    tmp.replace(dest)
            for source,dest in zip(originals,output):
                a=np.load(dest,mmap_mode='r');assert a.shape==(4,96,96,96) and np.isfinite(a).all()
                rows.append({'path':str(dest.relative_to(OUT)),'sha256':sha(dest),'role':role,'patient':pid,'reference':source['path']})
            if len(rows)%32==0:print(json.dumps({'prepared_patients':len(rows)//4,'seconds':round(time.perf_counter()-start,1)}),flush=True)
            save('preparation_progress.json',{'patients':len(rows)//4,'total':72,'seconds':time.perf_counter()-start})
    save('image_index.json',{'files':rows,'protocol_sha256':sha(OUT/'protocol.json'),'seconds':time.perf_counter()-start})
    print('IMAGE_PREPARATION_COMPLETE',flush=True)

def loss_fn(net,x):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        mu,sigma=net.encode(x)
        z=mu+sigma*torch.randn_like(sigma)
        rec=net.decode(z)
    xf=x.float();rf=rec.float();fg=xf!=0;bg=~fg;diff=(rf-xf).abs()
    foreground=diff[fg].mean() if fg.any() else diff.mean()*0
    background=diff[bg].mean() if bg.any() else diff.mean()*0
    edge=sum((torch.diff(rf,dim=a)-torch.diff(xf,dim=a)).abs().mean() for a in (2,3,4))/3
    kl=.5*(mu.float().square()+sigma.float().square()-2*torch.log(sigma.float().clamp_min(1e-8))-1).mean()
    loss=foreground+.1*background+.1*edge+1e-6*kl
    return loss,{'foreground':float(foreground.detach()),'background':float(background.detach()),'gradient':float(edge.detach()),'kl':float(kl.detach())}

def preflight():
    p,idx=protocol();torch.manual_seed(p['seed']);net=model(train=True)
    ref=CACHE/next(r['path'] for r in idx['files'] if r['role']=='train')
    with np.load(ref) as a:x=torch.from_numpy(a['flair'].astype(np.float32))[None,None].cuda()
    opt=torch.optim.Adam(net.parameters(),lr=p['learning_rate']);torch.cuda.reset_peak_memory_stats()
    times=[]
    for i in range(3):
        torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad(set_to_none=True)
        loss,parts=loss_fn(net,x);assert torch.isfinite(loss);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1);assert torch.isfinite(norm);opt.step()
        torch.cuda.synchronize();times.append(time.perf_counter()-start)
    save('training_preflight.json',{'passed':True,'disposable_updates':3,'model_weights_saved':False,
       'parameters':sum(q.numel() for q in net.parameters()),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
       'last_two_microstep_seconds':times[1:],'estimated_128_balanced_updates_seconds':sum(times[1:])/2*4*128,
       'last_loss_components':parts,'device':torch.cuda.get_device_name()})
    print(json.dumps(read('training_preflight.json')),flush=True)

def train():
    p,_=protocol();idx=read('image_index.json');assert idx['protocol_sha256']==sha(OUT/'protocol.json')
    rows=[r for r in idx['files'] if r['role']=='train'];assert len(rows)==256
    for r in rows:assert sha(OUT/r['path'])==r['sha256']
    torch.manual_seed(p['seed']);net=model(train=True);opt=torch.optim.Adam(net.parameters(),lr=p['learning_rate'])
    # Each block of64 updates exposes all64 patients once; crops and modality order are deterministic.
    rng=np.random.default_rng(p['seed']);by_pid={pid:[r for r in rows if r['patient']==pid] for pid in p['data']['train']}
    schedule=[]
    for epoch in range(2):
        for pid in rng.permutation(p['data']['train']):schedule.append(by_pid[pid][int(rng.integers(4))]['path'])
    save('training_schedule.json',{'paths':schedule,'seed':p['seed'],'modalities_each_update':MODS})
    start_step=0;history=[];checkpoint=OUT/'resume.pt'
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True);assert ck['protocol_sha256']==sha(OUT/'protocol.json')
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start_step=ck['step'];history=ck['history']
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    if (OUT/'adapted_vae.pt').exists():raise FileExistsError('Adaptation already complete; do not overwrite')
    start=time.perf_counter()
    for i in range(start_step,p['updates']):
        x=np.load(OUT/schedule[i]).astype(np.float32);opt.zero_grad(set_to_none=True);record={}
        for m in range(4):
            image=torch.from_numpy(x[m:m+1,None]).cuda()
            loss,parts=loss_fn(net,image)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite VAE loss')
            (loss/4).backward();record[MODS[m]]={'loss':float(loss.detach()),**parts}
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),p['gradient_clip'])
        if not torch.isfinite(gn):raise FloatingPointError('Nonfinite VAE gradient')
        opt.step();torch.cuda.synchronize();history.append({'update':i+1,'terms':record,'gradient_norm':float(gn)})
        elapsed=time.perf_counter()-start
        stopped=elapsed>p['max_training_wall_seconds_per_invocation']
        if (i+1)%p['save_every_updates']==0 or i+1==p['updates'] or stopped:
            tmp=checkpoint.with_suffix('.tmp');torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),
              'step':i+1,'history':history,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
              'protocol_sha256':sha(OUT/'protocol.json')},tmp);tmp.replace(checkpoint)
            save('training_progress.json',{'status':'paused_at_bound' if stopped else ('complete' if i+1==p['updates'] else 'running'),
              'updates':i+1,'total':p['updates'],'invocation_seconds':elapsed,
              'estimated_remaining_seconds':elapsed/max(i+1-start_step,1)*(p['updates']-i-1)})
            print(json.dumps(read('training_progress.json')),flush=True)
        if stopped and i+1<p['updates']:return
    torch.save(net.state_dict(),OUT/'adapted_vae.pt');save('training_log.json',history)
    save('weights.json',{'source_sha256':sha(WEIGHTS),'adapted_sha256':sha(OUT/'adapted_vae.pt'),'updates':p['updates'],
                         'train_patients':64,'sequence_exposures':{m:p['updates'] for m in MODS},'seed':p['seed']})
    print('VAE_ADAPTATION_COMPLETE',flush=True)

def roi_metrics(pred,x,label):
    error=np.abs(pred-x);brain=x!=0;lesion=label>0;normal=brain&~lesion;rim=lesion&~binary_erosion(lesion)
    def metric(mask):return float(error[mask].mean()) if mask.any() else None
    out={k:metric(v) for k,v in [('brain',brain),('lesion',lesion),('normal',normal),('boundary',rim)]}
    grads=[np.abs(np.diff(pred,axis=a)-np.diff(x,axis=a)).mean() for a in range(3)]
    out['gradient']=float(np.mean(grads));out['per_class']={str(c):metric(label==c) for c in range(1,5)}
    return out

@torch.no_grad()
def evaluate(variant):
    p,_=protocol();rows=[r for r in read('image_index.json')['files'] if r['role']=='discovery']
    assert len(rows)==32
    path=OUT/'adapted_vae.pt' if variant=='adapted' else WEIGHTS
    net=model(path);results=[];started=time.perf_counter();visual=[]
    for i,r in enumerate(rows):
        data=np.load(OUT/r['path']).astype(np.float32)
        with np.load(CACHE/r['reference']) as ref:label=ref['label']
        for m,mod in enumerate(MODS):
            x=data[m];scale=1.;offset=0.
            if variant=='patch_normalized':
                offset,high=np.percentile(x,[0,99.5]);scale=max(float(high-offset),1e-6)
            image=torch.from_numpy(((x-offset)/scale).astype(np.float32))[None,None].cuda()
            mu,_=net.encode(image);pred=net.decode(mu)[0,0].float().cpu().numpy()*scale+offset
            assert np.isfinite(pred).all()
            results.append({'patient':r['patient'],'patch':Path(r['path']).stem,'modality':mod,**roi_metrics(pred,x,label),
                            'latent_rms':float(mu.float().square().mean().sqrt()),'latent_spatial_std':float(mu.float().std(dim=(2,3,4)).mean())})
            if i in (0,16):
                k=int(np.argmax((label>0).sum((0,1))))
                visual.append({'patient':r['patient'],'modality':mod,'input':x[:,:,k],'prediction':pred[:,:,k],'label':label[:,:,k]})
        if (i+1)%8==0:print(json.dumps({'variant':variant,'patches':i+1,'total':32,'seconds':round(time.perf_counter()-started,1)}),flush=True)
    save(f'evaluation_{variant}.json',{'rows':results,'weights_sha256':sha(path),'seconds':time.perf_counter()-started,
      'scope':'32 fixed development patches from8 patients; mean-code decoding, FP32, no clipping',
      'variant':variant,'not_independent_confirmation':True})
    np.savez_compressed(OUT/f'visual_{variant}.npz',inputs=np.stack([v['input'] for v in visual]),
       predictions=np.stack([v['prediction'] for v in visual]),labels=np.stack([v['label'] for v in visual]))

if __name__=='__main__':
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','preflight','train','evaluate']);parser.add_argument('--variant',choices=['original','patch_normalized','adapted'],default='original')
    args=parser.parse_args();OUT.mkdir(exist_ok=True)
    if args.action=='evaluate':evaluate(args.variant)
    else:globals()[args.action]()
