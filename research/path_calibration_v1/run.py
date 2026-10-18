"""Fixed full-volume decoded-loss adaptation, three controls, frozen base."""
import sys, os, time, json, hashlib, gc, random, signal, fcntl, traceback
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from scipy.ndimage import binary_erosion, binary_dilation
P=Path(__file__).resolve().parent; B=P.parent
sys.path.insert(0,str(B/'joint_working_v1'))
import joint_model as jm
from residual_model import prepare
from adapters import install, uninstall, set_mode
r=jm.r
START=time.time(); STOP=False

def stop(*_):
    global STOP
    STOP=True

def check():
    if STOP or time.time()-START>42600:
        raise InterruptedError('Bound reached; resume verified successful checkpoint')

def status(phase, **kw):
    r.save(P/'status.json',dict(status=phase,pid=os.getpid(),seconds=time.time()-START,**kw))

def digest(m):
    h=hashlib.sha256()
    for n,v in sorted(m.state_dict().items()):
        h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def tensor_sha(x):
    return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()

def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def save_checkpoint(f,q,immutable=False):
    if immutable and f.exists():
        assert r.sha(f)==r.read(f.with_suffix('.sha256.json'))['sha256']
        return
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix('.tmp');torch.save(q,tmp);tmp.replace(f)
    r.save(f.with_suffix('.sha256.json'),dict(sha256=r.sha(f),step=q['step'],protocol_sha256=PH))

def load_checkpoint(f):
    receipt=r.read(f.with_suffix('.sha256.json'))
    assert r.sha(f)==receipt['sha256'] and receipt['protocol_sha256']==PH
    q=torch.load(f,map_location='cpu',weights_only=False)
    assert q['protocol_sha256']==PH and not q.get('not_resumable')
    return q

@lru_cache(maxsize=4)
def data(pid):
    assert pid in PROTO['train'] or pid in PROTO['dev']
    return r.load_case(ROWS[pid],True)

@torch.no_grad()
def context(m,pid):
    f=P/'contexts'/(pid+'.pt');f.parent.mkdir(exist_ok=True)
    if f.exists():
        meta=r.read(f.with_suffix('.json'))
        assert meta['protocol_sha256']==PH and meta['cache_sha256']==ROWS[pid]['sha256']
        assert meta['sha256']==r.sha(f)
        q=torch.load(f,map_location='cpu',weights_only=True)
    else:
        a=data(pid);known=torch.from_numpy(r.normalize_known(a['latent'][:3],STATS)).cuda()
        base,cond=prepare(m,m.base_head,known)
        q={'base':base.cpu(),'condition':cond.cpu()}
        tmp=f.with_suffix('.tmp');torch.save(q,tmp);tmp.replace(f)
        r.save(f.with_suffix('.json'),dict(protocol_sha256=PH,cache_sha256=ROWS[pid]['sha256'],sha256=r.sha(f),input='latent[:3] only'))
    return q['base'].cuda(),q['condition'].cuda()

def predict(m,base,cond,training=False):
    m.correction.train(training)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        delta=m.correction(torch.zeros_like(base),torch.zeros(1,device='cuda'),base,cond)
    return base+delta.float()

def decode_grad(vae,z):
    q=checkpoint(vae.post_quant_conv,z,use_reentrant=False)
    for block in vae.decoder.blocks:
        q=checkpoint(block,q,use_reentrant=False)
    return q

def decoded_vjp(vae,z,a,exact=False):
    mu=torch.tensor(STATS['mean'][3],device='cuda').reshape(1,8,1,1,1)
    sd=torch.tensor(STATS['std'][3],device='cuda').reshape(1,8,1,1,1)
    ref=None
    if exact:
        with torch.no_grad():ref=vae.decode(z*sd+mu)[...,:155].cpu()
        gc.collect();torch.cuda.empty_cache()
    leaf=z.detach().clone().requires_grad_(True)
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        pred=decode_grad(vae,leaf*sd+mu)[...,:155]
    if ref is not None:
        assert torch.equal(pred.detach().cpu(),ref),'Checkpoint decoder forward mismatch'
        del ref
    truth=torch.from_numpy(a['flair']).cuda()
    masks=[a['observed_brain_mask'].astype(bool),a['label']>0,
           (a['label']>0)&~binary_erosion(a['label']>0)]
    error=(pred[0,0]-truth).abs()
    terms=[error[torch.from_numpy(mask).cuda()].mean() if mask.any() else error.sum()*0 for mask in masks]
    loss=sum(terms)/3
    gz=torch.autograd.grad(loss,leaf)[0]
    assert torch.isfinite(loss) and torch.isfinite(gz).all() and gz.norm()>0
    rec=dict(loss=float(loss),brain_mae=float(terms[0]),lesion_mae=float(terms[1]),boundary_mae=float(terms[2]),latent_gradient_l2=float(gz.norm()))
    del loss,terms,error,pred,leaf,truth
    gc.collect();torch.cuda.empty_cache()
    return gz,rec

def update(m,vae,controls,opt,base,cond,a,exact=False):
    t=time.time();torch.cuda.reset_peak_memory_stats();opt.zero_grad(set_to_none=True)
    with torch.no_grad():z=predict(m,base,cond)
    gz,rec=decoded_vjp(vae,z,a,exact)
    out=predict(m,base,cond,True)
    assert torch.equal(out.detach(),z),'Staged recomputation mismatch'
    out.backward(gz)
    gn=torch.nn.utils.clip_grad_norm_(controls.parameters(),PROTO['clip'])
    assert torch.isfinite(gn) and gn>0
    assert all(v.grad is None or torch.isfinite(v.grad).all() for v in controls.parameters())
    assert all(v.grad is None for v in m.parameters())
    assert all(v.grad is None for v in vae.parameters())
    opt.step();torch.cuda.synchronize()
    assert all(torch.isfinite(v).all() for v in controls.parameters())
    rec.update(gradient_norm=float(gn),seconds=time.time()-t,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    del z,gz,out;gc.collect();torch.cuda.empty_cache()
    return rec

@torch.no_grad()
def seg_hash(m,pid):
    a=data(pid);x=torch.from_numpy(r.normalize_known(a['latent'][:3],STATS)).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x,'seg')[...,:155]
    return tensor_sha(out),r.segscore(out.argmax(1)[0].byte().cpu().numpy(),a['label'])

def preflight(m,vae):
    before={'model':digest(m),'vae':digest(vae)};records=[]
    for j,pid in enumerate(PROTO['engineering_train']):
        base,cond=context(m,pid);uninstall(m.correction.core.blocks)
        with torch.no_grad():ref=predict(m,base,cond)
        sh,_=seg_hash(m,pid)
        for arm in PROTO['arms']:
            check();controls=install(m.correction.core.blocks,arm).cuda()
            with torch.no_grad():z=predict(m,base,cond)
            assert torch.equal(ref,z),'Zero initialization is not exact'
            opt=torch.optim.AdamW(controls.parameters(),lr=PROTO['lr'],weight_decay=PROTO['weight_decay'])
            rec=update(m,vae,controls,opt,base,cond,data(pid),exact=(j==0 and arm=='generic'))
            set_mode(controls,'disabled')
            with torch.no_grad():z=predict(m,base,cond)
            assert torch.equal(ref,z),'Disable replay failed'
            assert seg_hash(m,pid)[0]==sh
            rec.update(patient=pid,arm=arm,parameters=sum(v.numel() for v in controls.parameters()),
                       zero_exact=True,disable_exact=True,segmentation_exact=True,throwaway_updates=1)
            records.append(rec);r.save(P/'preflight_partial.json',records)
            status('preflight',completed=len(records),total=9,last=rec)
            del controls,opt,z;gc.collect();torch.cuda.empty_cache()
        del base,cond,ref
    uninstall(m.correction.core.blocks)
    after={'model':digest(m),'vae':digest(vae)};assert before==after
    secs=[v['seconds'] for v in records]
    estimate=float(np.median(secs)*PROTO['steps']*3/3600)
    r.save(P/'preflight_result.json',dict(passed=True,records=records,before=before,after=after,
          median_update_seconds=float(np.median(secs)),training_hours_estimate=estimate,
          all_updates_discarded=True,protocol_sha256=PH))
    status('preflight_complete',estimated_training_hours=estimate)

def train(m,vae,arm):
    dest=P/arm;dest.mkdir(exist_ok=True);controls=install(m.correction.core.blocks,arm,PROTO['seed']).cuda()
    opt=torch.optim.AdamW(controls.parameters(),lr=PROTO['lr'],weight_decay=PROTO['weight_decay'])
    latest=dest/'latest.pt';done=0;records=[]
    random.seed(PROTO['seed']);np.random.seed(PROTO['seed']);torch.manual_seed(PROTO['seed'])
    if latest.exists():
        q=load_checkpoint(latest);assert q['arm']==arm
        controls.load_state_dict(q['adapters']);opt.load_state_dict(q['optimizer']);r.restore_rng(q)
        done=q['step'];records=q['records'];del q
    def state():
        return dict(arm=arm,step=done,adapters=controls.state_dict(),optimizer=opt.state_dict(),rng=rng(),records=records,
                    protocol_sha256=PH,patient_order=PROTO['patient_order'],source_checkpoint=PROTO['checkpoint'])
    if done==0:
        save_checkpoint(dest/'checkpoint_0.pt',state(),True);save_checkpoint(latest,state())
    try:
        for k in range(done,PROTO['steps']):
            check();pid=PROTO['patient_order'][k];assert ROWS[pid]['role']=='train'
            base,cond=context(m,pid)
            rec=update(m,vae,controls,opt,base,cond,data(pid));done=k+1
            rec.update(step=done,patient=pid);records.append(rec)
            if done%25==0 or done in PROTO['anchors']:
                save_checkpoint(latest,state())
                if done in PROTO['anchors']:save_checkpoint(dest/f'checkpoint_{done}.pt',state(),True)
            status('training',arm=arm,step=done,total=PROTO['steps'],last=rec)
            print(json.dumps(dict(arm=arm,step=done,loss=rec['loss'],seconds=rec['seconds'])),flush=True)
            del base,cond
        assert [q['patient'] for q in records]==PROTO['patient_order']
        r.save(dest/'complete.json',dict(step=done,checkpoint_sha256=r.sha(dest/f'checkpoint_{done}.pt'),protocol_sha256=PH))
    except BaseException as e:
        r.save(dest/'failure.json',dict(error=repr(e),last_completed_in_memory=done,resume='latest verified successful checkpoint only'))
        raise
    del controls,opt;gc.collect();torch.cuda.empty_cache()

def score(pred,a):
    truth=a['flair'];brain=a['observed_brain_mask'].astype(bool);lesion=a['label']>0
    masks=dict(brain=brain,lesion=lesion,boundary=lesion&~binary_erosion(lesion),normal=brain&~binary_dilation(lesion,iterations=2))
    err=pred-truth;bias=float(err[brain].mean());out={'brain_bias':bias}
    for name,mask in masks.items():
        out[name+'_mae']=float(np.abs(err[mask]).mean()) if mask.any() else None
        out[name+'_demeaned_mae']=float(np.abs(err[mask]-bias).mean()) if mask.any() else None
    ring=binary_dilation(lesion)&~binary_erosion(lesion)&brain
    n=0;total=0.
    for axis in range(3):
        sl=[slice(None)]*3;sr=sl.copy();sl[axis]=slice(None,-1);sr[axis]=slice(1,None)
        valid=ring[tuple(sl)]|ring[tuple(sr)]
        d=np.abs(np.diff(pred,axis=axis)-np.diff(truth,axis=axis))[valid]
        n+=d.size;total+=float(d.sum(dtype=np.float64))
    out['boundary_gradient_mae']=total/n if n else None
    return out

@torch.no_grad()
def evaluate(m,vae,arm):
    dest=P/'evaluation'/arm;dest.mkdir(parents=True,exist_ok=True)
    controls=None
    if arm=='original':uninstall(m.correction.core.blocks)
    else:
        controls=install(m.correction.core.blocks,arm).cuda()
        controls.load_state_dict(load_checkpoint(P/arm/f"checkpoint_{PROTO['steps']}.pt")['adapters'])
    for pid in PROTO['dev']:
        check();f=dest/(pid+'.json')
        if f.exists():
            old=r.read(f);assert old['protocol_sha256']==PH
            assert old['predictions_sha256']==r.sha(dest/(pid+'.npz'))
            continue
        a=data(pid);base,cond=context(m,pid)
        sh,ss=seg_hash(m,pid)
        if arm!='original':assert sh==r.read(P/'evaluation/original'/(pid+'.json'))['seg_hash']
        modes=['normal']
        if arm=='state' and pid in PROTO['mechanism_dev']:modes+=['disabled','spatial_mean','spatial_roll']
        variants={};latents={};pics={};maps={};plane=int((a['label']>0).sum((0,1)).argmax())
        for mode in modes:
            if controls is not None:
                set_mode(controls,mode)
                for ctl in controls:ctl.trace=[] if pid in PROTO['visual_patients'] and mode=='normal' else None
            z=predict(m,base,cond)
            if arm=='state' and mode=='disabled':
                assert tensor_sha(z)==r.read(P/'evaluation/original'/(pid+'.json'))['variants']['normal']['latent_sha256']
            pred=r.decode_flair(vae,z,STATS)[0,0].numpy()
            variants[mode]=dict(metrics=score(pred,a),latent_sha256=tensor_sha(z))
            latents[mode]=z.cpu().numpy()
            if pid in PROTO['visual_patients']:
                pics[mode]=pred[:,:,plane]
                if controls is not None and mode=='normal':
                    for i,ctl in enumerate(controls):
                        assert len(ctl.trace)==1
                        for key,value in ctl.trace[0].items():maps[f'layer{i}_{key}']=value.reshape(30,30,20)
            del z,pred;gc.collect();torch.cuda.empty_cache()
        if arm=='original':
            rec=r.decode_flair(vae,torch.from_numpy(r.normalize_target(a['latent'][3],STATS)),STATS)[0,0].numpy()
            variants['vae_reference']=dict(metrics=score(rec,a))
            if pid in PROTO['visual_patients']:pics['vae_reference']=rec[:,:,plane]
        np.savez_compressed(dest/(pid+'.npz'),**latents)
        if pics:
            np.savez_compressed(dest/(pid+'_slices.npz'),truth=a['flair'][:,:,plane],label=a['label'][:,:,plane],**pics)
        if maps:np.savez_compressed(dest/(pid+'_maps.npz'),**maps)
        r.save(f,dict(patient=pid,role='exposed_development',arm=arm,protocol_sha256=PH,
                    seg_hash=sh,seg=ss,variants=variants,predictions_sha256=r.sha(dest/(pid+'.npz'))))
        status('evaluating',arm=arm,patient=pid)
        del base,cond
    if controls is not None:
        for ctl in controls:ctl.trace=None
    del controls;gc.collect();torch.cuda.empty_cache()

def summarize():
    arms=['original']+PROTO['arms'];rows={arm:{pid:r.read(P/'evaluation'/arm/(pid+'.json')) for pid in PROTO['dev']} for arm in arms}
    results={}
    groups={'all40':PROTO['dev'],'prior12':PROTO['mechanism_dev'],'other28':[pid for pid in PROTO['dev'] if pid not in PROTO['mechanism_dev']]}
    for group,ids in groups.items():
        contrasts={}
        for ref in ['original','generic','condition']:
            bymetric={}
            for metric in ['lesion_mae','boundary_mae','normal_mae','brain_mae','brain_bias','lesion_demeaned_mae','boundary_gradient_mae']:
                ds=[rows['state'][pid]['variants']['normal']['metrics'][metric]-rows[ref][pid]['variants']['normal']['metrics'][metric] for pid in ids if rows['state'][pid]['variants']['normal']['metrics'][metric] is not None]
                v=np.asarray(ds);rr=np.random.default_rng(101)
                boots=v[rr.integers(0,len(v),size=(10000,len(v)))].mean(1)
                bymetric[metric]=dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),lower_is_better_count=int((v<0).sum()),paired_bootstrap95=np.quantile(boots,[.025,.975]).tolist())
            contrasts['state_minus_'+ref]=bymetric
        results[group]=contrasts
    full=results['all40'];checks={'lesion_all_three':all(full['state_minus_'+ref]['lesion_mae']['mean']<0 for ref in ['original','generic','condition']),
        'boundary_no_worse':full['state_minus_original']['boundary_mae']['mean']<=0,
        'normal_tolerance':full['state_minus_original']['normal_mae']['mean']<=.001}
    r.save(P/'summary.json',dict(contrasts=results,development_signal_checks=checks,development_signal=all(checks.values()),
          scope='Single seed, exposed dev, fixed500-update adaptation. No independent confirmation; no clinical margin; no claim of shared semantic circuit.',protocol_sha256=PH))

def main():
    global PROTO,PH,ROWS,STATS
    lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    PROTO=r.read(P/'protocol.json');PH=r.sha(P/'protocol.json')
    for n,h in r.read(P/'manifest.json').items():assert r.sha(P/n)==h,n
    for n,h in PROTO['dependencies'].items():assert r.sha(B/n)==h,n
    parent,_,ROWS,STATS=r.setup();torch.cuda.set_per_process_memory_fraction(.97)
    assert set(PROTO['train'])==set(parent['training_patients']) and set(PROTO['dev'])==set(parent['final_dev'])
    assert all(ROWS[pid]['role']=='train' for pid in PROTO['train'])
    assert all(ROWS[pid]['role']=='discovery' for pid in PROTO['dev'])
    import shutil
    mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemTotal:','MemAvailable:'))}
    assert mem['MemAvailable']>48*2**30 and shutil.disk_usage(P).free>16*2**30
    r.save(P/'resources.json',dict(ram=mem,disk_free=shutil.disk_usage(P).free,gpu=torch.cuda.get_device_name(),memory_fraction=.97))
    status('loading')
    m=jm.JointModel(jm.initial_model(r.read(B/'spatial_synthesis_v1r2/protocol.json'))).eval().requires_grad_(False)
    cp=B/PROTO['checkpoint']['path'];assert r.sha(cp)==PROTO['checkpoint']['sha256']
    q=torch.load(cp,map_location='cpu',weights_only=False);m.load_state_dict(q['model']);del q;m.cuda()
    vae=r.vae_model();before={'model':digest(m),'vae':digest(vae)}
    if '--preflight' in sys.argv:
        preflight(m,vae);return
    pf=r.read(P/'preflight_result.json');assert pf['passed'] and pf['protocol_sha256']==PH and pf['after']==before
    assert pf['training_hours_estimate']<10,'Training exceeds fixed time bound; do not silently reduce budget'
    r.save(P/'preflight_binding.json',dict(sha256=r.sha(P/'preflight_result.json'),protocol_sha256=PH))
    for arm in PROTO['arms']:train(m,vae,arm)
    for arm in ['original']+PROTO['arms']:evaluate(m,vae,arm)
    after={'model':digest(m),'vae':digest(vae)};assert before==after
    r.save(P/'integrity.json',dict(before=before,after=after,locked_access=False,protocol_sha256=PH,
          final_adapter_checkpoints={arm:r.sha(P/arm/f"checkpoint_{PROTO['steps']}.pt") for arm in PROTO['arms']}))
    summarize();status('complete',next='Collect, independently audit, and review fixed comparisons. No automatic extension.')

if __name__=='__main__':
    try:main()
    except BaseException as e:
        r.save(P/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),time=time.time()))
        status('stopped' if isinstance(e,InterruptedError) else 'failed',error=repr(e));raise
