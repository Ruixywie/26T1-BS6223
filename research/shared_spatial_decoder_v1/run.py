"""Bounded, matched decoder comparison on a frozen full-volume MRI encoder."""
import sys, os, time, json, gc, random, signal, fcntl, traceback, importlib.util
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent; B=P.parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
sys.path.insert(0,str(B/'path_calibration_v1'))
cal=module('calibration_runtime',B/'path_calibration_v1/run.py')
dec=module('shared_decoder_model',P/'model.py')
r=cal.r
START=time.time();STOP=False
def stop(*_):
    global STOP;STOP=True
def check():
    if STOP or time.time()-START>PROTO['bound_seconds']-180:raise InterruptedError('Bound reached; recover verified latest')
def status(phase,**kw):r.save(P/'status.json',dict(status=phase,pid=os.getpid(),seconds=time.time()-START,protocol_sha256=PH,**kw))
def data(pid):
    assert pid in PROTO['train'] or pid in PROTO['dev']
    return r.load_case(ROWS[pid],True)
@torch.no_grad()
def encode(encoder,a):
    x=torch.from_numpy(r.normalize_known(a['latent'][:3],STATS)).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):mem=encoder(x)
    return tuple(t.detach() for t in mem)
def forward(m,mem,task,mode='normal',features=False):
    with torch.autocast('cuda',dtype=torch.bfloat16):return m(mem,task,mode,features)
def save(f,q,immutable=False):
    if immutable and f.exists():
        old=load(f);assert old['step']==q['step'] and old['arm']==q['arm'];return
    f.parent.mkdir(exist_ok=True,parents=True);tmp=f.with_suffix('.tmp');torch.save(q,tmp);tmp.replace(f)
    r.save(f.with_suffix('.sha256.json'),dict(sha256=r.sha(f),step=q['step'],protocol_sha256=PH))
def load(f):
    receipt=r.read(f.with_suffix('.sha256.json'));assert receipt['protocol_sha256']==PH and r.sha(f)==receipt['sha256']
    q=torch.load(f,map_location='cpu',weights_only=False);assert q['protocol_sha256']==PH and not q.get('not_resumable');return q
def update(m,vae,opt,mem,a,task,exact=False):
    t=time.time();torch.cuda.reset_peak_memory_stats();opt.zero_grad(set_to_none=True);m.train()
    if task=='gen':
        with torch.no_grad():z=forward(m,mem,task).float()
        gz,rec=cal.decoded_vjp(vae,z,a,exact)
        out=forward(m,mem,task).float();assert torch.equal(out.detach(),z)
        out.backward(gz);del z,gz,out
    else:
        y=torch.from_numpy(a['label'].astype(np.int64)[None]).cuda()
        with torch.autograd.graph.save_on_cpu(pin_memory=True):out=forward(m,mem,task);loss=r.full_seg_loss(out,y)
        assert torch.isfinite(loss);loss.backward();rec={'loss':float(loss.detach())};del out,loss,y
    active=list(m.core(task).parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in active)
    inactive=m.gen_head if task=='seg' else m.seg_head
    assert all(p.grad is None for p in inactive.parameters())
    if m.arm=='separate':assert all(p.grad is None for p in m.core('gen' if task=='seg' else 'seg').parameters())
    component={n:float(sum(v.grad.detach().float().square().sum() for v in block.parameters()).sqrt())
               for n,block in m.core(task).named_children()}
    assert all(v>0 and np.isfinite(v) for v in component.values())
    gn=torch.nn.utils.clip_grad_norm_(m.parameters(),PROTO['clip']);assert torch.isfinite(gn) and gn>0
    opt.step();torch.cuda.synchronize()
    assert all(torch.isfinite(v).all() for v in m.parameters())
    rec.update(gradient_norm=float(gn),component_gradient_l2=component,seconds=time.time()-t,
               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();return rec

def preflight(encoder,vae):
    before={'encoder':cal.digest(encoder),'vae':cal.digest(vae)};records=[]
    for pid in PROTO['engineering_train']:
        a=data(pid);mem=encode(encoder,a)
        refs={}
        for arm in PROTO['arms']:
            m=dec.TaskDecoder(arm,PROTO['seed']).cuda().eval()
            with torch.no_grad():
                for task in ('seg','gen'):
                    out=forward(m,mem,task);h=cal.tensor_sha(out)
                    if arm=='separate':refs[task]=h
                    else:assert refs[task]==h,'Initial arm output mismatch'
                    del out
            # Reset for each task: all preflight updates are discarded.
            for task in ('seg','gen'):
                m=dec.TaskDecoder(arm,PROTO['seed']).cuda()
                opt=torch.optim.AdamW(m.parameters(),lr=PROTO['lr'],weight_decay=PROTO['weight_decay'])
                rec=update(m,vae,opt,mem,a,task,exact=(pid==PROTO['engineering_train'][0] and arm=='shared' and task=='gen'))
                rec.update(arm=arm,task=task,patient=pid,parameters=sum(v.numel() for v in m.parameters()))
                records.append(rec);r.save(P/'preflight_partial.json',records);status('preflight',completed=len(records),total=8,last=rec)
                del m,opt;gc.collect();torch.cuda.empty_cache()
        del a,mem
    after={'encoder':cal.digest(encoder),'vae':cal.digest(vae)};assert before==after
    assert all(p.grad is None for p in encoder.parameters()) and all(p.grad is None for p in vae.parameters())
    medians={task:float(np.median([v['seconds'] for v in records if v['task']==task])) for task in ('seg','gen')}
    # Encoder measured separately because update() receives frozen memories.
    t=time.time();a=data(PROTO['engineering_train'][0]);mem=encode(encoder,a);torch.cuda.synchronize();encsec=time.time()-t;del a,mem
    estimate=1.25*len(PROTO['arms'])*PROTO['steps_per_task']*(sum(medians.values())+2*encsec)/3600
    passed=estimate<PROTO['max_estimated_training_hours']
    r.save(P/'preflight_result.json',dict(passed=passed,matched_initial_outputs=True,records=records,before=before,after=after,
        median_seconds=medians,load_encode_seconds=encsec,training_hours_estimate_with25pct_margin=estimate,
        all_updates_discarded=True,protocol_sha256=PH))
    status('preflight_complete' if passed else 'preflight_budget_blocked',estimated_training_hours=estimate)

@torch.no_grad()
def evaluate(m,encoder,vae,arm,step,ids,mechanism=False):
    m.eval();dest=P/arm/(f'eval_{step}'+('_mechanism' if mechanism else ''));dest.mkdir(parents=True,exist_ok=True)
    for pid in ids:
        check();f=dest/(pid+'.json')
        if f.exists():
            old=r.read(f);assert old['protocol_sha256']==PH
            assert old['predictions_sha256']==r.sha(dest/(pid+'.npz'));continue
        a=data(pid);mem=encode(encoder,a);modes=['normal']
        if mechanism and pid in PROTO['mechanism_dev']:modes+=['roll','energy_noise']
        variants={};arrays={};plane=int((a['label']>0).sum((0,1)).argmax())
        for mode in modes:
            out=forward(m,mem,'seg',mode);sh=cal.tensor_sha(out)
            seg=out[...,:155].argmax(1)[0].byte().cpu().numpy();del out
            z=forward(m,mem,'gen',mode).float();zh=cal.tensor_sha(z)
            pred=r.decode_flair(vae,z,STATS)[0,0].numpy()
            variants[mode]={'seg':r.segscore(seg,a['label']),'gen':cal.score(pred,a),'seg_logits_sha256':sh,'latent_sha256':zh}
            arrays[mode+'_latent']=z.cpu().numpy();arrays[mode+'_seg']=seg
            if pid in PROTO['visual_patients']:
                arrays[mode+'_pred_slice']=pred[:,:,plane];arrays[mode+'_label_slice']=a['label'][:,:,plane];arrays['truth_slice']=a['flair'][:,:,plane]
            del z,pred,seg
        if len(modes)>1:
            out=forward(m,mem,'seg');z=forward(m,mem,'gen').float()
            assert cal.tensor_sha(out)==variants['normal']['seg_logits_sha256'] and cal.tensor_sha(z)==variants['normal']['latent_sha256']
            del out,z
        if mechanism and pid in PROTO['visual_patients']:
            features={}
            for task in ('seg','gen'):
                out,fs=forward(m,mem,task,features=True)
                for scale,value in zip(('coarse','mid','fine'),fs):features[task+'_'+scale]=value.float().cpu().half()
                del out,fs
            torch.save(features,dest/(pid+'_features.pt'))
        np.savez_compressed(dest/(pid+'.npz'),**arrays)
        r.save(f,dict(patient=pid,role=ROWS[pid]['role'],arm=arm,global_step=step,task_steps=step//2,
                      protocol_sha256=PH,variants=variants,replay_exact=len(modes)>1,
                      predictions_sha256=r.sha(dest/(pid+'.npz')),
                      feature_sha256=r.sha(dest/(pid+'_features.pt')) if (dest/(pid+'_features.pt')).exists() else None))
        status('evaluating',arm=arm,step=step,patient=pid)
        del a,mem,arrays;gc.collect();torch.cuda.empty_cache()

def train(encoder,vae,arm):
    dest=P/arm;dest.mkdir(exist_ok=True);m=dec.TaskDecoder(arm,PROTO['seed']).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=PROTO['lr'],weight_decay=PROTO['weight_decay'])
    latest=dest/'latest.pt';done=0;records=[]
    random.seed(PROTO['seed']);np.random.seed(PROTO['seed']);torch.manual_seed(PROTO['seed'])
    if latest.exists():
        q=load(latest);assert q['arm']==arm;m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);r.restore_rng(q)
        done=q['step'];records=q['records'];del q
    def state():return dict(arm=arm,step=done,task_steps={'seg':(done+1)//2,'gen':done//2},model=m.state_dict(),optimizer=opt.state_dict(),
        rng=cal.rng(),records=records,patient_order=PROTO['patient_order'],protocol_sha256=PH,source=PROTO['checkpoint'])
    if done==0:save(dest/'checkpoint_0.pt',state(),True);save(latest,state())
    for k in range(done,2*PROTO['steps_per_task']):
        check();task='seg' if k%2==0 else 'gen';pid=PROTO['patient_order'][task][k//2];assert ROWS[pid]['role']=='train'
        a=data(pid);mem=encode(encoder,a);rec=update(m,vae,opt,mem,a,task);done=k+1
        rec.update(step=done,task=task,task_step=k//2+1,patient=pid);records.append(rec)
        del a,mem
        anchor=done%2==0 and done//2 in PROTO['anchors']
        if done%100==0 or anchor:
            save(latest,state())
            if anchor:save(dest/f'checkpoint_{done}.pt',state(),True)
        if done%10==0:status('training',arm=arm,step=done,total=2*PROTO['steps_per_task'],last=rec)
        if done%100==0:print(json.dumps({'arm':arm,'step':done,'last':rec}),flush=True)
        if done%2==0 and done//2 in PROTO['early_eval_anchors']:
            saved=cal.rng()
            try:evaluate(m,encoder,vae,arm,done,PROTO['engineering_train']+PROTO['early_dev'])
            finally:r.restore_rng({'rng':saved})
    # Final mechanism configurations use a separate directory from early normal-only evaluation.
    evaluate(m,encoder,vae,arm,done,PROTO['dev'],False)
    evaluate(m,encoder,vae,arm,done,PROTO['mechanism_dev'],True)
    for task in ('seg','gen'):assert [v['patient'] for v in records if v['task']==task]==PROTO['patient_order'][task]
    receipts={}
    for n in PROTO['anchors']:
        f=dest/f'checkpoint_{2*n}.pt';q=load(f)
        assert q['step']==2*n and q['task_steps']=={'seg':n,'gen':n}
        assert set(q['rng'])=={'python','numpy','cpu','cuda'}
        receipts[str(2*n)]=r.sha(f);del q
    r.save(dest/'complete.json',dict(task_steps=PROTO['steps_per_task'],checkpoints=receipts,protocol_sha256=PH))
    del m,opt;gc.collect();torch.cuda.empty_cache()

def summarize():
    rows={arm:{pid:r.read(P/arm/f"eval_{2*PROTO['steps_per_task']}"/(pid+'.json'))['variants']['normal'] for pid in PROTO['dev']} for arm in PROTO['arms']}
    result={}
    for task,metric in [('seg','positive_dice')]+[('gen',s) for s in ('lesion_mae','brain_mae','boundary_mae','normal_mae','lesion_demeaned_mae','boundary_gradient_mae')]:
        ids=[pid for pid in PROTO['dev'] if all(rows[arm][pid][task][metric] is not None for arm in PROTO['arms'])]
        x=np.array([rows['shared'][pid][task][metric]-rows['separate'][pid][task][metric] for pid in ids]);g=np.random.default_rng(101)
        boots=x[g.integers(0,len(x),(10000,len(x)))].mean(1)
        result[task+'_'+metric]=dict(n=len(ids),means={arm:float(np.mean([rows[arm][pid][task][metric] for pid in ids])) for arm in PROTO['arms']},
            shared_minus_separate=float(x.mean()),paired_bootstrap95=np.quantile(boots,[.025,.975]).tolist(),
            shared_better_count=int(((x>0) if task=='seg' else (x<0)).sum()))
    r.save(P/'summary.json',dict(contrasts=result,protocol_sha256=PH,
        scope='One seed; exposed development; frozen warm encoder with new decoders; architecture/parameter tying and optimizer-state sharing comparison, not independent confirmation.'))

def main():
    global PROTO,PH,ROWS,STATS
    lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    PROTO=r.read(P/'protocol.json');PH=r.sha(P/'protocol.json')
    for n,h in r.read(P/'manifest.json').items():assert r.sha(P/n)==h,n
    for n,h in PROTO['dependencies'].items():assert r.sha(B/n)==h,n
    parent,_,ROWS,STATS=r.setup();cal.STATS=STATS;torch.cuda.set_per_process_memory_fraction(.97)
    assert set(PROTO['train'])==set(parent['training_patients']) and set(PROTO['dev'])==set(parent['final_dev'])
    assert not set(PROTO['train'])&set(PROTO['dev'])
    import shutil
    mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemTotal:','MemAvailable:'))}
    assert mem['MemAvailable']>48*2**30 and shutil.disk_usage(P).free>12*2**30
    r.save(P/'resources.json',dict(ram=mem,disk_free=shutil.disk_usage(P).free,gpu=torch.cuda.get_device_name()))
    status('loading');cp=B/PROTO['checkpoint']['path'];assert r.sha(cp)==PROTO['checkpoint']['sha256']
    q=torch.load(cp,map_location='cpu',weights_only=False)
    from spatial_model import ObservationEncoder
    encoder=ObservationEncoder();encoder.load_state_dict({n.removeprefix('encoder.'):v for n,v in q['model'].items() if n.startswith('encoder.')})
    del q;encoder.eval().requires_grad_(False).cuda();vae=r.vae_model()
    before={'encoder':cal.digest(encoder),'vae':cal.digest(vae)}
    if '--preflight' in sys.argv:preflight(encoder,vae);return
    pf=r.read(P/'preflight_result.json');assert pf['passed'] and pf['protocol_sha256']==PH and pf['after']==before
    r.save(P/'preflight_binding.json',dict(sha256=r.sha(P/'preflight_result.json'),protocol_sha256=PH))
    for arm in PROTO['arms']:train(encoder,vae,arm)
    assert before=={'encoder':cal.digest(encoder),'vae':cal.digest(vae)}
    r.save(P/'integrity.json',dict(frozen_states_unchanged=before,locked_access=False,protocol_sha256=PH))
    summarize();status('complete',next='Collect and review matched fixed-budget results. No automatic extension.')

if __name__=='__main__':
    try:main()
    except BaseException as e:
        r.save(P/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),time=time.time()))
        status('stopped' if isinstance(e,InterruptedError) else 'failed',error=repr(e));raise
