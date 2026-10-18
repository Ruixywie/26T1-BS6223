"""One gate, clean reset, one formal adaptation; bounded and restartable."""
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
import sys,time,json,gc,random,fcntl,signal,traceback,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;B=P.parent;BASE=B/'brainfm_matched_v1'
sys.path.insert(1,str(BASE))
import numpy as np
import torch
from model import BrainFM,read_model_tensors,sha,WEIGHT_SHA
from data import Cases
import runtime_v2 as rt
from metrics import segmentation_metrics,score
START=time.monotonic();STOP=False;STEP=0;PHASE='initializing';PROTO=None;CHECKPOINT=None
def stop(*_):
    global STOP
    STOP=True
def status(s,**kw):rt.save(P/'status.json',dict(status=s,phase=PHASE,pid=os.getpid(),step=STEP,elapsed_seconds=time.monotonic()-START,unix_time=time.time(),**kw))
def check():
    if STOP or time.monotonic()-START>PROTO['wall_seconds']-300:raise InterruptedError('Bounded wall time reached; retain complete-update checkpoint')
def setup_seed():
    torch.manual_seed(101);np.random.seed(101);random.seed(101)
def fresh():
    setup_seed();m=BrainFM().cuda();m.activation_checkpointing=True
    source=read_model_tensors(BASE/'brainfm_pretrained.pth');receipt=m.initialize(source);del source
    assert all(v.requires_grad for v in m.parameters());opt=rt.optimizer(m)
    return m,opt,receipt
def checkpoint(m,opt,path,order,phase):
    global CHECKPOINT
    if path.name!='latest.pt':assert not path.exists(),str(path)
    checkdata=dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=rt.rng(),step=STEP,task_steps=dict(seg=STEP,gen=STEP),phase=phase,patient_order=order,protocol_sha256=sha(P/'protocol.json'),manifest_sha256=sha(P/'manifest.json'),weight_sha256=WEIGHT_SHA,noise_rule='none; deterministic image prediction',elapsed_seconds=time.monotonic()-START)
    tmp=path.with_suffix('.tmp');torch.save(checkdata,tmp);tmp.replace(path)
    rec=dict(sha256=sha(path),bytes=path.stat().st_size,step=STEP,phase=phase,protocol_sha256=sha(P/'protocol.json'))
    rt.save(path.with_suffix('.sha256.json'),rec);CHECKPOINT=dict(path=str(path),**rec)
@torch.no_grad()
def evaluate(m,cases,ids,dest,archives=False):
    m.eval();rows=[]
    for pid in ids:
        check();f=dest/(pid+'.json')
        if f.exists():
            row=rt.read(f);assert row['protocol_sha256']==sha(P/'protocol.json') and row['step']==STEP
            if archives:assert sha(f.with_suffix('.npz'))==row['archive_sha256']
            rows.append(row);continue
        torch.cuda.empty_cache();x,aff=cases.observed(pid)
        xt=torch.from_numpy(np.pad(x,[(0,0),(0,0),(0,0),(0,5)])[None]).cuda()
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic()
        with torch.autocast('cuda',dtype=torch.bfloat16):z,g=m(xt)
        torch.cuda.synchronize();elapsed=time.monotonic()-t
        assert torch.isfinite(z).all() and torch.isfinite(g).all()
        pred=z[...,:155].argmax(1)[0].byte().cpu().numpy();image=g[0,0,...,:155].float().cpu().numpy()
        peak=torch.cuda.max_memory_allocated()/2**30;del z,g,xt
        truth,y=cases.targets(pid,aff);a=dict(flair=truth,label=y,observed_brain_mask=x[0]!=0)
        classes=segmentation_metrics(pred,y);pos=[c['positive_dice'] for c in classes.values() if c['target_present']]
        row=dict(patient=pid,role=cases.rows[pid]['role'],step=STEP,phase=PHASE,protocol_sha256=sha(P/'protocol.json'),seg=dict(positive_dice=float(np.mean(pos)) if pos else None,predicted_foreground_voxels=int((pred>0).sum()),classes=classes),gen=score(image,a),raw_t2_reference=score(x[2],a),both_tasks_seconds=elapsed,peak_allocated_gib=peak)
        f.parent.mkdir(parents=True,exist_ok=True)
        if archives:
            np.savez_compressed(f.with_suffix('.npz'),seg=pred,flair=image);row['archive_sha256']=sha(f.with_suffix('.npz'))
        rt.save(f,row);rows.append(row);status('evaluating',completed=len(rows),total=len(ids))
        del x,truth,y,a,pred,image;gc.collect();torch.cuda.empty_cache()
    m.train();return rows
def gate(cases):
    global PHASE,STEP
    PHASE='preflight';STEP=0;dest=P/'preflight';dest.mkdir(exist_ok=True)
    # An interrupted scientific gate is not silently rerun.
    if (dest/'started.json').exists():raise RuntimeError('Existing incomplete preflight: inspect retained state; no automatic rerun')
    rt.save(dest/'started.json',dict(time=time.time(),max_steps=PROTO['preflight_steps']))
    m,opt,init=fresh();rt.save(dest/'initialization.json',init)
    before=evaluate(m,cases,PROTO['monitor_train'],dest/'eval_0')
    cache={pid:rt.prepare(cases,pid) for pid in PROTO['monitor_train']}
    records=[]
    with (dest/'losses.jsonl').open('x',buffering=1) as log:
        for i in range(PROTO['preflight_steps']):
            check();pid=PROTO['monitor_train'][i%2];t=time.monotonic();rec=rt.update(m,opt,cache[pid]);STEP=i+1
            rec.update(step=STEP,patient=pid);records.append(rec);log.write(json.dumps(rec)+'\n')
            if STEP%10==0:status('preflight_two_patient_fit',max_steps=PROTO['preflight_steps'],last=rec)
    checkpoint(m,opt,dest/'diagnostic_300.pt',PROTO['monitor_train']*150,'preflight_only_discarded')
    after=evaluate(m,cases,PROTO['monitor_train'],dest/'eval_300',archives=True)
    mu=after[0];all_dice=[r['seg']['classes'][str(k)]['positive_dice'] for r in after for k in range(1,5) if r['seg']['classes'][str(k)]['target_present']]
    checks=dict(ET_on_MU=mu['seg']['classes']['1']['positive_dice']>=.10,NETC_on_MU=mu['seg']['classes']['2']['positive_dice']>=.10,mean_present_dice=float(np.mean(all_dice))>=.30,gen_mean_improves=bool(np.mean([r['gen']['lesion_mae'] for r in after])<np.mean([r['gen']['lesion_mae'] for r in before])))
    rate=float(np.median([r['seconds'] for r in records[-20:]]));estimate=PROTO['formal_steps']*(rate+2.)*1.2+3600
    checks['time_feasible']=estimate+time.monotonic()-START<PROTO['wall_seconds']-300
    result=dict(passed=all(checks.values()),checks=checks,initial=before,final=after,updates=STEP,all_updates_discarded_for_formal=True,seconds=time.monotonic()-START,steady_update_seconds=rate,formal_forecast_seconds=estimate,protocol_sha256=sha(P/'protocol.json'),manifest_sha256=sha(P/'manifest.json'))
    rt.save(P/'preflight_result.json',result);del cache,m,opt;gc.collect();torch.cuda.empty_cache()
    if not result['passed']:status('gate_failed',result=checks,next='No formal training or tuning automatically started');return False
    return True
def main():
    global PROTO,PHASE,STEP
    lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    PROTO=rt.read(P/'protocol.json');manifest=rt.read(P/'manifest.json')
    for n,h in manifest['local'].items():assert sha(P/n)==h,n
    for n,h in manifest['dependencies'].items():assert sha(BASE/n)==h,n
    assert sha(BASE/'brainfm_pretrained.pth')==WEIGHT_SHA
    assert not (P/'final_results.json').exists(),'Already complete; no duplicate training'
    assert shutil.disk_usage(P).free>35*2**30 if not (P/'formal/latest.pt').exists() else shutil.disk_usage(P).free>8*2**30
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.9)
    cpu=rt.cpu_contracts();rt.save(P/'cpu_contracts.json',cpu)
    cases=Cases(B);assert sha(cases.manifest_path)==PROTO['input_manifest_sha256'] and cases.train==PROTO['train'] and cases.dev==PROTO['dev']
    assert all(pid in cases.train for pid in PROTO['monitor_train'])
    if not (P/'preflight_result.json').exists():
        if not gate(cases):return
    else:
        g=rt.read(P/'preflight_result.json');assert g['passed'] and g['protocol_sha256']==sha(P/'protocol.json') and g['manifest_sha256']==sha(P/'manifest.json')
    PHASE='formal';STEP=0;dest=P/'formal';dest.mkdir(exist_ok=True)
    generator=np.random.default_rng(101);order=[]
    for _ in range(PROTO['epochs']):order.extend(generator.permutation(cases.train).tolist())
    assert len(order)==PROTO['formal_steps']
    m,opt,init=fresh();rt.save(P/'formal_initialization.json',init)
    candidates=[]
    for f in [dest/'latest.pt']+list(dest.glob('checkpoint_*.pt')):
        if f.exists() and f.with_suffix('.sha256.json').exists():
            rec=rt.read(f.with_suffix('.sha256.json'));assert rec['protocol_sha256']==sha(P/'protocol.json');candidates.append((rec['step'],f,rec))
    if candidates:
        _,f,rec=max(candidates,key=lambda x:x[0]);assert sha(f)==rec['sha256']
        q=torch.load(f,map_location='cpu',weights_only=False);assert q['phase']=='formal' and q['patient_order']==order and q['manifest_sha256']==sha(P/'manifest.json')
        m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);STEP=q['step'];rt.restore_rng(q['rng']);del q
    else:
        # Fingerprints prove formal starts from a fresh initialization, not preflight.
        selected={k:__import__('hashlib').sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in m.state_dict().items() if k.startswith('head.')}
        rt.save(P/'formal_reset_receipt.json',dict(source='official pretrained only; fresh five-class head and AdamW',official_sha256=WEIGHT_SHA,head_tensor_hashes=selected,optimizer_empty=len(opt.state)==0,preflight_updates_transferred=0))
        checkpoint(m,opt,dest/'checkpoint_0.pt',order,'formal')
    anchors=set(PROTO['anchors'])
    with (dest/'losses.jsonl').open('a',buffering=1) as log:
        for i in range(STEP,PROTO['formal_steps']):
            check();pid=order[i];assert pid in cases.train
            t=time.monotonic();a=rt.prepare(cases,pid);io=time.monotonic()-t
            factor=rt.schedule(opt,i,PROTO['formal_steps']);rec=rt.update(m,opt,a);del a;STEP=i+1
            rec.update(step=STEP,patient=pid,read_seconds=io,lr_factor=factor,learning_rates=[g['lr'] for g in opt.param_groups],task_steps=dict(seg=STEP,gen=STEP));log.write(json.dumps(rec)+'\n')
            if STEP in anchors:checkpoint(m,opt,dest/f'checkpoint_{STEP}.pt',order,'formal')
            if STEP%250==0 or STEP in anchors or STOP:checkpoint(m,opt,dest/'latest.pt',order,'formal')
            if STEP<=5 or STEP%10==0:status('formal_training',total_steps=PROTO['formal_steps'],epoch=(STEP-1)//425+1,last=rec)
            if STEP in PROTO['monitor_steps']:
                rows=evaluate(m,cases,PROTO['monitor_train'],dest/f'train_eval_{STEP}')
                if STEP==2000 and all(r['seg']['predicted_foreground_voxels']==0 for r in rows):raise RuntimeError('All fixed training monitors remain all background at step2000')
            gc.collect()
    rows=evaluate(m,cases,cases.dev,dest/f'eval_{STEP}',archives=True)
    rt.save(P/'final_results.json',dict(status='complete',patients=rows,steps_per_task=STEP,epochs=PROTO['epochs'],scope='40 exposed development patients; no sealed access; fixed endpoint, not best-checkpoint selection',protocol_sha256=sha(P/'protocol.json'),manifest_sha256=sha(P/'manifest.json'),elapsed_seconds=time.monotonic()-START))
    status('complete',development_patients=len(rows),next='Collect and compare fixed systems; no automatic additional training')
if __name__=='__main__':
    try:main()
    except BaseException as e:
        rt.save(P/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),phase=PHASE,last_complete_step=STEP,last_verified_checkpoint=CHECKPOINT,resume='Only SHA-verified complete-update formal checkpoints; no automatic restart or tuning'))
        status('stopped' if isinstance(e,InterruptedError) else 'failed',error=repr(e));raise
