"""Eight finite supervised-readout arms; all source encoders and VAE frozen."""
import os,sys,time,gc,json,random,signal,fcntl,shutil
from pathlib import Path
import numpy as np
from reuse_model import torch,F,r,B,load_encoder,fresh_head,features,loss_for,digest
P=Path(__file__).resolve().parent;START=time.time();STOP=False;LIMIT=14100
from reuse_eval import evaluate

def rng():return {'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def stop(*_):
    global STOP
    STOP=True
def check():
    if STOP or time.time()-START>LIMIT:raise InterruptedError('Four-hour stage budget/stop; resume only verified checkpoints after review')
def status(**kw):r.save(P/'status.json',{'pid':os.getpid(),'seconds':time.time()-START,**kw})

def save_ckpt(path,q,immutable=False):
    if immutable and path.exists():
        receipt=r.read(path.with_suffix('.sha256.json'));assert r.sha(path)==receipt['sha256']
        assert receipt['protocol_sha256']==r.sha(P/'protocol.json') and receipt['step']==q['step'];return
    tmp=path.with_suffix('.tmp');torch.save(q,tmp);tmp.replace(path)
    r.save(path.with_suffix('.sha256.json'),{'sha256':r.sha(path),'step':q['step'],'source':q['source'],'task':q['task'],'protocol_sha256':r.sha(P/'protocol.json')})

def audit_sources(p):
    hashes={};nparams={}
    for name,source in p['sources'].items():
        check();e=load_encoder(source);hashes[name]=digest(e);nparams[name]=sum(v.numel() for v in e.parameters());del e
    for key,want in [('gen_matches_original','gen'),('joint0_matches_gen','gen')]:
        e=load_encoder(p['source_audit'][key]);assert digest(e)==hashes[want],key;del e
    assert len(set(hashes.values()))==4,'Expected distinct encoder states'
    return {'encoder_digests':hashes,'encoder_parameters':nparams,'gen_same_as_original_synthesis_10000':True,
        'joint0_same_as_gen':True,'scope':'Source task provenance plus bitwise equality; unequal training histories retained.'}

def preflight(p,rows,stats,bank):
    result={};initial_hash={};all_times={'seg':[],'gen':[]}
    for source in p['source_order']:
        e=load_encoder(p['sources'][source]).cuda();before=digest(e)
        for task in p['task_order']:
            check();h=fresh_head(task,p).cuda().train();hd=digest(h)
            if task in initial_hash:assert hd==initial_hash[task]
            else:initial_hash[task]=hd
            a=bank[p['early_train'][0]];times=[];torch.cuda.reset_peak_memory_stats()
            for j in range(5):
                check();h.zero_grad(set_to_none=True);torch.cuda.synchronize();t0=time.time()
                x=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda();ff=features(e,x)
                with torch.autocast('cuda',dtype=torch.bfloat16):out=h(ff);loss=loss_for(task,out,a,stats)
                assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(h.parameters(),p['clip'])
                assert torch.isfinite(gn) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in h.parameters())
                assert all(v.grad is None for v in e.parameters())
                torch.cuda.synchronize();dt=time.time()-t0
                if j:times.append(dt)
                del x,ff,out,loss
            assert digest(h)==hd and digest(e)==before
            all_times[task].extend(times);result[source+'_'+task]={'steady_forward_backward_seconds':times,'peak_gib':torch.cuda.max_memory_allocated()/2**30,'initial_head_digest':hd,'head_parameters':sum(v.numel() for v in h.parameters()),'encoder_unchanged':True,'encoder_no_grad':True,'optimizer_updates':0}
            del h;gc.collect();torch.cuda.empty_cache()
        del e;gc.collect();torch.cuda.empty_cache()
    estimate=sum(max(all_times[t])*p['steps_per_arm']*4 for t in p['task_order'])*p['projection_margin']+p['evaluation_reserve_seconds']+time.time()-START
    result={'status':'passed' if estimate<LIMIT else 'blocked_projected_budget','arms':result,'initial_head_digests':initial_hash,
        'projected_total_seconds_upper_estimate':estimate,'projection':'maximum warm forward/backward across source arms ×16000 ×1.2, plus2400s evaluation/cache allowance and elapsed; optimizer/I/O approximated by margin','budget_seconds':p['budget_seconds']}
    r.save(P/'preflight.json',result)
    if estimate>=LIMIT:raise RuntimeError('Projected runtime exceeds frozen budget; no readout updates started')
    return result

def train_arm(source,task,p,parent,rows,stats,bank,pf):
    dest=P/'arms'/(source+'_'+task);dest.mkdir(parents=True,exist_ok=True)
    order=parent['schedule']['patient_order'][task][:p['steps_per_arm']]
    if (dest/'complete.json').exists():
        q=r.read(dest/'complete.json');assert q['protocol_sha256']==r.sha(P/'protocol.json')
        assert r.sha(dest/'checkpoint_2000.pt')==q['final_sha256'];return
    check();e=load_encoder(p['sources'][source]).cuda();ed=digest(e)
    h=fresh_head(task,p).cuda();assert digest(h)==pf['initial_head_digests'][task]
    random.seed(p['seed']);np.random.seed(p['seed']);torch.manual_seed(p['seed'])
    opt=torch.optim.AdamW(h.parameters(),lr=p['lr'][task],weight_decay=p['weight_decay'])
    done=0;records=[];latest=dest/'latest.pt'
    candidates=[latest]+list(dest.glob('checkpoint_*.pt'));valid=[]
    for f in candidates:
        if f.exists() and f.with_suffix('.sha256.json').exists():
            rr=r.read(f.with_suffix('.sha256.json'))
            if r.sha(f)==rr['sha256']:valid.append((rr['step'],f))
    if valid:
        _,f=max(valid,key=lambda q:q[0]);q=torch.load(f,map_location='cpu',weights_only=False)
        assert q['protocol_sha256']==r.sha(P/'protocol.json') and q['source']==source and q['task']==task
        assert q['encoder_digest']==ed and q['patient_order']==order
        h.load_state_dict(q['head']);opt.load_state_dict(q['optimizer']);r.restore_rng(q)
        done=q['step'];records=q['records'];del q
    def state():return {'head':h.state_dict(),'optimizer':opt.state_dict(),'rng':rng(),'step':done,'source':source,'task':task,
        'encoder_digest':ed,'source_checkpoint':p['sources'][source],'head_initial_digest':pf['initial_head_digests'][task],
        'protocol_sha256':r.sha(P/'protocol.json'),'patient_order':order,'records':records}
    def evaluation(k):
        saved=rng()
        try:
            status(status='evaluating',source=source,task=task,step=k)
            evaluate(e,h,source,task,k,p,rows,stats,check)
        finally:r.restore_rng({'rng':saved})
        assert digest(e)==ed and all(v.grad is None for v in e.parameters())
        h.train();e.eval()
    if done==0:
        save_ckpt(dest/'checkpoint_0.pt',state(),True);save_ckpt(latest,state())
    if done in p['anchors']:evaluation(done)
    h.train();e.eval();torch.cuda.reset_peak_memory_stats()
    for j in range(done,p['steps_per_arm']):
        if STOP or time.time()-START>LIMIT:
            save_ckpt(latest,state());check()
        pid=order[j];assert rows[pid]['role']=='train';a=bank[pid];t0=time.time()
        x=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda();ff=features(e,x)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):out=h(ff);loss=loss_for(task,out,a,stats)
        assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(h.parameters(),p['clip'])
        assert torch.isfinite(gn) and all(v.grad is None for v in e.parameters())
        opt.step();torch.cuda.synchronize();done=j+1
        records.append({'step':done,'patient':pid,'loss':float(loss.detach()),'gradient_norm':float(gn),'seconds':time.time()-t0})
        del x,ff,out,loss
        anchor=done in p['anchors']
        if done%p['latest_every']==0 or anchor:
            assert digest(e)==ed
            save_ckpt(latest,state())
            if anchor:save_ckpt(dest/f'checkpoint_{done}.pt',state(),True)
        if done%25==0:
            status(status='training',source=source,task=task,step=done,total=2000,last=records[-1],peak_gib=torch.cuda.max_memory_allocated()/2**30)
            print(json.dumps({'source':source,'task':task,'step':done,'loss':records[-1]['loss']}),flush=True)
        if anchor:evaluation(done)
    assert done==2000 and [v['patient'] for v in records]==order and digest(e)==ed
    receipts={}
    for k in p['anchors']:
        f=dest/f'checkpoint_{k}.pt';rr=r.read(f.with_suffix('.sha256.json'));assert r.sha(f)==rr['sha256']
        q=torch.load(f,map_location='cpu',weights_only=False)
        assert q['step']==k and q['encoder_digest']==ed and q['head_initial_digest']==pf['initial_head_digests'][task]
        assert [v['patient'] for v in q['records']]==order[:k] and set(q['rng'])=={'python','numpy','cpu','cuda'}
        assert all(torch.isfinite(v).all() for v in q['head'].values())
        if k:assert q['optimizer']['state']
        receipts[str(k)]=rr['sha256'];del q
    r.save(dest/'complete.json',{'status':'complete','protocol_sha256':r.sha(P/'protocol.json'),'steps':done,'source':source,'task':task,
        'encoder_unchanged':True,'encoder_digest':ed,'final_sha256':receipts['2000'],'checkpoints':receipts})
    del e,h,opt,records;gc.collect();torch.cuda.empty_cache()

def main():
    global LIMIT
    lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    p=r.read(P/'protocol.json');LIMIT=p['internal_stop_seconds']
    # Prior runtime counts toward the same budget if a separately authorized recovery is used.
    if (P/'runtime_used.json').exists():LIMIT-=r.read(P/'runtime_used.json')['seconds']
    for n,h in r.read(P/'manifest.json').items():assert r.sha(P/n)==h,n
    for n,h in p['dependencies'].items():assert r.sha(B/n)==h,n
    parent,_,rows,stats=r.setup()
    assert len(parent['training_patients'])==425 and set(p['final_dev'])==set(parent['final_dev'])
    assert len(p['final_dev'])==40 and len(p['probe_dev'])==12 and set(p['probe_dev'])<=set(p['final_dev'])
    assert all(rows[x]['role']=='train' for x in p['early_train']) and all(rows[x]['role']=='discovery' for x in p['final_dev'])
    for task in p['task_order']:
        order=parent['schedule']['patient_order'][task][:2000]
        assert len(order)==2000 and set(order)==set(parent['training_patients'])
    mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
    assert mem['MemAvailable']>p['ram_min_gib']*2**30 and shutil.disk_usage(P).free>p['disk_min_gib']*2**30
    r.save(P/'resources.json',{'ram':mem,'disk_free_bytes':shutil.disk_usage(P).free,'gpu':torch.cuda.get_device_name()})
    status(status='auditing_sources');r.save(P/'source_audit.json',audit_sources(p))
    status(status='loading_training_cache');bank={}
    for pid in parent['training_patients']:
        check();bank[pid]=r.load_case(rows[pid])
    r.save(P/'cache_memory.json',{'patients':len(bank),'bytes':sum(v.nbytes for a in bank.values() for v in a.values()),'roles':['train']})
    status(status='preflight');saved=rng();pf=preflight(p,rows,stats,bank);r.restore_rng({'rng':saved})
    for source in p['source_order']:
        for task in p['task_order']:train_arm(source,task,p,parent,rows,stats,bank,pf)
    del bank;gc.collect()
    import analyze
    analyze.make(P,p)
    r.save(P/'integrity.json',{'protocol_sha256':r.sha(P/'protocol.json'),'arms':8,'updates_per_arm':2000,
        'outputs':{str(f.relative_to(P)):r.sha(f) for f in (P/'results').iterdir() if f.is_file()},
        'metadata':{str(f.relative_to(P)):r.sha(f) for f in (P/'arms').rglob('*.json')},
        'locked_access':False,'seconds':time.time()-START})
    status(status='complete',arms=8,updates=16000,next='Collect transfer matrix and fixed candidate probe. No automatic seeds, architecture or locked evaluation.')

if __name__=='__main__':
    prior=r.read(P/'runtime_used.json')['seconds'] if (P/'runtime_used.json').exists() else 0
    try:main()
    except BaseException as e:
        r.save(P/'failure.json',{'error':repr(e),'last_status':r.read(P/'status.json') if (P/'status.json').exists() else None,'resume':'Prior verified complete-update checkpoint only; failed in-flight state not resumable'})
        status(status='failed',error=repr(e));raise
    finally:r.save(P/'runtime_used.json',{'seconds':prior+time.time()-START})
