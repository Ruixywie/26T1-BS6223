import os,time,random,gc,signal,fcntl,shutil,copy
import numpy as np
from joint_model import *
from analysis_tools import evaluate,traces,gradient_pair,gradients,summarize
from residual_model import prepare,predict
STOP=False
def stop(*_):
    global STOP;STOP=True
def rng():return {'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def save_ckpt(f,q,immutable=False):
    if immutable and f.exists():assert r.sha(f)==r.read(f.with_suffix('.sha256.json'))['sha256'];return
    tmp=f.with_suffix('.tmp');torch.save(q,tmp);tmp.replace(f);r.save(f.with_suffix('.sha256.json'),{'sha256':r.sha(f),'step':q['step'],'protocol_sha256':r.sha(P/'protocol.json')})

def engineering(m,original,gen,seg,rows,stats,p):
    a=r.load_case(rows[p['early_train'][0]]);x=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda();m.cuda().eval();original.cuda().eval()
    basehead=SpatialLatentDecoder().cuda();basehead.load_state_dict(gen['base_head']);basehead.eval();head=ResidualHead(original).cuda();head.load_state_dict(gen['residual_head']);head.eval()
    with torch.inference_mode():
        base,cond=prepare(original,basehead,x);ref,_,_=predict(head,base,cond,'deterministic',101)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=m(x,'gen')
        error=float((ref-z).abs().max());assert error==0
        # Verify grafted decoder with its source E in a throwaway model, not the training model.
        replay=copy.deepcopy(m).eval();replay.encoder.load_state_dict({n.removeprefix('encoder.'):v for n,v in seg['model'].items() if n.startswith('encoder.')})
        source=SpatialModel().cuda().eval();source.load_state_dict(seg['model'])
        with torch.autocast('cuda',dtype=torch.bfloat16):a1=replay(x,'seg');a2=source(x,'seg')
        segerr=float((a1-a2).abs().max());assert segerr==0
    del basehead,head,replay,source,a1,a2,base,cond,z,ref;original.cpu();gc.collect();torch.cuda.empty_cache()
    checks={}
    for task in ['seg','gen']:
        m.train();m.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();t0=time.time()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=m(x,task)
            loss=r.full_seg_loss(out,torch.from_numpy(a['label'].astype(np.int64)[None]).cuda()) if task=='seg' else F.mse_loss(out.float(),torch.from_numpy(r.normalize_target(a['latent'][3],stats)).cuda())
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(loss) and torch.isfinite(gn)
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in m.parameters())
        shared=float(sum(v.grad.abs().sum() for v in m.encoder.parameters() if v.grad is not None));assert shared>0
        inactive=[n for n,v in m.named_parameters() if not n.startswith('encoder.') and ((task=='seg' and n.startswith(('base_head.','correction.','gen_condition.'))) or (task=='gen' and not n.startswith(('base_head.','correction.','gen_condition.')))) and v.grad is not None];assert not inactive,inactive
        peak=torch.cuda.max_memory_allocated()/2**30;assert peak<26
        checks[task]={'loss':float(loss.detach()),'encoder_gradient_l1':shared,'peak_gib':peak,'forward_backward_seconds':time.time()-t0,'inactive_branch_no_grad':True}
        del out,loss
    m.zero_grad(set_to_none=True);del x;gc.collect();torch.cuda.empty_cache()
    return {'passed':True,'optimizer_updates':0,'synthesis_replay_max_abs':error,'seg_source_encoder_replay_max_abs':segerr,'formal_shared_encoder':'generation trained E, NOT segmentation source E','tasks':checks}

def main():
    lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    p=r.read(P/'protocol.json')
    for n,h in r.read(P/'manifest.json').items():assert r.sha(P/n)==h,n
    assert r.sha(P/'PLAN.txt')==p['plan_sha256']
    for n,h in p['dependency_hashes'].items():assert r.sha(B/n)==h,n
    parent,plan,rows,stats=r.setup();assert len(parent['training_patients'])==425 and set(p['final_dev'])==set(parent['final_dev'])
    for pid in parent['training_patients']:assert rows[pid]['role']=='train'
    for task in ['seg','gen']:assert len(parent['schedule']['patient_order'][task])>=p['steps_per_task']
    mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))};disk=shutil.disk_usage(P)
    assert mem['MemAvailable']>16*2**30 and disk.free>12*2**30
    r.save(P/'resources.json',{'ram_bytes':mem,'disk_free_bytes':disk.free,'gpu':torch.cuda.get_device_name()})
    r.save(P/'training_status.json',{'status':'engineering','pid':os.getpid(),'time':time.time()})
    m,original,gen,seg=initialize(p)
    if not (P/'latest.pt').exists():r.save(P/'engineering.json',engineering(m,original,gen,seg,rows,stats,p))
    del original,gen,seg;gc.collect();torch.cuda.empty_cache();m.cuda().train()
    random.seed(p['seed']);np.random.seed(p['seed']);torch.manual_seed(p['seed'])
    opt=torch.optim.AdamW(m.parameters(),lr=p['lr'],weight_decay=p['weight_decay']);done=0;records=[];latest=P/'latest.pt'
    if latest.exists():
        assert r.sha(latest)==r.read(latest.with_suffix('.sha256.json'))['sha256'];q=torch.load(latest,map_location='cpu',weights_only=False);assert not q.get('not_resumable') and q['protocol_sha256']==r.sha(P/'protocol.json')
        m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);r.restore_rng(q);done=q['step'];records=q['records'];del q
    def state():return {'model':m.state_dict(),'optimizer':opt.state_dict(),'step':done,'task_steps':{'seg':(done+1)//2,'gen':done//2},'rng':rng(),'protocol':p,'protocol_sha256':r.sha(P/'protocol.json'),'parent_protocol_sha256':r.sha(B/'formal_full_volume_v1/protocol.json'),'patient_order':{t:parent['schedule']['patient_order'][t][:p['steps_per_task']] for t in ['seg','gen']},'records':records}
    if done==0:save_ckpt(P/'checkpoint_0.pt',state(),True);save_ckpt(latest,state())
    r.save(P/'training_status.json',{'status':'loading_train_cache','pid':os.getpid(),'step':done})
    bank={pid:r.load_case(rows[pid]) for pid in parent['training_patients']}
    r.save(P/'cache_memory.json',{'train_patients':len(bank),'bytes':sum(v.nbytes for a in bank.values() for v in a.values()),'roles':['train'],'inputs_used':'latent[:3];target label or latent[3] only in losses'})
    def diagnostic(k):
        saved=rng()
        try:
            if k//2 in p['eval_anchors']:
                r.save(P/'training_status.json',{'status':'evaluating','step':k,'pid':os.getpid()});evaluate(m,k,rows,stats,p)
            traces(m,k,rows,stats,p)
            if k//2 in p['gradient_pair_anchors']:gradient_pair(m,k,bank[p['early_train'][0]],stats,p)
        finally:r.restore_rng({'rng':saved})
    if done%2==0 and done//2 in p['anchors']:diagnostic(done)
    start=time.time()
    try:
        for k in range(done,p['total_updates']):
            if STOP:save_ckpt(latest,state());raise InterruptedError('Stop at complete update')
            task='seg' if k%2==0 else 'gen';j=k//2;pid=parent['schedule']['patient_order'][task][j];a=bank[pid]
            x=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda();opt.zero_grad(set_to_none=True);t0=time.time()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=m(x,task)
                loss=r.full_seg_loss(out,torch.from_numpy(a['label'].astype(np.int64)[None]).cuda()) if task=='seg' else F.mse_loss(out.float(),torch.from_numpy(r.normalize_target(a['latent'][3],stats)).cuda())
            assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),p['clip']);assert torch.isfinite(gn)
            grads=gradients(m) if j%25==0 else None
            opt.step();torch.cuda.synchronize();done=k+1
            records.append({'step':done,'task':task,'task_step':j+1,'patient':pid,'loss':float(loss.detach()),'gradient_norm':float(gn),'component_gradients_after_clip':grads,'seconds':time.time()-t0})
            del x,out,loss
            anchor=done%2==0 and done//2 in p['anchors']
            if done%250==0 or anchor:
                save_ckpt(latest,state())
                if anchor:save_ckpt(P/f'checkpoint_{done}.pt',state(),True)
            if done%25==0:r.save(P/'training_status.json',{'status':'training','step':done,'total':p['total_updates'],'task_steps':{'seg':(done+1)//2,'gen':done//2},'pid':os.getpid(),'last':records[-1],'seconds':time.time()-start})
            if anchor:diagnostic(done)
        receipts={}
        for n in p['anchors']:
            f=P/f'checkpoint_{2*n}.pt';q=torch.load(f,map_location='cpu',weights_only=False);actual=r.sha(f);assert actual==r.read(f.with_suffix('.sha256.json'))['sha256'] and q['step']==2*n
            assert q['protocol_sha256']==r.sha(P/'protocol.json') and q['task_steps']=={'seg':n,'gen':n} and set(q['rng'])=={'python','numpy','cpu','cuda'}
            assert all(torch.isfinite(v).all() for v in q['model'].values())
            for task in ['seg','gen']:assert [v['patient'] for v in q['records'] if v['task']==task]==parent['schedule']['patient_order'][task][:n]
            if n:assert q['optimizer']['state']
            receipts[str(2*n)]=actual;del q
        assert r.sha(B/'full_vae_check/adapted_vae.pt')==p['data']['vae_sha256']
        summarize(p);r.save(P/'complete.json',{'status':'complete','task_steps':{'seg':10000,'gen':10000},'checkpoints':receipts,'seconds_training_diagnostics':time.time()-start,'protocol_sha256':r.sha(P/'protocol.json')})
        r.save(P/'training_status.json',{'status':'complete','step':done,'pid':os.getpid(),'time':time.time(),'next':'Collect fixed endpoint and mechanism traces; no automatic new training or architecture changes.'})
    except BaseException as e:
        r.save(P/'failure.json',{'error':repr(e),'last_complete_step':done,'resume':'Verified latest checkpoint only; failed update RNG is not resumable','time':time.time()});raise
if __name__=='__main__':
    try:main()
    except BaseException as e:
        r.save(P/'failure_detail.json',{'error':repr(e),'time':time.time()});raise
