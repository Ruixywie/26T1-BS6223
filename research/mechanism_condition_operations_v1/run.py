"""Frozen operation-family/segment nomination and paired decoded-image validation."""
import sys,os,time,gc,json,hashlib,signal,fcntl,importlib.util
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;B=P.parent;START=time.time();STOP=False
sys.path.insert(0,str(B/'mechanism_intervention_v1'))
spec=importlib.util.spec_from_file_location('condition_interface_core',B/'mechanism_intervention_v1/run.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
jm=core.jm;torch=core.torch;F=core.F;r=core.r
from perturb import directions,apply,seed_for
GROUPS={'attn_gate':[2],'attn_affine':[0,1],'mlp_gate':[5],'mlp_affine':[3,4]}
SEGMENTS={'early':[0,1],'middle':[2,3],'late':[4,5]}
def check():
    if STOP or time.time()-START>6900:raise InterruptedError('Bound reached; patient checkpoints retained')
def stop(*_):
    global STOP;STOP=True
def write_new(f,d):
    if f.exists():assert r.read(f)==d,'Immutable nomination differs'
    else:r.save(f,d)
def status(phase,**kw):r.save(P/'status.json',{'status':phase,'pid':os.getpid(),'seconds':time.time()-START,**kw})

def predict(m,base,cond,replacements=None,capture=False):
    hs=[];saved={}
    for li,block in enumerate(m.correction.core.blocks):
        if replacements and li in replacements:
            rep=replacements[li]
            def hook(mod,args,out,rep=rep):
                y=out.clone()
                for slot,value in rep.items():y[...,slot*192:(slot+1)*192]=value
                return y
            hs.append(block.ada.register_forward_hook(hook))
        if capture:
            hs.append(block.ada.register_forward_hook(lambda mod,args,out,li=li:saved.update({li:out.detach().clone()})))
    try:
        with torch.autocast(base.device.type,dtype=torch.bfloat16,enabled=base.is_cuda):
            delta=m.correction(torch.zeros_like(base),torch.zeros(1,device=base.device),base,cond)
        out=base+delta.float();assert torch.isfinite(out).all()
        return out,saved
    finally:
        for h in hs:h.remove()

def patches(clean,bad,layers,slots,mode,pid,random_index=None):
    ref,donor=(clean,bad) if mode=='damage' else (bad,clean)
    rep={};audit=[]
    for li in layers:
        rep[li]={}
        for slot in slots:
            a=ref[li][...,slot*192:(slot+1)*192];b=donor[li][...,slot*192:(slot+1)*192]
            d=b.float()-a.float();expected=float(d.norm())
            if random_index is None:value=b
            else:
                seed=int(hashlib.sha256(f'{pid}/{li}/{slot}/{random_index}'.encode()).hexdigest()[:8],16)
                rng=np.random.default_rng(seed);order=torch.tensor(rng.permutation(192),device=a.device)
                signs=torch.tensor(rng.choice([-1,1],192),device=a.device,dtype=torch.float32)
                noise=d[...,order]*signs;value=(a.float()+noise).to(a.dtype)
            actual=float((value.float()-a.float()).norm())
            rel=abs(actual/expected-1) if expected else 0.;assert rel<.03
            assert torch.equal((value!=a).any(-1),(d!=0).any(-1)),'Spatial support changed'
            rep[li][slot]=value
            audit.append({'layer':li,'slot':slot,'expected_l2':expected,'actual_l2':actual,'relative_error':rel})
    return rep,audit

@torch.inference_mode()
def context(m,a,pid,stage):
    known=torch.from_numpy(r.normalize_known(a['latent'][:3],STATS)).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        ff=m.encoder(known);base=m.base_head(ff).float()
        def condition(feats):
            f,mid,c=feats;up=F.interpolate(c,size=mid.shape[2:],mode='trilinear',align_corners=False).flatten(2).transpose(1,2)
            return m.gen_condition(torch.cat([jm.patchify(f,2),mid.flatten(2).transpose(1,2),up],-1))
        c0=condition(ff)
        selected,roi=core.regions(a['label'],a['observed_brain_mask'].astype(bool),ff[0].shape[2:]);assert selected is not None
        x=ff[0][0].float().cpu().numpy().reshape(32,-1);ids=selected['lesion']
        ds,donor=directions(x,ids,seed_for(pid,'fine','lesion'))
        def changed(kind):return torch.from_numpy(apply(x,ids,ds[kind],.75).reshape(ff[0].shape)).to(device='cuda',dtype=ff[0].dtype)
        c1=condition((changed('permutation'),ff[1],ff[2]))
        cn=condition((changed('noise'),ff[1],ff[2])) if stage=='dev' else None
    z0,v0=predict(m,base,c0,capture=True);z1,v1=predict(m,base,c1,capture=True)
    # Original full forward and prior task decomposition must agree, before any new scores.
    with torch.autocast('cuda',dtype=torch.bfloat16):original=m(known,'gen').float()
    assert torch.equal(z0,original),'Factorization changed original model'
    if stage=='dev':
        prior=r.read(B/'mechanism_branch_paths_v1/cases'/pid/'inference.json')
        prev={q['condition']:q for q in prior['conditions']}
        assert core.td(z0)==prev['clean']['output_hashes']['gen_latent']
        assert core.td(z1)==prev['permutation_condition_route']['output_hashes']['gen_latent']
    roi['donor_sha256']=hashlib.sha256(donor.tobytes()).hexdigest()
    del original,known,ff;return base,c0,c1,cn,z0,z1,v0,v1,roi

def condition_list(stage,nom):
    cases=[('clean',None),('bad',None),('base_only',None),('restore_all',None)] if stage=='family' else [('clean',None),('bad',None),('noop',None),('restore_all',None)]
    if stage=='family':
        for family in GROUPS:
            for mode in ['damage','restore']:cases.append((family+'_'+mode,(family,list(range(6)),mode,None)))
    elif stage=='segment':
        for segment,layers in SEGMENTS.items():
            for mode in ['damage','restore']:cases.append((segment+'_'+mode,(nom['family'],layers,mode,None)))
    else:
        cases += [('base_only',None),('noise_bad',None)]
        for label,layers in [('family',list(range(6))),('segment',SEGMENTS[nom['segment']])]:
            for mode in ['damage','restore']:cases.append((label+'_'+mode,(nom['family'],layers,mode,None)))
        for j in range(3):
            for mode in ['damage','restore']:cases.append((f'random{j}_{mode}',(nom['family'],SEGMENTS[nom['segment']],mode,j)))
    assert len(cases)=={'family':12,'segment':10,'dev':16}[stage];return cases

def score(pred,gt,brain,y):
    from scipy.ndimage import binary_dilation,binary_erosion
    normal=brain&~binary_dilation(y>0,iterations=2);lesion=y>0;rim=lesion&~binary_erosion(lesion)
    e=pred-gt;bias=float(e[brain].mean());m=r.genscore(pred,gt,brain,y)
    m.update(normal_mae=core.mean(abs(e),normal),brain_bias=bias,brain_abs_bias=abs(bias),
        demeaned_lesion_mae=core.mean(abs(e-bias),lesion),classes={str(c):core.mean(abs(e),y==c) for c in range(1,5)})
    vals=[]
    for axis in range(3):
        sl=[slice(None)]*3;sl[axis]=slice(0,-1);mask=rim[tuple(sl)]
        v=abs(np.diff(pred,axis=axis)-np.diff(gt,axis=axis));vals.append(core.mean(v,mask))
    m['boundary_gradient_mae']=float(np.mean([v for v in vals if v is not None])) if any(v is not None for v in vals) else None
    return m

@torch.inference_mode()
def patient(m,vae,stage,pid,nom):
    check();dest=P/stage/pid;dest.mkdir(parents=True,exist_ok=True);f=dest/'result.json'
    if f.exists():
        old=r.read(f);assert old['protocol_sha256']==PH and old['nomination']==nom
        assert r.sha(dest/'latents.npz')==old['latents_sha256'];return old
    t0=time.time();a=r.load_case(ROWS[pid],True);base,c0,c1,cn,z0,z1,v0,v1,roi=context(m,a,pid,stage)
    latents={};records=[];maps={}
    for li in range(6):
        for name,slots in GROUPS.items():
            chunks=[(v1[li][...,s*192:(s+1)*192].float()-v0[li][...,s*192:(s+1)*192].float()).square().sum(-1) for s in slots]
            maps[f'layer{li}_{name}']=sum(chunks).sqrt().reshape(30,30,20).cpu().numpy()
    core.atomic_npz(dest/'modulation_change_maps.npz',**maps)
    for name,op in condition_list(stage,nom):
        check();audit=[]
        if name=='clean':z=z0
        elif name=='bad':z=z1
        elif name=='base_only':z=base
        elif name=='noise_bad':z,_=predict(m,base,cn)
        elif name in ['noop','restore_all']:
            rep={li:{s:v0[li][...,s*192:(s+1)*192] for s in range(6)} for li in range(6)}
            z,_=predict(m,base,c0 if name=='noop' else c1,rep);assert torch.equal(z,z0),name
        else:
            family,layers,mode,j=op;rep,audit=patches(v0,v1,layers,GROUPS[family],mode,pid,j)
            z,_=predict(m,base,c0 if mode=='damage' else c1,rep)
        latents[name]=z.float().cpu().numpy();records.append({'condition':name,'latent_sha256':core.td(z),'operation':op,'energy_audit':audit})
    core.atomic_npz(dest/'latents.npz',**latents)
    del base,c0,c1,cn,z0,z1,v0,v1,z;gc.collect();torch.cuda.empty_cache()
    brain=a['observed_brain_mask'].astype(bool);gt=a['flair'];y=a['label'];cache={};pics={}
    plane=int((y>0).sum((0,1)).argmax());visual=pid in PROTO['visual_patients'] and stage=='dev'
    if visual:pics.update(truth=gt[:,:,plane],label=y[:,:,plane])
    rec=r.decode_flair(vae,torch.from_numpy(r.normalize_target(a['latent'][3],STATS)),STATS)[0,0].numpy()
    for item in records:
        check();name=item['condition'];h=item['latent_sha256']
        if h not in cache:
            pred=r.decode_flair(vae,torch.from_numpy(latents[name]),STATS)[0,0].numpy()
            cache[h]={'vs_raw':score(pred,gt,brain,y),'vs_vae':r.genscore(pred,rec,brain,y)}
            if visual:pics[h]=pred[:,:,plane].copy()
            del pred
        item['metrics']=cache[h]
        if visual:pics[name]=pics[h]
    if visual:core.atomic_npz(dest/'slices.npz',**{k:v for k,v in pics.items() if len(k)!=64})
    out={'patient':pid,'role':ROWS[pid]['role'],'stage':stage,'nomination':nom,'conditions':records,'roi':roi,
         'protocol_sha256':PH,'latents_sha256':r.sha(dest/'latents.npz'),'modulation_maps_sha256':r.sha(dest/'modulation_change_maps.npz'),
         'input_cache_sha256':ROWS[pid]['sha256'],'vae_reference':r.genscore(rec,gt,brain,y),'seconds':time.time()-t0,
         'unique_decodes':len(cache),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
    r.save(f,out);status(stage,patient=pid,conditions=len(records));print(json.dumps({'phase':stage,'patient':pid,'seconds':out['seconds']}),flush=True)
    del a,latents,rec;gc.collect();torch.cuda.empty_cache();return out

def nominate(items,choices):
    out={}
    for name in choices:
        damage=[];restore=[]
        for item in items:
            q={a['condition']:a['metrics']['vs_raw']['lesion_mae'] for a in item['conditions']}
            damage.append(q[name+'_damage']-q['clean']);restore.append(q['bad']-q[name+'_restore'])
        out[name]={'damage':damage,'restore':restore,'mean_damage':float(np.mean(damage)),'mean_restore':float(np.mean(restore)),
            'positive_damage':sum(x>0 for x in damage),'positive_restore':sum(x>0 for x in restore),'score':float(min(np.mean(damage),np.mean(restore)))}
    winner=max(choices,key=lambda n:out[n]['score']);return winner,out

def summarize(items,nom):
    means={};by=[{v['condition']:v['metrics']['vs_raw'] for v in a['conditions']} for a in items]
    for name in by[0]:means[name]={k:float(np.mean([a[name][k] for a in by])) for k in by[0][name] if k!='classes' and all(a[name][k] is not None for a in by)}
    tests={}
    for mode in ['damage','restore']:
        sign=1 if mode=='damage' else -1;ref='clean' if mode=='damage' else 'bad'
        direct=np.array([sign*(a['segment_'+mode]['lesion_mae']-a[ref]['lesion_mae']) for a in by])
        extra=np.array([sign*(a['segment_'+mode]['lesion_mae']-np.mean([a[f'random{j}_{mode}']['lesion_mae'] for j in range(3)])) for a in by])
        tests[mode]={'direct':direct.tolist(),'extra_over_random':extra.tolist(),'mean_direct':float(direct.mean()),'mean_extra':float(extra.mean()),
            'positive_direct':int((direct>0).sum()),'positive_extra':int((extra>0).sum()),'pass':bool(direct.mean()>0 and extra.mean()>0 and (extra>0).sum()>=9)}
    return {'nomination':nom,'patients':len(items),'means':means,'contrasts':tests,'gate':all(v['pass'] for v in tests.values()),
            'scope':'Frozen joint synthesis path, exposed development, label-assisted condition intervention; no semantics, transfer mediation, independent validation or architecture improvement claim.'}

def main():
    global PROTO,PH,ROWS,STATS
    lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    for n,h in r.read(P/'manifest.json').items():assert r.sha(P/n)==h,n
    PROTO=r.read(P/'protocol.json');PH=r.sha(P/'protocol.json')
    for n,h in PROTO['dependencies'].items():assert r.sha(B/n)==h,n
    parent,_,ROWS,STATS=r.setup();assert set(PROTO['fit_train'])<=set(parent['training_patients'])
    assert set(PROTO['discovery_dev'])<=set(parent['final_dev']) and not set(PROTO['fit_train'])&set(PROTO['discovery_dev'])
    status('starting',optimizer_updates=0);(P/'results').mkdir(exist_ok=True)
    m=jm.JointModel(jm.initial_model(r.read(B/'spatial_synthesis_v1r2/protocol.json'))).cuda().eval().requires_grad_(False)
    cp=B/PROTO['checkpoint']['path'];assert r.sha(cp)==PROTO['checkpoint']['sha256']
    q=torch.load(cp,map_location='cpu',weights_only=False);m.load_state_dict(q['model']);del q;gc.collect()
    vae=r.vae_model();before={'model':core.digest(m),'vae':core.digest(vae)};r.save(P/'model_before.json',before)
    family=[patient(m,vae,'family',pid,{}) for pid in PROTO['fit_train']]
    fam,table=nominate(family,list(GROUPS));write_new(P/'family_nomination.json',{'family':fam,'candidates':table,'protocol_sha256':PH,'fit_only':PROTO['fit_train']})
    segments=[patient(m,vae,'segment',pid,{'family':fam}) for pid in PROTO['fit_train']]
    seg,table=nominate(segments,list(SEGMENTS));nom={'family':fam,'segment':seg}
    write_new(P/'nomination.json',{'selected':nom,'candidates':table,'protocol_sha256':PH,'fit_only':PROTO['fit_train'],
        'family_nomination_sha256':r.sha(P/'family_nomination.json')})
    # This file is committed before the first development patient is loaded.
    items=[patient(m,vae,'dev',pid,nom) for pid in PROTO['discovery_dev']]
    after={'model':core.digest(m),'vae':core.digest(vae)};assert before==after
    r.save(P/'model_integrity.json',{'before':before,'after':after,'optimizer_updates':0})
    r.save(P/'results/patient_metrics.json',items);r.save(P/'results/summary.json',summarize(items,nom))
    r.save(P/'integrity.json',{'protocol_sha256':PH,'outputs':{str(f.relative_to(P)):r.sha(f) for f in (P/'results').iterdir()},
        'nomination_sha256':r.sha(P/'nomination.json'),'configurations':sum(len(a['conditions']) for a in family+segments+items),
        'optimizer_updates':0,'locked_access':False,'seconds':time.time()-START})
    status('complete',next='Recover, independently audit operation path and side effects before any further circuit decomposition; no automatic new experiments.')
if __name__=='__main__':
    try:main()
    except BaseException as e:
        import traceback
        r.save(P/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.time()-START})
        status('failed',error=repr(e));raise
