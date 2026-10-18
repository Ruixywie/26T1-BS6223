"""Frozen joint-model scale-interface interventions, bounded exposed-dev discovery."""
import sys,os,time,gc,json,hashlib,fcntl,signal
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
P=Path(__file__).resolve().parent;B=P.parent
sys.path.insert(0,str(B/'joint_working_v1'))
import joint_model as jm
from joint_model import torch,F
from perturb import directions,apply,seed_for,calibration
r=jm.r;STOP=False;START=time.time()
def stop(*_):
    global STOP;STOP=True
def check():
    if STOP or time.time()-START>21000:raise InterruptedError('Bounded stop; completed patient files retained')
def td(x):return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
def digest(m):
    h=hashlib.sha256()
    for n,v in sorted(m.state_dict().items()):h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def atomic_npz(f,**kw):
    tmp=f.with_suffix('.partial.npz');np.savez_compressed(tmp,**kw);tmp.replace(f)
def mean(a,mask):return float(a[mask].mean()) if mask.any() else None

def regions(y,brain,grid):
    label=np.pad((y>0).astype(np.float32),[(0,0),(0,0),(0,5)])
    mask=np.pad(brain.astype(np.float32),[(0,0),(0,0),(0,5)])
    shape=tuple(v for pair in zip(grid,np.array(label.shape)//grid) for v in pair)
    occ=label.reshape(shape).mean((1,3,5));bm=mask.reshape(shape).mean((1,3,5))>=.5
    lesion=bm&(occ>=.125);ids=np.flatnonzero(lesion)
    # Exclude one native feature-cell dilation; matched in count, not matched anatomy.
    normal=bm&~binary_dilation(occ>0,iterations=1)
    if len(ids)<2 or normal.sum()<len(ids):
        return None,{'eligible':False,'lesion_cells':len(ids),'normal_available':int(normal.sum())}
    xyz=np.stack(np.unravel_index(np.arange(occ.size),tuple(grid)),-1)
    center=xyz[ids].mean(0);center[0]=grid[0]-1-center[0]
    available=np.flatnonzero(normal)
    dist=np.square((xyz[available]-center)/np.array(grid)).sum(1)
    controls=available[np.lexsort((available,dist))[:len(ids)]]
    return {'lesion':ids,'normal':controls},{'eligible':True,'grid':list(map(int,grid)),
        'lesion_cells':len(ids),'normal_available':int(normal.sum()),
        'lesion_indices':ids.tolist(),'normal_indices':controls.tolist()}

def outputs(m,known,replace=None):
    handles=[];captured={}
    if replace is not None:handles.append(m.encoder.register_forward_hook(lambda mod,args,out:replace))
    handles.append(m.base_head.register_forward_hook(lambda mod,args,out:captured.update(base=out.detach().float().cpu())))
    handles.append(m.correction.register_forward_hook(lambda mod,args,out:captured.update(delta=out.detach().float().cpu())))
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            seg=m(known,'seg')[...,:155];sh=td(seg)
            pred=seg.argmax(1)[0].byte().cpu().numpy();del seg
            z=m(known,'gen').float().cpu()
        assert torch.isfinite(z).all() and np.isfinite(pred).all()
        return pred,z,{'seg_logits':sh,'gen_latent':td(z)},captured
    finally:
        for h in handles:h.remove()

@torch.inference_mode()
def inference(p,rows,stats):
    m=jm.JointModel(jm.initial_model(r.read(B/'spatial_synthesis_v1r2/protocol.json'))).cuda().eval().requires_grad_(False)
    cp=B/p['checkpoint']['path'];assert r.sha(cp)==p['checkpoint']['sha256']
    q=torch.load(cp,map_location='cpu',weights_only=False);m.load_state_dict(q['model']);del q;gc.collect()
    before=digest(m);allrecords=[]
    for pid in p['engineering_train']+p['discovery_dev']:
        check();case_start=time.time();dest=P/'cases'/pid;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'inference.json').exists():
            old=r.read(dest/'inference.json');assert old['protocol_sha256']==r.sha(P/'protocol.json')
            assert r.sha(dest/'latents.npz')==old['latents_sha256'];allrecords.append(old);continue
        a=r.load_case(rows[pid],True);known=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):clean=m.encoder(known)
        clean=tuple(v.detach().clone() for v in clean)
        baseline,bz,bhash,bc=outputs(m,known);zs={'clean':bz.numpy()};records=[];roi={};pictures={}
        plane=int((a['label']>0).sum((0,1)).argmax())
        if pid in p['visual_patients']:
            pictures.update(label=a['label'][:,:,plane],truth=a['flair'][:,:,plane],clean_seg=baseline[:,:,plane])
        def record(name,pred,z,hashes,capture,detail):
            item={'condition':name,'seg':r.segscore(pred,a['label']),'output_hashes':hashes,
                'seg_changed_voxels':int((pred!=baseline).sum()),
                'seg_changed_lesion_voxels':int(((pred!=baseline)&(a['label']>0)).sum()),
                'seg_changed_normal_voxels':int(((pred!=baseline)&a['observed_brain_mask'].astype(bool)&(a['label']==0)).sum()),
                'latent_change_rms':float((z-bz).square().mean().sqrt()),
                'base_change_rms':float((capture['base']-bc['base']).square().mean().sqrt()),
                'correction_change_rms':float((capture['delta']-bc['delta']).square().mean().sqrt()),**detail}
            records.append(item);zs[name]=z.numpy()
            if pid in p['visual_patients'] and (name in ['clean','noop','restore_fine','restore_coarse'] or 'lesion' in name and name.endswith('0.75')):
                pictures[name+'_seg']=pred[:,:,plane]
        record('clean',baseline,bz,bhash,bc,{})
        pred,z,hs,cap=outputs(m,known,clean);assert hs==bhash,'No-op interface not equivalent'
        record('noop',pred,z,hs,cap,{'exact_replay':True})
        for site,index in [('fine',0),('coarse',2)]:
            check();feature=clean[index];grid=feature.shape[2:]
            selected,info=regions(a['label'],a['observed_brain_mask'].astype(bool),grid);roi[site]=info
            if selected is None:continue
            x=feature[0].float().cpu().numpy().reshape(feature.shape[1],-1)
            for region,ids in selected.items():
                ds,donor=directions(x,ids,seed_for(pid,site,region))
                info[region+'_donor_sha256']=hashlib.sha256(donor.tobytes()).hexdigest()
                energies={}
                for kind in ['permutation','noise']:
                    for alpha in p['doses']:
                        check();changed=apply(x,ids,ds[kind],alpha)
                        t=torch.from_numpy(changed.reshape(feature.shape)).to(device='cuda',dtype=feature.dtype)
                        actual=(t.float()-feature.float())[0].flatten(1);energy=float(actual.square().sum().sqrt())
                        energies[(kind,alpha)]=energy
                        # BF16 rounding makes exact norm matching impossible; audit actual deviation.
                        if kind=='noise':assert abs(energy/energies[('permutation',alpha)]-1)<.03,'Post-cast norm mismatch'
                        inject=list(clean);inject[index]=t
                        for j in range(3):
                            if j!=index:assert inject[j] is clean[j]
                        pred,z,hs,cap=outputs(m,known,tuple(inject))
                        name=f'{site}_{region}_{kind}_{alpha}'
                        record(name,pred,z,hs,cap,{'site':site,'region':region,'kind':kind,'dose':alpha,
                            'cells':len(ids),'actual_delta_l2':energy,
                            'relative_feature_delta_l2':energy/max(float(feature.float().norm()),1e-30)})
                        del t,actual,inject,changed
            # Removal of replacement, replay of original forward; engineering control, not mediation proof.
            pred,z,hs,cap=outputs(m,known);assert hs==bhash,'Recovery failed'
            record('restore_'+site,pred,z,hs,cap,{'exact_replay':True})
        atomic_npz(dest/'latents.npz',**zs)
        if pictures:atomic_npz(dest/'seg_slices.npz',**pictures)
        result={'patient':pid,'role':rows[pid]['role'],'protocol_sha256':r.sha(P/'protocol.json'),
            'conditions':records,'roi':roi,'plane_axis2':plane,'latents_sha256':r.sha(dest/'latents.npz'),
            'input_hash':hashlib.sha256(r.normalize_known(a['latent'][:3],stats).tobytes()).hexdigest(),
            'seconds':time.time()-case_start}
        r.save(dest/'inference.json',result);allrecords.append(result)
        r.save(P/'status.json',{'status':'inference','patient':pid,'completed':len(allrecords),'total':14,'pid':os.getpid(),'seconds':time.time()-START})
        print(json.dumps({'phase':'inference','patient':pid,'conditions':len(records),'seconds':result['seconds']}),flush=True)
        del a,known,clean,baseline,bz,bc,pred,z,cap,zs;gc.collect();torch.cuda.empty_cache()
    assert digest(m)==before,'Frozen parameters changed'
    r.save(P/'model_integrity.json',{'before':before,'after':digest(m),'optimizer_updates':0})
    del m;gc.collect();torch.cuda.empty_cache()
    return allrecords

@torch.inference_mode()
def decode(p,allrecords,rows,stats):
    vae=r.vae_model();results=[]
    for item in allrecords:
        check();pid=item['patient'];dest=P/'cases'/pid;start=time.time()
        if (dest/'evaluation.json').exists():
            old=r.read(dest/'evaluation.json');assert old['protocol_sha256']==r.sha(P/'protocol.json');results.append(old);continue
        a=r.load_case(rows[pid],True);brain=a['observed_brain_mask'].astype(bool);y=a['label'];gt=a['flair']
        normal=brain&~binary_dilation(y>0,iterations=2)
        rec=r.decode_flair(vae,torch.from_numpy(r.normalize_target(a['latent'][3],stats)),stats)[0,0].numpy()
        pictures={};cond=[];baseline=None
        with np.load(dest/'latents.npz',allow_pickle=False) as lat:
            for old in item['conditions']:
                check();name=old['condition']
                if old.get('exact_replay'):
                    pred=baseline.copy()
                else:pred=r.decode_flair(vae,torch.from_numpy(lat[name]),stats)[0,0].numpy()
                if name=='clean':baseline=pred.copy()
                er=np.abs(pred-gt);item2=dict(old)
                item2['gen']={'vs_raw':r.genscore(pred,gt,brain,y),'vs_vae':r.genscore(pred,rec,brain,y),
                    'normal_mae':mean(er,normal),'brain_bias':mean(pred-gt,brain),
                    'normal_change_mae':mean(np.abs(pred-baseline),normal),
                    'lesion_change_mae':mean(np.abs(pred-baseline),y>0),
                    'classes':{str(c):mean(er,y==c) for c in range(1,5)}}
                cond.append(item2)
                if pid in p['visual_patients'] and (name=='clean' or name.startswith('restore_') or 'lesion' in name and name.endswith('0.75')):
                    pictures[name]=pred[:,:,item['plane_axis2']]
                del pred,er
        result={'patient':pid,'role':item['role'],'conditions':cond,'roi':item['roi'],
            'protocol_sha256':r.sha(P/'protocol.json'),'vae_reference':r.genscore(rec,gt,brain,y),
            'raw_T2_note':'Input T2 remains fixed across all paired interventions; no baseline task-ranking claim.',
            'seconds':time.time()-start,'latents_sha256':item['latents_sha256']}
        if pictures:atomic_npz(dest/'gen_slices.npz',**pictures)
        r.save(dest/'evaluation.json',result);results.append(result)
        r.save(P/'status.json',{'status':'decoding','patient':pid,'completed':len(results),'total':len(allrecords),'pid':os.getpid(),'seconds':time.time()-START})
        print(json.dumps({'phase':'decode','patient':pid,'seconds':result['seconds']}),flush=True)
        if len(results)==2:
            estimate=time.time()-START+np.mean([v['seconds'] for v in results])*12
            r.save(P/'timing.json',{'estimated_total_seconds':estimate,'hard_bound_seconds':21600,'train_decode_patients':2})
            assert estimate<21000,'Projected runtime exceeds bounded budget'
        del a,rec,baseline;gc.collect();torch.cuda.empty_cache()
    del vae;gc.collect();torch.cuda.empty_cache();return results

def main():
    P.joinpath('results').mkdir(exist_ok=True)
    lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    p=r.read(P/'protocol.json')
    for name,h in r.read(P/'manifest.json').items():assert r.sha(P/name)==h,name
    for name,h in p['dependencies'].items():assert r.sha(B/name)==h,name
    parent,_,rows,stats=r.setup()
    assert set(p['engineering_train'])<=set(parent['training_patients'])
    assert set(p['discovery_dev'])<=set(parent['final_dev']) and not set(p['discovery_dev'])&set(p['extension_not_run'])
    assert len(p['discovery_dev'])==12 and len(p['engineering_train'])==2
    r.save(P/'calibration.json',calibration())
    r.save(P/'status.json',{'status':'starting','pid':os.getpid(),'started':START,'optimizer_updates':0})
    inf=inference(p,rows,stats);out=decode(p,inf,rows,stats)
    r.save(P/'results/patient_metrics.json',out)
    import analyze
    analyze.make(P,p,out)
    hashes={str(f.relative_to(P)):r.sha(f) for f in (P/'results').iterdir() if f.is_file()}
    cases={str(f.relative_to(P)):r.sha(f) for f in (P/'cases').glob('*/*') if f.is_file()}
    r.save(P/'integrity.json',{'protocol_sha256':r.sha(P/'protocol.json'),'outputs':hashes,'case_artifacts':cases,
        'patients':len(out),'optimizer_updates':0,'locked_access':False,'seconds':time.time()-START})
    r.save(P/'status.json',{'status':'complete','pid':os.getpid(),'seconds':time.time()-START,
        'next':'Review exposed-development interventions; no extension or readout training auto-launched.'})
if __name__=='__main__':
    try:main()
    except BaseException as e:
        r.save(P/'failure.json',{'error':repr(e),'time':time.time()});r.save(P/'status.json',{'status':'failed','error':repr(e),'pid':os.getpid()});raise
