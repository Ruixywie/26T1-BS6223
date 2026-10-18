"""Fixed exposed-development evaluation and one predeclared fine-interface probe."""
import gc,time,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from reuse_model import torch,r,B,features,digest
from perturb import directions,apply,seed_for
P=Path(__file__).resolve().parent

def td(z):return hashlib.sha256(z.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
def atomic_npz(f,**kw):
    tmp=f.with_suffix('.partial.npz');np.savez_compressed(tmp,**kw);tmp.replace(f)
def mean(a,mask):return float(a[mask].mean()) if mask.any() else None

def lesion_ids(label,brain,grid):
    label=np.pad((label>0).astype(np.float32),[(0,0),(0,0),(0,5)])
    brain=np.pad(brain.astype(np.float32),[(0,0),(0,0),(0,5)])
    shape=tuple(v for pair in zip(grid,np.array(label.shape)//grid) for v in pair)
    ids=np.flatnonzero((label.reshape(shape).mean((1,3,5))>=.125)&(brain.reshape(shape).mean((1,3,5))>=.5))
    assert len(ids)>=2
    return ids

@torch.inference_mode()
def reference(pid,a,vae,stats,rows):
    dest=P/'references';dest.mkdir(exist_ok=True);meta=dest/(pid+'.json');file=dest/(pid+'.npz')
    if meta.exists():
        d=r.read(meta);assert d['protocol_sha256']==r.sha(P/'protocol.json') and d['input_sha256']==rows[pid]['sha256']
        assert r.sha(file)==d['reconstruction_sha256']
        with np.load(file,allow_pickle=False) as z:rec=z['reconstruction']
        return rec,d['metrics']
    rec=r.decode_flair(vae,torch.from_numpy(r.normalize_target(a['latent'][3],stats)),stats)[0,0].numpy()
    manifest=r.read(B/'full_cohort_cache_v1/input_manifest.json');sources={v['patient']:v for v in manifest['records']}
    relative=sources[pid]['images'][2];path=B/'full_cohort_cache_v1'/relative
    if not path.exists():path=B/'full_volume_cache_v1'/relative
    assert r.sha(path)==manifest['source_files'][relative]['sha256']
    import nibabel as nib
    raw=np.asarray(nib.as_closest_canonical(nib.load(path)).dataobj,dtype=np.float32);lo,hi=np.percentile(raw,[0,99.5]);assert hi>lo
    t2=(raw-lo)/(hi-lo);assert t2.shape==a['flair'].shape
    brain=a['observed_brain_mask'].astype(bool)
    metrics={'vae_reconstruction':r.genscore(rec,a['flair'],brain,a['label']),'raw_T2':r.genscore(t2,a['flair'],brain,a['label'])}
    atomic_npz(file,reconstruction=rec)
    r.save(meta,{'protocol_sha256':r.sha(P/'protocol.json'),'input_sha256':rows[pid]['sha256'],'reconstruction_sha256':r.sha(file),'metrics':metrics})
    return rec,metrics

@torch.inference_mode()
def evaluate(e,h,source,task,step,p,rows,stats,check):
    dest=P/'arms'/(source+'_'+task)/f'eval_{step}';dest.mkdir(parents=True,exist_ok=True)
    checkpoint=dest.parent/f'checkpoint_{step}.pt';ch=r.sha(checkpoint);ph=r.sha(P/'protocol.json')
    if (dest/'metrics.json').exists():
        q=r.read(dest/'metrics.json');assert q['status']=='complete' and q['protocol_sha256']==ph and q['checkpoint_sha256']==ch;return
    ids=p['final_dev'] if step==2000 else p['early_train']+p['early_dev']
    e.eval();h.eval();hd=digest(h);ed=digest(e);records=[];start=time.time();vae=r.vae_model() if task=='gen' else None
    for pid in ids:
        check();casefile=dest/(pid+'.json')
        if casefile.exists():
            item=r.read(casefile);assert item['checkpoint_sha256']==ch and item['protocol_sha256']==ph
            assert r.sha(dest/item['prediction_file'])==item['prediction_sha256'];records.append(item);continue
        probe=step==2000 and pid in p['probe_dev']
        a=r.load_case(rows[pid],task=='gen' or probe)
        x=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda();ff=features(e,x)
        def predict(f):
            with torch.autocast('cuda',dtype=torch.bfloat16):v=h(f)
            assert torch.isfinite(v).all()
            return v
        clean=predict(ff);clean_hash=td(clean);variant={'clean':clean.detach().float().cpu()};hashes={'clean':clean_hash};energies={}
        if probe:
            selected=lesion_ids(a['label'],a['observed_brain_mask'].astype(bool),ff[0].shape[2:])
            prior=r.read(B/'mechanism_intervention_v1/cases'/pid/'inference.json')
            assert selected.tolist()==prior['roi']['fine']['lesion_indices']
            z=ff[0][0].float().cpu().numpy().reshape(ff[0].shape[1],-1)
            ds,donor=directions(z,selected,seed_for(pid,'fine','lesion'))
            assert hashlib.sha256(donor.tobytes()).hexdigest()==prior['roi']['fine']['lesion_donor_sha256']
            for kind in p['probe']['kinds']:
                check();changed=torch.from_numpy(apply(z,selected,ds[kind],.75).reshape(ff[0].shape)).to(device='cuda',dtype=ff[0].dtype)
                energies[kind]=float((changed.float()-ff[0].float()).norm())
                if kind=='noise':assert abs(energies[kind]/energies['permutation']-1)<.03
                alt=predict((changed,ff[1],ff[2]));variant[kind]=alt.float().cpu();hashes[kind]=td(alt);del changed,alt
            replay=predict(ff);assert td(replay)==clean_hash
            variant['restore']=variant['clean'];hashes['restore']=clean_hash;del replay
        del clean,ff,x
        values={};saved={};slices={};plane=int((a['label']>0).sum((0,1)).argmax())
        if task=='gen':
            rec,refs=reference(pid,a,vae,stats,rows);brain=a['observed_brain_mask'].astype(bool);normal=brain&~binary_dilation(a['label']>0,iterations=2)
        else:refs={'all_background':r.segscore(np.zeros_like(a['label']),a['label'])}
        for name,v in variant.items():
            check()
            if name=='restore':values[name]=dict(values['clean']);values[name]['exact_replay']=True;continue
            if task=='seg':
                pred=v[...,:155].argmax(1)[0].byte().numpy();values[name]={'seg':r.segscore(pred,a['label']),'output_hash':hashes[name]};saved[name]=pred
            else:
                pred=r.decode_flair(vae,v,stats)[0,0].numpy();err=np.abs(pred-a['flair'])
                values[name]={'gen':{'vs_raw':r.genscore(pred,a['flair'],brain,a['label']),'vs_vae':r.genscore(pred,rec,brain,a['label']),
                    'normal_mae':mean(err,normal),'brain_bias':mean(pred-a['flair'],brain),'classes':{str(c):mean(err,a['label']==c) for c in range(1,5)}},'output_hash':hashes[name]};saved[name]=v.numpy()
            if pid in p['visual_patients'] and step in [0,2000]:slices[name]=pred[:,:,plane]
        if slices:
            slices['label']=a['label'][:,:,plane]
            if task=='gen':slices['truth']=a['flair'][:,:,plane];slices['vae']=rec[:,:,plane]
            atomic_npz(dest/(pid+'_slices.npz'),**slices)
        out=dest/(pid+'.npz');atomic_npz(out,**saved)
        item={'patient':pid,'role':rows[pid]['role'],'source':source,'task':task,'step':step,'variants':values,'references':refs,
            'prediction_file':out.name,'prediction_sha256':r.sha(out),'checkpoint_sha256':ch,'protocol_sha256':ph,
            'probe':probe,'actual_perturbation_norms':energies,'encoder_digest':ed,'head_digest':hd}
        r.save(casefile,item);records.append(item)
        r.save(dest/'progress.json',{'status':'evaluating','completed':len(records),'total':len(ids),'task':task,'seconds':time.time()-start})
        del a,variant,saved,values,pred;gc.collect();torch.cuda.empty_cache()
    assert digest(e)==ed and digest(h)==hd
    r.save(dest/'metrics.json',{'status':'complete','source':source,'task':task,'step':step,'patients':records,
        'protocol_sha256':ph,'checkpoint_sha256':ch,'seconds':time.time()-start,'scope':'Fixed exposed-development evaluation; target-trained head; no locked35.'})
    del vae;gc.collect();torch.cuda.empty_cache()
