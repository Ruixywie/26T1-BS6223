"""Full cohort feature extraction only. Frozen VAE; disjoint roles; train425 stats."""
import argparse,fcntl,os,shutil,time
from pathlib import Path
import numpy as np
import torch
import codec_io as io
P=Path(__file__).resolve().parent;CACHE=P/'cache';OLD=P.parent/'full_volume_cache_v1';io.HERE=P
sha,read,save=io.sha,io.read,io.save
def reuse(m,recipe):
    assert sha(OLD/'input_manifest.json')==m['reuse']['source_recipe_sha256']
    assert sha(OLD/'cache/index.json')==m['reuse']['source_index_sha256']
    om=read(OLD/'input_manifest.json');oi=read(OLD/'cache/index.json');rows={r['patient']:r for r in om['records']};files={r['patient']:r for r in oi['files']}
    for k in ['vae_sha256','modality_order','raw_to_canonical','input_shape','padded_shape','latent_shape','intensity','encoding','target_isolation']:assert om[k]==m[k],k
    count=0
    for r in m['records']:
        if r['patient'] not in m['reuse']['patients']:continue
        assert r==rows[r['patient']]
        for name in r['images']+[r['label']]:assert m['source_files'][name]==om['source_files'][name]
        src=OLD/'cache'/files[r['patient']]['path'];meta=read(src.with_suffix('.json'))
        assert sha(src)==files[r['patient']]['sha256']==meta['cache_sha256'] and meta['recipe_sha256']==m['reuse']['source_recipe_sha256'] and meta['vae_sha256']==m['vae_sha256']
        assert meta['source_sha256']=={n:m['source_files'][n]['sha256'] for n in r['images']+[r['label']]}
        dst=CACHE/r['role']/(r['patient']+'.npz');dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            try:os.link(src,dst)
            except OSError:shutil.copyfile(src,dst)
        assert sha(dst)==meta['cache_sha256']
        save(dst.with_suffix('.json'),{**meta,'recipe_sha256':recipe,'reused_from':str(src),'reused_metadata_sha256':sha(src.with_suffix('.json')),'migration_script_sha256':sha(P/'extract.py')})
        count+=1
    assert count==72
    return count
def finalize(m,recipe):
    n=0;mean=np.zeros((4,8),np.float64);m2=mean.copy();index=[]
    for r in m['records']:
        p=CACHE/r['role']/(r['patient']+'.npz');assert io.case_valid(p,recipe)
        with np.load(p,allow_pickle=False) as f:
            z=f['latent'].astype(np.float64);assert z.shape==(4,8,60,60,40) and np.isfinite(z).all()
            assert f['label'].shape==(240,240,155) and f['flair'].dtype==np.float32
            if r['role']=='train':
                k=int(np.prod(z.shape[2:]));cm=z.mean((2,3,4));cv=z.var((2,3,4));delta=cm-mean;m2+=cv*k+delta**2*n*k/(n+k);mean+=delta*k/(n+k);n+=k
        index.append({'path':str(p.relative_to(CACHE)),'patient':r['patient'],'role':r['role'],'sha256':sha(p),'bytes':p.stat().st_size})
    assert n==425*60*60*40;std=np.sqrt(m2/n);assert np.isfinite(std).all() and (std>1e-6).all()
    stats={'version':'modality-channel-population-zscore-v1','mean':mean.tolist(),'std':std.tolist(),'fitted_patients':m['patients']['train'],'count_patients':425,'voxels_per_channel':n,'modality_order':m['modality_order'],'recipe_sha256':recipe,'source':'FP16 unstandardized cached latents,425 train patients only, FP64 Welford combination','site_policy':'All sites including background and padding; identical grids give equal patient weight','inverse':'z=z_standardized*std+mean before frozen VAE decode','development_or_locked_used_for_fit':False}
    save(CACHE/'latent_stats.json',stats)
    s=np.zeros((4,8),np.float64);ss=s.copy();roundtrip=0.
    for r in index:
        if r['role']!='train':continue
        with np.load(CACHE/r['path'],allow_pickle=False) as f:z=f['latent'].astype(np.float64)
        a=(z-mean[:,:,None,None,None])/std[:,:,None,None,None];s+=a.sum((2,3,4));ss+=(a*a).sum((2,3,4));roundtrip=max(roundtrip,float(np.abs(a*std[:,:,None,None,None]+mean[:,:,None,None,None]-z).max()))
    assert np.abs(s/n).max()<1e-10 and np.abs(ss/n-1).max()<1e-10 and roundtrip<1e-10
    audit={'train_standardized_max_abs_mean':float(np.abs(s/n).max()),'train_standardized_max_second_moment_error':float(np.abs(ss/n-1).max()),'float64_inverse_max_abs_error':roundtrip,'patient_roles_disjoint':True,'weights_unchanged':True,'train_count':425,'development_or_locked_used_for_fit':False}
    save(CACHE/'statistics_audit.json',audit);save(CACHE/'index.json',{'status':'complete','recipe_sha256':recipe,'patients':m['patients'],'files':index,'stats_sha256':sha(CACHE/'latent_stats.json'),'stats_path':'latent_stats.json','statistics_audit':audit})
    return index
@torch.inference_mode()
def main(reuse_only=False):
    lock=(P/'extract.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.monotonic();m=read(P/'input_manifest.json');recipe=sha(P/'input_manifest.json')
    assert {k:len(v) for k,v in m['patients'].items()}=={'train':425,'discovery':40,'locked_retrospective':35}
    assert len(set(sum(m['patients'].values(),[])))==500 and len(m['records'])==500
    weights=P.parent/'full_vae_check/adapted_vae.pt';assert sha(weights)==m['vae_sha256'];CACHE.mkdir(exist_ok=True)
    if (CACHE/'recipe.json').exists():assert read(CACHE/'recipe.json')==m
    else:save(CACHE/'recipe.json',m)
    reused=reuse(m,recipe);pending=[r for r in m['records'] if not io.case_valid(CACHE/r['role']/(r['patient']+'.npz'),recipe)]
    missing=[n for r in pending for n in r['images']+[r['label']] if not (P/n).is_file()]
    if missing or reuse_only:
        save(P/'status.json',{'status':'awaiting_sources' if missing else 'ready_for_encoding','reused_verified':reused,'cached':500-len(pending),'total':500,'missing_files':len(missing),'statistics_fitted':False,'gpu_extraction_started':False});return
    assert not __import__('subprocess').check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    torch.set_num_threads(4);torch.manual_seed(41004);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.88)
    net=io.model(weights);assert not any(p.requires_grad for p in net.parameters());count=500-len(pending)
    for r in pending:
        if time.monotonic()-start>5400:raise TimeoutError('5400s extraction bound; atomic cases retained')
        t0=time.monotonic();x,y,meta=io.load_raw(r,m);assert x.shape==(4,240,240,155) and y.shape==(240,240,155);zs=[];timings=[];torch.cuda.reset_peak_memory_stats()
        for v in x:
            t=torch.from_numpy(np.pad(v,[(0,0),(0,0),(0,5)])[None,None]).cuda();torch.cuda.synchronize();t1=time.perf_counter();mu,sigma=net.encode(t);torch.cuda.synchronize();timings.append(time.perf_counter()-t1)
            assert mu.shape==(1,8,60,60,40) and torch.isfinite(mu).all();zs.append(mu[0].cpu().numpy().astype(np.float16));del t,mu,sigma
        z=np.stack(zs);assert np.isfinite(z).all();dst=CACHE/r['role']/(r['patient']+'.npz');dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix('.partial')
        with tmp.open('wb') as f:np.savez_compressed(f,latent=z,label=y,flair=x[3],observed_brain_mask=x[0]!=0)
        tmp.replace(dst);save(dst.with_suffix('.json'),{**r,**meta,'recipe_sha256':recipe,'vae_sha256':m['vae_sha256'],'cache_sha256':sha(dst),'cache_bytes':dst.stat().st_size,'latent_shape':list(z.shape),'dtype':str(z.dtype),'script_sha256':sha(P/'extract.py'),'codec_io_sha256':sha(P/'codec_io.py'),'encode_seconds_per_sequence':timings,'patient_seconds':time.monotonic()-t0,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'source_sha256':{n:m['source_files'][n]['sha256'] for n in r['images']+[r['label']]}})
        count+=1;save(P/'status.json',{'status':'extracting','pid':os.getpid(),'completed':count,'total':500,'reused':72,'current_patient':r['patient'],'elapsed_seconds':time.monotonic()-start});print(f'{count}/500',flush=True)
    assert sha(weights)==m['vae_sha256'];del net;torch.cuda.empty_cache();save(P/'status.json',{'status':'fitting_training_only_statistics','completed':500,'total':500})
    index=finalize(m,recipe);save(P/'status.json',{'status':'complete','completed':500,'roles':{k:len(v) for k,v in m['patients'].items()},'reused':72,'newly_encoded_total':428,'statistics_fitted':True,'elapsed_seconds':time.monotonic()-start,'cache_bytes':sum(r['bytes'] for r in index),'index_sha256':sha(CACHE/'index.json'),'vae_sha256':sha(weights),'training_started':False})
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--reuse-only',action='store_true');args=a.parse_args()
    try:main(args.reuse_only)
    except Exception as e:save(P/'status.json',{'status':'failed','error_type':type(e).__name__,'error':str(e)});raise
