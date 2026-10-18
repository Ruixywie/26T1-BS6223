"""Frozen adapted VAE full-volume extraction, resumable and training-only statistics."""
import argparse,fcntl,hashlib,json,os,time
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import AutoencoderKL
HERE=Path(__file__).resolve().parent
CACHE=HERE/'cache'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
def normalize(v):
    assert np.isfinite(v).all()
    lo,hi=np.percentile(v,[0,99.5]);assert hi-lo>1e-6
    return ((v-lo)/(hi-lo)).astype(np.float32),[float(lo),float(hi)]
def load_raw(row,manifest):
    paths=row['images']+[row['label']]
    for p in paths:assert sha(HERE/p)==manifest['source_files'][p]['sha256'],p
    ni=[nib.load(HERE/p) for p in paths]
    assert all(n.shape==ni[0].shape and np.allclose(n.affine,ni[0].affine,atol=1e-4) for n in ni)
    assert ni[0].shape==(240,240,155) and np.allclose(ni[0].header.get_zooms()[:3],1)
    affine=ni[0].affine.copy();ni=[nib.as_closest_canonical(n) for n in ni]
    assert all(nib.aff2axcodes(n.affine)==('R','A','S') for n in ni)
    x=[];params=[]
    for n in ni[:4]:
        v,p=normalize(np.asarray(n.dataobj,dtype=np.float32));x.append(v);params.append(p)
    label=np.asarray(ni[-1].dataobj)
    assert np.isfinite(label).all() and np.equal(label,np.rint(label)).all() and set(np.unique(label))<=set(range(5))
    y=np.asarray(manifest['raw_to_canonical'],np.uint8)[label.astype(np.uint8)]
    return np.stack(x),y,{'normalization':params,'source_affine':affine.tolist(),'working_affine':ni[0].affine.tolist(),'loader':'original NIfTI, hashes verified'}
def load_fixture(row,manifest):
    root=HERE.parent/'full_vae_check';meta=read(root/'input_metadata.json')
    assert row['patient']==meta['patient'] and row['role']==meta['role'] and row['visit']==meta['visit']
    for p in row['images']+[row['label']]:
        source=manifest['source_files'][p]
        assert meta['source_sha256'][source['source']]==source['sha256']
    verified=read(root/'installation_verified.json');entry=next(v for v in verified['files'] if v['path']=='input_fixture.npz')
    assert sha(root/'input_fixture.npz')==entry['sha256']
    with np.load(root/'input_fixture.npz',allow_pickle=False) as a:x=a['images'];y=a['label']
    return x,y,{'normalization':meta['normalization'],'source_affine':meta['source_affine'],'working_affine':meta['working_affine'],'loader':'verified existing FP32 fixture; exact source SHA and visit matches input manifest'}
def model(weights):
    net=AutoencoderKL(spatial_dims=3,in_channels=1,out_channels=1,latent_channels=8,channels=(64,128,256),num_res_blocks=2,norm_num_groups=32,norm_eps=1e-6,attention_levels=(False,False,False),with_encoder_nonlocal_attn=False,with_decoder_nonlocal_attn=False,include_fc=False).cuda().eval()
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    for p in net.parameters():p.requires_grad_(False)
    return net
def case_valid(path,recipe_sha):
    if not path.exists() or not path.with_suffix('.json').exists():return False
    m=read(path.with_suffix('.json'))
    assert m['recipe_sha256']==recipe_sha and sha(path)==m['cache_sha256'],'Existing cache does not match recipe/hash'
    return True
@torch.inference_mode()
def main(fixture_only=False):
    lock=(HERE/'extract.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic();manifest=read(HERE/'input_manifest.json');recipe_sha=sha(HERE/'input_manifest.json')
    pids=manifest['patients'];assert len(pids['train'])==64 and len(pids['discovery'])==8 and not set(pids['train'])&set(pids['discovery'])
    CACHE.mkdir(exist_ok=True)
    if (CACHE/'recipe.json').exists():assert read(CACHE/'recipe.json')==manifest
    else:save(CACHE/'recipe.json',manifest)
    weights=HERE.parent/'full_vae_check/adapted_vae.pt';assert sha(weights)==manifest['vae_sha256']
    rows=manifest['records']
    if fixture_only:rows=[r for r in rows if r['patient']==read(HERE.parent/'full_vae_check/input_metadata.json')['patient']];assert len(rows)==1
    missing=[p for r in rows for p in r['images']+[r['label']] if not (HERE/p).exists()]
    if missing and not fixture_only:
        save(HERE/'status.json',{'status':'awaiting_source_upload','missing_files':len(missing),'patients_requested':72,'extraction_started':False});return
    torch.set_num_threads(4);torch.manual_seed(41004);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.88)
    net=model(weights);assert not any(p.requires_grad for p in net.parameters())
    count=0
    for r in rows:
        if time.monotonic()-start>1200:raise TimeoutError('1200s bound; finished patients retained for resume')
        p=CACHE/r['role']/(r['patient']+'.npz');p.parent.mkdir(exist_ok=True)
        if not case_valid(p,recipe_sha):
            t0=time.monotonic();x,y,meta=load_fixture(r,manifest) if fixture_only else load_raw(r,manifest)
            assert x.shape==(4,240,240,155) and y.shape==(240,240,155)
            zs=[];timings=[]
            torch.cuda.reset_peak_memory_stats()
            for v in x:
                t=torch.from_numpy(np.pad(v,[(0,0),(0,0),(0,5)])[None,None]).cuda()
                torch.cuda.synchronize();t1=time.perf_counter();mu,sigma=net.encode(t);torch.cuda.synchronize();timings.append(time.perf_counter()-t1)
                assert mu.shape==(1,8,60,60,40) and torch.isfinite(mu).all()
                zs.append(mu[0].cpu().numpy().astype(np.float16));del t,mu,sigma
            z=np.stack(zs);assert np.isfinite(z).all()
            tmp=p.with_suffix('.partial')
            with tmp.open('wb') as f:np.savez_compressed(f,latent=z,label=y,flair=x[3],observed_brain_mask=x[0]!=0)
            tmp.replace(p)
            save(p.with_suffix('.json'),{**r,**meta,'recipe_sha256':recipe_sha,'vae_sha256':manifest['vae_sha256'],
                 'cache_sha256':sha(p),'cache_bytes':p.stat().st_size,'latent_shape':list(z.shape),'dtype':str(z.dtype),
                 'script_sha256':sha(Path(__file__)),'encode_seconds_per_sequence':timings,
                 'patient_seconds':time.monotonic()-t0,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                 'source_sha256':{q:manifest['source_files'][q]['sha256'] for q in r['images']+[r['label']]}})
        count+=1
        save(HERE/'status.json',{'status':'extracting','pid':os.getpid(),'completed_in_run':count,'requested_in_run':len(rows),'current_patient':r['patient'],'elapsed_seconds':time.monotonic()-start,'fixture_only':fixture_only})
        print(json.dumps({'completed':count,'total':len(rows),'seconds':round(time.monotonic()-start,2)}),flush=True)
    assert sha(weights)==manifest['vae_sha256']
    if fixture_only:
        save(HERE/'fixture_preflight.json',{'status':'complete','patients':1,'recipe_sha256':recipe_sha,'path':str(p),'cache_sha256':sha(p),'seconds':time.monotonic()-start,'statistics_fitted':False})
        save(HERE/'status.json',{'status':'fixture_preflight_complete_awaiting_full_sources','completed':1,'total':72,'statistics_fitted':False});return
    # Recompute once from all committed cache files. No partial/cohort-specific scaling.
    del net;torch.cuda.empty_cache()
    n=0;mean=np.zeros((4,8),np.float64);m2=mean.copy();index=[]
    for r in manifest['records']:
        p=CACHE/r['role']/(r['patient']+'.npz');assert case_valid(p,recipe_sha)
        with np.load(p,allow_pickle=False) as f:
            z=f['latent'].astype(np.float64);assert z.shape==(4,8,60,60,40)
            assert f['label'].shape==(240,240,155) and f['flair'].dtype==np.float32
            if r['role']=='train':
                k=int(np.prod(z.shape[2:]));cm=z.mean((2,3,4));cv=z.var((2,3,4));delta=cm-mean
                m2+=cv*k+delta**2*n*k/(n+k);mean+=delta*k/(n+k);n+=k
        index.append({'path':str(p.relative_to(CACHE)),'patient':r['patient'],'role':r['role'],'sha256':sha(p),'bytes':p.stat().st_size})
    assert n==64*60*60*40
    std=np.sqrt(m2/n);assert np.isfinite(std).all() and (std>1e-6).all()
    stats={'version':'modality-channel-population-zscore-v1','mean':mean.tolist(),'std':std.tolist(),
           'fitted_patients':pids['train'],'count_patients':64,'voxels_per_channel':n,'modality_order':manifest['modality_order'],
           'recipe_sha256':recipe_sha,'source':'FP16 stored latents from training only; FP64 Welford combination',
           'site_policy':'All sites including background and padded boundary; equal patient weight because identical grid sizes',
           'inverse':'z = z_standardized * std + mean before frozen VAE decode',
           'development_or_locked_used_for_fit':False}
    save(CACHE/'latent_stats.json',stats)
    # Independently verify aggregate training mean and variance after applying the saved constants.
    s=np.zeros((4,8),np.float64);ss=s.copy();roundtrip=0.
    for r in index:
        if r['role']!='train':continue
        with np.load(CACHE/r['path'],allow_pickle=False) as f:z=f['latent'].astype(np.float64)
        a=(z-mean[:,:,None,None,None])/std[:,:,None,None,None]
        s+=a.sum((2,3,4));ss+=(a*a).sum((2,3,4))
        roundtrip=max(roundtrip,float(np.abs(a*std[:,:,None,None,None]+mean[:,:,None,None,None]-z).max()))
    assert np.abs(s/n).max()<1e-10 and np.abs(ss/n-1).max()<1e-10 and roundtrip<1e-10
    audit={'train_standardized_max_abs_mean':float(np.abs(s/n).max()),'train_standardized_max_second_moment_error':float(np.abs(ss/n-1).max()),'float64_inverse_max_abs_error':roundtrip,'weights_unchanged':True,'patient_roles_disjoint':True}
    save(CACHE/'statistics_audit.json',audit)
    save(CACHE/'index.json',{'status':'complete','recipe_sha256':recipe_sha,'patients':pids,'files':index,'stats_sha256':sha(CACHE/'latent_stats.json'),'stats_path':'latent_stats.json','statistics_audit':audit})
    save(HERE/'status.json',{'status':'complete','completed':72,'train':64,'discovery':8,'statistics_fitted':True,'elapsed_seconds':time.monotonic()-start,'cache_bytes':sum(r['bytes'] for r in index),'index_sha256':sha(CACHE/'index.json')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture-only',action='store_true');args=p.parse_args()
    try:main(args.fixture_only)
    except Exception as e:
        save(HERE/'status.json',{'status':'failed','error_type':type(e).__name__,'error':str(e)});raise
