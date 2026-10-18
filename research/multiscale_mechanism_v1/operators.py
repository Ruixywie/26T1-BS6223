"""Deterministic offline interventions; no target enters the model forward."""
import hashlib,itertools
import numpy as np
from scipy.ndimage import binary_dilation,binary_erosion,gaussian_filter
SCALES=('fine','middle','coarse')
def seed(*parts):return int(hashlib.sha256('/'.join(map(str,parts)).encode()).hexdigest()[:8],16)
def masks(y,brain):
 lesion=y>0; boundary=lesion&~binary_erosion(lesion,iterations=2)
 return {'brain':brain,'lesion':lesion,'boundary':boundary,'interior':lesion&~boundary,
         'perilesion':binary_dilation(lesion,iterations=3)&brain&~lesion,
         'remote_normal':brain&~binary_dilation(lesion,iterations=8)}
def pool(mask,grid):
 a=np.pad(mask.astype(np.float32),[(0,0),(0,0),(0,5)])
 assert all(a.shape[i]%grid[i]==0 for i in range(3))
 return a.reshape(tuple(v for i in range(3) for v in (grid[i],a.shape[i]//grid[i]))).mean((1,3,5))
def regions(y,brain,grid,pid,site):
 ms=masks(y,brain);bm=pool(brain,grid)>=.5
 lesion=bm&(pool(ms['lesion'],grid)>=.125)
 out={'lesion':np.flatnonzero(lesion)}
 n=len(out['lesion']);rng=np.random.default_rng(seed(pid,site,'region'))
 for name in ['perilesion','remote_normal']:
  candidates=np.flatnonzero(bm&(pool(ms[name],grid)>=.125)&~lesion)
  # Fixed sampling; no fabricated equal-count region when insufficient cells.
  out[name]=np.sort(rng.choice(candidates,min(n,len(candidates)),replace=False)) if n else candidates[:0]
 return out,{k:{'cells':len(v),'eligible':len(v)>=2,'count_matches_lesion':len(v)==n,'indices':v.tolist()} for k,v in out.items()}
def cnorm(x):return np.sqrt(np.square(x.astype(np.float64)).sum(1))
def match(d,target):
 d=d-d.mean(1,keepdims=True);n=cnorm(d)
 return (d*(target/np.maximum(n,1e-30))[:,None]).astype(np.float32)
def bank(x,grid,ids,random_seed):
 assert len(ids)>=2 and len(np.unique(ids))==len(ids)
 rng=np.random.default_rng(random_seed);v=x[:,ids];n=len(ids)
 order=rng.permutation(n);donor=np.empty(n,np.int64);donor[order]=np.roll(order,1)
 assert (donor!=np.arange(n)).all()
 perm=v[:,donor]-v;target=cnorm(perm)
 iid=match(rng.normal(size=v.shape).astype(np.float32),target)
 field=rng.normal(size=(x.shape[0],*grid)).astype(np.float32)
 corr=gaussian_filter(field,sigma=(0,1,1,1),mode='reflect').reshape(x.shape)[:,ids]
 corr=match(corr,target)
 residual=v-v.mean(1,keepdims=True)
 scale=np.minimum(.75*target/np.maximum(cnorm(residual),1e-30),1)
 xyz=np.stack(np.unravel_index(ids,grid),1);voxel_step=np.array([240,240,160])/np.array(grid)
 distance=np.linalg.norm((xyz[donor]-xyz)*voxel_step,axis=1)
 cosine=(v*v[:,donor]).sum(0)/np.maximum(np.linalg.norm(v,axis=0)*np.linalg.norm(v[:,donor],axis=0),1e-30)
 return {'pure':v[:,donor].copy(),'mixed':perm,'iid':iid,'correlated':corr,'shrink':-residual*scale[:,None]}, {
  'seed':random_seed,'donor_indices':donor.tolist(),'donor_sha256':hashlib.sha256(donor.tobytes()).hexdigest(),
  'mean_move_image_voxels':float(distance.mean()),'min_move_image_voxels':float(distance.min()),
  'mean_donor_cosine':float(cosine.mean()),'shrink_beta_min':float((1-scale).min()),
  'shrink_clipped_channels':int((.75*target>cnorm(residual)).sum()),
  'correlation_sigma_native_cells':1,'image_voxel_step':voxel_step.tolist(),
  'target_per_channel_l2':target.tolist()}
def change(x,ids,dirs,kind,dose):
 out=x.copy()
 if kind=='pure':out[:,ids]=dirs['pure']
 elif kind=='shrink':out[:,ids]+=dirs['shrink']
 else:out[:,ids]+=np.float32(dose)*dirs[kind]
 return out
def statistics(x,grid,ids):
 v=x[:,ids];mask=np.zeros(np.prod(grid),bool);mask[ids]=True;mask=mask.reshape(grid)
 a=x.reshape(x.shape[0],*grid);sums=0.;pairs=0
 for axis in range(3):
  left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
  valid=mask[tuple(left)]&mask[tuple(right)]
  if valid.any():
   delta=(a[(slice(None),*left)]-a[(slice(None),*right)])[:,valid]
   sums+=float(np.square(delta.astype(np.float64)).sum());pairs+=delta.size
 # Spectrum of zero-masked, ROI-centred field. Boundary of support is a confound, reported.
 centered=np.zeros_like(x);centered[:,ids]=v-v.mean(1,keepdims=True)
 spec=np.fft.rfftn(centered.reshape(x.shape[0],*grid),axes=(1,2,3));power=(np.abs(spec)**2).sum(0)
 freq=np.meshgrid(np.fft.fftfreq(grid[0]),np.fft.fftfreq(grid[1]),np.fft.rfftfreq(grid[2]),indexing='ij')
 high=np.sqrt(sum(f*f for f in freq))>=.25
 return {'mean':v.mean(1).tolist(),'variance':v.var(1).tolist(),'rms':float(np.sqrt(np.mean(v.astype(np.float64)**2))),
  'neighbor_squared_difference':sums/pairs if pairs else None,'neighbor_scalar_pairs':pairs,
  'masked_centered_spectral_high_fraction':float(power[high].sum()/max(power.sum(),1e-30)),
  'spectrum_note':'Native-grid frequencies; masked ROI boundary contributes; not an anatomical frequency decomposition.'}
def conditions(role):
 out=[{'name':'clean'},{'name':'noop'}]
 def add(sites,region,kind,dose):out.append({'name':'+'.join(sites)+'_'+region+'_'+kind+'_'+str(dose),'sites':list(sites),'region':region,'kind':kind,'dose':dose})
 if role=='train':
  for s in SCALES:
   add([s],'lesion','pure',1);add([s],'lesion','mixed',.25)
  add(['coarse'],'lesion','mean_transfer',.25)
 else:
  for s in SCALES:
   for k,d in [('pure',1),('mixed',.25),('mixed',.75),('iid',.25),('iid',.75),('correlated',.25),('correlated',.75),('shrink',.75)]:add([s],'lesion',k,d)
   for region in ['perilesion','remote_normal']:
    for k in ['mixed','correlated']:add([s],region,k,.25)
  for k in ['mean_transfer','mean_random_sign']:add(['coarse'],'lesion',k,.25)
  for k in ['mixed','correlated']:
   for size in [2,3]:
    for ss in itertools.combinations(SCALES,size):add(ss,'lesion',k,.25)
 out.append({'name':'replay'})
 assert len(out)==(10 if role=='train' else 49)
 return out
def test():
 grid=(6,6,6);rng=np.random.default_rng(9);x=rng.normal(size=(4,216)).astype(np.float32);ids=np.arange(40,150)
 ds,info=bank(x,grid,ids,29);out=change(x,ids,ds,'pure',1);outside=np.ones(216,bool);outside[ids]=False
 assert np.array_equal(out[:,outside],x[:,outside]);assert np.array_equal(out[:,ids],x[:,ids][:,info['donor_indices']])
 for k in ['mixed','iid','correlated']:
  assert np.array_equal(change(x,ids,ds,k,0),x)
  assert np.allclose(cnorm(ds[k]),cnorm(ds['mixed']),rtol=2e-6,atol=1e-6)
 shr=change(x,ids,ds,'shrink',.75)[:,ids]
 assert np.allclose(shr.mean(1),x[:,ids].mean(1),atol=2e-7)
 assert (shr.var(1)<=x[:,ids].var(1)+1e-6).all()
 assert len(conditions('train'))==10 and len(conditions('discovery'))==49
 return {'passed':True,'pure_multiset_and_support':True,'zero_dose_exact':True,'channel_energy_match':True,'shrink_no_negative_beta':True,'maximum_configurations':8*10+12*49}
if __name__=='__main__':print(test())
