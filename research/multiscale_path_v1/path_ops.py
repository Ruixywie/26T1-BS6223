"""Matched repair vectors; names specify the actual counterfactual states."""
import hashlib
import numpy as np
def seed(*parts):return int(hashlib.sha256('/'.join(map(str,parts)).encode()).hexdigest()[:8],16)
def repairs(delta,brain,random_seed):
 assert delta.ndim==2 and delta.shape[1]==brain.size
 rng=np.random.default_rng(random_seed);permuted=delta.copy();noise=delta.copy();partitions=[]
 for mask in [brain.ravel(),~brain.ravel()]:
  ids=np.flatnonzero(mask)
  if len(ids)<2:
   partitions.append({'cells':len(ids),'unpermuted':True});continue
  v=delta[:,ids];mu=v.mean(1,keepdims=True);res=v-mu
  order=rng.permutation(len(ids));donor=np.empty(len(ids),np.int64);donor[order]=np.roll(order,1)
  permuted[:,ids]=v[:,donor]
  z=rng.normal(size=v.shape).astype(np.float32);z-=z.mean(1,keepdims=True)
  target=np.sqrt((res.astype(np.float64)**2).sum(1));norm=np.sqrt((z.astype(np.float64)**2).sum(1))
  noise[:,ids]=mu+z*(target/np.maximum(norm,1e-30))[:,None]
  assert np.allclose(noise[:,ids].mean(1),v.mean(1),atol=2e-6,rtol=2e-5)
  assert np.allclose((noise[:,ids].astype(np.float64)**2).sum(1),(v.astype(np.float64)**2).sum(1),atol=1e-6,rtol=2e-5)
  partitions.append({'cells':len(ids),'unpermuted':False,'donor_sha256':hashlib.sha256(donor.tobytes()).hexdigest(),'donor_local_indices':donor.tolist()})
 return {'correct':delta.copy(),'shuffled':permuted,'random':noise}, {'seed':random_seed,'partitions':partitions,'matching':'Separate observed-brain/outside partitions; per-channel mean and L2. No matching of covariance or spatial smoothness.'}
def test():
 x=np.random.default_rng(3).normal(size=(8,40)).astype(np.float32);brain=np.arange(40)<23
 a,info=repairs(x,brain,7)
 assert np.array_equal(a['correct'],x)
 for k in ['shuffled','random']:
  assert np.allclose((a[k].astype(np.float64)**2).sum(1),(x.astype(np.float64)**2).sum(1),rtol=2e-5)
 for mask in [brain,~brain]:assert np.array_equal(np.sort(a['shuffled'][:,mask],axis=1),np.sort(x[:,mask],axis=1))
 return {'passed':True,'matched_channel_mean_l2_by_partition':True,'shuffled_vector_multiset_preserved':True}
if __name__=='__main__':print(test())
