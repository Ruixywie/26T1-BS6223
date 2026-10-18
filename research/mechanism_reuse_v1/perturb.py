"""Deterministic spatial interventions; no image synthesis or model training."""
import hashlib
import numpy as np

def seed_for(patient,site,region):
    return 20261006+int(hashlib.sha256(f'{patient}/{site}/{region}'.encode()).hexdigest()[:8],16)

def directions(x,ids,seed):
    # x is [channels, spatial positions]; indices have no duplicates.
    assert x.ndim==2 and len(ids)>=2 and len(np.unique(ids))==len(ids)
    rng=np.random.default_rng(seed);v=x[:,ids].astype(np.float32)
    order=rng.permutation(len(ids))
    # A circular shift in a randomly ordered sequence is a derangement.
    donor=np.empty(len(ids),np.int64);donor[order]=np.roll(order,1)
    d=v[:,donor]-v
    noise=rng.normal(size=v.shape).astype(np.float32);noise-=noise.mean(1,keepdims=True)
    norms=np.sqrt(np.square(d.astype(np.float64)).sum(1))
    nn=np.sqrt(np.square(noise.astype(np.float64)).sum(1))
    noise=(noise*(norms/np.maximum(nn,1e-30))[:,None]).astype(np.float32)
    assert np.allclose(np.square(noise.astype(np.float64)).sum(1),norms**2,rtol=2e-6,atol=1e-8)
    return {'permutation':d,'noise':noise},donor

def apply(x,ids,d,alpha):
    y=x.copy();y[:,ids]+=np.float32(alpha)*d
    return y

def calibration():
    # Known crossed factors, not physical MRI and not a trained toy model.
    xyz=np.stack(np.meshgrid(*[np.linspace(-1,1,12)]*3,indexing='ij'))
    s0=(np.square(xyz).sum(0)<.4).astype(np.float32)
    s1=(np.square(xyz-np.array([.2,0,0])[:,None,None,None]).sum(0)<.4).astype(np.float32)
    eps=np.random.default_rng(17).normal(0,.01,s0.shape).astype(np.float32)
    images=[s0+eps,2*s0+eps,s1+eps,2*s1+eps]
    assert np.allclose(images[1]-images[0],s0,atol=2e-7)
    assert np.allclose(images[2]-images[0],s1-s0,atol=2e-7)
    x=np.stack([s0,xyz[0],xyz[1],xyz[2],eps]).reshape(5,-1).astype(np.float32)
    ids=np.flatnonzero(np.square(xyz).sum(0).ravel()<.7)
    ds,donor=directions(x,ids,11)
    y=apply(x,ids,ds['permutation'],1)
    assert np.allclose(y[:,ids],x[:,ids][:,donor],atol=1e-7)
    assert np.array_equal(apply(x,ids,ds['noise'],0),x)
    outside=np.ones(x.shape[1],bool);outside[ids]=False
    assert np.array_equal(y[:,outside],x[:,outside])
    for a in [.25,.75]:
        p=apply(x,ids,ds['permutation'],a)-x;n=apply(x,ids,ds['noise'],a)-x
        assert np.allclose(np.linalg.norm(p,axis=1),np.linalg.norm(n,axis=1),rtol=2e-5,atol=2e-6)
    return {'passed':True,'known_structure_appearance_pairs':True,'identical_noise_in_pairs':True,
            'spatial_support_preserved':True,'no_op_exact':True,'channelwise_perturbation_norm_match':True,
            'interpretation':'Auxiliary operator calibration only; no learned mechanism or physical MRI claim.'}
