"""Patient-level reporting primitives and label-free full-grid window layout."""
import itertools
import numpy as np

def window_layout(shape,size=96,stride=48):
    padded=tuple(max(size,((int(n)+7)//8)*8) for n in shape)
    axes=[]
    for n in padded:
        starts=list(range(0,n-size+1,stride))
        if starts[-1]!=n-size:starts.append(n-size)
        assert all(s%4==0 for s in starts)
        axes.append(starts)
    return padded,list(itertools.product(*axes))

def blend_weight(size=96):
    x=np.linspace(-1,1,size,dtype=np.float32)
    w=np.exp(-.5*(x/.45)**2)
    return np.maximum(w[:,None,None]*w[None,:,None]*w[None,None,:],1e-5)

def segmentation_metrics(pred,label):
    if pred.shape!=label.shape:raise ValueError('Prediction/label grid mismatch')
    result={}
    for c in range(1,5):
        a=pred==c;b=label==c;na=int(a.sum());nb=int(b.sum())
        result[str(c)]={'target_present':nb>0,'target_voxels':nb,'predicted_voxels':na,
          'positive_dice':float(2*np.logical_and(a,b).sum()/(na+nb)) if nb else None,
          'empty_false_positive_voxels':na if nb==0 else None}
    return result

def synthesis_metrics(pred,truth,known,label):
    """Offline scoring only: target and labels never define inference inputs."""
    from scipy.ndimage import binary_erosion
    if pred.shape!=truth.shape or label.shape!=truth.shape or known.shape!=(3,*truth.shape):
        raise ValueError('Evaluation grid mismatch')
    error=np.abs(pred.astype(np.float32)-truth.astype(np.float32))
    brain=np.any(known!=0,axis=0);lesion=label>0;rim=lesion&~binary_erosion(lesion)
    def score(mask):return float(error[mask].mean()) if mask.any() else None
    return {'brain_mae':score(brain),'lesion_mae':score(lesion),'boundary_mae':score(rim),
            'class_mae':{str(c):score(label==c) for c in range(1,5)}}

def verify():
    padded,starts=window_layout((240,240,155));assert padded==(240,240,160) and len(starts)==48
    counts=np.zeros(padded,np.float32);recon=np.zeros(padded,np.float32);w=blend_weight()
    for start in starts:
        sl=tuple(slice(s,s+96) for s in start);counts[sl]+=w;recon[sl]+=w*3
    assert counts.min()>0 and np.max(np.abs(recon/counts-3))<2e-6
    empty=np.zeros((3,3,3),np.uint8);pred=empty.copy();pred[0,0,0]=1
    r=segmentation_metrics(pred,empty)
    assert r['1']['positive_dice'] is None and r['1']['empty_false_positive_voxels']==1
    sy=synthesis_metrics(np.ones((3,3,3)),empty,np.ones((3,3,3,3)),empty)
    assert sy['brain_mae']==1 and sy['lesion_mae'] is None
    return {'windows_96':len(starts),'padded_shape':padded,'full_grid_coverage':True,
            'weighted_constant_reconstruction':True,'empty_classes_excluded_from_positive_dice':True}

if __name__=='__main__':
    from prepare_study import save
    result=verify();save('evaluation_preflight.json',result);print(result)
