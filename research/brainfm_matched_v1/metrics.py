"""Exact existing benchmark metric functions; no model/runtime imports."""
import numpy as np
from scipy.ndimage import binary_erosion,binary_dilation

def segmentation_metrics(pred,label):
    if pred.shape!=label.shape:raise ValueError('Prediction/label grid mismatch')
    result={}
    for c in range(1,5):
        a=pred==c;b=label==c;na=int(a.sum());nb=int(b.sum())
        result[str(c)]={'target_present':nb>0,'target_voxels':nb,'predicted_voxels':na,
          'positive_dice':float(2*np.logical_and(a,b).sum()/(na+nb)) if nb else None,
          'empty_false_positive_voxels':na if nb==0 else None}
    return result

def score(pred,a):
    truth=a['flair'];brain=a['observed_brain_mask'].astype(bool);lesion=a['label']>0
    masks=dict(brain=brain,lesion=lesion,boundary=lesion&~binary_erosion(lesion),normal=brain&~binary_dilation(lesion,iterations=2))
    err=pred-truth;bias=float(err[brain].mean());out={'brain_bias':bias}
    for name,mask in masks.items():
        out[name+'_mae']=float(np.abs(err[mask]).mean()) if mask.any() else None
        out[name+'_demeaned_mae']=float(np.abs(err[mask]-bias).mean()) if mask.any() else None
    ring=binary_dilation(lesion)&~binary_erosion(lesion)&brain
    n=0;total=0.
    for axis in range(3):
        sl=[slice(None)]*3;sr=sl.copy();sl[axis]=slice(None,-1);sr[axis]=slice(1,None)
        valid=ring[tuple(sl)]|ring[tuple(sr)]
        d=np.abs(np.diff(pred,axis=axis)-np.diff(truth,axis=axis))[valid]
        n+=d.size;total+=float(d.sum(dtype=np.float64))
    out['boundary_gradient_mae']=total/n if n else None
    return out
