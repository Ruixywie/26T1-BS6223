"""Single preregistered imbalance-aware recipe; original full-volume operations."""
import sys,math
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent/'brainfm_matched_v1'
sys.path.insert(0,str(BASE))
import runtime as original
import torch
from torch.nn import functional as F
prepare=original.prepare;tensors=original.tensors;optimizer=original.optimizer
read=original.read;save=original.save;rng=original.rng;restore_rng=original.restore_rng
def segmentation(logits,y):
    logits=logits.float();voxel_ce=F.cross_entropy(logits,y,reduction='none')
    ce=voxel_ce.mean();prob=logits.softmax(1);terms=[];class_ce=[]
    for k in range(5):
        mask=y==k
        if mask.any():
            class_ce.append(voxel_ce[mask].mean())
            if k:
                v=prob[:,k];terms.append(1-(2*v[mask].sum()+1e-5)/(v.sum()+mask.sum()+1e-5))
    cb=torch.stack(class_ce).mean();dice=torch.stack(terms).mean() if terms else prob.sum()*0
    return .5*ce+.5*cb+dice,dict(voxel_ce=ce,class_balanced_ce=cb,dice_loss=dice)
def losses(logits,pred,truth,y,masks):
    seg,parts=segmentation(logits[...,:155],y)
    err=(pred[0,0,...,:155].float()-truth).abs()
    mae=[err[m].mean() if m.any() else err.sum()*0 for m in masks]
    gen=sum(mae)/3;rec={k:float(v.detach()) for k,v in parts.items()}
    rec.update(seg_loss=float(seg.detach()),gen_loss=float(gen.detach()),brain_mae=float(mae[0].detach()),lesion_mae=float(mae[1].detach()),boundary_mae=float(mae[2].detach()))
    return seg+gen,rec
def update(m,opt,a):
    torch.cuda.empty_cache()
    original.losses=losses
    return original.update(m,opt,a)
def schedule(opt,step,total):
    # First 200 steps linearly ramp from 10% to full LR, then cosine to 10%.
    factor=.1+.9*(step+1)/200 if step<200 else .1+.9*.5*(1+math.cos(math.pi*(step-200)/(total-200)))
    for group,base in zip(opt.param_groups,[1e-4,1e-3]):group['lr']=base*factor
    return factor
def cpu_contracts():
    torch.manual_seed(101)
    z=torch.randn(1,5,2,3,4,requires_grad=True);y=torch.arange(24).remainder(5).reshape(1,2,3,4)
    loss,p=segmentation(z,y)
    logp=z.log_softmax(1);nll=-logp.gather(1,y[:,None]).squeeze(1)
    counts=torch.bincount(y.flatten(),minlength=5).float();w=counts.sum()/counts/5
    weighted=(nll*w[y]).mean();assert torch.allclose(p['class_balanced_ce'],weighted,atol=1e-6)
    loss.backward();assert torch.isfinite(z.grad).all() and z.grad.abs().sum()>0
    perfect=F.one_hot(y,5).movedim(-1,1).float()*24-12
    ideal,_=segmentation(perfect,y);assert ideal<1e-6
    absent_y=torch.zeros_like(y);absent,_=segmentation(z.detach(),absent_y);assert torch.isfinite(absent)
    return dict(passed=True,weighted_ce_absolute_error=float((p['class_balanced_ce']-weighted).abs().detach()),ideal_loss=float(ideal),background_only_finite=True)
