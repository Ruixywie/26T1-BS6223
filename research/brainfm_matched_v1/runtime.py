import json,time,hashlib,random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import binary_erosion
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
def prepare(cases,pid):
    x,aff=cases.observed(pid);truth,y=cases.targets(pid,aff)
    masks=np.stack([x[0]!=0,y>0,(y>0)&~binary_erosion(y>0)])
    return x,truth,y,masks
def tensors(a):
    x,f,y,m=a
    return (torch.from_numpy(np.pad(x,[(0,0),(0,0),(0,0),(0,5)])[None]).cuda(),
            torch.from_numpy(f).cuda(),torch.from_numpy(y.astype(np.int64)[None]).cuda(),torch.from_numpy(m).cuda())
def losses(logits,pred,truth,y,masks):
    logits=logits[...,:155].float();pred=pred[0,0,...,:155].float()
    ce=F.cross_entropy(logits,y);prob=logits.softmax(1);terms=[]
    for k in range(1,5):
        mask=y==k
        if mask.any():
            v=prob[:,k];terms.append(1-(2*v[mask].sum()+1e-5)/(v.sum()+mask.sum()+1e-5))
    dice=torch.stack(terms).mean() if terms else prob.sum()*0
    err=(pred-truth).abs();mae=[err[m].mean() if m.any() else err.sum()*0 for m in masks]
    gen=sum(mae)/3;seg=ce+dice
    return seg+gen,{'seg_loss':float(seg.detach()),'ce':float(ce.detach()),'dice_loss':float(dice.detach()),'gen_loss':float(gen.detach()),'brain_mae':float(mae[0].detach()),'lesion_mae':float(mae[1].detach()),'boundary_mae':float(mae[2].detach())}
def optimizer(m):
    new=list(m.head.final_conv_segmentation.parameters());old=list(m.backbone.parameters())+list(m.head.final_conv_FLAIR.parameters())
    return torch.optim.AdamW([{'params':old,'lr':1e-4,'name':'pretrained'},{'params':new,'lr':1e-3,'name':'new_segmentation'}],weight_decay=.01,foreach=False)
def update(m,opt,a):
    t=time.monotonic();m.train();opt.zero_grad(set_to_none=True);x,f,y,masks=tensors(a);torch.cuda.reset_peak_memory_stats()
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        with torch.autocast('cuda',dtype=torch.bfloat16):seg,gen=m(x)
        loss,rec=losses(seg,gen,f,y,masks)
    assert torch.isfinite(loss),'Nonfinite loss';loss.backward()
    groups={'encoder':m.backbone.encoders.parameters(),'decoder':m.backbone.decoders.parameters(),'seg_head':m.head.final_conv_segmentation.parameters(),'flair_head':m.head.final_conv_FLAIR.parameters()}
    grads={n:float(sum((p.grad.float().square().sum() for p in ps if p.grad is not None),torch.zeros((),device='cuda')).sqrt()) for n,ps in groups.items()}
    assert all(np.isfinite(v) and v>0 for v in grads.values()),grads
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);assert torch.isfinite(norm),'Nonfinite gradients'
    opt.step();opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
    rec.update(seconds=time.monotonic()-t,gradient_l2=grads,gradient_norm=float(norm),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    return rec
def rng():return {'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(q):
    random.setstate(q['python']);np.random.set_state(q['numpy']);torch.set_rng_state(q['cpu']);torch.cuda.set_rng_state_all(q['cuda'])
