"""Candidate common DiT with image-free output heads; frozen VAE lives outside."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from vendor.dit import DiT

def patchify(x,p):
    b,c,n,h,w=x.shape
    if p<=0 or any(s%p for s in (n,h,w)):raise ValueError('Each spatial size must be divisible by patch size')
    gn,gh,gw=n//p,h//p,w//p
    return x.reshape(b,c,gn,p,gh,p,gw,p).permute(0,2,4,6,1,3,5,7).reshape(b,gn*gh*gw,c*p**3)

def unpatchify(x,p,c,grid=None):
    b,n,d=x.shape
    if grid is None:
        g=round(n**(1/3));grid=(g,g,g)
    if len(grid)!=3 or math.prod(grid)!=n or d!=c*p**3:raise ValueError('Explicit token grid and feature size must match tokens')
    gn,gh,gw=grid
    return x.reshape(b,gn,gh,gw,c,p,p,p).permute(0,4,1,5,2,6,3,7).reshape(b,c,gn*p,gh*p,gw*p)

class MRIModel(nn.Module):
    def __init__(self,dim=192,depth=6,heads=6,patch=2,grad_checkpoint=True,seg_readout="target"):
        super().__init__();assert seg_readout in ("source","target");self.seg_readout=seg_readout;self.dim=dim;self.patch=patch;self.grad_checkpoint=grad_checkpoint
        assert dim%6==0
        self.source=nn.Linear(24*patch**3,dim)
        self.target=nn.Linear(8*patch**3,dim)
        self.types=nn.Embedding(2,dim);self.tasks=nn.Embedding(2,dim)
        self.clock=nn.Sequential(nn.Linear(1,dim),nn.SiLU(),nn.Linear(dim,dim))
        self.core=DiT(dim,depth,heads,4,dim,grad_checkpoint=False)
        self.gen_head=nn.Linear(dim,8*patch**3)
        self.seg_projection=nn.Linear(dim,32*patch**3)
        self.seg_decoder=nn.Sequential(nn.Conv3d(32,32,3,padding=1),nn.GroupNorm(8,32),nn.SiLU(),
          nn.ConvTranspose3d(32,16,2,stride=2),nn.GroupNorm(4,16),nn.SiLU(),
          nn.Conv3d(16,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
          nn.ConvTranspose3d(16,8,2,stride=2),nn.GroupNorm(4,8),nn.SiLU(),nn.Conv3d(8,5,1))

    def position(self,g,device,dtype):
        grid=(g,g,g) if isinstance(g,int) else tuple(g)
        xyz=torch.stack(torch.meshgrid(*[torch.linspace(-1,1,s,device=device) for s in grid],indexing='ij'),-1).reshape(-1,3)
        freq=torch.arange(1,self.dim//6+1,device=device)[None,None,:]*math.pi
        return torch.cat([(xyz[:,:,None]*freq).sin(),(xyz[:,:,None]*freq).cos()],-1).reshape(math.prod(grid),self.dim).to(dtype)

    def forward(self,known,task,noisy=None,t=None,trace=False,intervene=None):
        if known.ndim!=5 or known.shape[1]!=24:raise ValueError('Expected 3 x 8 observed latent channels')
        if task not in ('seg','gen'):raise ValueError(task)
        b=known.shape[0];grid=tuple(s//self.patch for s in known.shape[2:]);n=math.prod(grid)
        if task=='seg':
            noisy=torch.zeros((b,8,*known.shape[2:]),device=known.device,dtype=known.dtype)
            t=torch.zeros(b,device=known.device,dtype=known.dtype)
        elif noisy is None or t is None:raise ValueError('Explicit noisy target and time required')
        if noisy.shape!=(b,8,*known.shape[2:]) or t.shape!=(b,):raise ValueError('Target shape and time must match observed batch/grid')
        pos=self.position(grid,known.device,known.dtype)
        x=torch.cat([self.source(patchify(known,self.patch))+pos+self.types.weight[0],
                     self.target(patchify(noisy,self.patch))+pos+self.types.weight[1]],1)
        cond=(self.tasks.weight[int(task=='gen')]+self.clock(t[:,None]))[:,None,:].expand_as(x)
        states=[]
        for i,block in enumerate(self.core.blocks):
            x=checkpoint(block,x,cond,use_reentrant=False) if self.grad_checkpoint and self.training else block(x,cond)
            if intervene is not None:x=intervene(i,x)
            if trace:states.append(x.detach().clone())
        h=self.core.norm_out(x[:,:n] if task=="seg" and self.seg_readout=="source" else x[:,n:])
        out=(unpatchify(self.gen_head(h),self.patch,8,grid) if task=='gen' else
             self.seg_decoder(unpatchify(self.seg_projection(h),self.patch,32,grid)))
        return (out,states) if trace else out

def segmentation_loss(logits,label):
    ce=F.cross_entropy(logits.float(),label)
    probs=logits.float().softmax(1)
    one=F.one_hot(label,5).movedim(-1,1).float()
    dims=(2,3,4);present=one.sum(dims)[:,1:]>0
    dice=(2*(probs*one).sum(dims)+1e-5)/(probs.sum(dims)+one.sum(dims)+1e-5)
    # No perfect score reward for a background-only target; CE still penalizes false positives.
    dl=(1-dice[:,1:])[present].mean() if present.any() else probs.sum()*0
    return ce+dl
