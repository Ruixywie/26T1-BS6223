"""Final joint model. Tensor operations and state-dict keys retained from research/.

Packaging change only: no historical initial checkpoint is needed to construct
the module before loading its final weights. Volumes are not resized here.
"""
import math, copy, types
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .dit import DiT, Attention

class ConvResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)

def position(grid, dim, device, dtype):
    xyz = torch.stack(torch.meshgrid(*[
        torch.linspace(-1, 1, s, device=device) for s in grid
    ], indexing='ij'), -1).reshape(-1, 3)
    freq = torch.arange(1, dim // 6 + 1, device=device) * math.pi
    phase = xyz[..., None] * freq
    p = torch.cat([phase.sin(), phase.cos()], -1).reshape(math.prod(grid), -1)
    return F.pad(p, (0, dim-p.shape[-1])).to(dtype)

class SpatialAttention(nn.Module):
    def __init__(self, dim, heads=4, window=None):
        super().__init__()
        self.dim, self.heads, self.window = dim, heads, window
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3*dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))

    def forward(self, x):
        b,c,gx,gy,gz = x.shape
        if self.window:
            w = self.window
            assert all(g % w == 0 for g in (gx,gy,gz))
            z = x.permute(0,2,3,4,1).reshape(b,gx//w,w,gy//w,w,gz//w,w,c)
            z = z.permute(0,1,3,5,2,4,6,7).reshape(-1,w**3,c)
        else:
            z = x.flatten(2).transpose(1,2)
        n,t,_ = z.shape
        q,k,v = self.qkv(self.norm1(z)).reshape(n,t,3,self.heads,c//self.heads).permute(2,0,3,1,4).unbind(0)
        a = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,c)
        z = z+self.proj(a)
        z = z+self.mlp(self.norm2(z))
        if self.window:
            z = z.reshape(b,gx//w,gy//w,gz//w,w,w,w,c).permute(0,1,4,2,5,3,6,7)
            return z.reshape(b,gx,gy,gz,c).permute(0,4,1,2,3).contiguous()
        return z.transpose(1,2).reshape(b,c,gx,gy,gz)

class ObservationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv3d(24,32,3,padding=1)
        self.fine = ConvResidual(32)
        self.down1 = nn.Conv3d(32,64,2,stride=2)
        self.middle = ConvResidual(64)
        self.local = nn.ModuleList([SpatialAttention(64,4,5) for _ in range(2)])
        self.down2 = nn.Conv3d(64,128,2,stride=2)
        self.coarse = ConvResidual(128)
        self.global_blocks = nn.ModuleList([SpatialAttention(128,4) for _ in range(2)])
        self.grad_checkpoint = True

    def run(self, module, x):
        return checkpoint(module,x,use_reentrant=False) if self.grad_checkpoint and self.training else module(x)

    def forward(self, x):
        e0 = self.run(self.fine, self.stem(x))
        e1 = self.run(self.middle,self.down1(e0))
        e1 = e1+position(e1.shape[2:],64,e1.device,e1.dtype).T.reshape(1,64,*e1.shape[2:])
        for block in self.local:e1=self.run(block,e1)
        e2 = self.run(self.coarse,self.down2(e1))
        e2 = e2+position(e2.shape[2:],128,e2.device,e2.dtype).T.reshape(1,128,*e2.shape[2:])
        for block in self.global_blocks:e2=self.run(block,e2)
        return e0,e1,e2

class SpatialModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ObservationEncoder()
        self.up1 = nn.ConvTranspose3d(128,64,2,stride=2)
        self.fuse1 = nn.Sequential(nn.Conv3d(128,64,1),ConvResidual(64))
        self.up0 = nn.ConvTranspose3d(64,32,2,stride=2)
        self.fuse0 = nn.Sequential(nn.Conv3d(64,32,1),ConvResidual(32))
        # Same full-resolution tail as the baseline, including initialization.
        self.seg_decoder = nn.Sequential(
            nn.Conv3d(32,32,3,padding=1),nn.GroupNorm(8,32),nn.SiLU(),
            nn.ConvTranspose3d(32,16,2,stride=2),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv3d(16,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
            nn.ConvTranspose3d(16,8,2,stride=2),nn.GroupNorm(4,8),nn.SiLU(),nn.Conv3d(8,5,1))

    def forward(self, known, task='seg'):
        if task!='seg':raise ValueError('Generation not implemented or tested in this stage')
        if known.ndim!=5 or known.shape[1]!=24:raise ValueError('Only observed MRI latents accepted')
        e0,e1,e2=self.encoder(known)
        d1=self.encoder.run(self.fuse1,torch.cat([self.up1(e2),e1],1))
        d0=self.encoder.run(self.fuse0,torch.cat([self.up0(d1),e0],1))
        return self.seg_decoder(d0)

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

def partition(x,grid,w=5):
    b,n,c=x.shape;gx,gy,gz=grid
    assert n==math.prod(grid) and all(v%w==0 for v in grid)
    return x.reshape(b,gx//w,w,gy//w,w,gz//w,w,c).permute(0,1,3,5,2,4,6,7).reshape(-1,w**3,c)

def unpartition(x,grid,b,w=5):
    gx,gy,gz=grid;c=x.shape[-1]
    return x.reshape(b,gx//w,gy//w,gz//w,w,w,w,c).permute(0,1,4,2,5,3,6,7).reshape(b,math.prod(grid),c)

def local_attention(self,x,attn_mask=None):
    assert attn_mask is None
    return unpartition(Attention.forward(self,partition(x,self.grid)),self.grid,x.shape[0])

class UnifiedModel(SpatialModel):
    def __init__(self):
        super().__init__()
        self.gen_condition=nn.Sequential(nn.Linear(32*8+64+128,192),nn.LayerNorm(192))
        self.gen_target=nn.Linear(8*8,192)
        self.gen_clock=nn.Sequential(nn.Linear(1,192),nn.SiLU(),nn.Linear(192,192))
        self.gen_task=nn.Parameter(torch.zeros(192))
        self.gen_type=nn.Parameter(torch.zeros(192))
        self.gen_core=DiT(192,6,6,4,192,grad_checkpoint=False)
        self.gen_output=nn.Linear(192,8*8)
        self.gen_checkpoint=True
        for block in self.gen_core.blocks:
            block.attn.forward=types.MethodType(local_attention,block.attn)

    def encode_condition(self,known):
        if known.ndim!=5 or known.shape[1]!=24:raise ValueError('Only three observed latent modalities accepted')
        fine,middle,coarse=self.encoder(known)
        # Fine 2^3 blocks retain all positions before learned projection; no mean summary.
        a=patchify(fine,2);b=middle.flatten(2).transpose(1,2)
        c=F.interpolate(coarse,size=middle.shape[2:],mode='trilinear',align_corners=False).flatten(2).transpose(1,2)
        return self.gen_condition(torch.cat([a,b,c],-1)),tuple(middle.shape[2:])

    def velocity(self,noisy,t,condition,grid):
        if noisy.shape[1]!=8 or tuple(noisy.shape[2:])!=tuple(2*g for g in grid):raise ValueError('Target shape mismatch')
        if t.shape!=(noisy.shape[0],) or condition.shape!=(noisy.shape[0],math.prod(grid),192):raise ValueError('Condition/time mismatch')
        x=self.gen_target(patchify(noisy,2))+position(grid,192,noisy.device,noisy.dtype)+self.gen_type
        c=condition+self.gen_clock(t[:,None])[:,None,:]+self.gen_task
        for block in self.gen_core.blocks:
            block.attn.grid=grid
            x=checkpoint(block,x,c,use_reentrant=False) if self.gen_checkpoint and self.training else block(x,c)
        return unpatchify(self.gen_output(self.gen_core.norm_out(x)),2,8,grid)

    def forward(self,known,task='seg',noisy=None,t=None):
        if task=='seg':return super().forward(known,'seg')
        if task!='gen' or noisy is None or t is None:raise ValueError('Explicit noisy target and time required')
        condition,grid=self.encode_condition(known)
        return self.velocity(noisy,t,condition,grid)

class SpatialLatentDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse_to_mid=nn.Conv3d(128,64,1)
        self.fuse_mid=nn.Sequential(nn.Conv3d(128,64,1),ConvResidual(64))
        self.mid_to_fine=nn.Conv3d(64,32,1)
        self.fuse_fine=nn.Sequential(nn.Conv3d(64,32,1),ConvResidual(32))
        self.output=nn.Conv3d(32,8,1)
    def forward(self,features):
        fine,mid,coarse=features
        up=F.interpolate(self.coarse_to_mid(coarse),size=mid.shape[2:],mode='trilinear',align_corners=False)
        mid=self.fuse_mid(torch.cat([up,mid],1))
        up=F.interpolate(self.mid_to_fine(mid),size=fine.shape[2:],mode='trilinear',align_corners=False)
        return self.output(self.fuse_fine(torch.cat([up,fine],1)))

class ResidualHead(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.state_embed=copy.deepcopy(original.gen_target)
        self.base_embed=copy.deepcopy(original.gen_target)
        self.clock=copy.deepcopy(original.gen_clock)
        self.task=nn.Parameter(original.gen_task.detach().clone())
        self.kind=nn.Parameter(original.gen_type.detach().clone())
        self.core=copy.deepcopy(original.gen_core)
        self.output=copy.deepcopy(original.gen_output)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        for block in self.core.blocks:block.attn.forward=types.MethodType(local_attention,block.attn)
        self.requires_grad_(True)
    def forward(self,state,t,base,condition,trace=False):
        grid=tuple(s//2 for s in base.shape[2:]);assert state.shape==base.shape
        x=self.state_embed(patchify(state,2))+self.base_embed(patchify(base,2))+position(grid,192,base.device,base.dtype)+self.kind
        c=condition+self.clock(t[:,None])[:,None]+self.task
        details=[]
        for i,block in enumerate(self.core.blocks):
            block.attn.grid=grid
            x=checkpoint(block,x,c,use_reentrant=False) if self.training else block(x,c)
            if trace:details.append({'layer':i+1,'activation_rms':float(x.float().square().mean().sqrt())})
        out=unpatchify(self.output(self.core.norm_out(x)),2,8,grid)
        return (out,details) if trace else out

class JointModel(SpatialModel):
    def __init__(self,source=None):
        if source is None:source=UnifiedModel()
        super().__init__()
        self.gen_condition=copy.deepcopy(source.gen_condition)
        self.base_head=SpatialLatentDecoder()
        self.correction=ResidualHead(source)
    def forward(self,known,task='seg'):
        if task=='seg':return super().forward(known,'seg')
        assert task=='gen' and known.shape[1]==24
        fine,mid,coarse=self.encoder(known)
        base=self.base_head((fine,mid,coarse)).float()
        c=F.interpolate(coarse,size=mid.shape[2:],mode='trilinear',align_corners=False).flatten(2).transpose(1,2)
        cond=self.gen_condition(torch.cat([patchify(fine,2),mid.flatten(2).transpose(1,2),c],-1))
        # Deterministic correction: no noisy target, target image, label or mask input.
        delta=self.correction(torch.zeros_like(base),torch.zeros(base.shape[0],device=base.device),base,cond)
        return base+delta.float()
