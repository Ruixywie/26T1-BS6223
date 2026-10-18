"""Preserve the segmentation path; condition a separate velocity DiT on E."""
import sys,types,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

B=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(B/'spatial_encoder_v1'))
from spatial_model import SpatialModel,position
from readout_model import patchify,unpatchify
from vendor.dit import DiT,Attention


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


def initial_model(spec):
    torch.manual_seed(101)
    m=UnifiedModel()
    # This is the previously saved random INITIAL encoder, not trained segmentation weights.
    q=torch.load(B/spec['seg_initial_path'],map_location='cpu',weights_only=False)
    missing,unexpected=m.load_state_dict(q['model'],strict=False)
    assert not unexpected and missing and all(n.startswith('gen_') for n in missing)
    assert all(torch.equal(m.state_dict()[n],v) for n,v in q['model'].items())
    base=torch.load(B/'pilot_full_volume_v1/initial.pt',map_location='cpu',weights_only=True)['model']
    m.gen_target.load_state_dict({n.removeprefix('target.'):v for n,v in base.items() if n.startswith('target.')})
    m.gen_clock.load_state_dict({n.removeprefix('clock.'):v for n,v in base.items() if n.startswith('clock.')})
    m.gen_core.load_state_dict({n.removeprefix('core.'):v for n,v in base.items() if n.startswith('core.')})
    m.gen_output.load_state_dict({n.removeprefix('gen_head.'):v for n,v in base.items() if n.startswith('gen_head.')})
    with torch.no_grad():m.gen_task.copy_(base['tasks.weight'][1]);m.gen_type.copy_(base['types.weight'][1])
    return m


@torch.inference_mode()
def sample(model,known,seed,steps=32):
    """Target-free inference; E evaluated once, using observed MRI only."""
    generator=torch.Generator(device='cuda').manual_seed(seed)
    z=torch.randn((known.shape[0],8,*known.shape[2:]),device='cuda',generator=generator)
    model.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        cond,grid=model.encode_condition(known)
        for k in range(steps):
            t=torch.full((known.shape[0],),1-k/steps,device='cuda')
            z=z-model.velocity(z,t,cond,grid).float()/steps
    assert torch.isfinite(z).all()
    return z
