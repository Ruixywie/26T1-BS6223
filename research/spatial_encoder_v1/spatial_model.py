"""Segmentation candidate with an explicit multiscale observation encoder.

This is a controlled design inspired by hierarchical segmentation networks,
not a reproduction of nnFormer. No generation path is trained in this stage.
"""
import math
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

B = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(B / 'attention_architecture_v1'))
from model import make_model as original_model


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


def make_model(arm):
    if arm=='local_last':return original_model('window_5')
    if arm=='spatial_encoder':return SpatialModel()
    raise ValueError(arm)


def initialize(model, arm):
    q=torch.load(B/'pilot_full_volume_v1/initial.pt',map_location='cpu',weights_only=True)['model']
    if arm=='local_last':
        model.load_state_dict(q)
        assert all(torch.equal(v.cpu(),q[n]) for n,v in model.state_dict().items())
    else:
        tail={k.removeprefix('seg_decoder.'):v for k,v in q.items() if k.startswith('seg_decoder.')}
        model.seg_decoder.load_state_dict(tail)
        assert all(torch.equal(v.cpu(),tail[n]) for n,v in model.seg_decoder.state_dict().items())


def engineering_checks():
    # Independent per-window implementation verifies spatial partition ordering.
    torch.manual_seed(101)
    layer=SpatialAttention(8,2,5).cuda().eval()
    global_layer=SpatialAttention(8,2).cuda().eval();global_layer.load_state_dict(layer.state_dict())
    x=torch.randn(2,8,10,5,5,device='cuda',requires_grad=True)
    z=x.detach().clone().requires_grad_()
    actual=layer(x)
    ref=torch.cat([global_layer(z[:,:,:5]),global_layer(z[:,:,5:])],2)
    assert torch.allclose(actual,ref,atol=2e-6,rtol=2e-5)
    probe=torch.randn_like(actual)
    g1=torch.autograd.grad((actual*probe).sum(),x)[0];g2=torch.autograd.grad((ref*probe).sum(),z)[0]
    assert torch.allclose(g1,g2,atol=4e-6,rtol=4e-5)
    model=SpatialModel().cuda().train()
    known=torch.randn(1,24,20,20,20,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):out=model(known);loss=out.float().square().mean()
    assert out.shape==(1,5,80,80,80)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for module in [model.encoder.fine,model.encoder.local,model.encoder.global_blocks,model.fuse0,model.fuse1]:
        assert sum(float(p.grad.abs().sum()) for p in module.parameters())>0
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        original=model(known)
        h=model.encoder.fine.register_forward_hook(lambda m,a,o:torch.zeros_like(o))
        changed=model(known);h.remove();restored=model(known)
    assert torch.equal(original,restored) and not torch.equal(original,changed)
    return {'passed':True,'window_reference_and_input_gradient':True,'shape_and_finite_backward':True,
            'all_encoder_decoder_paths_receive_gradients':True,'hook_restoration_exact':True,
            'no_label_or_target_argument_in_forward':True,'parameters':sum(p.numel() for p in model.parameters()),
            'optimizer_updates':0}
