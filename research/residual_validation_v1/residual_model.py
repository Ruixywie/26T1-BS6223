"""Matched deterministic/flow residual heads; fixed observation encoder and base."""
import sys,copy,types,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
P=Path(__file__).resolve().parent;B=P.parent;BASE=B/'observation_decoder_v1r1';SOURCE=B/'spatial_synthesis_v1r2'
sys.path.insert(0,str(BASE));sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(B/'formal_full_volume_v1'))
import runner as r
from observation_model import SpatialLatentDecoder
from unified_model import initial_model,patchify,unpatchify,position,local_attention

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

def load_fixed(spec,expected_sha):
    f=BASE/'direct/checkpoint_2000.pt';assert r.sha(f)==expected_sha
    q=torch.load(f,map_location='cpu',weights_only=False)
    m=initial_model(spec).cuda();m.load_state_dict(q['model']);m.requires_grad_(False);m.eval()
    base=SpatialLatentDecoder().cuda();base.load_state_dict(q['head']);base.requires_grad_(False);base.eval()
    return m,base,q

@torch.no_grad()
def prepare(m,head,known):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        fine,mid,coarse=m.encoder(known)
        base=head((fine,mid,coarse)).float()
        c=F.interpolate(coarse,size=mid.shape[2:],mode='trilinear',align_corners=False).flatten(2).transpose(1,2)
        cond=m.gen_condition(torch.cat([patchify(fine,2),mid.flatten(2).transpose(1,2),c],-1))
    return base,cond

@torch.inference_mode()
def predict(net,base,cond,arm,seed,steps=32,trace=False):
    net.eval();snapshots={};details={}
    if arm=='deterministic':
        with torch.autocast('cuda',dtype=torch.bfloat16):v,acts=net(torch.zeros_like(base),torch.zeros(base.shape[0],device='cuda'),base,cond,True)
        return base+v.float(),{'correction':v.float().cpu()},{'activation_rms':acts}
    g=torch.Generator(device='cuda').manual_seed(seed);state=torch.randn(base.shape,device='cuda',generator=g)
    for k in range(steps):
        t=torch.full((base.shape[0],),1-k/steps,device='cuda')
        take=trace and k in [0,8,16,24,31]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=net(state,t,base,cond,take)
        if take:
            v,acts=result;snapshots[f'clean_estimate_k{k}']=(base+state-t[:,None,None,None,None]*v.float()).cpu()
            details[str(k)]={'t':float(t[0]),'activation_rms':acts,'state_rms':float(state.square().mean().sqrt()),'velocity_rms':float(v.float().square().mean().sqrt())}
        else:v=result
        state=state-v.float()/steps
    assert torch.isfinite(state).all()
    snapshots['correction']=state.cpu()
    return base+state,snapshots,details
