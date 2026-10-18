"""Single-pass task-state exchange, before the original nonlinear task tails.

No target image/label argument. Base model and state producers remain frozen.
The four routes have identical parameters; self/unidirectional routes execute
the common core twice, which is explicitly accounted for, not called FLOP matched.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LocalBlock(nn.Module):
    def __init__(self, width=32, window=5, heads=4):
        super().__init__()
        self.width,self.window,self.heads=width,window,heads
        self.norm1=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.proj=nn.Linear(width,width)
        self.norm2=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))

    def forward(self,x):
        b,c,gx,gy,gz=x.shape;w=self.window
        assert c==self.width and all(g%w==0 for g in (gx,gy,gz))
        z=x.permute(0,2,3,4,1).reshape(b,gx//w,w,gy//w,w,gz//w,w,c)
        z=z.permute(0,1,3,5,2,4,6,7).reshape(-1,w**3,c)
        n,t,_=z.shape
        q,k,v=self.qkv(self.norm1(z)).reshape(n,t,3,self.heads,c//self.heads).permute(2,0,3,1,4).unbind(0)
        z=z+self.proj(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,c))
        z=z+self.ff(self.norm2(z))
        return z.reshape(b,gx//w,gy//w,gz//w,w,w,w,c).permute(0,1,4,2,5,3,6,7).reshape(b,gx,gy,gz,c).permute(0,4,1,2,3).contiguous()


class CommonState(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.mix=nn.Conv3d(2*width,width,1)
        self.spatial=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv3d(width,width,3,padding=1,groups=width),nn.Conv3d(width,width,1))
        self.attn=LocalBlock(width)

    def forward(self,s,g):
        x=self.mix(torch.cat([s,g],1))
        return self.attn(x+self.spatial(x))


class Reader(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.net=nn.Sequential(nn.Conv3d(2*width,width,1),nn.GroupNorm(8,width),nn.SiLU(),nn.Conv3d(width,width,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,own,common):return self.net(torch.cat([own,common],1))


class StateExchange(nn.Module):
    ROUTES=('self','gen_to_seg','seg_to_gen','bidirectional')
    def __init__(self,seed=101):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.project=nn.ModuleDict({t:nn.Sequential(nn.GroupNorm(8,32),nn.Conv3d(32,32,1)) for t in ('seg','gen')})
            self.common=CommonState()
            self.read=nn.ModuleDict({t:Reader() for t in ('seg','gen')})

    def forward(self,s,g,route='bidirectional',donor_seg=None,donor_gen=None,restore=None,disabled=False):
        assert route in self.ROUTES and s.shape==g.shape and s.shape[1]==32
        if disabled:return torch.zeros_like(s),torch.zeros_like(g),{'core_calls':0}
        ps=self.project['seg'](s if donor_seg is None else donor_seg)
        pg=self.project['gen'](g if donor_gen is None else donor_gen)
        if route=='bidirectional':
            zs=zg=self.common(ps,pg);calls=1
        elif route=='self':
            zs=self.common(self.project['seg'](s),self.project['seg'](s))
            zg=self.common(self.project['gen'](g),self.project['gen'](g));calls=2
        elif route=='gen_to_seg':
            zs=self.common(ps,pg);zg=self.common(self.project['gen'](g),self.project['gen'](g));calls=2
        else:
            zs=self.common(self.project['seg'](s),self.project['seg'](s));zg=self.common(ps,pg);calls=2
        if restore:
            zs=restore.get('seg',zs);zg=restore.get('gen',zg)
        return self.read['seg'](s,zs),self.read['gen'](g,zg),{'common_seg':zs,'common_gen':zg,'project_seg':ps,'project_gen':pg,'core_calls':calls}



def make_context(old,known,patchify):
    """Only observed MRI latents enter; same original operations and precision."""
    fine,mid,coarse=old.encoder(known)
    s=old.fuse0(torch.cat([old.up0(old.fuse1(torch.cat([old.up1(coarse),mid],1))),fine],1))
    h=old.base_head
    up=F.interpolate(h.coarse_to_mid(coarse),size=mid.shape[2:],mode='trilinear',align_corners=False)
    gm=h.fuse_mid(torch.cat([up,mid],1))
    up=F.interpolate(h.mid_to_fine(gm),size=fine.shape[2:],mode='trilinear',align_corners=False)
    g=h.fuse_fine(torch.cat([up,fine],1))
    c=F.interpolate(coarse,size=mid.shape[2:],mode='trilinear',align_corners=False).flatten(2).transpose(1,2)
    condition=old.gen_condition(torch.cat([patchify(fine,2),mid.flatten(2).transpose(1,2),c],-1))
    return {'seg':s,'gen':g,'condition':condition}


def continue_task(old,context,task,write):
    if task=='seg':return old.seg_decoder(context['seg']+write)
    assert task=='gen'
    # Modification precedes base output AND all six original correction blocks.
    base=old.base_head.output(context['gen']+write).float()
    delta=old.correction(torch.zeros_like(base),torch.zeros(base.shape[0],device=base.device),base,context['condition'])
    return base+delta.float()


def predict(old,bridge,context,route='bidirectional',task=None,**kw):
    ds,dg,trace=bridge(context['seg'],context['gen'],route,**kw)
    if task is not None:return continue_task(old,context,task,ds if task=='seg' else dg),trace
    return {'seg':continue_task(old,context,'seg',ds),'gen':continue_task(old,context,'gen',dg)},trace
