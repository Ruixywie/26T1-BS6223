"""Task-conditioned multiscale observation readers; no target-dependent inputs.

Both arms use the same operators. Only decoder-core parameter tying differs.
This is a new decoder on a frozen, previously trained observation encoder.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv3d(c, c, 3, padding=1),
                                 nn.GroupNorm(8, c), nn.SiLU(), nn.Conv3d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class AlignedRead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mix = nn.Conv3d(2*c, c, 1)
        self.process = Residual(c)

    def forward(self, state, memory):
        return self.process(self.mix(torch.cat((state, memory), 1)))


class LocalRead(nn.Module):
    """Queries from current task state, keys/values from observed mid features."""
    def __init__(self, c=64, heads=4, window=5):
        super().__init__()
        self.heads, self.window = heads, window
        self.qnorm, self.mnorm = nn.LayerNorm(c), nn.LayerNorm(c)
        self.q, self.kv, self.out = nn.Linear(c, c), nn.Linear(c, 2*c), nn.Linear(c, c)
        self.process = Residual(c)

    def partition(self, x):
        b,c,gx,gy,gz = x.shape; w = self.window
        assert all(g % w == 0 for g in (gx,gy,gz))
        return x.permute(0,2,3,4,1).reshape(b,gx//w,w,gy//w,w,gz//w,w,c).permute(0,1,3,5,2,4,6,7).reshape(-1,w**3,c)

    def unpartition(self, x, shape):
        b,c,gx,gy,gz = shape; w = self.window
        return x.reshape(b,gx//w,gy//w,gz//w,w,w,w,c).permute(0,1,4,2,5,3,6,7).reshape(b,gx,gy,gz,c).permute(0,4,1,2,3).contiguous()

    def tokens(self, state, memory):
        n,t,c = state.shape
        q = self.q(self.qnorm(state)).reshape(n,t,self.heads,c//self.heads).transpose(1,2)
        k,v = self.kv(self.mnorm(memory)).reshape(n,t,2,self.heads,c//self.heads).permute(2,0,3,1,4).unbind(0)
        return state + self.out(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,c))

    def forward(self, state, memory):
        return self.process(self.unpartition(self.tokens(self.partition(state), self.partition(memory)), state.shape))


class DecoderCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse_read = AlignedRead(128)
        self.up_mid = nn.ConvTranspose3d(128,64,2,stride=2)
        self.mid_read = LocalRead()
        self.up_fine = nn.ConvTranspose3d(64,32,2,stride=2)
        self.fine_read = AlignedRead(32)
        self.checkpointing = True

    def call(self, op, *args):
        return checkpoint(op,*args,use_reentrant=False) if self.training and self.checkpointing else op(*args)

    def forward(self, memories, prompt, fine_mode='normal', return_features=False):
        fine,mid,coarse = memories
        state = coarse + prompt.reshape(1,128,1,1,1)
        h2 = self.call(self.coarse_read,state,coarse)
        h1 = self.call(self.mid_read,self.up_mid(h2),mid)
        memory = fine
        if fine_mode in ('roll','energy_noise'):
            rolled = torch.roll(fine,tuple(s//2 for s in fine.shape[2:]),(2,3,4))
            if fine_mode == 'roll':
                memory = rolled
            else:
                gen = torch.Generator(device=fine.device).manual_seed(90101)
                noise = torch.randn(fine.shape,device=fine.device,dtype=torch.float32,generator=gen)
                noise = noise * ((rolled.float()-fine.float()).norm()/noise.norm().clamp_min(1e-12))
                memory = fine + noise.to(fine.dtype)
        elif fine_mode != 'normal':
            raise ValueError(fine_mode)
        h0 = self.call(self.fine_read,self.up_fine(h1),memory)
        return (h0,(h2,h1,h0)) if return_features else h0


class TaskDecoder(nn.Module):
    def __init__(self, arm, seed=101):
        super().__init__()
        assert arm in ('separate','shared')
        self.arm = arm
        # Fork RNG so construction cannot alter an experiment's sampling stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            core = DecoderCore()
            self.prompts = nn.ParameterDict({t: nn.Parameter(torch.randn(128)*.02) for t in ('seg','gen')})
            self.seg_head = nn.Sequential(
                nn.Conv3d(32,32,3,padding=1),nn.GroupNorm(8,32),nn.SiLU(),
                nn.ConvTranspose3d(32,16,2,stride=2),nn.GroupNorm(4,16),nn.SiLU(),
                nn.Conv3d(16,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
                nn.ConvTranspose3d(16,8,2,stride=2),nn.GroupNorm(4,8),nn.SiLU(),nn.Conv3d(8,5,1))
            self.gen_head = nn.Conv3d(32,8,3,padding=1)
        self.cores = nn.ModuleDict({'shared':core} if arm=='shared' else {'seg':core,'gen':copy.deepcopy(core)})

    def core(self, task):
        return self.cores['shared' if self.arm=='shared' else task]

    def forward(self, memories, task, fine_mode='normal', return_features=False):
        assert task in ('seg','gen') and len(memories)==3
        value = self.core(task)(memories,self.prompts[task],fine_mode,return_features)
        h,features = value if return_features else (value,None)
        out = self.seg_head(h) if task=='seg' else self.gen_head(h)
        return (out,features) if return_features else out
