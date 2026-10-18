"""Small, zero-output controls of frozen MLP writes; no label/target input."""
import types
import torch
from torch import nn
from torch.nn import functional as F


class Controller(nn.Module):
    def __init__(self, arm, dim=192, rho=.5):
        super().__init__()
        assert arm in ('generic', 'condition', 'state')
        self.arm, self.rho, self.mode = arm, rho, 'normal'
        self.dim = dim
        width = 12 if arm == 'condition' else 8
        self.down = nn.Linear(dim if arm == 'condition' else 2*dim, width)
        self.up = nn.Linear(width, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.trace = None

    def forward(self, c, x, write):
        cn = F.layer_norm(c.float(), (self.dim,))
        xn = F.layer_norm(x.float(), (self.dim,))
        inp = cn if self.arm == 'condition' else torch.cat([cn, xn], -1)
        s = self.rho * torch.tanh(self.up(F.gelu(self.down(inp))).float())
        if self.mode == 'disabled':
            s = torch.zeros_like(s)
        elif self.mode == 'spatial_roll':
            # Diagnostic only: preserves modulation values, changes assignment.
            s = torch.roll(s, s.shape[1]//2, 1)
        elif self.mode == 'spatial_mean':
            s = s.mean(1, keepdim=True).expand_as(s)
        else:
            assert self.mode == 'normal'
        scale = write.float()
        if self.arm == 'generic':
            # Matched bounded magnitude; can add a new channel direction.
            scale = scale.detach().square().mean(-1, keepdim=True).sqrt()
        delta = s * scale
        if self.trace is not None:
            self.trace.append({
                'modulation': s.detach().square().mean(-1).sqrt().cpu().numpy(),
                'write': write.detach().float().square().mean(-1).sqrt().cpu().numpy(),
                'delta': delta.detach().square().mean(-1).sqrt().cpu().numpy()})
        return delta.to(write.dtype)


def install(blocks, arm, seed=101):
    """Keep original modules/weights registered exactly as before."""
    torch.manual_seed(seed)
    controls = nn.ModuleList([Controller(arm) for _ in blocks])
    for block, control in zip(blocks, controls):
        if not hasattr(block, '_original_forward'):
            block._original_forward = block.forward
        def forward(self, x, c, attn_mask=None, control=control):
            g1,b1,a1,g2,b2,a2 = self.ada(F.silu(c)).chunk(6,-1)
            x = x + a1*self.attn((1+g1)*self.norm1(x)+b1, attn_mask)
            write = a2*self.mlp((1+g2)*self.norm2(x)+b2)
            return (x + write) + control(c, x, write)
        block.forward = types.MethodType(forward, block)
    return controls


def uninstall(blocks):
    for block in blocks:
        if hasattr(block, '_original_forward'):
            block.forward = block._original_forward


def set_mode(controls, mode):
    for c in controls:
        c.mode = mode
