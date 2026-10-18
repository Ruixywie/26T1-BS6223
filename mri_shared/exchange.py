"""Local relation transfer; donor values cannot cross the recipient interface.

This is a candidate derived from PAP, not a claim that affinity exchange is new.
Gate interventions are block-level. Relations are learned statistical weights,
not established anatomical connectivity or identified causal mechanisms.
"""
import itertools
import torch
from torch import nn
from torch.nn import functional as F

OFFSETS = tuple(itertools.product((-1, 0, 1), repeat=3))
TASKS = ('seg', 'gen')


def neighbor(x, offset):
    """x(p+offset); padding has no wrap-around."""
    d, h, w = x.shape[-3:]
    a, b, c = offset
    y = F.pad(x, (1, 1, 1, 1, 1, 1))
    return y[..., 1+a:1+a+d, 1+b:1+b+h, 1+c:1+c+w]


def valid_support(x):
    one = torch.ones_like(x[:, :1])
    return torch.cat([neighbor(one, o) for o in OFFSETS], 1).bool()


def permute_interior_rows(a):
    """Move complete affinity rows, preserving row statistics and valid support.

    Boundary rows unchanged: only interior rows share all 27 valid offsets.
    This does not preserve spatial smoothness or prove an in-distribution control.
    """
    assert min(a.shape[-3:]) >= 4
    z = a.clone()
    inner = a[..., 1:-1, 1:-1, 1:-1]
    z[..., 1:-1, 1:-1, 1:-1] = torch.roll(
        inner, tuple(n//2 for n in inner.shape[-3:]), (-3, -2, -1))
    return z


class Relation(nn.Module):
    def __init__(self, width=32, rank=8):
        super().__init__()
        self.embed = nn.Conv3d(width, rank, 1, bias=False)

    def forward(self, x):
        e = F.normalize(self.embed(x).float(), dim=1, eps=1e-6)
        logits = torch.cat([(e * neighbor(e, o)).sum(1, keepdim=True)
                            for o in OFFSETS], 1) * 4.
        return logits.masked_fill(~valid_support(x), -torch.inf).softmax(1)


class Router(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        # No donor state argument. Only own state and two relation tensors.
        self.net = nn.Sequential(nn.Conv3d(width+54, 16, 1), nn.SiLU(), nn.Conv3d(16, 1, 1))

    def forward(self, own, own_a, donor_a):
        x = torch.cat([own.float(), own_a, donor_a], 1)
        return self.net(F.adaptive_avg_pool3d(x, (3, 3, 2)))


class Recipient(nn.Module):
    def __init__(self, width=32, values=16):
        super().__init__()
        self.value = nn.Conv3d(width, values, 1)
        self.write = nn.Conv3d(values, width, 1)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.write.bias)

    def forward(self, own, relation):
        v = self.value(own)
        # Avoid materializing C x 27 x whole-volume tensor.
        z = torch.zeros_like(v, dtype=torch.float32)
        for i, o in enumerate(OFFSETS):
            z = z + relation[:, i:i+1] * neighbor(v, o).float()
        return self.write(z)


class RelationExchange(nn.Module):
    ROUTES = ('self', 'gen_to_seg', 'seg_to_gen', 'bidirectional')

    def __init__(self, seed=101):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.relation = nn.ModuleDict({t: Relation() for t in TASKS})
            self.recipient = nn.ModuleDict({t: Recipient() for t in TASKS})
            self.router = nn.ModuleDict({t: Router() for t in TASKS})

    def receive(self, task, own, own_a, donor_a, gate=None):
        """Deliberately accepts donor relation, never donor value/state."""
        logits = self.router[task](own, own_a, donor_a)
        blocks = logits.sigmoid() if gate is None else torch.as_tensor(gate, device=own.device)
        if blocks.ndim == 0:
            blocks = torch.ones_like(logits) * blocks
        assert tuple(blocks.shape) == tuple(logits.shape)
        assert torch.isfinite(blocks).all() and (blocks >= 0).all() and (blocks <= 1).all()
        expanded = F.interpolate(blocks.float(), size=own.shape[-3:], mode='nearest')
        used = (1-expanded)*own_a + expanded*donor_a
        return self.recipient[task](own, used), dict(logits=logits, gate=blocks, used=used)

    def forward(self, s, g, route='bidirectional', mode='aligned', gates=None, restore=None, disabled=False):
        assert route in self.ROUTES and mode in ('aligned', 'misaligned')
        assert s.shape == g.shape and s.shape[1] == 32
        if disabled:
            return torch.zeros_like(s), torch.zeros_like(g), {}
        states = dict(seg=s, gen=g)
        aa = {t: self.relation[t](states[t]) for t in TASKS}
        out, trace = {}, {'relations': aa}
        for t, source, enabled in [('seg', 'gen', route in ('gen_to_seg', 'bidirectional')),
                                   ('gen', 'seg', route in ('seg_to_gen', 'bidirectional'))]:
            donor = aa[source] if mode == 'aligned' else permute_interior_rows(aa[source])
            if restore is not None:
                donor = restore.get(t, donor)
            gate = 0. if not enabled else (gates or {}).get(t)
            out[t], trace[t] = self.receive(t, states[t], aa[t], donor, gate)
        return out['seg'], out['gen'], trace

    def calibration_only(self):
        """Freeze measurement operators. Optimizer must then contain routers only."""
        self.requires_grad_(False)
        self.router.requires_grad_(True)
        return list(self.router.parameters())


@torch.no_grad()
def contribution_target(self_loss, aligned_loss, misaligned_loss, removal_only=False):
    """Hard two-criterion target in native task loss units; no learned scaling.

    Caller supplies FULL output loss after a single fixed input-block intervention.
    Zero credit at identity init is expected. Requires frozen operator warm-up.
    """
    assert self_loss.shape == aligned_loss.shape == misaligned_loss.shape
    assert all(torch.isfinite(x).all() for x in (self_loss, aligned_loss, misaligned_loss))
    benefit = self_loss - aligned_loss
    correspondence = misaligned_loss - aligned_loss
    target = benefit > 0
    if not removal_only:
        target = target & (correspondence > 0)
    return dict(target=target.float(), benefit=benefit.detach(), correspondence=correspondence.detach())


def calibration_loss(logits, credit):
    return F.binary_cross_entropy_with_logits(logits, credit['target'].detach().to(logits))

def aggregate(a,v):
    z=torch.zeros_like(v,dtype=torch.float32)
    for i,o in enumerate(OFFSETS):z=z+a[:,i:i+1]*neighbor(v,o).float()
    return z

class MatchedExchange(RelationExchange):
    ARMS=('self','feature','relation')

    def freeze_operators(self):
        raise RuntimeError("Freezing exchange operators is prohibited in this protocol")

    def forward(self,s,g,arm='relation',gates=None,mode='aligned',restore=None,disabled=False):
        assert arm in self.ARMS and mode in ('aligned','misaligned') and s.shape==g.shape
        if disabled:return torch.zeros_like(s),torch.zeros_like(g),{}
        states={'seg':s,'gen':g}
        aa={t:self.relation[t](states[t]) for t in TASKS}
        vv={t:self.recipient[t].value(states[t]) for t in TASKS}
        out={};trace={'relations':aa,'values':vv}
        for t,source in [('seg','gen'),('gen','seg')]:
            own_a=aa[t];own_v=vv[t]
            if arm=='self':
                support=valid_support(states[t]).float()
                candidate_a=support/support.sum(1,keepdim=True)
                candidate_v=own_v
            else:
                candidate_a=aa[source]
                candidate_v=own_v if arm=='relation' else vv[source]
                if mode=='misaligned':
                    candidate_a=permute_interior_rows(candidate_a)
                    if arm=='feature':candidate_v=permute_interior_rows(candidate_v)
                if restore:
                    candidate_a=restore.get(t,{}).get('relation',candidate_a)
                    candidate_v=restore.get(t,{}).get('value',candidate_v)
            logits=self.router[t](states[t],own_a,candidate_a)
            gate=logits.sigmoid() if gates is None or t not in gates else torch.ones_like(logits)*gates[t]
            alpha=F.interpolate(gate.float(),size=s.shape[-3:],mode='nearest')
            # Exactly two aggregations for every arm. Same local offsets/width.
            first=aggregate(own_a,own_v);second=aggregate(candidate_a,candidate_v)
            out[t]=self.recipient[t].write((1-alpha)*first+alpha*second)
            trace[t]={'gate':gate,'logits':logits,'candidate_relation':candidate_a,'candidate_value':candidate_v}
        return out['seg'],out['gen'],trace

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
