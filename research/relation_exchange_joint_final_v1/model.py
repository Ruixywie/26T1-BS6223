"""Matched tensors, own-supervised warmup, then jointly trainable operators.

All arms have 5474 parameters. Only candidate (relation,value) differs.
Direct feature control is deliberately narrow; NOT a full PAD/MTI reproduction.
"""
import torch
from torch.nn import functional as F
from relations import RelationExchange, TASKS, OFFSETS, valid_support, neighbor, permute_interior_rows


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
