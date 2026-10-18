"""Frozen encoders and task-matched fresh decoders; no inherited trained heads."""
import sys,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
B=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(B/'observation_decoder_v1r1'))
from observation_model import SpatialLatentDecoder,r
from spatial_model import ObservationEncoder,SpatialModel

def digest(module):
    h=hashlib.sha256()
    for name,v in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def load_encoder(source):
    path=B/source['path'];assert r.sha(path)==source['sha256']
    q=torch.load(path,map_location='cpu',weights_only=False)
    weights={k.removeprefix('encoder.'):v for k,v in q['model'].items() if k.startswith('encoder.')}
    e=ObservationEncoder();e.load_state_dict(weights,strict=True)
    e.requires_grad_(False);e.eval();e.grad_checkpoint=False
    return e

class SegReadout(nn.Module):
    def __init__(self):
        super().__init__();m=SpatialModel()
        for name in ['up1','fuse1','up0','fuse0','seg_decoder']:setattr(self,name,getattr(m,name))
    def forward(self,features):
        fine,mid,coarse=features
        d1=self.fuse1(torch.cat([self.up1(coarse),mid],1))
        d0=self.fuse0(torch.cat([self.up0(d1),fine],1))
        return self.seg_decoder(d0)

def fresh_head(task,p):
    torch.manual_seed(p['readout_init_seed'][task])
    return SegReadout() if task=='seg' else SpatialLatentDecoder()

def features(e,known):
    # no_grad, not inference_mode: readout backward must save these tensors.
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):return e(known)

def loss_for(task,out,a,stats):
    if task=='seg':return r.full_seg_loss(out,torch.from_numpy(a['label'].astype('int64')[None]).cuda())
    target=torch.from_numpy(r.normalize_target(a['latent'][3],stats)).cuda()
    return F.mse_loss(out.float(),target)
