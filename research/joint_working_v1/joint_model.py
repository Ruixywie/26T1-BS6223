"""One shared observation encoder, trained segmentation and deterministic synthesis paths."""
import sys,copy
from pathlib import Path
P=Path(__file__).resolve().parent;B=P.parent
sys.path.insert(0,str(B/'residual_validation_v1'))
from residual_model import ResidualHead,SpatialLatentDecoder,initial_model,patchify,r,torch,nn,F
from spatial_model import SpatialModel

class JointModel(SpatialModel):
    def __init__(self,source):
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

def initialize(p):
    for name,h in p['source_checkpoints'].items():assert r.sha(B/name)==h,name
    gen=torch.load(B/'residual_validation_v1/deterministic/checkpoint_2000.pt',map_location='cpu',weights_only=False)
    seg=torch.load(B/'spatial_encoder_v1/spatial_encoder/checkpoint_10000.pt',map_location='cpu',weights_only=False)
    original=initial_model(r.read(B/'spatial_synthesis_v1r2/protocol.json'))
    original.load_state_dict(gen['model'])
    m=JointModel(original)
    own=m.state_dict()
    for n in own:
        if n.startswith('base_head.'):own[n]=gen['base_head'][n.removeprefix('base_head.')]
        elif n.startswith('correction.'):own[n]=gen['residual_head'][n.removeprefix('correction.')]
        elif n.startswith(('encoder.','gen_condition.')):own[n]=gen['model'][n]
        else:own[n]=seg['model'][n]
    m.load_state_dict(own);m.requires_grad_(True)
    return m,original,gen,seg
