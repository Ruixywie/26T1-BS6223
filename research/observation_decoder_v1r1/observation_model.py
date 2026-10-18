"""A full-volume spatial synthesis head on a frozen, generation-trained encoder."""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
P=Path(__file__).resolve().parent;B=P.parent;SOURCE=B/'spatial_synthesis_v1r2'
sys.path.insert(0,str(B/'formal_full_volume_v1'));sys.path.insert(0,str(SOURCE))
import runner as r
from unified_model import initial_model,sample
from spatial_model import ConvResidual

class SpatialLatentDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse_to_mid=nn.Conv3d(128,64,1)
        self.fuse_mid=nn.Sequential(nn.Conv3d(128,64,1),ConvResidual(64))
        self.mid_to_fine=nn.Conv3d(64,32,1)
        self.fuse_fine=nn.Sequential(nn.Conv3d(64,32,1),ConvResidual(32))
        self.output=nn.Conv3d(32,8,1)
    def forward(self,features):
        fine,mid,coarse=features
        up=F.interpolate(self.coarse_to_mid(coarse),size=mid.shape[2:],mode='trilinear',align_corners=False)
        mid=self.fuse_mid(torch.cat([up,mid],1))
        up=F.interpolate(self.mid_to_fine(mid),size=fine.shape[2:],mode='trilinear',align_corners=False)
        return self.output(self.fuse_fine(torch.cat([up,fine],1)))

def load_models(spec,arm):
    backbone=initial_model(spec).cuda()
    q=torch.load(SOURCE/'checkpoint_10000.pt',map_location='cpu',weights_only=False)
    backbone.load_state_dict(q['model']);backbone.requires_grad_(False);backbone.eval()
    torch.manual_seed(910101)
    head=SpatialLatentDecoder().cuda()
    if arm=='direct':
        opt=torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=.01)
    else:
        for n,v in backbone.named_parameters():
            if n.startswith('gen_') and not n.startswith('gen_condition.'):v.requires_grad_(True)
        # Preserve original optimizer ordering/state. Frozen parameters get no gradients or decay.
        opt=torch.optim.AdamW(backbone.parameters(),lr=1e-4,weight_decay=.01)
        opt.load_state_dict(q['optimizer']);head.requires_grad_(False)
    r.restore_rng(q)
    return backbone,head,opt,q

def features(backbone,known):
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):return backbone.encoder(known)

@torch.inference_mode()
def direct(backbone,head,known):
    with torch.autocast('cuda',dtype=torch.bfloat16):return head(features(backbone,known)).float()
