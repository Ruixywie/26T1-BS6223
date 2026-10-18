"""Official shared BrainFM U-Net with explicit, limited task adaptation."""
import hashlib,json,zipfile,sys,types,ast,importlib
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
P=Path(__file__).resolve().parent
# The official utility file imports unrelated HDF5 training dependencies. Load only
# the two unchanged, audited utility definitions used by the U-Net constructor.
_utils=types.ModuleType('vendor.Trainer.models.unet3d.utils');_utils.importlib=importlib
_tree=ast.parse((P/'vendor/Trainer/models/unet3d/utils.py').read_text())
_defs=[n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name in ('get_class','number_of_features_per_level')]
assert len(_defs)==2
exec(compile(ast.Module(body=_defs,type_ignores=[]),'<official BrainFM utility definitions>','exec'),_utils.__dict__)
sys.modules[_utils.__name__]=_utils
from vendor.Trainer.models.unet3d.model import UNet3D
WEIGHT_SHA='227263e184004f044c6f62d4b436f4ffb87ecf815eb16923e7a7b1de1c53fec8'
def sha(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read_model_tensors(path):
    # Interpret already-audited tensor metadata; never unpickle the downloaded file.
    assert sha(path)==WEIGHT_SHA,'Full checkpoint SHA mismatch'
    meta=json.loads((P/'weight_structure.json').read_text())['model'];out={}
    with zipfile.ZipFile(path) as z:
        prefix='checkpoint_latest/'
        if prefix+'byteorder' in z.namelist():assert z.read(prefix+'byteorder')==b'little'
        assert sys.byteorder=='little'
        for key,v in meta.items():
            raw=bytearray(z.read(prefix+'data/'+v['storage']['key']))
            assert len(raw)==v['storage']['numel']*4
            tensor=torch.frombuffer(raw,dtype=torch.float32)
            out[key]=tensor.as_strided(v['shape'],v['stride'],v['storage_offset']).clone()
            assert torch.isfinite(out[key]).all(),key
    return out
class BrainFM(nn.Module):
    def __init__(self,channels=3,classes=5,f_maps=64,levels=6):
        super().__init__();self.backbone=UNet3D(in_channels=channels,f_maps=f_maps,num_levels=levels,layer_order='gcl',num_groups=8,is_unit_vector=True)
        if channels==3:
            # Independently normalize each observed contrast, preserving the original
            # one-channel operation when all three inputs are the same image.
            self.backbone.encoders[0].basic_module.SingleConv1.groupnorm=nn.GroupNorm(3,3)
        self.head=nn.Module();self.head.final_conv_segmentation=nn.Conv3d(f_maps,classes,1)
        self.head.final_conv_FLAIR=nn.Conv3d(f_maps,1,1)
        self.activation_checkpointing=False
    def features(self,x):
        skips=[]
        for block in self.backbone.encoders:
            x=checkpoint(block,x,use_reentrant=False) if self.activation_checkpointing and self.training else block(x)
            skips.insert(0,x)
        for block,skip in zip(self.backbone.decoders,skips[1:]):
            x=checkpoint(block,skip,x,use_reentrant=False) if self.activation_checkpointing and self.training else block(skip,x)
        return torch.nn.functional.normalize(x,dim=1) if self.backbone.is_unit_vector else x
    def forward(self,x,task='both'):
        assert x.ndim==5 and x.shape[1]==self.backbone.encoders[0].basic_module.SingleConv1.conv.in_channels
        h=self.features(x)
        if task=='seg':return self.head.final_conv_segmentation(h)
        if task=='gen':return self.head.final_conv_FLAIR(h)
        assert task=='both'
        return self.head.final_conv_segmentation(h),self.head.final_conv_FLAIR(h)
    def initialize(self,source):
        target=self.state_dict();copied=[];adapted=[];fresh=[]
        for k in target:
            if k.startswith('head.final_conv_segmentation.') and target[k].shape!=source[k].shape:fresh.append(k);continue
            v=source[k]
            if target[k].shape!=v.shape:
                if k.endswith('encoders.0.basic_module.SingleConv1.conv.weight'):v=v.repeat(1,3,1,1,1)/3
                elif '.encoders.0.basic_module.SingleConv1.groupnorm.' in k:v=v.repeat(3)
                else:raise ValueError('Unplanned adaptation '+k)
                adapted.append(k)
            else:copied.append(k)
            assert target[k].shape==v.shape,k
            target[k]=v
        self.load_state_dict(target,strict=True)
        return {'copied':copied,'adapted':adapted,'new':fresh,'unused_original_heads':[k for k in source if k not in target]}
