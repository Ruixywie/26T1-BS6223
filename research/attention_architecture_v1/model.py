"""Same weights and source readout; vary only the attention operator."""
import sys,types,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'readout_path_v1'))
from readout_model import MRIModel
import torch
from torch.nn import functional as F
from vendor.dit import Attention

def partition(x,grid,w):
 b,t,d=x.shape;gx,gy,gz=grid;assert t==2*math.prod(grid) and all(n%w==0 for n in grid)
 ax,ay,az=gx//w,gy//w,gz//w
 return x.reshape(b,2,ax,w,ay,w,az,w,d).permute(0,2,4,6,1,3,5,7,8).reshape(b*ax*ay*az,2*w**3,d)
def unpartition(x,grid,w,b):
 gx,gy,gz=grid;d=x.shape[-1];ax,ay,az=gx//w,gy//w,gz//w
 return x.reshape(b,ax,ay,az,2,w,w,w,d).permute(0,4,1,5,2,6,3,7,8).reshape(b,2*gx*gy*gz,d)
def varied_forward(self,x,attn_mask=None):
 if self.mode=='global':return Attention.forward(self,x,attn_mask)
 if self.mode=='no_attention':return torch.zeros_like(x)
 assert self.mode=='window_5' and attn_mask is None
 y=partition(x,self.grid,5);out=Attention.forward(self,y)
 return unpartition(out,self.grid,5,x.shape[0])
def make_model(mode,grid=(30,30,20)):
 assert mode in ['global','no_attention','window_5']
 m=MRIModel(seg_readout='source')
 for bl in m.core.blocks:
  bl.attn.mode=mode;bl.attn.grid=tuple(grid);bl.attn.forward=types.MethodType(varied_forward,bl.attn)
 return m

def engineering_checks():
 # Actual grid, both streams, two patients: ordering and boundary preservation.
 grid=(30,30,20);x=torch.arange(2*36000).reshape(2,36000,1)
 assert torch.equal(x,unpartition(partition(x,grid,5),grid,5,2))
 p=partition(x,grid,5);assert torch.equal(p[:,125:]-p[:,:125],torch.full_like(p[:,:125],18000))
 assert p[:144].max()<36000 and p[144:].min()>=36000
 # Compare window attention and input gradient against an independently masked global reference.
 a=Attention(12,3).cuda();grid=(10,5,5);t=2*math.prod(grid)
 x=torch.randn(1,t,12,device='cuda',requires_grad=True);z=x.detach().clone().requires_grad_()
 a.mode='window_5';a.grid=grid
 got=varied_forward(a,x)
 spatial=torch.arange(math.prod(grid),device='cuda').reshape(grid)
 window_ids=(torch.arange(grid[0],device='cuda')[:,None,None]//5).expand(grid).reshape(-1)
 ids=torch.cat([window_ids,window_ids]);allowed=ids[:,None]==ids[None,:]
 q,k,v=a.qkv(z).chunk(3,-1);shape=(1,t,a.heads,a.head_dim)
 q=a.q_norm(q.view(shape)).transpose(1,2);k=a.k_norm(k.view(shape)).transpose(1,2);v=v.view(shape).transpose(1,2)
 expected=a.proj(F.scaled_dot_product_attention(q,k,v,attn_mask=allowed).transpose(1,2).reshape(1,t,12))
 diff=float((got-expected).abs().max());assert torch.allclose(got,expected,atol=2e-5,rtol=2e-5)
 probe=torch.randn_like(got);gx=torch.autograd.grad((got*probe).sum(),x)[0];gz=torch.autograd.grad((expected*probe).sum(),z)[0]
 gd=float((gx-gz).abs().max());assert torch.allclose(gx,gz,atol=5e-5,rtol=5e-5)
 # No leakage across two disjoint windows, including both streams.
 with torch.no_grad():
  u=x.detach().clone();u[:,ids==1]+=torch.randn_like(u[:,ids==1])*3
  changed=varied_forward(a,u);assert torch.equal(changed[:,ids==0],got.detach()[:,ids==0])
 # The global operator is the original, including nonzero trained residual gates.
 old=MRIModel(seg_readout='source').cuda().eval();new=make_model('global',grid=(4,4,4)).cuda().eval()
 with torch.no_grad():
  for bl in old.core.blocks:bl.ada.bias.normal_(std=.02)
  new.load_state_dict(old.state_dict());inp=torch.randn(1,24,8,8,8,device='cuda');assert torch.equal(old(inp,'seg'),new(inp,'seg'))
 assert list(old.state_dict())==list(new.state_dict())
 return {'actual_grid_roundtrip':True,'source_target_alignment':True,'patient_isolation':True,'masked_reference_max_abs_error':diff,'input_gradient_max_abs_error':gd,'cross_window_isolation':True,'global_matches_original_nonzero_gates':True,'nominal_parameters':sum(v.numel() for v in old.parameters()),'optimizer_updates':0}
