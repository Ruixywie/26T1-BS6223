"""CPU synthetic tensors only: differentiated base prefixes, exchange and tails."""
from pathlib import Path
import sys,json,hashlib,importlib.util
import torch
P=Path(__file__).resolve().parent;B=P.parent
spec=importlib.util.spec_from_file_location('joint_exchange_cpu_candidate',P/'model.py');candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate);MatchedExchange=candidate.MatchedExchange
import base_interface as bi
for d in [B/'readout_path_v1',B/'formal_full_volume_v1',B/'joint_working_v1']:sys.path.insert(0,str(d))
from joint_model import JointModel,patchify
from unified_model import UnifiedModel
torch.set_num_threads(2);torch.manual_seed(101)
base=JointModel(UnifiedModel()).train().requires_grad_(True)
m=MatchedExchange()
with torch.no_grad():
 for q in m.recipient.values():q.write.weight.normal_(0,.01)
x=torch.randn(1,24,20,20,20);records=[]
def norm(ps):return sum(float(v.grad.square().sum()) for v in ps if v.grad is not None)**.5
for arm in m.ARMS:
 for t in ['seg','gen']:
  base.zero_grad(set_to_none=True);m.zero_grad(set_to_none=True)
  c=bi.make_context(base,x,patchify);assert c['seg'].requires_grad and c['gen'].requires_grad
  s,g,_=m(c['seg'],c['gen'],arm);z=bi.continue_task(base,c,t,s if t=='seg' else g);z.square().mean().backward()
  gn={'encoder':norm(base.encoder.parameters()),'seg_prefix':norm(v for n,v in base.named_parameters() if n.startswith(('up1.','fuse1.','up0.','fuse0.'))),'gen_prefix':norm(v for n,v in base.named_parameters() if n.startswith('base_head.') and not n.startswith('base_head.output.')),'seg_tail':norm(base.seg_decoder.parameters()),'gen_tail':norm(v for n,v in base.named_parameters() if n.startswith(('base_head.output.','correction.','gen_condition.')))}
  other='gen' if t=='seg' else 'seg'
  assert gn['encoder']>0 and gn[t+'_prefix']>0 and gn[t+'_tail']>0 and gn[other+'_tail']==0
  assert (gn[other+'_prefix']>0)==(arm!='self')
  records.append(dict(arm=arm,task=t,gradients=gn));del c,s,g,z
q={'passed':True,'scope':'CPU synthetic tensors; no MRI, no optimizer updates','all_original_parameters_enabled':all(v.requires_grad for v in base.parameters()),'original_parameters':sum(v.numel() for v in base.parameters()),'exchange_parameters':sum(v.numel() for v in m.parameters()),'records':records,'base_interface_sha256':hashlib.sha256((P/'base_interface.py').read_bytes()).hexdigest()}
(P/'full_path_contracts.json').write_text(json.dumps(q,indent=2));print(json.dumps(q,indent=2))
