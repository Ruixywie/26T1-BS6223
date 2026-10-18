"""Synthetic CPU tests of the scientific gradient and interface contracts."""
import torch,json,hashlib
from pathlib import Path
from model import MatchedExchange
torch.set_num_threads(2);torch.manual_seed(313)
s=torch.randn(1,32,6,6,6,requires_grad=True);g=torch.randn_like(s,requires_grad=True)
m=MatchedExchange();checks=[];records=[]
assert sum(p.numel() for p in m.parameters() if p.requires_grad)==5474
for arm in m.ARMS:
 a,b,_=m(s,g,arm);assert a.count_nonzero()==0 and b.count_nonzero()==0
with torch.no_grad():
 for x in m.recipient.values():x.write.weight.normal_(0,.01)
for arm in m.ARMS:
 for task in ['seg','gen']:
  m.zero_grad(set_to_none=True);s.grad=None;g.grad=None
  a,b,tr=m(s,g,arm);(a if task=='seg' else b).square().mean().backward()
  def norm(module):return sum(float(p.grad.square().sum()) for p in module.parameters() if p.grad is not None)**.5
  source='gen' if task=='seg' else 'seg'
  grads={'own_relation':norm(m.relation[task]),'source_relation':norm(m.relation[source]),'own_value':norm(m.recipient[task].value),'source_value':norm(m.recipient[source].value),'own_write':norm(m.recipient[task].write),'source_write':norm(m.recipient[source].write),'own_router':norm(m.router[task]),'source_router':norm(m.router[source])}
  assert all(grads[k]>0 for k in ['own_relation','own_value','own_write','own_router'])
  assert grads['source_write']==grads['source_router']==0
  assert (grads['source_relation']>0)==(arm!='self')
  assert (grads['source_value']>0)==(arm=='feature')
  assert (tr[task]['candidate_value'] is tr['values'][source])==(arm=='feature')
  records.append(dict(arm=arm,task=task,gradients=grads))
checks.append('all 5474 parameters enabled; both directions carry recipient-loss gradients to donor relations in exchange arms')
checks.append('donor values receive gradients only in feature arm; self arm has no cross-task path')
for arm in ['feature','relation']:
 a,b,tr=m(s,g,arm);x,y,_=m(s,g,arm,mode='misaligned');assert not torch.equal(a,x)
 restore={t:{'relation':tr[t]['candidate_relation'],'value':tr[t]['candidate_value']} for t in ['seg','gen']}
 x,y,_=m(s,g,arm,mode='misaligned',restore=restore);assert torch.equal(a,x) and torch.equal(b,y)
 x,y,_=m(s,g,arm,disabled=True);assert x.count_nonzero()==y.count_nonzero()==0
checks.append('exact restoration and disabled-write identity; no target arguments in forward')
p=Path(__file__).resolve().parent
q=dict(passed=True,scope='Synthetic CPU tensors only; not MRI training',checks=checks,records=records,parameters=5474,model_sha256=hashlib.sha256((p/'model.py').read_bytes()).hexdigest())
(p/'cpu_contracts.json').write_text(json.dumps(q,indent=2));print(json.dumps(q,indent=2))
