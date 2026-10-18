"""Middle output edge versus middle node -> coarse path, frozen model."""
import sys,os,json,time,gc,signal,fcntl,hashlib,traceback,importlib.util
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;B=P.parent;PREV=B/'multiscale_mechanism_v1';START=time.monotonic()
sys.path.insert(0,str(PREV))
spec=importlib.util.spec_from_file_location('multiscale_runtime',PREV/'run.py');ms=importlib.util.module_from_spec(spec);spec.loader.exec_module(ms)
from path_ops import repairs,seed,test
from operators import regions,bank,change,pool,masks
torch=ms.torch;r=ms.r
ms.P=P;ms.START=START
def check():
 if ms.STOP or time.monotonic()-START>6800:raise InterruptedError('Bounded stop; completed patient/condition artifacts retained')
ms.check=check
def status(phase,**kw):ms.status(phase,**kw)
def node_features(model,known,middle):
 # The hook is inside the encoder, after the last middle attention block and before down2.
 h=model.encoder.local[-1].register_forward_hook(lambda module,args,out:middle)
 try:
  with torch.autocast('cuda',dtype=torch.bfloat16):out=tuple(v.detach().clone() for v in model.encoder(known))
 finally:h.remove()
 return out
def response(a,b,roi):
 delta=(a.float()-b.float())[0].cpu().numpy();flat=delta.reshape(delta.shape[0],-1)
 return {'rms':float(np.sqrt(np.mean(flat.astype(np.float64)**2))),'l2':float(np.linalg.norm(flat.astype(np.float64))),
  'max_abs':float(np.max(np.abs(flat))),'changed_fraction':float(np.mean(flat!=0)),
  'by_region':{n:float(np.sqrt(np.mean(flat[:,mask.ravel()].astype(np.float64)**2))) if mask.any() else None for n,mask in roi.items()},'sha256':ms.td(a)}
@torch.inference_mode()
def inference(p,ids,rows,stats):
 model=ms.load_model(p);before=ms.digest(model);ph=r.sha(P/'protocol.json');times=[]
 for pid in ids:
  check();t0=time.monotonic();dest=P/'cases'/pid;dest.mkdir(parents=True,exist_ok=True)
  if (dest/'inference.json').exists():
   old=r.read(dest/'inference.json');assert old['protocol_sha256']==ph
   for c in old['conditions']:assert r.sha(dest/'latents'/(c['name']+'.npz'))==c['latent_sha256']
   continue
  a=r.load_case(rows[pid],True);y=a['label'];brain=a['observed_brain_mask'].astype(bool);roi=masks(y,brain)
  coords=np.argwhere(y>0);planes=np.rint(coords.mean(0)).astype(int).tolist() if len(coords) else [120,120,77]
  known=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda()
  with torch.autocast('cuda',dtype=torch.bfloat16):clean=tuple(v.detach().clone() for v in model.encoder(known))
  baseline,bz,bhash,bc=ms.outputs(model,known)
  historical=r.read(PREV/'cases'/pid/'inference.json')
  assert bhash==historical['conditions'][0]['output_hashes'],'Clean prediction differs from prior frozen study'
  records=[];audits={};grids=[tuple(v.shape[2:]) for v in clean]
  cbrain=pool(brain,grids[2])>=.5;clesion=pool(y>0,grids[2])>=.125
  croi={'brain':cbrain,'lesion':clesion,'brain_nonlesion':cbrain&~clesion,'outside_brain':~cbrain}
  selected,regioninfo=regions(y,brain,grids[1],pid,'middle');ii=selected['lesion'];assert len(ii)>=2
  x=clean[1][0].float().cpu().numpy().reshape(clean[1].shape[1],-1)
  dirs,donors=bank(x,grids[1],ii,ms.seed(pid,'middle','lesion'))
  # Persist states so counterfactual calculations can be reconstructed without choosing new directions.
  ms.npz(dest/'clean_states.npz',**{k:v.float().cpu().numpy() for k,v in zip(['fine','middle','coarse'],clean)})
  def evaluate(name,features,detail=None,expected=None):
   check();st=time.monotonic()
   if name=='clean':pred,z,hs,cap=baseline,bz,bhash,bc
   else:pred,z,hs,cap=ms.outputs(model,known,features)
   if expected is not None:assert hs==expected,'Counterfactual identity failed: '+name
   exact=name in ['cached_noop','middle_node_noop','replay']
   lf=dest/'latents'/(name+'.npz');ms.npz(lf,z=z.numpy())
   out={'name':name,'status':'complete','protocol_sha256':ph,'output_hashes':hs,'exact_replay':exact,
    'seg':r.segscore(pred,y),'seg_regions':{n:{'voxels':int(mask.sum()),'error_rate':ms.average(pred!=y,mask),'prediction_change_rate':ms.average(pred!=baseline,mask)} for n,mask in roi.items()},
    'latent_sha256':r.sha(lf),'latent_change_rms':float((z-bz).square().mean().sqrt()),
    'base_change_rms':float((cap['base_head']-bc['base_head']).square().mean().sqrt()),'correction_change_rms':float((cap['correction']-bc['correction']).square().mean().sqrt()),
    'seconds':time.monotonic()-st,**(detail or {})}
   if pid in p['visual_patients']:
    pictures={}
    for key,arr in [('seg',pred),('label',y),('truth',a['flair']),('seg_error',(pred!=y).astype(np.uint8))]:pictures.update({key+'_'+k:v for k,v in ms.slices(arr,planes).items()})
    ms.npz(dest/'visuals'/(name+'_seg.npz'),**pictures)
   r.save(dest/'conditions'/(name+'.json'),out);records.append(out)
   status('inference',patient=pid,role=rows[pid]['role'],condition=name,completed_conditions=len(records),total_conditions=28)
   print(json.dumps({'phase':'inference','patient':pid,'condition':name,'seconds':out['seconds']}),flush=True)
   return hs
  evaluate('clean',None);evaluate('cached_noop',clean,expected=bhash)
  noop=node_features(model,known,clean[1]);assert all(torch.equal(a,b) for a,b in zip(noop,clean))
  evaluate('middle_node_noop',noop,expected=bhash);del noop
  for family in p['families']:
   for dose in p['doses']:
    check();group=family+'_'+str(dose)
    altered=change(x,ii,dirs,family,dose)
    md=torch.from_numpy(altered.reshape(clean[1].shape)).to('cuda',dtype=clean[1].dtype)
    actual=(md.float()-clean[1].float()).cpu().numpy();intended=(altered-x).reshape(actual.shape)
    norm=float(np.linalg.norm(actual.astype(np.float64)));want=float(np.linalg.norm(intended.astype(np.float64)))
    assert abs(norm/max(want,1e-30)-1)<.05
    edge=(clean[0],md,clean[2]);node=node_features(model,known,md)
    assert torch.equal(node[0],clean[0]) and torch.equal(node[1],md)
    coarse_only=(clean[0],clean[1],node[2])
    delta=(clean[2].float()-node[2].float())[0].cpu().numpy().reshape(clean[2].shape[1],-1)
    rs,repairinfo=repairs(delta,cbrain,seed(pid,group,'coarse_repair'))
    states={'edge':edge,'node':node,'coarse_only':coarse_only};repair_audit={}
    for kind,vector in rs.items():
     repaired=(node[2].float()+torch.from_numpy(vector.reshape(clean[2].shape)).cuda()).to(clean[2].dtype)
     if kind=='correct':assert torch.equal(repaired,clean[2]),'Correct additive repair did not reproduce clean coarse state'
     effective=(repaired.float()-node[2].float()).cpu().numpy();effective_norm=float(np.linalg.norm(effective.astype(np.float64)))
     target_norm=float(np.linalg.norm(delta.astype(np.float64)))
     err=abs(effective_norm/max(target_norm,1e-30)-1) if target_norm>1e-10 else 0
     assert err<.05,'Post-cast repair energy mismatch'
     states['restore_'+kind]=(clean[0],md,repaired)
     repair_audit[kind]={'actual_repair_l2':effective_norm,'target_repair_l2':target_norm,'relative_energy_error':err,'repaired_sha256':ms.td(repaired)}
    audits[group]={'middle_actual_l2':norm,'middle_relative_roi_l2':norm/max(float(np.linalg.norm(x[:,ii].astype(np.float64))),1e-30),
     'coarse_propagation':response(node[2],clean[2],croi),'repair':repairinfo,'realized_repair':repair_audit}
    ms.npz(dest/'path_states'/(group+'.npz'),middle=md.float().cpu().numpy(),coarse_node=node[2].float().cpu().numpy(),**{'repair_'+k:v for k,v in rs.items()})
    edge_hash=None
    for kind in ['edge','node','coarse_only','restore_correct','restore_shuffled','restore_random']:
     hs=evaluate(group+'_'+kind,states[kind],{'family':family,'dose':dose,'path':kind},expected=edge_hash if kind=='restore_correct' else None)
     if kind=='edge':edge_hash=hs
    r.save(dest/'path_audit.json',{'patient':pid,'protocol_sha256':ph,'middle_region':regioninfo,'middle_donors':donors,'groups':audits})
    del states,node,edge,coarse_only,md,rs,delta,repaired;gc.collect();torch.cuda.empty_cache()
  evaluate('replay',None,expected=bhash);assert len(records)==28
  result={'patient':pid,'role':rows[pid]['role'],'conditions':records,'protocol_sha256':ph,'planes':planes,'seconds':time.monotonic()-t0,'historical_clean_exact':True}
  r.save(dest/'inference.json',result);times.append(result['seconds'])
  del a,known,clean,baseline,bz,bc;gc.collect();torch.cuda.empty_cache()
 assert ms.digest(model)==before
 r.save(P/('model_integrity_'+rows[ids[0]]['role']+'.json'),{'before':before,'after':ms.digest(model),'optimizer_updates':0})
 del model;gc.collect();torch.cuda.empty_cache();return times
def main():
 (P/'results').mkdir(exist_ok=True)
 lock=Path('/root/autodl-tmp/multiscale_mechanism.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 stage=(P/'run.lock').open('a');fcntl.flock(stage,fcntl.LOCK_EX|fcntl.LOCK_NB)
 signal.signal(signal.SIGTERM,ms.stop);signal.signal(signal.SIGINT,ms.stop)
 p=r.read(P/'protocol.json')
 for n,h in r.read(P/'manifest.json').items():assert r.sha(P/n)==h,n
 for n,h in p['dependencies'].items():assert r.sha(B/n)==h,n
 parent,_,rows,stats=r.setup()
 assert set(p['engineering_train'])<=set(parent['training_patients']) and set(p['discovery_dev'])<=set(parent['final_dev'])
 assert all(rows[i]['role']=='train' for i in p['engineering_train']) and all(rows[i]['role']=='discovery' for i in p['discovery_dev'])
 r.save(P/'operator_checks.json',test());status('starting')
 ti=inference(p,p['engineering_train'],rows,stats);td=ms.decode(p,p['engineering_train'],rows,stats)
 elapsed=time.monotonic()-START;estimate=(sum(ti)+sum(td))/max(len(ti),1)*12 if ti else None
 r.save(P/'engineering_verified.json',{'status':'passed','patients':p['engineering_train'],'historical_clean_exact':True,'middle_hook_noop_exact':True,'correct_restore_equals_edge_exact':True,'zero_parameter_updates':True,'elapsed_seconds':elapsed,'estimated_remaining_seconds':estimate})
 if estimate is not None:assert elapsed+estimate<6600,'Projected budget exceeds two-hour cap'
 inference(p,p['discovery_dev'],rows,stats);ms.decode(p,p['discovery_dev'],rows,stats)
 data=[r.read(P/'cases'/pid/'evaluation.json') for pid in p['engineering_train']+p['discovery_dev']];r.save(P/'results/patient_metrics.json',data)
 spec=importlib.util.spec_from_file_location('path_analysis',P/'analyze.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.make(P,data)
 hashes={str(f.relative_to(P)):r.sha(f) for f in P.rglob('*') if f.is_file() and f.suffix in ['.json','.npz','.txt','.png','.pdf'] and f.name not in ['integrity.json','status.json']}
 r.save(P/'integrity.json',{'protocol_sha256':r.sha(P/'protocol.json'),'files':hashes,'optimizer_updates':0,'sealed_scored':0,'maximum_configurations':392})
 status('complete',patients=len(data),next='Review middle-node propagation and controlled repair; no training or further experiment automatically launched.')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  r.save(P/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'unix_time':time.time()});status('failed',error=repr(e));raise
