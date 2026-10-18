import gc,time,statistics
import numpy as np
from joint_model import *
sys.path.insert(0,str(B/'spatial_encoder_v1'))
from diagnostics import indices
from step_quality_audit import metrics

def module_map(m):
    e=m.encoder
    return {'stem':e.stem,'fine':e.fine,'middle':e.middle,'local1':e.local[0],'local2':e.local[1],'coarse':e.coarse,'global1':e.global_blocks[0],'global2':e.global_blocks[1],
            'seg_mid':m.fuse1,'seg_fine':m.fuse0,'seg_tail':m.seg_decoder[0],'base_mid':m.base_head.fuse_mid,'base_fine':m.base_head.fuse_fine,'condition':m.gen_condition,
            **{f'correction{i+1}':block for i,block in enumerate(m.correction.core.blocks)}}

def gradients(m):
    d={}
    for name,mod in module_map(m).items():
        gs=[v.grad.detach().float() for v in mod.parameters() if v.grad is not None];n=sum(v.numel() for v in gs)
        d[name]={'rms':float((sum(v.square().sum() for v in gs)/n).sqrt()) if n else None,'active_parameters':n}
    return d

@torch.inference_mode()
def traces(m,k,rows,stats,p):
    dest=P/'traces';dest.mkdir(exist_ok=True);m.eval();records=[]
    for pid in p['trace_patients']:
        a=r.load_case(rows[pid]);ids,coords,frac=indices(a['label']);arrays={'reference_ids':ids,'coordinates':coords,'label_fractions_analysis_only':frac};layers=[]
        x=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda()
        for task in ['seg','gen']:
            handles=[]
            def record(name,kind,v):
                if not isinstance(v,torch.Tensor):return
                if v.ndim==5:
                    grid=np.array(v.shape[2:]);c=np.minimum(np.floor((coords+.5)/np.array([30,30,20])*grid).astype(int),grid-1)
                    ix=torch.as_tensor(np.ravel_multi_index(c.T,tuple(grid)),device=v.device);sample=v.flatten(2).transpose(1,2)[:,ix]
                elif v.ndim==3 and v.shape[1]==18000:sample=v[:,torch.as_tensor(ids,device=v.device)]
                else:return
                z=sample.float().cpu().numpy();assert np.isfinite(z).all();arrays[f'{task}_{name}_{kind}']=z
                layers.append({'task':task,'module':name,'kind':kind,'shape':list(v.shape),'sampled_rms':float(np.sqrt(np.mean(z*z)))})
            for name,mod in module_map(m).items():
                handles.append(mod.register_forward_pre_hook(lambda mod,args,n=name:record(n,'input',args[0])))
                handles.append(mod.register_forward_hook(lambda mod,args,out,n=name:record(n,'output',out)))
            try:
                with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x,task)
                assert torch.isfinite(out).all();del out
            finally:
                for h in handles:h.remove()
        # A task-independent shared encoder must give identical features in both calls.
        for n in ['stem','fine','middle','local1','local2','coarse','global1','global2']:
            assert np.array_equal(arrays[f'seg_{n}_output'],arrays[f'gen_{n}_output'])
        f=dest/f'features_{k}_{pid}.npz';np.savez_compressed(f,**arrays);records.append({'patient':pid,'role':rows[pid]['role'],'sha256':r.sha(f),'file':f.name,'layers':layers});del x,a
    r.save(dest/f'formation_{k}.json',{'global_step':k,'protocol_sha256':r.sha(P/'protocol.json'),'patients':records,'shared_encoder_equal_by_construction':True,'warning':'Equality is architectural; not evidence of beneficial sharing.'});m.train()

def gradient_pair(m,k,a,stats,p):
    m.eval();x=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda();stored={};losses={}
    for task in ['seg','gen']:
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=m(x,task)
            loss=r.full_seg_loss(z,torch.from_numpy(a['label'].astype(np.int64)[None]).cuda()) if task=='seg' else F.mse_loss(z.float(),torch.from_numpy(r.normalize_target(a['latent'][3],stats)).cuda())
        loss.backward();assert torch.isfinite(loss)
        stored[task]={n:v.grad.detach().float().cpu().clone() for n,v in m.encoder.named_parameters() if v.grad is not None};losses[task]=float(loss.detach());del z,loss
    dot=sum((stored['seg'][n]*stored['gen'][n]).sum().double() for n in stored['seg']);norms={t:float(sum(v.double().square().sum() for v in d.values()).sqrt()) for t,d in stored.items()}
    r.save(P/'traces'/f'gradient_pair_{k}.json',{'global_step':k,'patient':p['early_train'][0],'loss':losses,'encoder_norms':norms,'encoder_dot':float(dot),'encoder_cosine':float(dot)/max(1e-30,norms['seg']*norms['gen']),'optimizer_updates':0,'scope':'Local unpreconditioned loss gradients, not causal task-benefit score'})
    m.zero_grad(set_to_none=True);m.train();del stored,x;gc.collect();torch.cuda.empty_cache()

@torch.inference_mode()
def evaluate(m,k,rows,stats,p):
    dest=P/f'eval_{k}';dest.mkdir(exist_ok=True)
    if (dest/'metrics.json').exists():assert r.read(dest/'metrics.json')['protocol_sha256']==r.sha(P/'protocol.json');return
    ids=p['final_dev'] if k==p['total_updates'] else p['early_train']+p['early_dev'];m.eval();records=[];zs={};slices={};start=time.time()
    for pid in ids:
        a=r.load_case(rows[pid]);x=torch.from_numpy(r.normalize_known(a['latent'][:3],stats)).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=m(x,'seg')[...,:155];z=m(x,'gen')
        assert torch.isfinite(logits).all() and torch.isfinite(z).all();pred=logits.argmax(1)[0].byte().cpu().numpy();zs[pid]=z.float().cpu()
        records.append({'patient':pid,'role':rows[pid]['role'],'seg':r.segscore(pred,a['label'])})
        np.savez_compressed(dest/f'{pid}.npz',seg=pred,generated_latent=zs[pid].numpy())
        if pid in p['early_dev']:
            plane=int((a['label']>0).sum((0,1)).argmax());slices[f'{pid}_seg']=pred[:,:,plane];slices[f'{pid}_label']=a['label'][:,:,plane]
        r.save(dest/'progress.json',{'phase':'predicting','completed':len(records),'total':len(ids)})
    del x,logits,z,a;gc.collect();torch.cuda.empty_cache();vae=r.vae_model()
    for i,v in enumerate(records):
        pid=v['patient'];a=r.load_case(rows[pid],True);gt=a['flair'];y=a['label'];brain=a['observed_brain_mask'].astype(bool)
        pred=r.decode_flair(vae,zs[pid],stats)[0,0].numpy();rec=r.decode_flair(vae,torch.from_numpy(r.normalize_target(a['latent'][3],stats)),stats)[0,0].numpy()
        v['gen']=metrics(pred,gt,rec,brain,y);v['vae_reference']=metrics(rec,gt,rec,brain,y)
        v['prediction_sha256']=r.sha(dest/f'{pid}.npz')
        if pid in p['early_dev']:
            plane=int((y>0).sum((0,1)).argmax())
            for name,arr in [('truth',gt),('generated',pred),('vae',rec)]:slices[f'{pid}_{name}']=arr[:,:,plane]
        r.save(dest/'progress.json',{'phase':'decoding','completed':i+1,'total':len(records)})
    np.savez_compressed(dest/'slices.npz',**slices)
    r.save(dest/'metrics.json',{'status':'complete','global_step':k,'task_steps':{'seg':k//2,'gen':k//2},'protocol_sha256':r.sha(P/'protocol.json'),'checkpoint_sha256':r.sha(P/f'checkpoint_{k}.pt'),'patients':records,'seconds':time.time()-start,'single_weight_for_both_tasks':True})
    del vae,zs;gc.collect();torch.cuda.empty_cache();m.train()
    if k==4000 and all(v['seg']['predicted_foreground_voxels']==0 for v in records):raise RuntimeError('Both fixed train/dev all-background at2000per task')

def summarize(p):
    d=r.read(P/f"eval_{p['total_updates']}/metrics.json");v=d['patients'];assert len(v)==40 and all(x['role']=='discovery' for x in v)
    g={'positive_dice':statistics.mean(x['seg']['positive_dice'] for x in v),'lesion_mae':statistics.mean(x['gen']['vs_raw']['lesion_mae'] for x in v),'boundary_mae':statistics.mean(x['gen']['vs_raw']['boundary_mae'] for x in v),'brain_mae':statistics.mean(x['gen']['vs_raw']['brain_mae'] for x in v),'gradient_cosine':statistics.mean(x['gen']['normal_spatial_vs_raw']['gradient_cosine'] for x in v)}
    gate=p['gate'];checks={'seg':g['positive_dice']>=gate['positive_dice_min'],'lesion':g['lesion_mae']<=gate['lesion_mae_max'],'boundary':g['boundary_mae']<=gate['boundary_mae_max'],'alignment':g['gradient_cosine']>=gate['gradient_cosine_min']}
    r.save(P/'summary.json',{'means':g,'engineering_gates':checks,'passed_all':all(checks.values()),'scope':'Warm-start joint feasibility on exposed development. Not matched training benefit or clinical validation.','next':'Stop training; collect both tasks, subgroup failures and internal traces before intervention design.'})
