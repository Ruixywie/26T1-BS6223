"""Record reproducible spatial features without changing training RNG or labels."""
import math
import numpy as np
import torch


def modules(model,arm):
    if arm=='local_last':
        return {'source':model.source,**{f'block{i+1}':b for i,b in enumerate(model.core.blocks)},
                'seg_projection':model.seg_projection,'tail_input':model.seg_decoder[0]}
    e=model.encoder
    return {'fine':e.fine,'middle':e.middle,'local1':e.local[0],'local2':e.local[1],
            'coarse':e.coarse,'global1':e.global_blocks[0],'global2':e.global_blocks[1],
            'fuse_middle':model.fuse1,'fuse_fine':model.fuse0,'tail_input':model.seg_decoder[0]}


def gradient_record(model,arm):
    result={}
    for name,m in modules(model,arm).items():
        parts=[p.grad.detach().float() for p in m.parameters() if p.grad is not None]
        n=sum(g.numel() for g in parts)
        result[name]={'gradient_rms_after_clip':float((sum(g.square().sum() for g in parts)/n).sqrt()) if n else None,
                      'parameters_with_gradient':n}
    return result


def indices(label):
    y=np.pad(label,[(0,0),(0,0),(0,5)])
    fractions=np.stack([(y==c).reshape(30,8,30,8,20,8).mean((1,3,5)).reshape(-1) for c in range(5)],-1)
    chosen=list(np.linspace(0,17999,64).astype(int))
    for c in range(1,5):
        pos=np.flatnonzero(fractions[:,c]>0)
        if len(pos):chosen.extend(pos[np.linspace(0,len(pos)-1,min(8,len(pos))).astype(int)].tolist())
    ids=np.unique(chosen)
    coords=np.stack(np.unravel_index(ids,(30,30,20)),-1)
    return ids,coords,fractions[ids]


@torch.inference_mode()
def formation(model,arm,step,bank,rows,stats,spec,r,P):
    dest=P/arm/'traces';dest.mkdir(exist_ok=True)
    target=dest/f'formation_{step}.json'
    if target.exists():
        assert r.read(target)['protocol_sha256']==r.sha(P/'protocol.json');return
    model.eval();patients=[]
    for pid in spec['trace_patients']:
        ids,coords,frac=indices(bank[pid]['label'])
        arrays={'reference_token_indices':ids,'reference_grid':np.array([30,30,20]),
                'label_fractions_sampling_only':frac.astype(np.float32)}
        stats_layers=[];handles=[]
        def record(name,kind,v):
            if not isinstance(v,torch.Tensor):return
            if v.ndim==5:
                grid=np.array(v.shape[2:]);c=np.floor((coords+.5)/np.array([30,30,20])*grid).astype(int)
                c=np.minimum(c,grid-1);idx=torch.as_tensor(np.ravel_multi_index(c.T,tuple(grid)),device=v.device)
                sampled=v.flatten(2).transpose(1,2)[:,idx]
            elif v.ndim==3 and v.shape[1] in [18000,36000]:
                ix=np.concatenate([ids,ids+18000]) if v.shape[1]==36000 else ids
                sampled=v[:,torch.as_tensor(ix,device=v.device)]
            else:return
            z=sampled.float().cpu().numpy();assert np.isfinite(z).all()
            arrays[name+'_'+kind]=z
            # These descriptive RMS values are not semantic or causal importance scores.
            stats_layers.append({'module':name,'kind':kind,'shape':list(v.shape),
                                 'sampled_rms':float(np.sqrt(np.mean(z*z))),
                                 'sampled_spatial_centered_rms':float(np.sqrt(np.mean((z-z.mean(1,keepdims=True))**2)))})
        for name,m in modules(model,arm).items():
            handles.append(m.register_forward_pre_hook(lambda mod,args,n=name:record(n,'input',args[0])))
            handles.append(m.register_forward_hook(lambda mod,args,out,n=name:record(n,'output',out)))
        x=torch.from_numpy(r.normalize_known(bank[pid]['latent'][:3],stats)).cuda()
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):out=model(x,'seg')[...,:155]
            assert torch.isfinite(out).all()
            score=r.segscore(out.argmax(1)[0].byte().cpu().numpy(),bank[pid]['label'])
        finally:
            for h in handles:h.remove()
        f=dest/f'features_{step}_{pid}.npz';np.savez_compressed(f,**arrays)
        patients.append({'patient':pid,'role':rows[pid]['role'],'features':str(f.relative_to(P)),
                         'sha256':r.sha(f),'sample_count':len(ids),'layers':stats_layers,'score':score})
        del x,out
    r.save(target,{'step':step,'protocol_sha256':r.sha(P/'protocol.json'),'patients':patients,
                   'sampling':'64 fixed uniformly spaced reference tokens plus up to8 per present class; labels only annotate/select stored feature coordinates, never enter model'})
    model.train()
