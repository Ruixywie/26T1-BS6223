"""Frozen full-volume feature characterization, no training, no held-out access."""
import os,sys,time,json,hashlib,gc,fcntl,signal
from pathlib import Path
P=Path(__file__).resolve().parent;B=P.parent
sys.path.insert(0,str(B/'joint_working_v1'))
import joint_model as jm
from joint_model import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=jm.r; STOP=False
def stop(*args):
    global STOP;STOP=True
def save(path,obj):r.save(path,obj)
def digest(m):
    h=hashlib.sha256()
    for name,v in sorted(m.state_dict().items()):
        h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def cka(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64);a-=a.mean(0);b-=b.mean(0)
    den=np.linalg.norm(a.T@a)*np.linalg.norm(b.T@b)
    return float(np.square(a.T@b).sum()/den) if den>1e-20 else None
def vector_rms(a):return float(np.sqrt(np.mean(a.astype(np.float64)**2)))
def descriptor(a):
    x=a.astype(np.float64);ev=np.maximum(np.linalg.eigvalsh(np.cov(x,rowvar=False)),0)
    return {'rms':vector_rms(x),'centered_rms':vector_rms(x-x.mean(0)),
            'participation_rank':float(ev.sum()**2/max(np.square(ev).sum(),1e-20))}
def pack(v,coords):
    if v.ndim==3:
        assert v.shape[1]==18000;v=v.transpose(1,2).reshape(1,v.shape[2],30,30,20)
    assert v.ndim==5 and v.shape[0]==1
    v=v[0].float();grid=np.array(v.shape[1:]);ix=np.minimum(((coords+.5)/np.array([30,30,20])*grid).astype(int),grid-1)
    idx=torch.as_tensor(ix,device=v.device)
    a={'sample':v[:,idx[:,0],idx[:,1],idx[:,2]].T.cpu().numpy().astype(np.float32),'grid':grid}
    for axis in range(3):a[f'plane{axis}']=v.select(axis+1,int(grid[axis]//2)).movedim(0,-1).cpu().numpy().astype(np.float32)
    return a
def get_sites(m):
    return {'fine':m.encoder.fine,'middle':m.encoder.local[-1],'coarse':m.encoder.global_blocks[-1],
            'seg_fine':m.fuse0,'base_fine':m.base_head.fuse_fine,'condition':m.gen_condition,
            'correction1':m.correction.core.blocks[0],'correction6':m.correction.core.blocks[-1]}
def read_arrays(cp,pid):
    with np.load(P/'features'/f'{cp}__{pid}.npz',allow_pickle=False) as a:return {k:a[k] for k in a.files}

@torch.inference_mode()
def extract(p,rows,stats):
    dest=P/'features';dest.mkdir(exist_ok=True);meta={};bank={};selected=p['fit_train']+p['discovery_dev']
    for idx,pid in enumerate(selected):
        assert rows[pid]['role']==('train' if pid in p['fit_train'] else 'discovery')
        a=r.load_case(rows[pid],True)
        mask=np.pad(a['observed_brain_mask'].astype(bool),[(0,0),(0,0),(0,5)])
        brain=mask.reshape(30,8,30,8,20,8).mean((1,3,5))>=.5
        candidates=np.flatnonzero(brain);assert len(candidates)>=p['sample_count_per_patient']
        seed=p['seed']+int(hashlib.sha256(pid.encode()).hexdigest()[:8],16)
        ids=np.sort(np.random.default_rng(seed).choice(candidates,p['sample_count_per_patient'],replace=False))
        coords=np.stack(np.unravel_index(ids,(30,30,20)),-1)
        y=np.pad(a['label'],[(0,0),(0,0),(0,5)])
        frac=np.stack([(y==c).reshape(30,8,30,8,20,8).mean((1,3,5)).ravel()[ids] for c in range(5)],-1)
        entry={'coords':coords,'brain':brain,'fractions':frac,'role':rows[pid]['role']}
        for axis in range(3):
            entry[f'label_plane{axis}']=np.take(y,y.shape[axis]//2,axis=axis)
            fp=np.pad(a['flair'],[(0,0),(0,0),(0,5)])
            entry[f'flair_plane{axis}']=np.take(fp,fp.shape[axis]//2,axis=axis)
        meta[pid]=entry;bank[pid]=r.normalize_known(a['latent'][:3],stats)
        with torch.autocast('cuda',dtype=torch.bfloat16):raw=pack(torch.from_numpy(bank[pid]).cuda(),coords)
        np.savez_compressed(dest/f'raw__{pid}.npz',**{f'raw_{k}':v for k,v in raw.items()},coordinates=coords,label_fractions_analysis_only=frac)
        if pid in p['visual_patients']:np.savez_compressed(P/'results'/f'reference__{pid}.npz',**{k:v for k,v in entry.items() if isinstance(v,np.ndarray)})
    m=jm.JointModel(jm.initial_model(r.read(B/'spatial_synthesis_v1r2/protocol.json'))).cuda().eval().requires_grad_(False)
    index=[];joint0=None
    for cp in p['checkpoints']:
        if STOP:raise InterruptedError('Bounded run stopped between checkpoints')
        f=B/cp['path'];assert r.sha(f)==cp['sha256'],str(f)
        q=torch.load(f,map_location='cpu',weights_only=False)
        if cp['kind']=='joint':m.load_state_dict(q['model'])
        else:m.encoder.load_state_dict({n.removeprefix('encoder.'):v for n,v in q['model'].items() if n.startswith('encoder.')})
        del q;gc.collect();m.eval();before=digest(m);ed=digest(m.encoder)
        if cp['id']=='joint_0':joint0=ed
        if cp['id']=='gen':assert ed==joint0,'Grafted encoder must equal source generation encoder'
        names=p['sites'] if cp['kind']=='joint' else p['sites'][:3]
        for pid in selected:
            if STOP:raise InterruptedError('Bounded run stopped between patients')
            arrays={};handles=[];coords=meta[pid]['coords'];known=torch.from_numpy(bank[pid]).cuda();start=time.time()
            def capture(name,out):
                packed=pack(out,coords)
                if name+'_sample' in arrays:
                    assert np.array_equal(arrays[name+'_sample'],packed['sample']),'Shared encoder call mismatch'
                    return
                for key,value in packed.items():arrays[name+'_'+key]=value
            try:
                for name,module in get_sites(m).items():
                    if name in names:handles.append(module.register_forward_hook(lambda mod,args,out,n=name:capture(n,out)))
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    if cp['kind']=='joint':
                        s=m(known,'seg');g=m(known,'gen');assert torch.isfinite(s).all() and torch.isfinite(g).all();del s,g
                    else:out=m.encoder(known);del out
            finally:
                for h in handles:h.remove()
            assert all(np.isfinite(v).all() for v in arrays.values())
            f=dest/f"{cp['id']}__{pid}.npz";np.savez_compressed(f,**arrays)
            index.append({'checkpoint':cp['id'],'patient':pid,'role':meta[pid]['role'],'file':str(f.relative_to(P)),'sha256':r.sha(f),'seconds':time.time()-start,'sites':names,'input':'T1/T1ce/T2 only'})
            save(P/'status.json',{'status':'extracting','pid':os.getpid(),'checkpoint':cp['id'],'patient':pid,'completed':len(index),'total':len(selected)*len(p['checkpoints'])})
            del known
        assert digest(m)==before,'Frozen inference changed parameters or buffers'
    save(P/'feature_index.json',{'protocol_sha256':r.sha(P/'protocol.json'),'records':index,'no_parameter_updates':True,'shared_encoder_equal_by_construction':True})
    del m,bank;gc.collect();torch.cuda.empty_cache()
    return meta

def analyze(p,meta):
    result=P/'results';joint=[c['id'] for c in p['checkpoints'] if c['kind']=='joint'];basis={};basis_arrays={};descriptors=[];comparisons=[]
    for site in p['sites']:
        x=np.concatenate([read_arrays(cp,pid)[site+'_sample'] for cp in joint for pid in p['fit_train']]).astype(np.float64)
        mu=x.mean(0);xc=x-mu;val,vec=np.linalg.eigh(xc.T@xc/(len(x)-1));order=np.argsort(val)[::-1];val=val[order];vec=vec[:,order[:3]]
        for col in range(3):
            if vec[np.abs(vec[:,col]).argmax(),col]<0:vec[:,col]*=-1
        z=xc@vec;lo,hi=np.percentile(z,[1,99],axis=0);assert np.all(hi>lo)
        basis[site]=(mu,vec,lo,hi);basis_arrays.update({site+'_mean':mu,site+'_components':vec,site+'_lo':lo,site+'_hi':hi,site+'_variance_ratio':val[:3]/val.sum()})
        for cp in joint:
            for pid in p['discovery_dev']:
                a=read_arrays(cp,pid)[site+'_sample'];descriptors.append({'checkpoint':cp,'patient':pid,'site':site,**descriptor(a),'pca3_fraction_current_variance':float(np.var((a-mu)@vec,axis=0).sum()/max(np.var(a,axis=0).sum(),1e-20))})
    np.savez_compressed(result/'training_only_pca_basis.npz',**basis_arrays)
    for pid in p['discovery_dev']:
        arrays={cp['id']:read_arrays(cp['id'],pid) for cp in p['checkpoints']};raw=read_arrays('raw',pid)['raw_sample'];coords=meta[pid]['coords'];xyz=(coords+.5)/np.array([30,30,20])*2-1
        phase=xyz[:,:,None]*np.arange(1,5)[None,None,:]*np.pi;position=np.concatenate([np.sin(phase),np.cos(phase)],-1).reshape(len(coords),-1)
        for cp in joint:
            for site in p['sites'][:3]:
                a=arrays[cp][site+'_sample'];refs={'random':arrays['random'][site+'_sample'],'single_seg':arrays['seg'][site+'_sample'],'single_gen':arrays['gen'][site+'_sample'],'joint_0':arrays['joint_0'][site+'_sample'],'raw_VAE':raw,'position':position}
                for ref,v in refs.items():comparisons.append({'patient':pid,'checkpoint':cp,'site':site,'reference':ref,'linear_cka':cka(a,v)})
    aggregates=[]
    for cp in joint:
        for site in p['sites'][:3]:
            for ref in ['random','single_seg','single_gen','joint_0','raw_VAE','position']:
                vals=[v['linear_cka'] for v in comparisons if v['checkpoint']==cp and v['site']==site and v['reference']==ref]
                aggregates.append({'checkpoint':cp,'site':site,'reference':ref,'patient_n':len(vals),'mean':float(np.mean(vals)),'min':float(np.min(vals)),'max':float(np.max(vals))})
    save(result/'descriptors.json',descriptors);save(result/'cka_patient_rows.json',comparisons)
    save(result/'summary.json',{'status':'complete_descriptive_only','n_train_fit':8,'n_dev_discovery':12,'extension_not_analyzed':28,'locked_not_accessed':35,'aggregates':aggregates,'pca_explained_variance':{s:basis_arrays[s+'_variance_ratio'].tolist() for s in p['sites']},'warning':'CKA/PCA do not measure capacity, sharing benefit, or causal use. Joint0 is pretrained. Branches have different coordinate spaces.'})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':180})
    sites=['fine','middle','coarse','seg_fine','correction6']
    titles=['Fine shared features','Middle shared features','Coarse shared features','Segmentation fusion','Synthesis correction 6']
    for pid in p['visual_patients']:
        for axis in [0,1,2]:
            fig,axs=plt.subplots(4,5,figsize=(12,9),layout='constrained')
            for i,cp in enumerate(joint):
                a=read_arrays(cp,pid)
                for j,site in enumerate(sites):
                    mu,vec,lo,hi=basis[site];z=(a[site+f'_plane{axis}']-mu)@vec;rgb=np.clip((z-lo)/(hi-lo),0,1)
                    axs[i,j].imshow(np.transpose(rgb,(1,0,2)),origin='lower',interpolation='nearest');axs[i,j].set_xticks([]);axs[i,j].set_yticks([])
                    if i==0:axs[i,j].set_title(titles[j])
                    if j==0:axs[i,j].set_ylabel(f"{int(cp.split('_')[1])//2:,} updates/task")
            fig.suptitle(f'{pid} | central RAS axis {axis} slice | descriptive PCA\nTraining-only basis pooled across checkpoints; colors comparable within a column only',fontsize=11)
            fig.savefig(result/f'pca_{pid}_axis{axis}.png');plt.close(fig)
        fig,axs=plt.subplots(2,3,figsize=(9,6),layout='constrained')
        for axis in range(3):
            axs[0,axis].imshow(meta[pid][f'flair_plane{axis}'].T,origin='lower',cmap='gray',vmin=0,vmax=1)
            axs[1,axis].imshow(meta[pid][f'label_plane{axis}'].T,origin='lower',cmap=matplotlib.colors.ListedColormap(['black','#d55e00','#cc79a7','#009e73','#0072b2']),vmin=0,vmax=4,interpolation='nearest')
            axs[0,axis].set_title(f'Central axis {axis}')
            for ax in axs[:,axis]:ax.axis('off')
        fig.suptitle(f'{pid} | FLAIR / reference labels (offline display only)\nBlack=background, orange=ET, purple=NETC, green=SNFH, blue=RC',fontsize=10);fig.savefig(result/f'reference_{pid}.png');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout='constrained');refs=['random','single_seg','single_gen','raw_VAE','position'];colors=['#777777','#0072b2','#d55e00','#009e73','#cc79a7']
    for ax,site in zip(axs,p['sites'][:3]):
        for ref,color in zip(refs,colors):
            vals=[next(v['mean'] for v in aggregates if v['checkpoint']==cp and v['site']==site and v['reference']==ref) for cp in joint]
            ax.plot([0,1000,5000,10000],vals,'o-',label=ref,color=color,markersize=4)
        ax.set_title(site);ax.set_ylim(0,1.02);ax.set_xlabel('Joint updates per task');ax.set_ylabel('Mean patient-wise linear CKA');ax.grid(alpha=.15)
    axs[-1].legend(fontsize=7);fig.suptitle('Representation geometry on 12 exposed development patients | similarity is not task utility',fontsize=10)
    fig.savefig(result/'representation_geometry.png');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    for site in p['sites']:
        vals=[[d for d in descriptors if d['checkpoint']==cp and d['site']==site] for cp in joint]
        axs[0].plot([0,1000,5000,10000],[np.mean([v['centered_rms'] for v in a]) for a in vals],'o-',label=site,markersize=3)
        axs[1].plot([0,1000,5000,10000],[np.mean([v['participation_rank'] for v in a]) for a in vals],'o-',label=site,markersize=3)
    axs[0].set_ylabel('Centered activation RMS (descriptive)');axs[1].set_ylabel('Participation rank (descriptive)')
    for ax in axs:ax.set_xlabel('Joint updates per task');ax.grid(alpha=.15)
    axs[1].legend(fontsize=6,ncol=2);fig.suptitle('Shared encoder and task-specific paths | magnitude and rank are not ability scores',fontsize=10)
    fig.savefig(result/'branch_trajectories.png');plt.close(fig)

def main():
    start=time.time();P.joinpath('results').mkdir(exist_ok=True);lock=(B/'formal_training.gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    p=r.read(P/'protocol.json')
    for n,h in r.read(P/'manifest.json').items():assert r.sha(P/n)==h,n
    for n,h in p['dependencies'].items():assert r.sha(B/n)==h,n
    parent,plan,rows,stats=r.setup();assert set(p['fit_train']).issubset(parent['training_patients']) and set(p['discovery_dev']).issubset(parent['final_dev'])
    assert not(set(p['discovery_dev'])&set(p['extension_dev']))
    save(P/'status.json',{'status':'extracting','pid':os.getpid(),'started':start,'optimizer_updates':0})
    meta=extract(p,rows,stats);save(P/'status.json',{'status':'analyzing','pid':os.getpid(),'time':time.time()});analyze(p,meta)
    idx=r.read(P/'feature_index.json');assert len(idx['records'])==140
    for row in idx['records']:assert r.sha(P/row['file'])==row['sha256']
    hashes={str(f.relative_to(P)):r.sha(f) for f in (P/'results').iterdir() if f.is_file()}
    save(P/'integrity.json',{'protocol_sha256':r.sha(P/'protocol.json'),'feature_files_verified':140,'outputs':hashes,'optimizer_updates':0,'locked_access':False,'seconds':time.time()-start})
    save(P/'status.json',{'status':'complete','pid':os.getpid(),'seconds':time.time()-start,'next':'Review descriptive results, freeze at most two hypotheses before controlled interventions. No automatic new jobs.'})
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save(P/'failure.json',{'error':repr(e),'time':time.time()});save(P/'status.json',{'status':'failed','error':repr(e),'pid':os.getpid()});raise
