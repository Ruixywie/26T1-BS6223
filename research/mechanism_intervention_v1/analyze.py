"""Paired patient-level descriptive effects; no feature search or model selection."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def make(P,p,data):
    dev=[v for v in data if v['patient'] in p['discovery_dev']]
    names=sorted(set(v['condition'] for a in dev for v in a['conditions'] if 'kind' in v))
    paired=[];summary=[]
    for a in dev:
        by={v['condition']:v for v in a['conditions']};base=by['clean']
        for name in names:
            if name not in by:continue
            v=by[name]
            d={'patient':a['patient'],'condition':name,'site':v['site'],'region':v['region'],'kind':v['kind'],'dose':v['dose'],
                'delta_positive_dice':v['seg']['positive_dice']-base['seg']['positive_dice'],
                'delta_lesion_mae':v['gen']['vs_raw']['lesion_mae']-base['gen']['vs_raw']['lesion_mae'],
                'delta_boundary_mae':v['gen']['vs_raw']['boundary_mae']-base['gen']['vs_raw']['boundary_mae'],
                'delta_normal_mae':v['gen']['normal_mae']-base['gen']['normal_mae']}
            paired.append(d)
    for name in names:
        vals=[v for v in paired if v['condition']==name]
        summary.append({'condition':name,'n':len(vals),**{k:float(np.mean([v[k] for v in vals])) for k in ['delta_positive_dice','delta_lesion_mae','delta_boundary_mae','delta_normal_mae']}})
    contrasts=[]
    for site in p['sites']:
        for region in ['lesion','normal']:
            for dose in p['doses']:
                vals=[]
                for a in dev:
                    by={v['condition']:v for v in paired if v['patient']==a['patient']}
                    perm=by.get(f'{site}_{region}_permutation_{dose}');noise=by.get(f'{site}_{region}_noise_{dose}')
                    if perm and noise:vals.append({'patient':a['patient'],**{k:perm[k]-noise[k] for k in ['delta_positive_dice','delta_lesion_mae','delta_boundary_mae','delta_normal_mae']}})
                contrasts.append({'site':site,'region':region,'dose':dose,'n':len(vals),'patient_rows':vals,
                    'mean_permutation_minus_noise':{k:float(np.mean([v[k] for v in vals])) if vals else None for k in ['delta_positive_dice','delta_lesion_mae','delta_boundary_mae','delta_normal_mae']}})
    result={'status':'complete_discovery_only','n_dev':len(dev),'n_train_engineering':2,'paired_effects':paired,'condition_means':summary,
        'matched_noise_contrasts':contrasts,'interpretation':'Positive Dice delta is improvement; positive MAE delta is harm. No multiple-comparison significance claims. Perturbation/restoration establishes interface dependence, not shared semantic mechanism.'}
    (P/'results/summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,key,title in zip(axes.flat,['delta_positive_dice','delta_lesion_mae','delta_boundary_mae','delta_normal_mae'],['Segmentation: Dice change (+ better)','Synthesis: lesion MAE change (+ worse)','Synthesis: boundary MAE change (+ worse)','Synthesis: normal MAE change (+ worse)']):
        for i,v in enumerate(summary):
            dots=[d[key] for d in paired if d['condition']==v['condition']]
            ax.scatter([i]*len(dots),dots,s=9,alpha=.4,color='#777777')
            ax.scatter(i,v[key],s=35,color='#0072b2' if '_permutation_' in v['condition'] else '#d55e00',zorder=4)
        ax.axhline(0,color='black',lw=.7);ax.set_title(title)
        ax.set_xticks(range(len(summary)),[v['condition'].replace('permutation','perm').replace('normal','ctrl') for v in summary],rotation=90,fontsize=7)
    fig.suptitle('Frozen scale-interface interventions | 12 exposed development patients\nDots: patients; blue: spatial permutation; orange: matched noise; markers: means')
    fig.savefig(P/'results/paired_effects.png');fig.savefig(P/'results/paired_effects.pdf');plt.close(fig)
    for pid in p['visual_patients']:
        dest=P/'cases'/pid
        with np.load(dest/'seg_slices.npz') as s,np.load(dest/'gen_slices.npz') as g:
            selected=[n for n in ['clean','coarse_lesion_permutation_0.75','coarse_lesion_noise_0.75','fine_lesion_permutation_0.75','fine_lesion_noise_0.75','restore_coarse'] if n in g]
            fig,axs=plt.subplots(len(selected)+1,3,figsize=(9,2*(len(selected)+1)),layout='constrained')
            cmap=matplotlib.colors.ListedColormap(['black','#d55e00','#cc79a7','#009e73','#0072b2'])
            axs[0,0].imshow(s['label'].T,origin='lower',cmap=cmap,vmin=0,vmax=4);axs[0,0].set_title('Reference labels')
            axs[0,1].imshow(s['truth'].T,origin='lower',cmap='gray',vmin=0,vmax=1);axs[0,1].set_title('True FLAIR')
            axs[0,2].axis('off')
            for i,name in enumerate(selected,1):
                axs[i,0].imshow(s[name+'_seg'].T,origin='lower',cmap=cmap,vmin=0,vmax=4);axs[i,0].set_ylabel(name.replace('_',' '),fontsize=7)
                axs[i,1].imshow(g[name].T,origin='lower',cmap='gray',vmin=0,vmax=1)
                im=axs[i,2].imshow(np.abs(g[name]-g['clean']).T,origin='lower',cmap='magma',vmin=0,vmax=.25)
            for ax in axs.flat:ax.set_xticks([]);ax.set_yticks([])
            axs[1,0].set_title('Predicted segmentation');axs[1,1].set_title('Generated FLAIR');axs[1,2].set_title('Absolute change vs clean')
            fig.colorbar(im,ax=axs[1:,2].tolist(),shrink=.4);fig.suptitle(pid+' | fixed maximum-lesion-area slice | development only')
            fig.savefig(P/f'results/intervention_{pid}.png');plt.close(fig)
