"""Fixed transfer matrix, patient paired gains, learning curves and candidate dependence."""
import json,statistics as st
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def make(P,p):
    out=P/'results';out.mkdir(exist_ok=True);all_eval={};matrix=[];curves=[];summaries=[]
    for source in p['source_order']:
        for task in p['task_order']:
            arm=source+'_'+task;complete=json.loads((P/'arms'/arm/'complete.json').read_text());assert complete['status']=='complete'
            for k in p['anchors']:
                ev=json.loads((P/'arms'/arm/f'eval_{k}'/'metrics.json').read_text());assert ev['status']=='complete'
                all_eval[(source,task,k)]=ev
                for role in ['train','discovery']:
                    # Learning curves keep exactly the early cases at every anchor, including2000.
                    ids=p['early_train'] if role=='train' else p['early_dev']
                    cases=[v for v in ev['patients'] if v['patient'] in ids and v['role']==role]
                    if cases:
                        score=st.mean(metric(v['variants']['clean'],task) for v in cases)
                        curves.append({'source':source,'task':task,'step':k,'role':role,'n':len(cases),'score':score})
            ev=all_eval[(source,task,2000)]
            assert len(ev['patients'])==40 and {v['patient'] for v in ev['patients']}==set(p['final_dev'])
            row={'source':source,'task':task,'n':40,'score':st.mean(metric(v['variants']['clean'],task) for v in ev['patients'])}
            if task=='gen':row.update({key:st.mean(v['variants']['clean']['gen']['vs_raw'][key] for v in ev['patients']) for key in ['boundary_mae','brain_mae']})
            matrix.append(row)
            summaries.append({'source':source,'task':task,'complete':complete,'patients':ev['patients']})
    gains=[];probe_gains=[]
    for task in p['task_order']:
        baseline={v['patient']:v for v in all_eval[('random',task,2000)]['patients']}
        for source in ['seg','gen','joint']:
            cases={v['patient']:v for v in all_eval[(source,task,2000)]['patients']}
            for variant in ['clean','permutation','noise','restore']:
                ids=p['final_dev'] if variant=='clean' else p['probe_dev']
                rows=[{'patient':pid,'gain':benefit(cases[pid]['variants'][variant],baseline[pid]['variants'][variant],task)} for pid in ids]
                gains.append({'source':source,'task':task,'variant':variant,'n':len(rows),'mean_gain':st.mean(v['gain'] for v in rows),
                    'median_gain':st.median(v['gain'] for v in rows),'positive_patients':sum(v['gain']>0 for v in rows),'patients':rows})
            for pid in p['probe_dev']:
                g={variant:benefit(cases[pid]['variants'][variant],baseline[pid]['variants'][variant],task) for variant in ['clean','permutation','noise']}
                probe_gains.append({'source':source,'task':task,'patient':pid,**g,'permutation_minus_noise_gain':g['permutation']-g['noise']})
    result={'status':'complete_fixed_budget_readout_study','matrix':matrix,'learning_curves_fixed_cases':curves,
        'positive_benefit_vs_random':gains,'fixed12_probe_gain_changes':probe_gains,
        'primary_directions':{'seg':'gen','gen':'seg'},'limits':p['limits'],
        'metric_note':'Seg score is positive-class Dice (higher better); gen score is lesion MAE (lower better). Gain vs random uses task-appropriate sign. No seed inference or independent confirmation.'}
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (out/'endpoint_patients.json').write_text(json.dumps(summaries,indent=2,allow_nan=False))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    colors={'random':'#777777','seg':'#0072b2','gen':'#d55e00','joint':'#009e73'}
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,task in zip(axs,p['task_order']):
        for i,source in enumerate(p['source_order']):
            vals=[metric(v['variants']['clean'],task) for v in all_eval[(source,task,2000)]['patients']]
            ax.scatter([i]*len(vals),vals,s=11,alpha=.4,color=colors[source]);ax.scatter(i,st.mean(vals),s=60,marker='D',color=colors[source],edgecolors='black',linewidths=.5)
        ax.set_xticks(range(4),p['source_order']);ax.set_xlabel('Frozen encoder training source')
        ax.set_title('Fresh segmentation head: Dice (+ better)' if task=='seg' else 'Fresh synthesis head: lesion MAE (- better)')
    fig.suptitle('2000 updates per fresh head | 40 exposed development patients')
    fig.savefig(out/'transfer_matrix.png');fig.savefig(out/'transfer_matrix.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,task in zip(axs,p['task_order']):
        for source in p['source_order']:
            vals=[v for v in curves if v['source']==source and v['task']==task and v['role']=='discovery']
            ax.plot([v['step'] for v in vals],[v['score'] for v in vals],marker='o',ms=3,color=colors[source],label=source)
        ax.set_xlabel('Readout optimizer updates');ax.set_title('Fixed2 development: '+('Dice' if task=='seg' else 'lesion MAE'));ax.legend()
    fig.suptitle('Fixed-case learning curves; separate from final40 means')
    fig.savefig(out/'learning_curves.png');fig.savefig(out/'learning_curves.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,task,source in zip(axs,['seg','gen'],['gen','seg']):
        vals=[v for v in probe_gains if v['task']==task and v['source']==source]
        for i,var in enumerate(['clean','permutation','noise']):
            y=[v[var] for v in vals];ax.scatter([i]*len(y),y,alpha=.5,s=18,color=colors[source]);ax.scatter(i,st.mean(y),s=60,marker='D',color=colors[source])
        ax.axhline(0,lw=.8,color='black');ax.set_xticks(range(3),['Clean','Fine permutation','Matched noise']);ax.set_title(source+' encoder -> '+task+'; gain vs random (+ better)')
    fig.suptitle('Fixed12 candidate probe | same patient mask, encoder-specific norm matching')
    fig.savefig(out/'candidate_reuse_probe.png');fig.savefig(out/'candidate_reuse_probe.pdf');plt.close(fig)
    for pid in p['visual_patients']:
        fig,axs=plt.subplots(2,5,figsize=(13,6),layout='constrained')
        for row,task in enumerate(['seg','gen']):
            for col,source in enumerate(p['source_order'],1):
                with np.load(P/'arms'/(source+'_'+task)/'eval_2000'/(pid+'_slices.npz')) as z:
                    if col==1:
                        axs[row,0].imshow(z['label' if task=='seg' else 'truth'].T,origin='lower',cmap='tab10' if task=='seg' else 'gray',vmin=0,vmax=4 if task=='seg' else 1);axs[row,0].set_title('Reference '+task)
                    axs[row,col].imshow(z['clean'].T,origin='lower',cmap='tab10' if task=='seg' else 'gray',vmin=0,vmax=4 if task=='seg' else 1);axs[row,col].set_title(source+' encoder')
        for ax in axs.flat:ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle(pid+' | fixed slice; identical fresh-head budget, different source histories')
        fig.savefig(out/f'endpoint_{pid}.png');plt.close(fig)

def metric(v,task):return v['seg']['positive_dice'] if task=='seg' else v['gen']['vs_raw']['lesion_mae']
def benefit(v,ref,task):return (metric(v,task)-metric(ref,task))*(1 if task=='seg' else -1)
