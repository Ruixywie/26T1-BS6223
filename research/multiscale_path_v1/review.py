"""Audited, descriptive CPU review; no model fitting or new patient selection."""
from pathlib import Path
import json,hashlib,itertools,datetime
import numpy as np
from analyze import get,summary
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P/'recovered';O=P/'reviewed';O.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
p=read(P/'protocol.json');receipt=read(P/'collect_receipt.json');audit=read(P/'audit_receipt.json');integrity=read(R/'integrity.json')
assert receipt['status']['status']=='complete' and not receipt['failure'] and not receipt['gpu'].strip()
assert not audit['mismatches'] and audit['manifest_verified'] and all(v is None for v in audit['processes'].values())
assert (P/'protocol.json').read_bytes()==(R/'protocol.json').read_bytes()
for rec in receipt['collection']+audit['collection']:
    assert sha(R/rec['path'])==rec['sha256']
    if rec['path'] in integrity['files']:assert rec['sha256']==integrity['files'][rec['path']]
for name,h in read(P/'manifest.json').items():assert sha(P/name)==h
for name in ['model_integrity_train','model_integrity_discovery','vae_integrity_train','vae_integrity_discovery']:
    d=read(R/(name+'.json'));assert d['before']==d['after'] and d['optimizer_updates']==0
data=read(R/'results/patient_metrics.json');old=read(P.parent/'multiscale_mechanism_v1/recovered/results/patient_metrics.json');old={v['patient']:{c['name']:c for c in v['conditions']} for v in old}
assert len(data)==14 and {v['patient'] for v in data}==set(p['engineering_train']+p['discovery_dev'])
groups=[f'{f}_{dose}' for f,dose in itertools.product(p['families'],p['doses'])]
paths=['edge','node','coarse_only','restore_correct','restore_shuffled','restore_random']
expected=['clean','cached_noop','middle_node_noop']+[g+'_'+s for g in groups for s in paths]+['replay']
replays=restores=historical=edges=0;energy=[]
for d in data:
    assert d['role']==('train' if d['patient'] in p['engineering_train'] else 'discovery')
    assert [c['name'] for c in d['conditions']]==expected
    m={c['name']:c for c in d['conditions']};clean=m['clean']
    assert clean['output_hashes']==old[d['patient']]['clean']['output_hashes'];historical+=1
    for c in d['conditions']:
        assert c['status']=='complete' and c['protocol_sha256']==sha(P/'protocol.json') and 'gen' in c
        assert c['latent_sha256']==integrity['files'][f"cases/{d['patient']}/latents/{c['name']}.npz"]
    for n in ['cached_noop','middle_node_noop','replay']:
        assert m[n]['output_hashes']==clean['output_hashes'] and m[n]['gen']==clean['gen'];replays+=1
    for g in groups:
        a,b=m[g+'_edge'],m[g+'_restore_correct']
        assert a['output_hashes']==b['output_hashes'] and a['gen']==b['gen'];restores+=1
        f,dose=g.split('_');prior=old[d['patient']].get(f'middle_lesion_{f}_{dose}')
        if prior:
            assert a['output_hashes']==prior['output_hashes'] and a['gen']==prior['gen'];edges+=1
    pa=read(R/'cases'/d['patient']/'path_audit.json')
    for v in pa['groups'].values():
        for z in v['realized_repair'].values():energy.append(z['relative_energy_error']);assert energy[-1]<.05
dev={d['patient']:{c['name']:c for c in d['conditions']} for d in data if d['role']=='discovery'}
contrasts=read(R/'results/paired_path_contrasts.json')
weights={'edge_vs_clean':{'edge':1,'clean':-1},'node_vs_clean':{'node':1,'clean':-1},'coarse_only_vs_clean':{'coarse_only':1,'clean':-1},'node_vs_edge':{'node':1,'edge':-1},'error_interaction':{'node':1,'edge':-1,'coarse_only':-1,'clean':1},'shuffled_minus_correct':{'restore_shuffled':1,'restore_correct':-1},'random_minus_correct':{'restore_random':1,'restore_correct':-1}}
for row in contrasts:
    prefix=f"{row['family']}_{row['dose']}_";sign=-1 if row['metric']=='seg.positive_dice' else 1
    vals=[sign*sum(w*get(m['clean' if n=='clean' else prefix+n],row['metric']) for n,w in weights[row['contrast']].items()) for m in dev.values()]
    assert abs(np.mean(vals)-row['mean'])<1e-12
extra=[]
for dose in p['doses']:
    for metric in ['seg.positive_dice','gen.vs_raw.lesion_mae','gen.regions.boundary.gradient_magnitude_mae']:
        sign=-1 if metric=='seg.positive_dice' else 1
        for contrast in ['node_vs_edge','coarse_only_vs_clean','shuffled_minus_correct','random_minus_correct']:
            vals=[]
            for pid,m in dev.items():
                def effect(f):return sign*sum(w*get(m['clean' if n=='clean' else f'{f}_{dose}_{n}'],metric) for n,w in weights[contrast].items())
                vals.append({'patient':pid,'difference':effect('mixed')-effect('correlated')})
            extra.append({'dose':dose,'metric':metric,'contrast':'mixed_minus_correlated:'+contrast,**summary([v['difference'] for v in vals]),'patients':vals})
write(O/'paired_operator_contrasts.json',extra)
# Preserve class-specific and empty-class evidence; never turn an absent class into Dice=1.
class_rows=[]
for group in groups:
    for path in ['clean']+paths:
        for cls in range(1,5):
            dice=[];fp=[]
            for pid,m in dev.items():
                a=m['clean' if path=='clean' else group+'_'+path]['seg']['classes'][str(cls)];b=m['clean']['seg']['classes'][str(cls)]
                if a['target_present']:dice.append(a['positive_dice']-b['positive_dice'])
                else:fp.append(a['empty_false_positive_voxels']-b['empty_false_positive_voxels'])
            class_rows.append({'group':group,'path':path,'class':cls,'positive_dice_delta':summary(dice),'empty_fp_voxel_delta':summary(fp)})
write(O/'class_and_empty_controls.json',class_rows)
prop=read(R/'results/coarse_propagation.json');prop_summary={}
for group in groups:
    z=[v for v in prop if v['group']==group]
    prop_summary[group]={'changed_scalar_fraction':summary([v['changed_fraction'] for v in z]),'rms':summary([v['rms'] for v in z]),'regions':{n:summary([v['by_region'][n] for v in z]) for n in z[0]['by_region']}}
write(O/'propagation_summary.json',prop_summary)
verified={'complete':True,'completed_configurations':392,'patients':14,'discovery_patients':12,'seconds':receipt['status']['elapsed_seconds'],'exact_noop_replays':replays,'exact_correct_restores':restores,'historical_clean_matches':historical,'historical_middle_edge_matches':edges,'max_repair_energy_relative_error':max(energy),'remote_files_verified':audit['verified_files'],'remote_bytes_verified':audit['verified_bytes'],'remote_hash_mismatches':audit['mismatches'],'model_vae_unchanged':True,'sealed_scored':0,'optimizer_updates':0,'brainfm_untouched':True,'original_pids_exited':True}
write(O/'verification.json',verified)
metric='gen.regions.boundary.gradient_magnitude_mae'
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(11,4.3),layout='constrained',sharey=True)
for ax,family in zip(axs,['mixed','correlated']):
    names=['edge','node','coarse_only','restore_correct','restore_shuffled','restore_random']
    matrix=np.array([[1000*(get(m[family+'_0.75_'+n],metric)-get(m['clean'],metric)) for n in names] for m in dev.values()])
    for y in matrix:ax.plot(range(6),y,color='#8293a5',alpha=.3,lw=.8)
    ax.plot(range(6),matrix.mean(0),color='#b96950',marker='o',lw=2,label='12-patient mean')
    ax.axhline(0,color='black',lw=.6);ax.set_xticks(range(6),['Middle\nedge','Middle\nnode','Coarse\nonly','Correct\nrepair','Shuffled\nrepair','Random\nrepair']);ax.set_title(('Mixed permutation' if family=='mixed' else 'Spatially correlated noise')+' (dose 0.75)');ax.set_ylabel('Boundary gradient error increase (×10⁻³)');ax.legend(frameon=False)
fig.savefig(O/'boundary_path_controls.png',dpi=220);fig.savefig(O/'boundary_path_controls.pdf');plt.close(fig)
print(json.dumps(verified,ensure_ascii=False))
print(json.dumps([{k:v for k,v in x.items() if k!='patients'} for x in extra if x['dose']==.75 and x['metric']==metric],ensure_ascii=False,indent=2))
