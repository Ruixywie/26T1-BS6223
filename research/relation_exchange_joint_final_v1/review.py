"""Fixed endpoint comparisons; patient uncertainty conditional on one seed."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P/'recovered'
read=lambda f:json.loads(f.read_text(encoding='utf-8'))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for n,h in read(P/'collection_receipt.json').items():assert sha(R/n)==h,n
for n,h in read(P/'manifest.json').items():assert sha(P/n)==h,n
assert sha(P/'protocol.json')==sha(R/'protocol.json')
p=read(P/'protocol.json');ph=sha(P/'protocol.json');st=read(R/'status.json');integ=read(R/'integrity.json')
assert st['status']=='complete' and integ['protocol_sha256']==ph
assert integ['actual_training_updates']==5400 and not integ['router_patients_accessed'] and not integ['locked_access']
arms=['original','self','feature','relation'];ids=p['monitor_train']+p['operator_check']+p['dev']
rows={a:{pid:read((P.parent/'relation_exchange_cohort_v1/recovered/original/eval_0' if a=='original' else R/a/'eval_1800')/(pid+'.json')) for pid in ids} for a in arms}
for a in arms:
 if a!='original':
  done=read(R/a/'complete.json');assert done['step']==1800 and done['task_steps']=={'seg':900,'gen':900} and done['hashes']['vae']==integ['vae_frozen_sha256'] and done['hashes']['original']!=integ['initial_source_hash']
 for pid,q in rows[a].items():
  assert q['patient']==pid
  if a!='original':assert q['protocol_sha256']==ph
  assert q['role']==('discovery' if pid in p['dev'] else 'train')
  if a=='original' and pid in p['dev']:
   f=P.parent/'preserved_path_full_eval_v1/recovered/original'/(pid+'.json')
   ref=read(f);assert all(q[k]==ref[k] for k in ['seg','gen','seg_hash','latent_hash'])

def metric(q,k):
 if k=='positive_dice':return q['seg'][k]
 if k.startswith('dice_'):return q['seg']['classes'][k[-1]]['positive_dice']
 if k=='synthesis_loss':
  vals=[q['gen'][s] for s in ['brain_mae','lesion_mae','boundary_mae']]
  return sum(v if v is not None else 0 for v in vals)/3
 return q['gen'][k]
metrics=['positive_dice']+['dice_'+c for c in ['1','2','3','4']]+['synthesis_loss','brain_mae','lesion_mae','boundary_mae','normal_mae','brain_bias','brain_demeaned_mae','lesion_demeaned_mae','boundary_demeaned_mae','normal_demeaned_mae','boundary_gradient_mae']
groups={'dev40':p['dev'],'operator_check25':p['operator_check'],'monitor_train2':p['monitor_train']}
pairs=[('self','original'),('feature','original'),('relation','original'),('relation','self'),('feature','self'),('relation','feature')]
report=dict(scope='FINAL full MRI-network joint fine-tuning, VAE frozen, fresh matched optimizers; single seed101 fixed endpoints; 300 operator fit,100 untouched calibration,25 training-side check,40 exposed development. Check25 unseen only by NEW modules; old model trained on them. Bootstrap is conditional on fixed weights, unadjusted descriptive intervals, not independent replication or multiplicity-corrected evidence.',elapsed_hours=st['seconds']/3600,metadata_files=len(read(P/'collection_receipt.json')),groups={})
for group,ids in groups.items():
 means={};classes={};contrasts={}
 for a in arms:
  means[a]={};classes[a]={}
  for k in metrics:
   vv=[metric(rows[a][pid],k) for pid in ids if metric(rows[a][pid],k) is not None]
   means[a][k]=dict(n=len(vv),mean=float(np.mean(vv)) if vv else None)
  for c in ['1','2','3','4']:
   pos=[rows[a][pid]['seg']['classes'][c] for pid in ids if rows[a][pid]['seg']['classes'][c]['target_present']]
   empty=[rows[a][pid]['seg']['classes'][c] for pid in ids if not rows[a][pid]['seg']['classes'][c]['target_present']]
   classes[a][c]=dict(positive_n=len(pos),zero_dice_cases=sum(x['positive_dice']==0 for x in pos),no_class_prediction_cases=sum(x['predicted_voxels']==0 for x in pos),empty_n=len(empty),empty_fp_cases=sum(x['predicted_voxels']>0 for x in empty),empty_fp_total_voxels=sum(x['predicted_voxels'] for x in empty),empty_fp_mean_voxels=float(np.mean([x['predicted_voxels'] for x in empty])) if empty else None)
 for a,ref in pairs:
  contrast={}
  for k in metrics:
   pp=[pid for pid in ids if metric(rows[a][pid],k) is not None and metric(rows[ref][pid],k) is not None]
   v=np.array([metric(rows[a][pid],k)-metric(rows[ref][pid],k) for pid in pp])
   if not len(v):continue
   direction=1 if k=='positive_dice' or k.startswith('dice_') else -1
   ci=np.quantile(v[np.random.default_rng(101).integers(0,len(v),(10000,len(v)))].mean(1),[.025,.975]).tolist() if len(ids)>2 else None
   contrast[k]=dict(n=len(v),mean_delta=float(v.mean()),median_delta=float(np.median(v)),ci95=ci,better=None if k=='brain_bias' else int((v*direction>0).sum()),worse=None if k=='brain_bias' else int((v*direction<0).sum()),tied=int((v==0).sum()),patients=pp,deltas=v.tolist())
  joint=sum(metric(rows[a][pid],'positive_dice')>metric(rows[ref][pid],'positive_dice') and metric(rows[a][pid],'synthesis_loss')<metric(rows[ref][pid],'synthesis_loss') for pid in ids)
  contrast['both_primary_improved_descriptive']=dict(count=joint,n=len(ids),scope='descriptive; not prespecified success threshold')
  contrasts[a+'_minus_'+ref]=contrast
 report['groups'][group]=dict(means=means,classes=classes,contrasts=contrasts)
(P/'verified_summary.json').write_text(json.dumps(report,indent=2))

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained')
colors=['#3274a1','#e1812c','#3a923a'];comparisons=['self_minus_original','feature_minus_self','relation_minus_self']
for i,group in enumerate(['dev40','operator_check25']):
 for j,(k,title) in enumerate([('positive_dice','Positive-class Dice (higher better)'),('lesion_mae','Lesion MAE (lower better)'),('boundary_gradient_mae','Boundary gradient MAE (lower better)')]):
  ax=axs[i,j]
  for n,contrast in enumerate(comparisons):
   q=report['groups'][group]['contrasts'][contrast][k];x=q['mean_delta'];lo,hi=q['ci95']
   ax.plot([lo,hi],[n,n],color=colors[n],lw=2);ax.scatter(x,n,color=colors[n],s=30)
  ax.axvline(0,color='gray',ls=':');ax.set(yticks=range(3),yticklabels=['Self - original','Feature - self','Relation - self'],title=title if i==0 else '',xlabel='Mean paired difference')
  ax.invert_yaxis();ax.ticklabel_format(axis='x',style='sci',scilimits=(-3,3))
 axs[i,0].set_ylabel('40 exposed development' if i==0 else '25 new-module check patients')
fig.suptitle('Matched local exchange | Fixed endpoints, one seed\nUnadjusted 95% patient-bootstrap intervals; cohorts reported separately',fontsize=12)
for ext in ['png','pdf','svg']:fig.savefig(P/('results.'+ext),dpi=170)

lines=['关系交换完整共同训练：固定终点评估（2026-10-10回收）','',f'实际耗时{report["elapsed_hours"]:.3f}小时。复用同一MRI模型与预热模块；三组各1800共同训练步，实际5400更新，每组每任务900更新，单seed101。',
'仅VAE冻结；原编码器、任务分支和新增交互全部共同训练。100人路由校准池未加载，35人封存未评分。当前未进行贡献校准训练。',
'指标中的Dice为患者等权阳性类别Dice；逐类Dice只在该类阳性患者上计算，空类误检另报。MAE越低越好。',
'40开发已反复曝光；25人仅未用于新增模块训练，原模型见过它们。不能相加为65人独立测试。下列CI是固定权重患者bootstrap，未校正多重比较，不包含种子随机性。','']
for group in ['dev40','operator_check25']:
 gg=report['groups'][group];lines.append(group)
 for a in arms:
  mm=gg['means'][a];lines.append(a+' | '+ ' | '.join(f'{k}={mm[k]["mean"]:.6f}' for k in ['positive_dice','brain_mae','lesion_mae','boundary_mae','boundary_gradient_mae']))
 for pair in comparisons+['relation_minus_feature']:
  for k in ['positive_dice','lesion_mae','synthesis_loss','boundary_gradient_mae']:
   q=gg['contrasts'][pair][k];lines.append(f'{pair} {k}: delta={q["mean_delta"]:+.8f}, CI={q["ci95"]}, better/worse={q["better"]}/{q["worse"]}')
 lines.append('逐类阳性Dice与空类误检：')
 for c,name in zip(['1','2','3','4'],['ET','NETC','SNFH','RC']):
  for a in arms:
   cc=gg['classes'][a][c];lines.append(f'{name} {a}: positiveDice={gg["means"][a]["dice_"+c]["mean"]}; '+json.dumps(cc))
 lines.append('')
lines += ['解释边界：关系组是否胜出必须与self/feature对照比较，不能只看相对原模型提高。差异接近零不等于已经证明关系没被使用，更不能据此判定门控关闭。',
'训练终点不能直接证明空间对应机制。仅汇总本轮预定的四病例关闭/错位/恢复结果；依用户决定，完成核验后直接进入写作，不追加贡献校准、架构试验或训练预算。',
'实际权重文件、优化器、全网络参数变化与共同起点一致性由remote_file_audit.json另行记录；本报告不把仅有状态complete当作审计完成。']
(P/'REPORT.txt').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'elapsed_hours':report['elapsed_hours'],'metadata_files':report['metadata_files'],'groups':{g:{a:{k:x['mean'] for k,x in report['groups'][g]['means'][a].items() if k in ['positive_dice','lesion_mae','boundary_gradient_mae']} for a in arms} for g in ['dev40','operator_check25']}},indent=2))
