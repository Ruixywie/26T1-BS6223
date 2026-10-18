"""Descriptive paired path contrasts; no natural/pure mediation claim."""
import json,itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
METRICS=['seg.positive_dice','gen.vs_raw.brain_mae','gen.vs_raw.lesion_mae','gen.vs_raw.boundary_mae','gen.regions.boundary.gradient_magnitude_mae','seg_regions.interior.error_rate','seg_regions.boundary.error_rate']
def get(d,path):
 for k in path.split('.'):
  if not isinstance(d,dict):return None
  d=d.get(k)
 return d
def summary(x):
 x=np.array([v for v in x if v is not None and np.isfinite(v)],float)
 if not len(x):return {'n':0,'mean':None,'ci95':None}
 rng=np.random.default_rng(101);b=x[rng.integers(len(x),size=(2000,len(x)))].mean(1)
 return {'n':len(x),'mean':float(x.mean()),'ci95':np.quantile(b,[.025,.975]).tolist(),'positive_count':int((x>0).sum()),'negative_count':int((x<0).sum())}
def write(f,d):f.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
def make(p,data):
 p=Path(p);out=p/'results';out.mkdir(exist_ok=True)
 maps={v['patient']:{c['name']:c for c in v['conditions']} for v in data if v['role']=='discovery'}
 rows=[]
 for family,dose in itertools.product(['mixed','correlated'],[.25,.75]):
  prefix=family+'_'+str(dose)+'_'
  for metric in METRICS:
   sign=-1 if metric=='seg.positive_dice' else 1
   contrasts={'edge_vs_clean':{'edge':1,'clean':-1},'node_vs_clean':{'node':1,'clean':-1},'coarse_only_vs_clean':{'coarse_only':1,'clean':-1},
    'node_vs_edge':{'node':1,'edge':-1},'error_interaction':{'node':1,'edge':-1,'coarse_only':-1,'clean':1},
    'shuffled_minus_correct':{'restore_shuffled':1,'restore_correct':-1},'random_minus_correct':{'restore_random':1,'restore_correct':-1}}
   for label,weights in contrasts.items():
    patients=[]
    for pid,m in maps.items():
     xs={n:get(m['clean' if n=='clean' else prefix+n],metric) for n in weights}
     if any(v is None for v in xs.values()):continue
     patients.append({'patient':pid,'difference_error_scale':float(sign*sum(weights[n]*xs[n] for n in xs))})
    rows.append({'family':family,'dose':dose,'metric':metric,'contrast':label,**summary([v['difference_error_scale'] for v in patients]),'patients':patients})
 write(out/'paired_path_contrasts.json',rows)
 propagation=[]
 for pid in maps:
  f=p/'cases'/pid/'path_audit.json'
  if f.exists():
   a=json.loads(f.read_text())
   for group,v in a['groups'].items():propagation.append({'patient':pid,'group':group,**v['coarse_propagation']})
 write(out/'coarse_propagation.json',propagation)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
 for ax,(family,metric) in zip(axs.flat,itertools.product(['mixed','correlated'],['seg.positive_dice','gen.vs_raw.lesion_mae'])):
  for j,dose in enumerate([.25,.75]):
   entries=[next(r for r in rows if r['family']==family and r['dose']==dose and r['metric']==metric and r['contrast']==c) for c in ['edge_vs_clean','node_vs_clean','coarse_only_vs_clean']]
   vals=np.array([r['mean'] for r in entries]);limits=np.array([r['ci95'] for r in entries]);x=np.arange(3)+(j-.5)*.3
   ax.errorbar(x,vals,yerr=np.maximum(np.stack([vals-limits[:,0],limits[:,1]-vals]),0),fmt='o',capsize=3,label=f'dose {dose}',color=['#547ca8','#bd7659'][j])
  ax.axhline(0,color='black',lw=.6);ax.set_xticks(range(3),['Middle edge','Middle node','Coarse only']);ax.set_title(family+' | '+('Dice loss' if metric.startswith('seg') else 'Lesion MAE increase'));ax.legend(frameon=False)
 fig.savefig(out/'edge_node_effects.png',dpi=220);fig.savefig(out/'edge_node_effects.pdf');plt.close(fig)
 lines=['中尺度出口与内部节点路径诊断：自动汇总（需核验）','2训练工程病例+12已暴露开发；固定联合模型/VAE、全尺寸、零参数更新。',
 'Middle edge: F0,Md,C0; Middle node: F0,Md,C(Md); Coarse only: F0,M0,C(Md).',
 '正确粗尺度恢复后等于Middle edge是构造恒等式/实现检查，不是独立的机制证明。',
 'node-edge是指定中尺度受损背景下改变粗尺度的条件效应；不是纯自然间接效应。',
 '错误恢复控制匹配修复向量的分区通道均值/L2，不完全匹配空间平滑性或协方差；避免将错位恢复的损伤直接解释成语义专一性。',
 '误差指标非线性、混合状态离分布、已暴露病例与有限干预范围均限制因果解释。','']
 for r in rows:
  if r['metric'] in ['seg.positive_dice','gen.vs_raw.lesion_mae'] and r['contrast'] in ['node_vs_edge','coarse_only_vs_clean','shuffled_minus_correct','random_minus_correct']:
   lines.append(f"{r['family']} {r['dose']} {r['metric']} {r['contrast']}: mean={r['mean']} CI95={r['ci95']} n={r['n']}")
 lines+=['','未自动启动训练、尺度删除、非饱和细尺度实验、扩大病例或BrainFM实验。']
 (out/'REPORT.txt').write_text('\n'.join(lines),encoding='utf-8')
