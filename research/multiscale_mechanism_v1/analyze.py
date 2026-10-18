"""Patient-paired descriptive analysis; no pixel-level independent replicates."""
import json,itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from operators import SCALES
def write(f,x):f.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def get(v,path):
 for key in path.split('.'):
  if not isinstance(v,dict):return None
  v=v.get(key)
 return v
def summary(values):
 vals=np.asarray([x for x in values if x is not None and np.isfinite(x)],float)
 if not len(vals):return {'n':0,'mean':None,'ci95':None}
 rng=np.random.default_rng(101);bs=np.mean(vals[rng.integers(len(vals),size=(2000,len(vals)))],1)
 return {'n':len(vals),'mean':float(vals.mean()),'median':float(np.median(vals)),'ci95':np.quantile(bs,[.025,.975]).tolist(),'positive_count':int((vals>0).sum()),'negative_count':int((vals<0).sum())}
def make(p,data):
 p=Path(p);out=p/'results';out.mkdir(exist_ok=True)
 dev=[v for v in data if v['role']=='discovery']
 maps={v['patient']:{c['name']:c for c in v['conditions'] if c['status']=='complete'} for v in dev}
 metrics=['seg.positive_dice','gen.vs_raw.brain_mae','gen.vs_raw.lesion_mae','gen.vs_raw.boundary_mae']
 metrics += ['seg.classes.'+str(c)+'.positive_dice' for c in range(1,5)]
 metrics += ['gen.regions.'+r+'.mae' for r in ['interior','perilesion','remote_normal']]
 metrics += ['seg_regions.'+r+'.error_rate' for r in ['boundary','interior','perilesion','remote_normal']]
 metrics += ['gen.regions.boundary.gradient_magnitude_mae']
 names=sorted(set().union(*(set(x) for x in maps.values())))
 effects=[]
 for name in names:
  for metric in metrics:
   pairs=[]
   for pid,cases in maps.items():
    a=get(cases.get(name,{}),metric);b=get(cases['clean'],metric)
    if a is not None and b is not None:pairs.append({'patient':pid,'change':a-b})
   effects.append({'condition':name,'metric':metric,**summary([v['change'] for v in pairs]),'pairs':pairs})
 write(out/'paired_effects.json',effects)
 interactions=[]
 for family in ['mixed','correlated']:
  def cname(ss):return '+'.join(s for s in SCALES if s in ss)+'_lesion_'+family+'_0.25' if ss else 'clean'
  for a,b in itertools.combinations(SCALES,2):
   third=next(s for s in SCALES if s not in [a,b])
   for background in [(),(third,)]:
    for metric in metrics[:4]:
     vals=[]
     for pid,cases in maps.items():
      ns=[cname(set(background)|set(extra)) for extra in [(),(a,),(b,),(a,b)]]
      xs=[get(cases.get(n,{}),metric) for n in ns]
      if any(v is None for v in xs):continue
      sign=-1 if metric=='seg.positive_dice' else 1
      vals.append({'patient':pid,'interaction':sign*(xs[3]-xs[1]-xs[2]+xs[0])})
     interactions.append({'family':family,'pair':a+'+'+b,'background':list(background),'metric':metric,**summary([v['interaction'] for v in vals]),'pairs':vals})
 write(out/'factorial_interactions.json',interactions)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for ax,metric,title,sign in zip(axs,[metrics[0],metrics[2]],['Segmentation Dice loss','Decoded lesion MAE increase'],[-1,1]):
  kinds=[('pure',1),('mixed',.75),('iid',.75),('correlated',.75),('shrink',.75)]
  matrix=np.full((3,len(kinds)),np.nan)
  for i,s in enumerate(SCALES):
   for j,(k,d) in enumerate(kinds):
    rec=next((e for e in effects if e['condition']==s+'_lesion_'+k+'_'+str(d) and e['metric']==metric),None)
    if rec and rec['mean'] is not None:matrix[i,j]=rec['mean']*sign
  scale=max(np.nanmax(np.abs(matrix)),1e-8);im=ax.imshow(matrix,cmap='RdBu_r',vmin=-scale,vmax=scale)
  ax.set_yticks(range(3),SCALES);ax.set_xticks(range(len(kinds)),['Pure\nperm.','Mixed\n0.75','IID\nmatched','Spatial\nmatched','Shrink\ncapped']);ax.set_title(title)
  for i,j in np.ndindex(matrix.shape):
   if np.isfinite(matrix[i,j]):ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',fontsize=9)
  fig.colorbar(im,ax=ax,fraction=.04)
 fig.savefig(out/'scale_control_effects.png',dpi=220);fig.savefig(out/'scale_control_effects.pdf');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for ax,metric,title in zip(axs,[metrics[0],metrics[2]],['Interaction: segmentation error','Interaction: decoded lesion MAE']):
  for index,family in enumerate(['mixed','correlated']):
   recs=[v for v in interactions if v['metric']==metric and v['family']==family and not v['background']]
   x=np.arange(3)+(index-.5)*.3;means=[v['mean'] if v['mean'] is not None else np.nan for v in recs]
   ax.bar(x,means,.28,label=family,color=['#547ca8','#d19465'][index])
  ax.axhline(0,color='black',lw=.6);ax.set_xticks(range(3),['Fine + middle','Fine + coarse','Middle + coarse']);ax.set_title(title);ax.legend(frameon=False)
 fig.savefig(out/'scale_interactions.png',dpi=220);fig.savefig(out/'scale_interactions.pdf');plt.close(fig)
 # Preselected examples only; retain all three orthogonal planes in raw NPZ files.
 for patient in json.loads((p/'protocol.json').read_text())['visual_patients']:
  dest=p/'cases'/patient/'visuals';chosen=['clean']+[s+'_lesion_mixed_0.75' for s in SCALES]
  fig,axs=plt.subplots(3,4,figsize=(11,8),layout='constrained')
  loaded=[]
  for name in chosen:
   sf=dest/(name+'_seg.npz');gf=dest/(name+'_gen.npz')
   loaded.append((dict(np.load(sf)),dict(np.load(gf))) if sf.exists() and gf.exists() else None)
  vmax=max([float(v[1]['error_2'].max()) for v in loaded if v] or [1])
  for col,item in enumerate(loaded):
   for ax in axs[:,col]:ax.axis('off')
   axs[0,col].set_title(chosen[col].replace('_lesion_mixed_0.75',''))
   if not item:continue
   seg,gen=item
   axs[0,col].imshow(seg['seg_2'].T,origin='lower',cmap='tab10',vmin=0,vmax=9)
   axs[1,col].imshow(gen['flair_2'].T,origin='lower',cmap='gray',vmin=0,vmax=1)
   axs[2,col].imshow(gen['error_2'].T,origin='lower',cmap='magma',vmin=0,vmax=vmax)
  fig.suptitle(patient+' | predictions and absolute FLAIR error; fixed slice and scales')
  fig.savefig(out/(patient+'_visual.png'),dpi=200);plt.close(fig)
 lines=['三尺度机制诊断首轮自动汇总（需人工核查）','仅12名已暴露开发病例；训练8人用于工程验证，零权重更新；35人封存集未评分。',
 '本轮只干预编码器返回接口，其余尺度保持正常；不是上游重算、不是纯中介效应或尺度固有贡献百分比。',
 '纯置换保留ROI向量集合但不保留邻域平滑性；收缩剂量可被截断；区域数量不足须按原始记录报告。',
 '两种三尺度析因干预为mixed与correlated，剂量0.25。交互定义为误差标尺上的超加性，不自动证明协同。',
 'CI为患者重采样的描述性区间，不作多重检验后的显著性主张。Dice与MAE分开解释。','', '各尺度混合置换0.75相对清洁基线：']
 for s in SCALES:
  for metric in metrics[:4]:
   e=next(v for v in effects if v['condition']==s+'_lesion_mixed_0.75' and v['metric']==metric)
   lines.append(f"{s} {metric}: n={e['n']} mean_change={e['mean']} CI95={e['ci95']}")
 lines+=['','所有逐类Dice、空类误检、区域误差、边界梯度、原始与VAE参考指标在patient_metrics.json保留。',
 '下一步：先核查有效扰动、性能地板、区域支持和能量匹配，再冻结少量路径恢复；不自动启动后续实验。']
 (out/'REPORT.txt').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':
 import sys
 p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
 make(p,json.loads((p/'results/patient_metrics.json').read_text()))
