"""Post-run CPU review; preserve raw outputs and disclose control limitations."""
import json,hashlib,itertools,datetime
from pathlib import Path
import numpy as np
from analyze import get,summary
from operators import conditions,SCALES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P/'recovered';O=P/'reviewed';O.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
protocol=read(P/'protocol.json');audit=read(P/'audit_receipt.json');receipt=read(P/'collect_receipt.json')
assert audit['mismatches']==[] and audit['manifest_verified'] and receipt['status']['status']=='complete'
assert (R/'protocol.json').read_bytes()==(P/'protocol.json').read_bytes()
integrity=read(R/'integrity.json')
for rec in receipt['collection']+audit['collection']:
 assert sha(R/rec['path'])==rec['sha256'],rec['path']
 if rec['path'] in integrity['files']:assert rec['sha256']==integrity['files'][rec['path']]
for name,h in read(P/'manifest.json').items():assert sha(P/name)==h
for name in ['model_integrity_train','model_integrity_discovery','vae_integrity_train','vae_integrity_discovery']:
 v=read(R/(name+'.json'));assert v['before']==v['after'] and v['optimizer_updates']==0
data=read(R/'results/patient_metrics.json');assert {v['patient'] for v in data}==set(protocol['calibration_train']+protocol['discovery_dev'])
skips=[];completed=0;replays=0
for row in data:
 assert len(row['conditions'])==len(conditions(row['role']))
 assert [c['name'] for c in row['conditions']]==[c['name'] for c in conditions(row['role'])]
 clean=row['conditions'][0]
 for c in row['conditions']:
  assert c['protocol_sha256']==sha(P/'protocol.json')
  if c['status']=='skipped':skips.append({'patient':row['patient'],**c});continue
  completed+=1
  assert c['gen']
  if c['name'] in ['noop','replay']:
   assert c['exact_replay'] and c['output_hashes']==clean['output_hashes'];replays+=1
assert completed==664 and len(skips)==4 and replays==40
dev=[v for v in data if v['role']=='discovery'];maps={v['patient']:{c['name']:c for c in v['conditions']} for v in dev}
contrasts=[]
for a,b in [('fine_lesion_mixed_0.75','fine_lesion_correlated_0.75'),('fine_lesion_mixed_0.75','fine_lesion_iid_0.75'),('fine_lesion_shrink_0.75','fine_lesion_mixed_0.75'),('coarse_lesion_mean_transfer_0.25','coarse_lesion_mean_random_sign_0.25')]:
 for metric in ['seg.positive_dice','gen.vs_raw.lesion_mae','gen.vs_raw.boundary_mae','gen.regions.boundary.gradient_magnitude_mae']:
  vals=[{'patient':pid,'difference':get(m[a],metric)-get(m[b],metric)} for pid,m in maps.items()]
  contrasts.append({'a':a,'b':b,'metric':metric,**summary([v['difference'] for v in vals]),'patients':vals})
operator_audit={}
for s in SCALES:
 entries=[read(R/'cases'/pid/'feature_audit.json')['scales'][s]['regions'] for pid in maps]
 variance=[];energy=[];cosine=[]
 for pid,e in zip(maps,entries):
  d=maps[pid][s+'_lesion_shrink_0.75']['feature_intervention'][s]
  variance.append(sum(d['statistics']['variance'])/sum(e['lesion']['clean_statistics']['variance']))
  energy.append(d['relative_energy_to_permutation']);cosine.append(e['lesion']['operator']['mean_donor_cosine'])
 operator_audit[s]={'lesion_cell_counts':[e['lesion']['cells'] for e in entries],'perilesion_cell_counts':[e['perilesion']['cells'] for e in entries],
  'mean_donor_cosine':float(np.mean(cosine)),'shrink_retained_variance_range':[min(variance),max(variance)],'shrink_energy_ratio_range':[min(energy),max(energy)],
  'perilesion_count_matches_lesion':sum(e['perilesion']['count_matches_lesion'] for e in entries)}
# Recompute conditional factorial interactions independently from cached summary.
factorial=read(R/'results/factorial_interactions.json')
for entry in factorial:
 a,b=entry['pair'].split('+');background=set(entry['background']);family=entry['family'];metric=entry['metric'];vals=[]
 def name(ss):return '+'.join(s for s in SCALES if s in ss)+'_lesion_'+family+'_0.25' if ss else 'clean'
 for m in maps.values():
  z=[get(m[name(background|set(e))],metric) for e in [(),(a,),(b,),(a,b)]]
  vals.append((-1 if metric=='seg.positive_dice' else 1)*(z[3]-z[1]-z[2]+z[0]))
 assert abs(float(np.mean(vals))-entry['mean'])<1e-12
verification={'complete':True,'seconds':receipt['status']['elapsed_seconds'],'completed_configurations':completed,'planned_skips':skips,'exact_replays':replays,
 'verified_remote_files':audit['verified_files'],'verified_remote_bytes':audit['verified_bytes'],'remote_hash_mismatches':audit['mismatches'],
 'model_and_vae_unchanged':True,'local_received_hashes_passed':True,'factorial_recomputed':True,'optimizer_updates':0,'sealed_scored':0,'brainfm_untouched':True}
write(O/'verification.json',verification);write(O/'paired_contrasts.json',contrasts);write(O/'operator_audit_summary.json',operator_audit)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for ax,metric,title,sign in zip(axs,['seg.positive_dice','gen.vs_raw.lesion_mae','gen.regions.boundary.gradient_magnitude_mae'],
 ['Segmentation Dice loss','Lesion MAE increase','Boundary gradient-error increase'],[-1,1,1]):
 pairs=[]
 for pid,m in maps.items():
  values=[sign*(get(m[n],metric)-get(m['clean'],metric)) for n in ['fine_lesion_correlated_0.75','fine_lesion_mixed_0.75']]
  pairs.append(values);ax.plot([0,1],values,color='#9da5ac',alpha=.55,lw=.8)
  ax.scatter([0,1],values,c=['#547ca8','#be6c50'],s=19,zorder=3)
 pair=np.array(pairs);ax.plot([0,1],pair.mean(0),color='black',marker='D',lw=2,label='Patient mean',zorder=4)
 ax.axhline(0,color='black',lw=.6,ls=':');ax.set_xticks([0,1],['Spatial noise','Mixed permutation']);ax.set_xlim(-.2,1.2);ax.set_title(title);ax.legend(frameon=False,fontsize=8)
fig.suptitle('Fine-scale lesion intervention: equal-energy controls, 12 exposed development patients',fontsize=12)
fig.savefig(O/'paired_fine_controls.png',dpi=220);fig.savefig(O/'paired_fine_controls.pdf');plt.close(fig)
lines=['三尺度机制诊断首轮：回收核验与解释修正','日期：2026-10-11（香港）','',
 '执行状态：完整结束，用时4227.47秒（约70.46分钟）。8训练+12已暴露开发；664个配置完成，4个粗尺度周边区域配置因不足2个网格位置按预设跳过（UCSF_100130/100170各2项），不是失败。',
 '40项空操作/完整恢复输出哈希一致；模型和VAE训练/开发阶段前后状态哈希一致；2291个远端文件、1927400224字节重新哈希无失配；回收文件与远端完整性清单一致。0参数更新，封存35人未评分。BrainFM未操作。',
 '', '一、三尺度读出接口的敏感性',
 '清洁平均阳性Dice=0.56486235，病灶MAE=0.16933237。病灶混合置换0.75：细尺度Dice变化-0.236513、病灶MAE+0.039146；中尺度-0.010312/+0.003173；粗尺度+0.007640/+0.002045。不能将这些当成三尺度总贡献排名：其他尺度保持清洁，且支持范围/算子不同。',
 '粗病灶原生格点数4—64，供体平均余弦约0.333；不能把其小效应全部归因于只交换了一个位置或向量几乎完全相同。细/中格点分别214—3156和35—452。',
 '', '二、最重要的解释修正：分割与合成并不呈现相同的对照模式',
 '细尺度混合置换0.75 vs 空间相关噪声：分割Dice额外下降0.187415，12/12同方向，描述性CI[-0.252310,-0.125735]。病灶MAE额外增加仅0.001304，7/12增加，CI[-0.017389,0.018402]。后者不支持总体病灶MAE存在稳健额外损伤，也不能宣称二者等效。',
 '独立噪声仍复现旧趋势：相对于IID噪声，混合置换病灶MAE增加0.026898（10/12同方向）。因此旧“空间对应特异性”的合成解释对噪声控制种类敏感。',
 '但不能把合成结果概括成完全无空间特异效应：预设边界梯度幅度误差在混合置换下高于相关噪声，12/12同方向；具体数值及描述性CI见paired_contrasts.json。该指标是梯度幅度差，不含梯度方向，不能称完整边界恢复。',
 '', '三、收缩对照实际几乎是ROI常数化',
 '细尺度收缩后空间方差仅剩原值0—1.85e-7；30—32/32通道达到收缩上限。实际扰动能量是混合置换0.75的93.0%—95.4%，并未精确匹配。它使Dice下降0.331327、病灶MAE增加0.054006；相比混合置换，12/12分割更差、11/12合成更差。',
 '它证明抹去ROI内部差异也足以严重破坏输出，不证明温和收缩即可重现结果，更不能证明此前混合置换的全部效应由方差丢失解释。纯置换保留取值集合仍有损伤，说明不能只保留均值和直方图。',
 '', '四、位置与尺度交互',
 '细病灶混合置换的分类错误增量：病灶内部+0.212427、两体素边界+0.056459、周边+0.102976，远处正常脑区约+0.000013。因此不是仅边界受影响，也不能直接命名细尺度为边界编码。',
 '细中合成病灶MAE在混合置换轻剂量下有小正交互+0.0008995（CI[0.0003975,0.0014235]），相关噪声下约+0.0002838（CI跨0）。其余交互普遍较小；本轮没有形成粗尺度稳定补偿细尺度的强证据。误差交互含解码和指标非线性，不是纯计算协同。',
 '病灶外干预的病灶MAE效应很小。但周边ROI在三个尺度均不满足病灶等数量匹配（12/12不足），粗周边还跳过4项；不能据此断言周边信息没有作用。远处正常区域数量匹配，但解剖和扰动能量不匹配。',
 '', '五、粗尺度区域均值方向提供一个任务分化线索',
 '向正常区均值移动相比等幅随机符号方向：Dice进一步下降0.009876（9/12）；病灶MAE反而低0.002722（9/12）。这是特定方向下两任务响应不同的线索，不是证明共享解剖语义或均值通道机制。',
 '', '结论边界与下一步（未启动）',
 '当前最稳妥表述：细尺度出口承载对两任务重要的局部空间差异，但两任务对损伤结构及评价终点反应不同；同一载体重要不等于利用同一计算规则。中/粗直接出口作用较弱不等于上游计算无用。',
 '优先仅做小型预注册后续：1) 用训练侧固定的非饱和收缩梯度，区分差异保留量与位置对应，不把本轮饱和收缩当成温和对照；2) 围绕边界梯度/区域内部差异做限定信息恢复，并配同区域错位和随机恢复；3) 少量中尺度节点干预重算粗尺度，与接口干预比较。先明确路径，再考虑28已暴露开发扩展或BrainFM复核。',
 '不自动开启任何后续GPU实验、训练、架构调整或heartbeat。不宣称独立验证或多重检验校正后的显著性。']
gradient=next(v for v in contrasts if v['a']=='fine_lesion_mixed_0.75' and v['b']=='fine_lesion_correlated_0.75' and v['metric']=='gen.regions.boundary.gradient_magnitude_mae')
lines.append('边界梯度幅度误差配对差：'+json.dumps({k:gradient[k] for k in ['mean','ci95','positive_count','n']},ensure_ascii=False))
(O/'REVIEW_CN.txt').write_text('\n'.join(lines),encoding='utf-8')
control=P.parent/'mechanism_research_control.json';state=read(control);brainfm=state.get('brainfm_external_baseline')
entry=state.setdefault('multiscale_mechanism_v1',{});entry.update({'last_verified_status':receipt['status'],'last_verified_gpu_commands':receipt['commands'],'status':'complete_reviewed','verification':'multiscale_mechanism_v1/reviewed/verification.json','review':'multiscale_mechanism_v1/reviewed/REVIEW_CN.txt','completed_configurations':664,'predeclared_skips':4,'followup_started':False,'updated_local':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()})
assert state.get('brainfm_external_baseline')==brainfm
temp=control.with_suffix('.tmp');write(temp,state);temp.replace(control)
(P/'RUNNING_STATUS.txt').write_text('已完成并回收核验：约70分钟，664配置完成，4项预设跳过。完整评议见reviewed/REVIEW_CN.txt。没有启动后续实验。BrainFM原实例未操作。\n',encoding='utf-8')
narrative=P.parent/'RESEARCH_NARRATIVE_AND_EVIDENCE.txt';marker='[2026-10-11 三尺度首轮完成与解释修正]'
if marker not in narrative.read_text(encoding='utf-8'):
 with narrative.open('a',encoding='utf-8') as f:f.write('\n'+marker+'\n'+'\n'.join(lines)+'\n')
print(json.dumps({'verification':verification,'gradient_contrast':{k:gradient[k] for k in ['mean','ci95','positive_count','n']},'review':str(O/'REVIEW_CN.txt')},ensure_ascii=False))
