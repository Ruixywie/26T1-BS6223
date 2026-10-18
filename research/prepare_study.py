"""Create a patient manifest and audit headers without changing historical data."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import nibabel as nib
import numpy as np
from real_data import ROOT, DATA, sha

OUT=ROOT/'preparation'
BASE=ROOT.parent

def save(name,obj):
    OUT.mkdir(exist_ok=True)
    p=OUT/name
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def ordered(items):
    return sorted(items,key=lambda x:hashlib.sha256(('MRI-mechanism-20261004:'+x).encode()).hexdigest())

def main():
    start=time.perf_counter()
    old=json.loads((BASE/'research_followup/manifest.json').read_text(encoding='utf-8'))
    train={p.stem for p in (DATA/'library_v3_crop_p995_noclip/train').glob('*.pt')}
    val={p.stem for p in (DATA/'library_v3_crop_p995_noclip/val').glob('*.pt')}
    assert len(train)==425 and len(val)==75 and not train&val
    dev=set()
    for cohort,n in [('MU_',16),('UCSF_',24)]:
        dev.update(ordered([p for p in val if p.startswith(cohort)])[:n])
    hold=val-dev
    records=[]; errors=[]; header_counts=Counter(); affines=Counter(); seenpaths={}
    for row in old['records']:
        pid=row['patient']; role='train' if pid in train else ('discovery' if pid in dev else 'locked_retrospective')
        assert pid in train|val
        visits=[]
        for v in row['visits']:
            shapes=[]; matrices=[]
            for rel in v['images']+[v['label']]:
                path=BASE/rel
                if not path.exists():errors.append({'patient':pid,'missing':rel}); continue
                ni=nib.load(path)
                shapes.append(ni.shape); matrices.append(ni.affine)
                header_counts[str((ni.shape,tuple(float(z) for z in ni.header.get_zooms()[:3])))]+=1
                affines[str(nib.aff2axcodes(ni.affine))]+=1
                if rel in seenpaths and seenpaths[rel]!=pid:errors.append({'reused_path':rel})
                seenpaths[rel]=pid
            if len(shapes)!=5 or len(set(shapes))!=1 or any(not np.allclose(m,matrices[0],atol=1e-4) for m in matrices):
                errors.append({'patient':pid,'visit':v['visit'],'geometry_mismatch':True})
            visits.append({'visit':v['visit'],'images':v['images'],'label':v['label'],
                           'shape':list(shapes[0]) if shapes else None})
        records.append({'patient':pid,'cohort':row['cohort'],'role':role,'visits':visits,
                        'researcher_exposure':'previous project development or training cohort; not prospectively unseen'})
    assert {r['patient'] for r in records}==train|val
    # Calibration selection is deterministic, using training identities only, before inspecting images.
    calibration=[]
    for prefix in ['MU_','UCSF_']:
        calibration+=ordered([p for p in train if p.startswith(prefix)])[:4]
    pilot=[]
    for prefix,n in [('MU_',26),('UCSF_',38)]:
        first=[p for p in calibration if p.startswith(prefix)]
        pilot+=first+[p for p in ordered([p for p in train if p.startswith(prefix)]) if p not in first][:n-len(first)]
    manifest={'version':'mechanism-data-v1','source_sha256':sha(BASE/'research_followup/manifest.json'),
              'old_splits_sha256':sha(DATA/'library_v3_crop_p995_noclip/splits.json'),
              'input_order':['T1','T1ce','T2'],'source_order':['T1ce','T1','T2','FLAIR'],
              'raw_to_canonical':[0,2,3,1,4],'labels':{'0':'background','1':'ET','2':'NETC/NCR','3':'SNFH/edema','4':'RC'},
              'roles':{'train':sorted(train),'discovery':sorted(dev),'locked_retrospective':sorted(hold)},
              'pilot_train_64':pilot,'preflight_train_8':calibration,
              'role_policy':'Locked retrospective is held out of NEW DiT training and discovery only. Previously exposed to researcher; VAE subject overlap unknown. No independent prospective test claim.',
              'normalization_policy':'Per-modality own observed volume P0/P99.5; target statistics never used for condition preprocessing. New latent stats must be fit only on new training material.',
              'records':records}
    counts={role:{'patients':sum(r['role']==role for r in records),'visits':sum(len(r['visits']) for r in records if r['role']==role),
                  'cohorts':dict(Counter(r['cohort'] for r in records if r['role']==role))} for role in manifest['roles']}
    save('data_manifest.json',manifest)
    save('data_audit.json',{'counts':counts,'headers':dict(header_counts),'orientations':dict(affines),'errors':errors,
                          'source_paths_checked':len(seenpaths),'elapsed_seconds':time.perf_counter()-start,
                          'identity_check':'Exact patient IDs and source paths; cross-dataset renamed identities not established',
                          'image_content_qc':'Only training preflight images opened separately; header audit does not establish every image or label is correct',
                          'manifest_sha256':sha(OUT/'data_manifest.json')})
    print(json.dumps({'counts':counts,'errors':errors,'headers_checked':len(seenpaths),'seconds':time.perf_counter()-start}),flush=True)

if __name__=='__main__':main()
