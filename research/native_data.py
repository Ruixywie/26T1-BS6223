"""Native-grid first-visit input pipeline with patient roles and target-free crops."""
import hashlib
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from prepare_study import OUT,BASE

def normalize_volume(v):
    # Use only this modality's statistics; retain the full supplied 1mm grid.
    lo,hi=np.percentile(v,[0,99.5])
    if not np.isfinite(v).all() or hi-lo<1e-6:raise ValueError('Invalid MRI intensity range')
    return ((v-lo)/(hi-lo)).astype(np.float32),[float(lo),float(hi)]

class NativeInputs:
    def __init__(self,role,confirmation_unlocked=False):
        self.manifest=json.loads((OUT/'data_manifest.json').read_text(encoding='utf-8'))
        if role not in self.manifest['roles']:raise ValueError(role)
        if role=='locked_retrospective' and not confirmation_unlocked:
            raise PermissionError('Locked retrospective set requires a frozen confirmation protocol')
        self.role=role;self.rows={r['patient']:r for r in self.manifest['records'] if r['role']==role}

    def load_first(self,pid):
        if pid not in self.rows:raise PermissionError('Patient outside allowed role')
        visit=self.rows[pid]['visits'][0]
        # New canonical channel order, including target last.
        paths=[visit['images'][i] for i in (1,0,2,3)]
        nis=[nib.load(BASE/p) for p in paths+[visit['label']]]
        assert all(n.shape==nis[0].shape and np.allclose(n.affine,nis[0].affine,atol=1e-4) for n in nis)
        assert np.allclose(nis[0].header.get_zooms()[:3],1)
        original_affine=nis[0].affine.copy()
        nis=[nib.as_closest_canonical(n) for n in nis]
        assert all(nib.aff2axcodes(n.affine)==('R','A','S') for n in nis)
        arrays=[];params=[]
        for n in nis[:4]:
            a,p=normalize_volume(np.asarray(n.dataobj,dtype=np.float32));arrays.append(a);params.append(p)
        label=np.asarray(nis[-1].dataobj)
        if not np.isfinite(label).all() or not np.equal(label,np.rint(label)).all() or not set(np.unique(label))<=set(range(5)):
            raise ValueError('Invalid labels')
        y=np.asarray(self.manifest['raw_to_canonical'],np.uint8)[label.astype(np.uint8)]
        return np.stack(arrays),y,{'visit':visit['visit'],'normalization':params,'source_files':paths+[visit['label']],
                                 'orientation':'RAS','source_affine':original_affine.tolist(),'working_affine':nis[0].affine.tolist()}

    @staticmethod
    def coordinates(known,pid,count=4,size=96):
        # Neither labels nor FLAIR are accepted by this API. Same crop bank for both tasks.
        assert known.shape[0]==3
        rng=np.random.default_rng(int(hashlib.sha256(('native96:'+pid).encode()).hexdigest()[:16],16))
        inside=np.flatnonzero(known[0]!=0)
        if not len(inside):raise ValueError('Empty T1 mask')
        centers=np.array(np.unravel_index(rng.choice(inside,size=count,replace=len(inside)<count),known.shape[1:])).T
        starts=np.clip(centers-size//2,0,np.array(known.shape[1:])-size)
        return [tuple(int(j) for j in v) for v in starts]

    def patches(self,pid,count=4):
        x,y,meta=self.load_first(pid)
        coords=self.coordinates(x[:3],pid,count)
        for start in coords:
            sl=tuple(slice(s,s+96) for s in start)
            yield x[(slice(None),)+sl].copy(),y[sl].copy(),dict(meta,start=list(start))
