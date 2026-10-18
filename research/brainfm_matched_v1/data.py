"""Observed inputs and supervised targets are separate APIs; sealed cases forbidden."""
import hashlib,json
from pathlib import Path
import numpy as np
import nibabel as nib
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def normalize(x):
    assert np.isfinite(x).all()
    lo,hi=np.percentile(x,[0,99.5]);assert hi-lo>1e-6
    return ((x-lo)/(hi-lo)).astype(np.float32)
class Cases:
    def __init__(self,root):
        self.root=Path(root);self.manifest_path=self.root/'full_cohort_cache_v1/input_manifest.json'
        self.manifest=json.loads(self.manifest_path.read_text(encoding='utf-8-sig'))
        self.rows={r['patient']:r for r in self.manifest['records'] if r['role'] in ('train','discovery')}
        self.train=self.manifest['patients']['train'];self.dev=self.manifest['patients']['discovery']
        assert len(self.train)==425 and len(self.dev)==40 and not set(self.train)&set(self.dev)
        assert self.manifest['modality_order']==['T1','T1ce','T2','FLAIR']
    def _volume(self,name):
        paths=[self.root/r/name for r in ('full_cohort_cache_v1','full_volume_cache_v1')]
        f=next((p for p in paths if p.is_file()),None);assert f is not None,name
        assert sha(f)==self.manifest['source_files'][name]['sha256'],name
        n=nib.as_closest_canonical(nib.load(f));a=np.asarray(n.dataobj,dtype=np.float32)
        assert a.shape==(240,240,155) and np.allclose(n.header.get_zooms()[:3],1)
        assert np.isfinite(a).all();return a,n.affine
    def observed(self,pid):
        row=self.rows[pid];x=[];aff=None
        for name in row['images'][:3]:
            v,a=self._volume(name)
            if aff is not None:assert np.allclose(a,aff,atol=1e-4)
            aff=a;x.append(normalize(v))
        return np.stack(x),aff
    def targets(self,pid,aff):
        row=self.rows[pid];f,fa=self._volume(row['images'][3]);y,ya=self._volume(row['label'])
        assert np.allclose(fa,aff,atol=1e-4) and np.allclose(ya,aff,atol=1e-4)
        assert np.equal(y,np.rint(y)).all() and set(np.unique(y))<=set(range(5))
        return normalize(f),np.asarray(self.manifest['raw_to_canonical'],np.uint8)[y.astype(np.uint8)]
