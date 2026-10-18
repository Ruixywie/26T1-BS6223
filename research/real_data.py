"""Audited development-cache adapter, not a final-resolution data pipeline."""
import hashlib
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
DATA = Path('D:/PROJECT/diffusion/data')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()

class DevelopmentCache:
    """Resolve sequence order by manifest; never load legacy semantic targets."""
    def __init__(self):
        self.latents=DATA/'library_v3_crop_p995_noclip'
        self.labels=DATA/'segmentation_v3_canonical'
        self.meta=json.loads((self.latents/'feature_manifest.json').read_text(encoding='utf-8-sig'))
        self.recipe=json.loads((self.labels/'recipe.json').read_text(encoding='utf-8-sig'))
        assert self.meta['status']=='ready'
        assert sha(self.latents/'splits.json')==self.meta['splits_sha256']
        assert self.recipe['feature_recipe_sha256']==self.meta['recipe_sha256']
        assert self.recipe['splits_sha256']==self.meta['splits_sha256']
        self.order=self.meta['recipe']['modality_order']
        assert set(self.order)=={'t1n','t1c','t2w','t2f'}
        self.indices={k:[8*self.order.index(m)+c for m in ms for c in range(8)]
                      for k,ms in [('known',['t1n','t1c','t2w']),('target',['t2f'])]}
        stats=json.loads((self.latents/'splits.json').read_text(encoding='utf-8-sig'))
        self.mean=torch.tensor(stats['channel_mean']).reshape(32,1,1,1)
        self.std=torch.tensor(stats['channel_std']).reshape(32,1,1,1)
        assert (self.std>0).all()

    def read(self,path,frame=0):
        if path.parent!=self.latents/'train':
            raise ValueError('This preflight is restricted to training data')
        target_path=self.labels/'train'/path.name
        a=torch.load(path,map_location='cpu',weights_only=True)
        s=torch.load(target_path,map_location='cpu',weights_only=True)
        assert a['feature_recipe_sha256']==self.meta['recipe_sha256']
        assert s['label_schema']==self.recipe['label_schema']
        assert a['patient_id']==s['patient_id']
        assert len(s['frames'])==len(a['appearance'])
        assert s['source_sha256']==sha(path)
        return self.pack(a['appearance'][frame],s['frames'][frame]['mask64']), {
            'latent_file_sha256':sha(path),'label_file_sha256':sha(target_path),
            'frame_count':len(s['frames']),'role':'previously used training cohort; development preflight only'}

    def pack(self,app,label):
        if tuple(app.shape)!=(32,16,16,16) or tuple(label.shape)!=(64,64,64):
            raise ValueError('Unexpected cache geometry')
        z=(app.float()-self.mean)/self.std
        assert torch.isfinite(z).all()
        assert label.min()>=0 and label.max()<5
        return {'known':z[self.indices['known']], 'synthesis_target':z[self.indices['target']],
                'segmentation_target':label.long()}

def main():
    adapter=DevelopmentCache()
    selected=[]
    # One training case per cohort is an input-contract check, not an evaluation.
    for cohort in ['MU','UCSF']:
        path=next(iter(sorted((adapter.latents/'train').glob(cohort+'_*.pt'))),None)
        if path is None:raise FileNotFoundError(cohort)
        sample,meta=adapter.read(path)
        record=torch.load(path,map_location='cpu',weights_only=True)
        changed=record['appearance'][0].clone()
        changed[adapter.indices['target']]+=100
        packed=adapter.pack(changed,sample['segmentation_target'])
        assert torch.equal(packed['known'],sample['known'])
        changed_labels=adapter.pack(record['appearance'][0],torch.zeros_like(sample['segmentation_target']))
        assert torch.equal(changed_labels['known'],sample['known'])
        meta.update(cohort=cohort,shapes={k:list(v.shape) for k,v in sample.items()},target_isolation_passed=True,
                    present_classes=torch.unique(sample['segmentation_target']).tolist())
        selected.append(meta)
    vae=ROOT.parent/'weights_audit/candidates/c3_nvidia_brats/brats_mri_generative_diffusion/models/model_autoencoder.pt'
    vae_digest=sha(vae) if vae.exists() else None
    vae_matches=vae_digest==adapter.meta['recipe']['vae_sha256']
    if vae.exists() and not vae_matches:raise ValueError('VAE weights differ from cache provenance')
    result={'scope':'input contract checks only; no model trained on real MRI',
            'order':adapter.order,'known_indices':adapter.indices['known'],'target_indices':adapter.indices['target'],
            'label_schema':adapter.recipe['label_schema'],'samples':selected,
            'vae_file_exists':vae.exists(),'vae_sha256':vae_digest,'vae_matches_cache':vae_matches,
            'full_vae_forward_verified':False,'independent_confirmation_established':False,
            'final_spatial_resolution_frozen':False,'adapter_sha256':sha(Path(__file__))}
    (ROOT/'outputs/real_input_preflight.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'input_contract_passed':True,'training_cases_checked':len(selected),'vae_matches_cache':vae_matches}))

if __name__=='__main__':main()
