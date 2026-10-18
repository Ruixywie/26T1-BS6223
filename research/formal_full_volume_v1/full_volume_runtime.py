"""Whole-volume adapted-codec runtime. Inference accepts observed latents only."""
import numpy as np
import torch
from mri_model import segmentation_loss

LATENT_GRID=(60,60,40)
IMAGE_GRID=(240,240,155)

def normalize_known(observed_latents,stats):
    z=np.asarray(observed_latents,dtype=np.float32)
    if z.shape!=(3,8,*LATENT_GRID):raise ValueError('Only three observed modalities are accepted')
    mu=np.asarray(stats['mean'],np.float32)[:3,:,None,None,None]
    sd=np.asarray(stats['std'],np.float32)[:3,:,None,None,None]
    if not np.isfinite(z).all() or not (sd>0).all():raise ValueError('Invalid input or scale')
    return ((z-mu)/sd).reshape(1,24,*LATENT_GRID)

def normalize_target(flair_latent,stats):
    z=np.asarray(flair_latent,np.float32)
    if z.shape!=(8,*LATENT_GRID):raise ValueError('Target shape')
    return ((z-np.asarray(stats['mean'],np.float32)[3,:,None,None,None])/
            np.asarray(stats['std'],np.float32)[3,:,None,None,None])[None]

def full_seg_loss(padded_logits,labels):
    if tuple(padded_logits.shape[2:])!=(240,240,160) or tuple(labels.shape[1:])!=IMAGE_GRID:
        raise ValueError('Whole-volume loss expects unpadded labels and padded logits')
    return segmentation_loss(padded_logits[...,:155],labels)

@torch.inference_mode()
def infer_latents(model,known,*,seed=1004,steps=32):
    """No clean FLAIR, labels, patient-specific target scaling, or file access."""
    if known.shape!=(1,24,*LATENT_GRID) or steps<1:raise ValueError('Input shape or steps')
    model.eval()
    rng=torch.Generator(device=known.device).manual_seed(seed)
    state=torch.randn((1,8,*LATENT_GRID),device=known.device,generator=rng)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        seg=model(known,'seg')[...,:155].argmax(1).to(torch.uint8).cpu()
        for k in range(steps):
            t=torch.full((1,),1-k/steps,device=known.device)
            velocity=model(known,'gen',state,t)
            state=state-velocity.float()/steps
    if not torch.isfinite(state).all():raise ValueError('Nonfinite generated latent')
    return {'seg':seg,'standardized_flair_latent':state.cpu()}

@torch.inference_mode()
def decode_flair(vae,standardized_latent,stats,device='cuda'):
    """Invert only the fixed training-population latent scale, then decode."""
    z=standardized_latent.to(device=device,dtype=torch.float32)
    mu=torch.tensor(stats['mean'][3],device=device).reshape(1,8,1,1,1)
    sd=torch.tensor(stats['std'][3],device=device).reshape(1,8,1,1,1)
    vae.eval()
    pred=vae.decode(z*sd+mu)[...,:155].float().cpu()
    if pred.shape!=(1,1,*IMAGE_GRID) or not torch.isfinite(pred).all():raise ValueError('Invalid decoded output')
    return pred
