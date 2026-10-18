# Third-party notices

- **BrainFM**: https://github.com/jhuldr/BrainFM. The selected upstream U-Net source files are retained in `research/brainfm_matched_v1/vendor/`, together with their Apache-2.0 license. Our task adaptation is implemented separately in `model.py`, `data.py`, `runtime.py`, and `brainfm_formal_v2/`. Official pretrained weights are not redistributed.
- **MONAI BraTS MRI generative diffusion bundle**: https://github.com/Project-MONAI/model-zoo/tree/dev/models/brats_mri_generative_diffusion. The study adapts its 3D autoencoder; the upstream Apache-2.0 license is retained as `MONAI_BraTS_LICENSE`. No MONAI model weights are included.
- The local `dit.py` implements the project's per-token conditioned Transformer blocks. The scientific origins of DiT, task interaction, affinity propagation and representation analysis are cited in the paper. The final synthesis model uses deterministic correction rather than a diffusion sampler.

Upstream licenses apply to their respective components. No additional blanket license is assigned to the report, poster or original project material by this release.
