# Shared Spatial Representations and Task-Specific Computation in Joint 3D MRI Segmentation and Synthesis

**Yuan Xuanhao · School of Biological Sciences, Nanyang Technological University**

BS6223 practicum, supervised by Chiam Keng Hwee.

This repository contains the **final paper, poster, method implementation and experimental evidence**. It studies what is shared—and what remains task-specific—when one model performs postoperative lesion segmentation and FLAIR synthesis. Historical drafts, intermediate experiment outputs, raw MRI data and model weights are not included.

## Paper and poster

- [Final paper (PDF)](paper/report.pdf) · [Editable Word document](paper/report.docx)
- [Final poster (PDF)](poster/poster.pdf) · [Editable PowerPoint](poster/poster.pptx)

## Method

**T1 + T1ce + T2 → five-class segmentation + FLAIR.** The classes are background, enhancing tissue (ET), non-enhancing tumor core (NETC), surrounding non-enhancing FLAIR hyperintensity (SNFH), and resection cavity (RC).

The model processes complete `240 × 240 × 155` volumes, padded to depth 160. A frozen, adapted 3D VAE produces an 8-channel latent for each modality. The concatenated observed latents feed a shared convolution–attention encoder with fine, middle and coarse spatial scales. Separate branches decode segmentation and predict a FLAIR latent using a base prediction plus **one deterministic conditional correction**, not iterative diffusion sampling.

Internal experiments examine representation changes, controlled spatial perturbations, path restoration, scale contributions and supervised encoder reuse. The subsequent relation-exchange module transfers local `3 × 3 × 3` affinity weights while aggregating the receiving task's own values. Its final experiment trains the encoder, task branches and interaction module jointly, with the VAE frozen. Within-task processing and direct feature exchange are matched controls. **BrainFM is an independently adapted external comparison**, not the backbone of our model.

## Final comparison

Patient-equal results on the same 40 development patients. Dice is higher-is-better; image errors are lower-is-better. Full precision is available in [CSV](results/final_comparison.csv) and [JSON](results/final_comparison.json).

| Model | Positive-class Dice ↑ | Brain MAE ↓ | Lesion MAE ↓ | Boundary MAE ↓ | Boundary-gradient MAE ↓ |
|---|---:|---:|---:|---:|---:|
| Original joint | 0.5611 | 0.1288 | 0.1607 | 0.1465 | 0.0681 |
| Within-task control | 0.5801 | 0.0947 | 0.1348 | 0.1182 | 0.0663 |
| Feature exchange | 0.5796 | 0.0947 | 0.1343 | 0.1181 | 0.0662 |
| Relation exchange | 0.5799 | 0.0945 | 0.1341 | 0.1182 | 0.0662 |
| Adapted BrainFM | 0.5843 | 0.1119 | 0.1594 | 0.1344 | 0.0778 |

The experiments support partially reusable spatial information with task-specific use. Relation exchange has only a small incremental effect relative to within-task processing; these results do not establish an identical shared algorithm or a general advantage of cross-task interaction. Training histories and adaptation budgets differ between the original model, continued-adaptation controls and BrainFM; see the paper for the comparison design.

## Repository contents

| Directory | Contents |
|---|---|
| `paper/`, `poster/` | One final submission version in editable and PDF formats |
| `mri_shared/` | Portable final joint-model and relation-exchange definitions |
| `research/` | Selected final training/analysis scripts and their required source dependencies |
| `configs/` | Data contract and training-set latent statistics |
| `results/` | Final comparison and completed internal-computation summaries |
| `tests/` | CPU packaging and interface checks |
| `docs/` | Reproduction notes and experiment map |
| `third_party/` | Attribution and upstream license information |

Some dependency directory names retain their original experiment identifiers to preserve imports and provenance. They are supporting code used by the final experiments, **not a collection of old releases**. SSH scripts, credentials, cloud launchers, caches and training checkpoints are excluded.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

```python
from mri_shared import JointModel, MatchedExchange

model = JointModel()                     # 6,626,541 parameters; random until loaded
exchange = MatchedExchange()            # 5,474 added parameters
# model.load_state_dict(final_model_state, strict=True)
```

This release intentionally contains **no pretrained or adapted weights**. The example constructs the architecture; it is not a trained predictor. Full-volume inference and training require the corresponding weights, authorized data, preprocessing and a suitable CUDA GPU. See [reproduction notes](docs/REPRODUCTION.md) for the code entry points and limitations.

## Data and acknowledgements

The study uses 500 first-visit patients from MU-GliomaPost (202) and UCSF (298): 425 training, 40 development, and 35 reserved and unscored. Obtain the data from the original providers under their terms; patient images and labels are not redistributed here.

The adapted codec originates from the [MONAI BraTS MRI generative diffusion bundle](https://github.com/Project-MONAI/model-zoo/tree/dev/models/brats_mri_generative_diffusion). The external model uses [BrainFM](https://github.com/jhuldr/BrainFM). See the paper's bibliography for the full methodological references and [third-party notices](third_party/NOTICES.md) for retained licenses.
