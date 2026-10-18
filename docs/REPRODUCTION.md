# Implementation and reproduction

## Final inference architecture

`mri_shared/models.py` assembles the final model definitions from the research files without loading historical initialization checkpoints. State-dict keys and tensor operations are preserved. `JointModel()` accepts standardized observed latents with shape `[B,24,60,60,40]`. `model(x, 'seg')` produces padded `[B,5,240,240,160]` logits; crop to depth 155. `model(x, 'gen')` produces `[B,8,60,60,40]` standardized FLAIR latents. Restore the FLAIR training-set latent scale before passing these latents to the adapted VAE decoder.

The input modality order is T1, T1ce, T2. `configs/latent_stats.json` contains statistics fitted on the 425 training patients, with four rows ordered T1, T1ce, T2, FLAIR. The target FLAIR and segmentation labels are supervision only, never inference conditions.

`mri_shared/exchange.py` implements the final local relations and matched controls. Use `make_context(model, x, patchify)` to create the two 32-channel task states and the synthesis condition. `MatchedExchange()(context['seg'], context['gen'], arm=...)` returns residual writes for `self`, `feature`, or `relation`. Pass each write to `continue_task(model, context, task, write)`; it changes the intermediate state before the original task tail. The synthesis condition is not a second cross-task residual path.

## Final research entry points

| Purpose | Source |
|---|---|
| Joint training and full-volume evaluation | `research/joint_working_v1/run.py`, `analysis_tools.py` |
| Jointly trainable relation exchange and matched controls | `research/relation_exchange_joint_final_v1/run.py`, `model.py`, `relations.py` |
| External BrainFM formal adaptation | `research/brainfm_formal_v2/run.py`, `runtime_v2.py` |
| Training-time representation changes | `research/mechanism_formation_v1/run.py` |
| Controlled perturbation and restoration | `research/mechanism_intervention_v1/run.py`, `perturb.py` |
| Condition-path analysis | `research/mechanism_condition_operations_v1/run.py` |
| Supervised encoder reuse | `research/mechanism_reuse_v1/run.py`, `reuse_model.py` |
| Three-scale diagnostic controls | `research/multiscale_mechanism_v1/run.py`, `operators.py` |
| Middle-to-coarse path repair | `research/multiscale_path_v1/run.py`, `path_ops.py` |
| VAE adaptation | `research/vae_adaptation.py` |

These research scripts preserve the final experiment's original operations, hashes and relative layout. They are **auditable experiment snapshots, not turnkey dataset downloaders**. They require Linux/CUDA (including `fcntl` locking), the original data/cache manifests, source checkpoints, and output directories. Hash checks deliberately reject a different experiment state. Some initialization and formation studies require historical checkpoints that are not distributed in this final-only repository. Do not disable checks to make an incomplete environment appear reproducible.

The portable package separates architecture use from that historical initialization requirement. Its CPU tests check extraction equivalence, parameter counts, patch ordering, valid local affinities, and receiver-value isolation. Small synthetic tensors in engineering tests are not a change to the paper's full-volume protocol. They do not replace full-volume numerical evaluation.

## Artifacts intentionally excluded

- All model weights, optimizer/RNG snapshots and intermediate checkpoints, as requested for this upload.
- Original BrainFM pretraining weights; use its official repository for provenance and availability.
- MRI volumes, labels, latent caches, per-patient image arrays and access credentials.
- Earlier paper/poster versions, deployment helpers, logs and scratch exports.
- Administrative submission declarations and similarity reports.

`release_provenance.json` records selected source-file SHA-256 hashes. Original protocol hashes describe the recorded experiments; they are not claims that the complete original execution environment is shipped. The final documents in `paper/` and `poster/` are copied from the final submission folder, without conversion or rewriting.

## Model version identifiers

The original joint endpoint is `joint_working_v1/checkpoint_20000.pt` (10,000 updates per task), SHA-256 `42455b4a1d5cc184d5f97526259154646a14c8a860930b74e09ad73e631bf78b`.

The final interaction endpoints are the `self`, `feature`, and `relation` arms in `relation_exchange_joint_final_v1`, each at `checkpoint_1800.pt` (900 updates per task in that phase, after the common warmup). The external endpoint is `brainfm_formal_v2/formal/checkpoint_10200.pt`. Full provenance is recorded in the corresponding experiment protocols.

The adapted VAE SHA-256 is `492a484e02768be75b27b9e16233696c966c442c0cb9888c1fcfe5b6bab954f4`. None of these files is included in this release.
