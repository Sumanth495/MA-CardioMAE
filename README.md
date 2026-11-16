# MA-CardioMAE

**A modality-agnostic cardiac encoder, robust to missing modalities at inference.**

M.Tech Major Technical Project — Sumanth Ippili, Vision and Intelligent Systems,
IIT Kharagpur.

## Idea

A single shared transformer encoder pretrained via masked autoencoding
separately on ECG and PCG (heart sound) — no paired data required for
pretraining — then fine-tuned with random modality dropout on paired
simultaneous ECG+PCG recordings. The goal: one model that works whether only
ECG, only PCG, or both are available at inference, instead of separate
single-modality models.

## Environment note

`environment.yml` / `requirements.txt` originally carried ST-MEM's upstream
pins (`numpy==1.21.6`, `pandas==1.4.2`, `scipy==1.8.1`, `PyYAML==6.0`) which
predate Python 3.11 wheel availability — `conda env create` fails outright
on a `python=3.11` environment with these (numpy 1.21.6 has no cp311 wheel
at all, so pip's resolver rejects the whole install before reaching torch).
Bumped to `numpy==1.26.4`, `pandas==1.5.3`, `scipy==1.11.4`, `PyYAML==6.0.1`
— all confirmed Python 3.11-compatible, and none of this repo's actual usage
(`pd.read_csv`, `pd.to_pickle`, basic `np.array`/`np.random` calls) is
sensitive to the version gap between old and new pins.

## Attribution

This project is built on top of **ST-MEM** (Na et al., ICLR 2024,
[github.com/vuno/ST-MEM](https://github.com/vuno/ST-MEM)), used under its
original CC BY-NC 4.0 license (see `LICENSE`). The base ST-MEM implementation
handles ECG-only spatio-temporal masked pretraining via lead embeddings;
this project extends it to be modality-agnostic (see below) and applies it
to a second modality (PCG) it was not originally designed for.

## What's changed from upstream ST-MEM

- **`models/encoder/st_mem_vit.py`** — added `modality_embeddings`
  (a learnable vector per modality: 0=ECG, 1=PCG), added uniformly across
  every lead/patch of a sample, alongside the existing per-lead embeddings.
  `forward_encoding` accepts an optional `modality_idx`; defaults to `None`
  for full backward compatibility with single-modality use.
- **`models/st_mem.py`** — the pretraining model previously hardcoded
  `self.num_leads` into masking, decoding, and the lead-wise decode loop,
  which meant one instance couldn't process a 12-lead ECG batch and a
  1-lead PCG batch interchangeably. Generalized to read `num_leads` from
  each batch at call-time, and threads `modality_idx` through the full
  encoder → decoder path.
- **`test_modality_agnostic.py`** (new) — verifies a dummy 12-lead ECG batch
  and a dummy 1-lead PCG batch both pass through the *same* model instance
  with correct shapes, and that gradients correctly reach shared transformer
  weights, both modality embeddings, and all lead embeddings (including
  ECG-only leads that a PCG batch never touches).
- **`engine_pretrain.py`** — `train_one_epoch` now builds a `modality_idx`
  tensor from `config['modality_idx']` (a fixed modality id for the whole
  run) and passes it into the model call. Falls back to `None` if the config
  doesn't define it, so old single-modality configs still run unchanged.
- **Bug fixes carried over from Stage 1–2 debugging, baked into the repo
  (previously only patched live in a notebook):**
  - `util/misc.py` — `from torch._six import inf` doesn't exist on PyTorch
    2.x; replaced with `from math import inf` (same value, `torch._six` was
    just re-exporting it).
  - `data/process_ecg.py` — lead-name lookup was case-sensitive
    (`sig_name.index("aVR")`), which fails on datasets whose header casing
    differs (e.g. `AVR`); made case-insensitive.
- **`engine_pretrain.py::train_one_epoch_joint`** + **`main_pretrain_joint.py`**
  (new) — joint ECG+PCG pretraining with *balanced per-step sampling*,
  addressing the ~22:1 ECG:PCG dataset-size imbalance (~188K ECG vs ~8.5K
  PCG). One ECG batch and one (cycled) PCG batch are combined into every
  optimizer step, rather than epoch-level alternation or naive concatenation
  — otherwise the larger ECG pool dominates gradients to the shared encoder
  roughly in proportion to its size, and PCG-relevant structure is
  underlearned. Verified with `test_joint_pretrain.py` using a synthetic
  40:6 ECG:PCG split (mirrors the real ratio) — confirms the smaller loader
  cycles correctly without exhausting mid-epoch, both modality losses are
  logged per step, and both modality embeddings (plus shared transformer
  weights) actually update after one epoch.
- **`data/process_pcg.py`** (new) — PCG counterpart to `process_ecg.py`,
  generalized for any WFDB-format PCG source (verified against synthetic
  PhysioNet2016-style and CirCor-style records with different sample rates
  and naming). No label parsing needed since pretraining is self-supervised.
  Includes `combine_indices()` to merge multiple sources into one index for
  `main_pretrain_joint.py`'s PCG branch.
- **`engine_pretrain.py`** — guarded both `torch.cuda.synchronize()` calls
  with `torch.cuda.is_available()` (harmless on GPU, was previously
  crashing any CPU-only debugging/dry-run of the training loop).

## Workspace layout

```
scripts/                  utility scripts (e.g. setup_symlinks.sh)
notebooks/                exploratory notebooks only — never pipeline logic
outputs/<exp_name>/       all run artifacts: checkpoints/, logs/, tensorboard/
pretrained_checkpoints/   "final" reusable encoder checkpoints, treated read-only
configs/pretrain/         one YAML per pretraining experiment
configs/downstream/       one YAML per fine-tuning/linear-probe experiment
environment.yml           exact conda environment for reproducibility
```

`data/` should contain **symlinks** to real datasets on the shared machine,
not copies — see `scripts/setup_symlinks.sh` (edit the paths at the top to
match your actual dataset locations, then `bash scripts/setup_symlinks.sh`).

`configs/pretrain/ecg_only_v1_TEMPLATE.yaml` is a starting point for an
ECG-only pretraining sanity check. `configs/pretrain/joint_ecg_pcg_TEMPLATE.yaml`
is the actual Stage 4 config (balanced joint ECG+PCG), run via
`python main_pretrain_joint.py --config_path configs/pretrain/joint_ecg_pcg_v1.yaml`
— copy and fill in the `EDIT ME` data paths before running either.

## Additional public PCG sources (beyond PhysioNet 2016 + CirCor)

Checked what else is realistically available, rather than assuming:

| Dataset | Size | Notes |
|---|---|---|
| PASCAL Challenge (2011) | ~832 recordings | Usable |
| Heart Sounds Shenzhen (HSS) | 845 recordings, 170 subjects | May need a data-access request |
| BUET multi-disease dataset | 412 recordings, 206 patients | Usable |
| EPHNOGRAM | Smaller, simultaneous ECG+PCG, all-normal | No labels needed for pretraining, so usable here even though it's unsuitable for classification eval |
| Yaseen et al. 2018 | 1,000 recordings | Skip — clips are only 1-4s, too short for a 9s crop |
| SUFHSDB | Fetal heart sounds | Skip — different physiology, doesn't fit the adult-cardiac framing |

Even collecting everything usable, the realistic PCG total tops out around
**10,000-11,000 recordings** vs. ~188K ECG — roughly 17:1, not fundamentally
closed by data collection alone. This is a genuine, known scarcity in public
PCG data relative to ECG, worth stating plainly as a field-wide constraint
in the thesis rather than something to over-engineer around.

## Controlling the ECG:PCG repetition ratio per epoch

By default, `train_one_epoch_joint` defines one epoch as a full pass over
the ECG loader (the larger pool), cycling PCG to keep pace — meaning each
PCG sample gets repeated roughly (ECG pool / PCG pool) times per epoch.
Set `train.steps_per_epoch` in the joint config to decouple epoch length
from ECG's raw dataset size entirely: both loaders are then cycled to
exactly that many steps per epoch, giving direct control over the
ECG:PCG repetition ratio and per-epoch wall-clock time, independent of
how much ECG data you have. Verified in `test_joint_pretrain.py` (second
check) — confirms the cap is honored exactly and both modalities still
train correctly under it.



## Per-modality masking ratio

ECG's masked patches can be reconstructed from temporal context (nearby
time patches, same lead) *and* cross-lead context (same time position,
other leads — all 12 leads are correlated projections of the same cardiac
event). This supports an aggressive mask ratio (0.75, as in the ST-MEM
paper). PCG is single-channel: a masked patch only has temporal context to
fall back on, no cross-lead redundancy. Masking it as aggressively as ECG
makes the pretext task needlessly hard and the training signal noisier.

`train_one_epoch_joint` takes `ecg_mask_ratio` and `pcg_mask_ratio`
independently (config keys `mask_ratio_ecg` / `mask_ratio_pcg` — both
default to 0.75 for backward compatibility if unset). The template config
starts PCG at 0.45, consistent with typical 1D/audio-domain MAE literature
where redundancy is lower than in multi-lead settings — tune from the
actual PCG reconstruction loss curve once you're training on real data,
not blind. Verified in `test_joint_pretrain.py` (third check) that the two
ratios are applied independently and correctly (checked against the actual
masked-fraction of each forward call, not just "it ran").



## Project stages

| Stage | Description | Status |
|---|---|---|
| 1 | ECG SSL baseline: reproduce ST-MEM, fine-tune on PTB-XL (5-class) | Done |
| 2 | Cross-modal transfer probe: adapt the ECG-pretrained encoder to PCG (PhysioNet 2016 normal/abnormal), compare linear-probe vs. fine-tune | Done |
| 3 | Modality-embedding architecture extension (this drop) | Done, unit-tested |
| 4 | Unpaired masked pretraining on ECG (Chapman + Ningbo + CODE-15) and PCG (PhysioNet 2016 + CirCor DigiScope) separately | Not started |
| 5 | Paired fine-tuning with random modality dropout on PhysioNet 2016 training-a (simultaneous ECG+PCG) | Not started |
| 6 | Robustness evaluation: ECG-only / PCG-only / both at inference | Not started |

## Stage 1–2 results (reference)

| Task | Mode | Accuracy | F1 macro | AUROC |
|---|---|---|---|---|
| ECG (PTB-XL, 5-class) | Fine-tune | 0.7365 | 0.6372 | 0.9212 |
| PCG (normal/abnormal) | Fine-tune | 0.7387 | 0.6932 | 0.7920 |
| PCG (normal/abnormal) | Linear Probe | 0.6579 | 0.6137 | 0.6627 |

The linear-probe/fine-tune gap on PCG is the empirical motivation for
Stage 3 onward: an ECG-only pretrained encoder transfers partially to PCG,
but not fully — motivating a jointly-pretrained shared encoder rather than
reusing a single-modality one as-is.

## Watching training from your phone

TensorBoard.dev (Google's hosted viewer) was shut down in January 2024, so
that's not an option anymore. Instead, `main_pretrain_joint.py` has optional
[Weights & Biases](https://wandb.ai) support — a live dashboard viewable from
any browser or the W&B mobile app, with **no port forwarding or exposing
anything on the shared machine** (outbound HTTPS only, nothing to open up on
a machine other students also use).

To enable: `wandb login` once on the remote machine (needs a free W&B
account), then set `wandb.enabled: true` in your config. TensorBoard logging
under `outputs/<exp_name>/` still happens regardless — W&B is additive, not
a replacement, and training runs identically if you leave it disabled.

## Setup

```bash
pip install -r requirements.txt
python test_modality_agnostic.py   # sanity check the modality-agnostic model
```

See `data/README.md` for expected data layout and `configs/README.md` for
config structure. `run_pretrain.sh` / `run_downstream.sh` are the original
ST-MEM training entry points, reused for both ECG and PCG.

## Docs

`docs/mtp_review.tex` / `docs/mtp_review.pdf` — first progress review slides.
