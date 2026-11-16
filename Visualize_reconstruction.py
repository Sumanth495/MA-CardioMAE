"""
Load a trained MA-CardioMAE checkpoint and visualize masked-patch reconstruction
on one real ECG sample and one real PCG sample -- the most direct sanity check of
what the pretrained model actually learned, beyond just watching the loss curve.

Saves one PNG per modality: original signal in black, and in red, ONLY the model's
reconstruction at the positions it was masked (never shown the real values for) --
this is the honest check, since overlaying reconstruction everywhere (including
patches the model could see) makes quality look better than it is.

IMPORTANT: if the checkpoint was trained with norm_pix_loss=True, pass
--norm_pix_loss so the prediction gets correctly rescaled before plotting (see
unnormalize_pred() below for why -- otherwise you're comparing a normalized-scale
prediction against the raw-scale signal, which makes reconstruction look worse
than it may actually be).

Usage:
    python visualize_reconstruction.py \
        --checkpoint outputs/joint_v1_normpix/checkpoint-429.pth \
        --config configs/pretrain/joint_ecg_pcg_v1_normpix.yaml \
        --ecg_pkl data/ecg_pretrain/pkl/<some_relative_path>.pkl --ecg_fs 500 \
        --pcg_pkl data/pcg_pretrain/pkl/physionet2016/<some_file>.pkl --pcg_fs 2000 \
        --out_dir outputs/joint_v1_normpix/reconstructions \
        --norm_pix_loss

--ecg_fs / --pcg_fs must match the SAMPLE_RATE recorded for that specific file in
its index CSV -- native rate varies by source (Chapman/Ningbo ~500Hz, CODE-15
400Hz, PhysioNet2016 2000Hz, CirCor 4000Hz), since the pkl files store signal at
their ORIGINAL native rate, not resampled.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

import models
from util.transforms import Resample, Standardize

_ECG_LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True,
                   help="A full checkpoint-*.pth (has encoder+decoder), NOT encoder.pth "
                        "(encoder-only, can't reconstruct).")
    p.add_argument('--config', required=True)
    p.add_argument('--ecg_pkl', required=True)
    p.add_argument('--ecg_fs', type=int, required=True,
                   help="Native sample rate of this specific ECG pkl file (check its SAMPLE_RATE in the index CSV).")
    p.add_argument('--pcg_pkl', required=True)
    p.add_argument('--pcg_fs', type=int, required=True,
                   help="Native sample rate of this specific PCG pkl file.")
    p.add_argument('--out_dir', default='reconstructions')
    p.add_argument('--mask_ratio_ecg', type=float, default=0.75)
    p.add_argument('--mask_ratio_pcg', type=float, default=0.45)
    p.add_argument('--max_leads_to_plot', type=int, default=4)
    p.add_argument('--norm_pix_loss', action='store_true',
                   help="Set this if the checkpoint was trained with norm_pix_loss=True "
                        "(check the config you trained with) -- rescales pred per-patch "
                        "before plotting so the comparison is fair.")
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def load_and_prepare(pkl_path, native_fs, target_fs, crop_length, lead_slice=None):
    sig = pd.read_pickle(pkl_path).astype(np.float32)  # (C, L) at native_fs
    resample = Resample(target_fs=target_fs)
    sig = resample(sig, native_fs)  # -> (C, L') at target_fs
    if lead_slice is not None:
        sig = sig[lead_slice]
    if sig.shape[1] < crop_length:
        raise ValueError(f'{pkl_path}: only {sig.shape[1]} samples after resampling to '
                         f'{target_fs}Hz, need at least {crop_length} for this model.')
    # deterministic center crop (not the random crop used during training) so results
    # are reproducible run to run
    start = (sig.shape[1] - crop_length) // 2
    sig = sig[:, start:start + crop_length]
    standardize = Standardize(axis=(-1, -2))
    sig = standardize(sig)
    return sig.astype(np.float32)  # (C, crop_length)


def unnormalize_pred(pred, original, patch_size, eps=1e-6):
    """
    When the model was trained with norm_pix_loss=True, the loss normalizes each
    TARGET patch to zero-mean/unit-variance before computing MSE against pred --
    but pred itself is never transformed, so the model learns to output values on
    that normalized per-patch scale, not the original signal's raw scale. Plotting
    pred directly against the raw original signal is therefore comparing two
    different scales and makes reconstruction look worse than it may actually be.

    This undoes that normalization for visualization purposes, using each patch's
    OWN true mean/variance (computed from the real original signal at that patch's
    position) -- valid here since we have ground truth, mirroring exactly what the
    training loss itself used (see models/st_mem.py forward_loss).

    pred: (C, n_patches, patch_size) numpy -- normalized-scale prediction
    original: (C, seq_len) numpy -- the true raw signal
    Returns: (C, n_patches, patch_size) numpy -- pred rescaled to match original's
             true per-patch scale, directly comparable to the raw signal now.
    """
    C, seq_len = original.shape
    n_patches = seq_len // patch_size
    target_patches = original.reshape(C, n_patches, patch_size)
    mean = target_patches.mean(axis=-1, keepdims=True)
    var = target_patches.var(axis=-1, keepdims=True)
    return pred * np.sqrt(var + eps) + mean


def masked_correlation(original, out, patch_size, norm_pix_loss=False):
    """
    Pearson correlation between predicted and true values, restricted to masked
    positions only, pooled across all leads/channels. A quantitative check that
    doesn't depend on eyeballing a line plot -- r near 0 means the model's
    prediction carries essentially no information about the true signal in masked
    regions (beyond whatever constant/near-constant value it defaults to); r
    meaningfully above 0 means real structure is being captured even if it's not
    visually obvious.
    """
    pred = out['pred'][0].detach().cpu().numpy()
    mask = out['mask'][0].detach().cpu().numpy()
    if norm_pix_loss:
        pred = unnormalize_pred(pred, original, patch_size)

    C, n_patches = mask.shape
    target_patches = original.reshape(C, n_patches, patch_size)

    pred_vals, true_vals = [], []
    for c in range(C):
        for p in range(n_patches):
            if mask[c, p] > 0.5:
                pred_vals.append(pred[c, p])
                true_vals.append(target_patches[c, p])
    pred_vals = np.concatenate(pred_vals)
    true_vals = np.concatenate(true_vals)
    if pred_vals.std() < 1e-8 or true_vals.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(pred_vals, true_vals)[0, 1])


def plot_reconstruction(original, out, patch_size, tag, out_dir, lead_names, max_leads_to_plot=4,
                        norm_pix_loss=False):
    """
    original: (C, seq_len) numpy, the true (standardized) input signal
    out: model(...) output dict, with 'pred' (1, C, n_patches, patch_size) and
         'mask' (1, C, n_patches) where mask==1 means that patch was hidden from
         the encoder and had to be reconstructed from context alone.
    norm_pix_loss: must match the value the checkpoint was actually trained with --
                  if True, pred is rescaled per-patch before plotting so the
                  comparison against the raw original signal is fair.
    """
    pred = out['pred'][0].detach().cpu().numpy()   # (C, n_patches, patch_size)
    mask = out['mask'][0].detach().cpu().numpy()   # (C, n_patches)

    if norm_pix_loss:
        pred = unnormalize_pred(pred, original, patch_size)

    C = original.shape[0]
    n_plot = min(C, max_leads_to_plot)
    fig, axes = plt.subplots(n_plot, 1, figsize=(12, 2.5 * n_plot), squeeze=False)

    for i in range(n_plot):
        ax = axes[i, 0]
        n_patches = pred.shape[1]
        recon_full = pred[i].reshape(-1)
        orig_full = original[i]

        ax.plot(orig_full, label='original', color='black', linewidth=0.8, alpha=0.7)

        masked_recon = np.full_like(orig_full, np.nan)
        for p in range(n_patches):
            if mask[i, p] > 0.5:
                s, e = p * patch_size, (p + 1) * patch_size
                masked_recon[s:e] = recon_full[s:e]
        ax.plot(masked_recon, label='reconstructed (masked regions only)', color='red', linewidth=0.9)

        lead_label = lead_names[i] if i < len(lead_names) else f'channel {i}'
        ax.set_title(f'{tag} \u2014 {lead_label} ({mask[i].mean()*100:.0f}% masked)'
                     f'{" [rescaled]" if norm_pix_loss else ""}')
        ax.legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f'{tag.lower()}_reconstruction.png')
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f'Saved {out_path}')


def main():
    args = get_parser()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = models.__dict__[config['model_name']](**config['model']).to(device)

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    print(f'Loaded {args.checkpoint} (epoch {ckpt.get("epoch", "?")}) on {device}')
    if args.norm_pix_loss:
        print('norm_pix_loss rescaling enabled for plotting')

    seq_len = config['model']['seq_len']
    patch_size = config['model']['patch_size']
    target_fs = config['dataset_ecg']['fs']

    ecg_sig = load_and_prepare(args.ecg_pkl, args.ecg_fs, target_fs, seq_len)
    pcg_sig = load_and_prepare(args.pcg_pkl, args.pcg_fs, target_fs, seq_len, lead_slice=slice(0, 1))

    ecg_tensor = torch.from_numpy(ecg_sig).unsqueeze(0).to(device)
    pcg_tensor = torch.from_numpy(pcg_sig).unsqueeze(0).to(device)

    with torch.no_grad():
        ecg_out = model(ecg_tensor, mask_ratio=args.mask_ratio_ecg,
                        modality_idx=torch.zeros(1, dtype=torch.long, device=device))
        pcg_out = model(pcg_tensor, mask_ratio=args.mask_ratio_pcg,
                        modality_idx=torch.ones(1, dtype=torch.long, device=device))

    print(f'ECG reconstruction loss (this sample): {ecg_out["loss"].item():.4f}')
    print(f'PCG reconstruction loss (this sample): {pcg_out["loss"].item():.4f}')
    print('(Note: loss values are NOT directly comparable between a norm_pix_loss=True '
         'checkpoint and a norm_pix_loss=False one -- they measure different quantities. '
         'Judge visually from the saved plots instead.)')

    for tag, sig, out, mr in [('ECG', ecg_sig, ecg_out, args.mask_ratio_ecg),
                              ('PCG', pcg_sig, pcg_out, args.mask_ratio_pcg)]:
        r = masked_correlation(sig, out, patch_size, norm_pix_loss=args.norm_pix_loss)
        print(f'{tag} masked-region correlation (pred vs true, {mr*100:.0f}% masked): r = {r:.3f} '
             f'{"(near-zero -- essentially no learned signal in masked regions)" if abs(r) < 0.1 else ""}')

    plot_reconstruction(ecg_sig, ecg_out, patch_size, 'ECG', args.out_dir,
                        _ECG_LEAD_NAMES, args.max_leads_to_plot, norm_pix_loss=args.norm_pix_loss)
    plot_reconstruction(pcg_sig, pcg_out, patch_size, 'PCG', args.out_dir,
                        ['PCG'], args.max_leads_to_plot, norm_pix_loss=args.norm_pix_loss)


if __name__ == '__main__':
    main()