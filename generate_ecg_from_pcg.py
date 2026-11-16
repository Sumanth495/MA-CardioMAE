"""
Generate an ECG waveform from a single real PCG signal using a trained
PCG->ECG generator checkpoint. Plots predicted vs. true ECG (if a paired true
ECG file is given) and prints the correlation -- the same metric used during
training, so this number is directly comparable to your training-run numbers.

Usage (with ground truth, for a visual/quantitative check):
    python generate_ecg_from_pcg.py \
        --checkpoint outputs/pcg_to_ecg_v1_unfrozen/best_model.pth \
        --config configs/pcg_to_ecg_v1_unfrozen.yaml \
        --pcg_pkl data/ephnogram_paired/pkl/ECGPCG0001_0_pcg.pkl --pcg_fs 2000 \
        --true_ecg_pkl data/ephnogram_paired/pkl/ECGPCG0001_0_ecg.pkl \
        --out_dir outputs/pcg_to_ecg_v1_unfrozen/generated

Usage (no ground truth available -- just generate):
    python generate_ecg_from_pcg.py \
        --checkpoint outputs/pcg_to_ecg_v1_unfrozen/best_model.pth \
        --config configs/pcg_to_ecg_v1_unfrozen.yaml \
        --pcg_pkl /path/to/some_pcg.pkl --pcg_fs 2000 \
        --out_dir outputs/pcg_to_ecg_v1_unfrozen/generated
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

from models.encoder import st_mem_vit_base
from models.pcg_to_ecg_generator import PCGToECGGenerator
from util.transforms import Resample, Standardize


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help="best_model.pth from training.")
    p.add_argument('--config', required=True)
    p.add_argument('--pcg_pkl', required=True)
    p.add_argument('--pcg_fs', type=int, required=True,
                   help="Native sample rate of this PCG pkl file.")
    p.add_argument('--true_ecg_pkl', default=None,
                   help="Optional: the paired true ECG file, for comparison. "
                        "Assumed to be at the same native fs as the PCG file "
                        "(true for EPHNOGRAM and training-a paired extractions).")
    p.add_argument('--out_dir', default='generated')
    return p.parse_args()


def load_and_prepare(pkl_path, native_fs, target_fs, crop_length):
    sig = pd.read_pickle(pkl_path).astype(np.float32)
    resample = Resample(target_fs=target_fs)
    sig = resample(sig, native_fs)
    if sig.shape[1] < crop_length:
        pad = crop_length - sig.shape[1]
        sig = np.pad(sig, ((0, 0), (0, pad)), mode='edge')
    start = (sig.shape[1] - crop_length) // 2  # deterministic center crop
    sig = sig[:, start:start + crop_length]
    standardize = Standardize(axis=(-1, -2))
    return standardize(sig).astype(np.float32)


def main():
    args = get_parser()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seq_len = config['model']['seq_len']
    target_fs = config['dataset']['fs']

    encoder = st_mem_vit_base(num_leads=config['model']['num_leads'],
                              num_modalities=config['model']['num_modalities'],
                              seq_len=seq_len, patch_size=config['model']['patch_size'])
    model = PCGToECGGenerator(encoder, patch_size=config['model']['patch_size'],
                              decoder_depth=config['model'].get('decoder_depth', 4),
                              decoder_heads=config['model'].get('decoder_heads', 8),
                              freeze_encoder=config['model'].get('freeze_encoder', True)).to(device)

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f'Loaded {args.checkpoint} (epoch {ckpt.get("epoch", "?")}, '
         f'val_correlation at save time: {ckpt.get("val_correlation", "?")})')

    pcg = load_and_prepare(args.pcg_pkl, args.pcg_fs, target_fs, seq_len)
    pcg_tensor = torch.from_numpy(pcg).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_ecg = model(pcg_tensor)[0].cpu().numpy()

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(pcg[0], color='tab:blue', linewidth=0.8)
    axes[0].set_title('Input PCG')

    if args.true_ecg_pkl:
        true_ecg = load_and_prepare(args.true_ecg_pkl, args.pcg_fs, target_fs, seq_len)[0]
        r = float(np.corrcoef(pred_ecg, true_ecg)[0, 1])
        axes[1].plot(true_ecg, color='black', linewidth=0.8, alpha=0.7, label='true ECG')
        axes[1].plot(pred_ecg, color='red', linewidth=0.9, label='generated ECG')
        axes[1].set_title(f'Generated vs. true ECG (correlation r = {r:.3f})')
        axes[1].legend(loc='upper right', fontsize=9)
        print(f'Correlation with true ECG: r = {r:.4f}')
    else:
        axes[1].plot(pred_ecg, color='red', linewidth=0.9)
        axes[1].set_title('Generated ECG (no ground truth provided)')

    plt.tight_layout()
    out_path = os.path.join(args.out_dir, 'generated_ecg.png')
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f'Saved {out_path}')

    # also save the raw generated waveform, in case you want it for anything else
    np.save(os.path.join(args.out_dir, 'generated_ecg.npy'), pred_ecg)
    print(f'Saved raw array to {os.path.join(args.out_dir, "generated_ecg.npy")}')


if __name__ == '__main__':
    main()