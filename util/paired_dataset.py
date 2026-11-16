"""
Paired ECG+PCG dataset for Stage 5 (fine-tuning with modality dropout), reading
the index produced by data/process_training_a_paired.py.

Note: the "ECG" here is PhysioNet 2016 training-a's single-lead reference ECG
(confirmed from a real header file: a0007.hea lists exactly one ECG channel),
NOT the 12-lead ECG used in Stage 1/4 pretraining. Both modalities are therefore
loaded and encoded as single-channel (num_leads=1) signals here.
"""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from util.transforms import Resample, Standardize


class PairedModalityDataset(Dataset):
    def __init__(self, index_csv, pkl_dir, target_fs, crop_length, train=True):
        self.df = pd.read_csv(index_csv)
        self.pkl_dir = pkl_dir
        self.target_fs = target_fs
        self.crop_length = crop_length
        self.train = train
        self.resample = Resample(target_fs=target_fs)
        self.standardize = Standardize(axis=(-1, -2))

    def __len__(self):
        return len(self.df)

    def _load(self, fname, native_fs):
        sig = pd.read_pickle(os.path.join(self.pkl_dir, fname)).astype(np.float32)
        sig = self.resample(sig, native_fs)
        if sig.shape[1] < self.crop_length:
            # pad with edge values rather than dropping the sample -- crops this
            # close to the minimum length are rare but shouldn't silently vanish
            pad = self.crop_length - sig.shape[1]
            sig = np.pad(sig, ((0, 0), (0, pad)), mode='edge')
        if self.train:
            start = np.random.randint(0, sig.shape[1] - self.crop_length + 1)
        else:
            start = (sig.shape[1] - self.crop_length) // 2  # deterministic center crop for eval
        sig = sig[:, start:start + self.crop_length]
        return self.standardize(sig).astype(np.float32)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fs = row['SAMPLE_RATE']
        ecg = self._load(row['ECG_FILE_NAME'], fs)
        pcg = self._load(row['PCG_FILE_NAME'], fs)
        label = int(row['LABEL'])
        return torch.from_numpy(ecg), torch.from_numpy(pcg), label