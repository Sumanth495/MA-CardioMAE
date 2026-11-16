"""Paired ECG+PCG dataset for PCG->ECG generation (no labels needed -- this is
generation, not classification). Reads the index produced by
data/process_ephnogram_paired.py."""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from util.transforms import Resample, Standardize


class EphnogramPairedDataset(Dataset):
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
            pad = self.crop_length - sig.shape[1]
            sig = np.pad(sig, ((0, 0), (0, pad)), mode='edge')
        return sig

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fs = row['SAMPLE_RATE']
        ecg = self._load(row['ECG_FILE_NAME'], fs)
        pcg = self._load(row['PCG_FILE_NAME'], fs)

        # SAME crop position for both -- required for position-wise correspondence
        # between PCG patches and the ECG patches the decoder predicts
        if self.train:
            start = np.random.randint(0, ecg.shape[1] - self.crop_length + 1)
        else:
            start = (ecg.shape[1] - self.crop_length) // 2
        ecg = ecg[:, start:start + self.crop_length]
        pcg = pcg[:, start:start + self.crop_length]

        ecg = self.standardize(ecg).astype(np.float32)
        pcg = self.standardize(pcg).astype(np.float32)
        return torch.from_numpy(ecg).squeeze(0), torch.from_numpy(pcg)