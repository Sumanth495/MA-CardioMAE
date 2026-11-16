"""
Stage 5: paired fine-tuning with modality dropout.

Wraps the shared ST_MEM_ViT encoder (pretrained in Stage 3/4) with a
classification head, encoding ECG and PCG through the SAME encoder (different
modality_idx) and fusing their pooled embeddings. During training, each sample
independently has ECG and/or PCG randomly dropped (at least one always kept) --
teaching the shared encoder's downstream head to work whether both modalities,
or only one, are available at inference.

forward_encoding already pools to a single (batch, width) embedding internally
(mean over leads and patches -- see models/encoder/st_mem_vit.py), so no extra
pooling is needed here before fusion.
"""
import torch
import torch.nn as nn


class MultimodalClassifier(nn.Module):
    def __init__(self, encoder, num_classes, modality_dropout_prob=0.5):
        """
        encoder: a built ST_MEM_ViT instance (e.g. from models.encoder.st_mem_vit_base),
                 typically loaded with Stage 4's pretrained encoder.pth weights.
        modality_dropout_prob: probability of DROPPING each modality independently
                               per sample during training (0.5 is a reasonable
                               starting point -- matches roughly equal exposure to
                               ECG-only, PCG-only, and both-present cases).
        """
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.width, num_classes)
        self.modality_dropout_prob = modality_dropout_prob

    def encode(self, x, modality_idx):
        return self.encoder.forward_encoding(x, modality_idx)  # (B, width), already pooled

    def forward(self, ecg, pcg, training=None):
        """
        ecg: (B, 12, seq_len), pcg: (B, 1, seq_len) -- both always provided (training-a
             has every sample paired); modality dropout is applied internally.
        training: if None, uses self.training (standard nn.Module behavior). Pass
                 explicitly to force eval-style behavior (both modalities always kept)
                 even while the module is in .train() mode, e.g. for a validation
                 pass during training.
        """
        if training is None:
            training = self.training

        B = ecg.shape[0]
        device = ecg.device

        ecg_feat = self.encode(ecg, torch.zeros(B, dtype=torch.long, device=device))
        pcg_feat = self.encode(pcg, torch.ones(B, dtype=torch.long, device=device))

        if training:
            keep_ecg = (torch.rand(B, device=device) > self.modality_dropout_prob).float()
            keep_pcg = (torch.rand(B, device=device) > self.modality_dropout_prob).float()
            # never drop both -- a sample with zero modalities is undefined, not a
            # meaningful robustness case
            both_dropped = (keep_ecg + keep_pcg) == 0
            keep_ecg = torch.where(both_dropped, torch.ones_like(keep_ecg), keep_ecg)
        else:
            keep_ecg = torch.ones(B, device=device)
            keep_pcg = torch.ones(B, device=device)

        keep_ecg = keep_ecg.unsqueeze(-1)
        keep_pcg = keep_pcg.unsqueeze(-1)
        denom = (keep_ecg + keep_pcg).clamp(min=1)
        fused = (ecg_feat * keep_ecg + pcg_feat * keep_pcg) / denom

        logits = self.head(fused)
        return logits

    def forward_fixed_modality(self, ecg=None, pcg=None):
        """
        Inference helper for explicitly testing a specific missing-modality scenario
        (e.g. Stage 6 robustness evaluation): pass only ecg, only pcg, or both. At
        least one must be provided.
        """
        assert ecg is not None or pcg is not None, "At least one modality must be provided"
        device = ecg.device if ecg is not None else pcg.device
        B = ecg.shape[0] if ecg is not None else pcg.shape[0]

        if ecg is not None:
            ecg_feat = self.encode(ecg, torch.zeros(B, dtype=torch.long, device=device))
        if pcg is not None:
            pcg_feat = self.encode(pcg, torch.ones(B, dtype=torch.long, device=device))

        if ecg is not None and pcg is not None:
            fused = (ecg_feat + pcg_feat) / 2
        elif ecg is not None:
            fused = ecg_feat
        else:
            fused = pcg_feat

        return self.head(fused)