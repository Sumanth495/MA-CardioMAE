"""
PCG -> ECG generation, built on top of the existing pretrained shared encoder
WITHOUT modifying anything about Stages 1-5. Uses the encoder's new (purely
additive, default-off) return_sequence=True option on forward_encoding to get
per-timestep PCG embeddings, then a small transformer decoder predicts the
corresponding ECG patch at each of the same time positions -- valid because
EPHNOGRAM's ECG and PCG crops are extracted together at matching crop indices,
so position i always corresponds to the same real time window in both signals.

Chosen as the PCG->ECG direction (not ECG->PCG) per literature precedent --
Karimi et al. (IEEE EMBS BHI 2025 / arXiv 2506.10212) found PCG->ECG
reconstruction substantially more tractable than the reverse, consistent with
our own Stage 4 finding that PCG reconstruction is intrinsically harder (near-
zero masked-region correlation vs. ECG's 0.93).

Loss: L1 (mean absolute error), not MSE. Our Stage 4 pretraining runs showed
plain MSE collapsing toward near-silence prediction on PCG-adjacent signals;
L1 is more robust to that failure mode for biomedical waveforms and is a safer
default choice from the start here, rather than repeating that debugging cycle.
"""
import torch
import torch.nn as nn

from models.encoder.vit import TransformerBlock


class PCGToECGGenerator(nn.Module):
    def __init__(self, encoder, patch_size, decoder_depth=4, decoder_heads=8,
                freeze_encoder=True):
        """
        encoder: a built ST_MEM_ViT instance, typically loaded with Stage 4's
                 pretrained encoder.pth weights.
        freeze_encoder: if True (default), the encoder's weights are frozen --
                        only the new decoder trains. This is the safer default
                        given limited EPHNOGRAM data (~60 usable recordings):
                        fine-tuning the full encoder risks overfitting and, per
                        your instruction, keeps Stages 1-5's encoder completely
                        unchanged even in spirit, not just in code. Set False
                        to allow the encoder to adapt too, once the frozen
                        baseline's results are in hand.
        """
        super().__init__()
        self.encoder = encoder
        self.patch_size = patch_size
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        width = encoder.width
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(input_dim=width, output_dim=width, hidden_dim=width * 4,
                            heads=decoder_heads, dim_head=width // decoder_heads)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(width)
        self.decoder_head = nn.Linear(width, patch_size)  # per-patch -> raw ECG samples

    def forward(self, pcg):
        """
        pcg: (B, 1, seq_len) -- single-channel PCG input
        returns: (B, seq_len) predicted ECG waveform
        """
        if self.freeze_encoder:
            with torch.no_grad():
                seq = self.encoder.forward_encoding(
                    pcg, modality_idx=torch.ones(pcg.shape[0], dtype=torch.long, device=pcg.device),
                    return_sequence=True)
        else:
            seq = self.encoder.forward_encoding(
                pcg, modality_idx=torch.ones(pcg.shape[0], dtype=torch.long, device=pcg.device),
                return_sequence=True)

        b, c, n, width = seq.shape  # c == 1 for single-channel PCG
        x = seq.reshape(b, c * n, width)

        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_norm(x)
        x = self.decoder_head(x)  # (b, n, patch_size)

        ecg_pred = x.reshape(b, c * n * self.patch_size)  # (b, seq_len)
        return ecg_pred