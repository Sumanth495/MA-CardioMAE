"""
Sanity check for the modality-agnostic ST_MEM extension.
Run from the ST-MEM repo root: python test_modality_agnostic.py
"""
import torch
from models.st_mem import st_mem_vit_base_dec256d4b

torch.manual_seed(0)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

SEQ_LEN, PATCH_SIZE = 2250, 75
MAX_LEADS = 12          # capacity: ECG needs 12, PCG only uses index 0
NUM_MODALITIES = 2      # 0 = ECG, 1 = PCG

model = st_mem_vit_base_dec256d4b(
    seq_len=SEQ_LEN,
    patch_size=PATCH_SIZE,
    num_leads=MAX_LEADS,
    num_modalities=NUM_MODALITIES,
).to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f'Model built OK. Total params: {n_params:,}')
print(f'lead_embeddings table size: {len(model.encoder.lead_embeddings)} (expected {MAX_LEADS})')
print(f'modality_embeddings table size: {len(model.encoder.modality_embeddings)} (expected {NUM_MODALITIES})')

# ---- Batch 1: dummy ECG, 12 leads, modality 0 ----
ecg = torch.randn(4, 12, SEQ_LEN, device=device)
ecg_modality_idx = torch.zeros(4, dtype=torch.long, device=device)
out_ecg = model(ecg, mask_ratio=0.75, modality_idx=ecg_modality_idx)
print(f'\nECG batch  -> pred shape {tuple(out_ecg["pred"].shape)}, loss {out_ecg["loss"].item():.4f}')
assert out_ecg['pred'].shape == (4, 12, SEQ_LEN // PATCH_SIZE, PATCH_SIZE)

# ---- Batch 2: dummy PCG, 1 lead, modality 1 --- SAME model instance ----
pcg = torch.randn(4, 1, SEQ_LEN, device=device)
pcg_modality_idx = torch.ones(4, dtype=torch.long, device=device)
out_pcg = model(pcg, mask_ratio=0.75, modality_idx=pcg_modality_idx)
print(f'PCG batch  -> pred shape {tuple(out_pcg["pred"].shape)}, loss {out_pcg["loss"].item():.4f}')
assert out_pcg['pred'].shape == (4, 1, SEQ_LEN // PATCH_SIZE, PATCH_SIZE)

# ---- Backward pass: confirm gradients reach both shared and modality-specific params ----
model.zero_grad()
total_loss = out_ecg['loss'] + out_pcg['loss']
total_loss.backward()

shared_param = next(p for p in model.encoder.block0.parameters() if p.requires_grad)
mod0_embed = model.encoder.modality_embeddings[0]
mod1_embed = model.encoder.modality_embeddings[1]
lead0_embed = model.encoder.lead_embeddings[0]
lead11_embed = model.encoder.lead_embeddings[11]

print('\n--- Gradient check ---')
print(f'shared transformer weight grad is not None: {shared_param.grad is not None}')
print(f'modality_embeddings[0] (ECG) grad norm:  {mod0_embed.grad.norm().item():.6f}')
print(f'modality_embeddings[1] (PCG) grad norm:  {mod1_embed.grad.norm().item():.6f}')
print(f'lead_embeddings[0] grad norm (used by both ECG lead-0 and PCG): {lead0_embed.grad.norm().item():.6f}')
print(f'lead_embeddings[11] grad norm (ECG-only lead, PCG never touches it): '
      f'{lead11_embed.grad.norm().item():.6f}')

assert shared_param.grad is not None, 'Shared transformer weights got no gradient!'
assert mod0_embed.grad is not None and mod0_embed.grad.norm() > 0, 'ECG modality embedding got no gradient!'
assert mod1_embed.grad is not None and mod1_embed.grad.norm() > 0, 'PCG modality embedding got no gradient!'
assert lead0_embed.grad is not None and lead0_embed.grad.norm() > 0, 'lead_embeddings[0] got no gradient!'
# lead 11 is never used by a 1-lead PCG batch or... wait ECG batch uses all 12, so it SHOULD have grad too
assert lead11_embed.grad is not None and lead11_embed.grad.norm() > 0, \
    'lead_embeddings[11] should get gradient from the ECG batch'

# ---- Backward-compatibility check: forward with modality_idx=None still works ----
out_no_modality = model(ecg, mask_ratio=0.75, modality_idx=None)
print(f'\nBackward-compat (modality_idx=None) -> pred shape '
      f'{tuple(out_no_modality["pred"].shape)}, loss {out_no_modality["loss"].item():.4f}')

print('\nAll checks passed.')