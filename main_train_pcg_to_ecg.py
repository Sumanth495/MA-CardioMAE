# """
# Train the PCG -> ECG generator on EPHNOGRAM paired data.

# Usage:
#     python main_train_pcg_to_ecg.py --config_path configs/pcg_to_ecg_v1.yaml \
#         --output_dir outputs --exp_name pcg_to_ecg_v1
# """
# import argparse
# import json
# import os

# import numpy as np
# import torch
# import torch.nn as nn
# import yaml
# from torch.utils.data import DataLoader

# from models.encoder import st_mem_vit_base
# from models.pcg_to_ecg_generator import PCGToECGGenerator
# from util.ephnogram_dataset import EphnogramPairedDataset


# def get_parser():
#     p = argparse.ArgumentParser()
#     p.add_argument('--config_path', required=True)
#     p.add_argument('--output_dir', default='outputs')
#     p.add_argument('--exp_name', default='pcg_to_ecg_v1')
#     args = p.parse_args()
#     with open(args.config_path) as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)
#     config['output_dir'] = args.output_dir
#     config['exp_name'] = args.exp_name
#     return config


# @torch.no_grad()
# def correlation(pred, target):
#     """Pearson correlation, pooled across the whole batch -- same diagnostic that
#     proved informative for the earlier reconstruction debugging. r near 0 would
#     mean the generator isn't capturing real structure; the literature precedent
#     (Karimi et al.) reports r=0.78 for their best dedicated model, so that's the
#     realistic bar, not 1.0."""
#     pred_flat = pred.detach().cpu().numpy().reshape(-1)
#     target_flat = target.detach().cpu().numpy().reshape(-1)
#     if pred_flat.std() < 1e-8 or target_flat.std() < 1e-8:
#         return 0.0
#     return float(np.corrcoef(pred_flat, target_flat)[0, 1])


# @torch.no_grad()
# def evaluate(model, loader, device):
#     model.eval()
#     total_loss, total_r, n_batches = 0.0, 0.0, 0
#     for ecg, pcg in loader:
#         ecg, pcg = ecg.to(device), pcg.to(device)
#         pred = model(pcg)
#         loss = nn.functional.l1_loss(pred, ecg)
#         total_loss += loss.item()
#         total_r += correlation(pred, ecg)
#         n_batches += 1
#     model.train()
#     return total_loss / max(n_batches, 1), total_r / max(n_batches, 1)


# def main():
#     config = get_parser()
#     device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
#     torch.manual_seed(config.get('seed', 0))
#     np.random.seed(config.get('seed', 0))

#     output_dir = os.path.join(config['output_dir'], config['exp_name'])
#     os.makedirs(output_dir, exist_ok=True)

#     data_cfg = config['dataset']
#     train_set = EphnogramPairedDataset(data_cfg['train_csv'], data_cfg['pkl_dir'],
#                                        data_cfg['fs'], data_cfg['crop_length'], train=True)
#     valid_set = EphnogramPairedDataset(data_cfg['valid_csv'], data_cfg['pkl_dir'],
#                                        data_cfg['fs'], data_cfg['crop_length'], train=False)
#     print(f'Train: {len(train_set)} paired crops | Valid: {len(valid_set)} paired crops')

#     train_loader = DataLoader(train_set, batch_size=config['dataloader']['batch_size'],
#                               shuffle=True, num_workers=config['dataloader']['num_workers'])
#     valid_loader = DataLoader(valid_set, batch_size=config['dataloader']['batch_size'],
#                               shuffle=False, num_workers=config['dataloader']['num_workers'])

#     encoder = st_mem_vit_base(num_leads=config['model']['num_leads'],
#                               num_modalities=config['model']['num_modalities'],
#                               seq_len=config['model']['seq_len'],
#                               patch_size=config['model']['patch_size'])
#     ckpt = torch.load(config['encoder_path'], map_location='cpu')
#     state_dict = ckpt['model'] if 'model' in ckpt else ckpt
#     msg = encoder.load_state_dict(state_dict, strict=False)
#     print(f'Loaded pretrained encoder from {config["encoder_path"]}')
#     print(f'  missing_keys: {msg.missing_keys}')
#     print(f'  unexpected_keys: {msg.unexpected_keys}')

#     model = PCGToECGGenerator(encoder, patch_size=config['model']['patch_size'],
#                               decoder_depth=config['model'].get('decoder_depth', 4),
#                               decoder_heads=config['model'].get('decoder_heads', 8),
#                               freeze_encoder=config['model'].get('freeze_encoder', True)).to(device)

#     trainable_params = [p for p in model.parameters() if p.requires_grad]
#     optimizer = torch.optim.AdamW(trainable_params, lr=config['train']['lr'],
#                                   weight_decay=config['train'].get('weight_decay', 0.05))

#     best_val_r = -1.0
#     log_path = os.path.join(output_dir, 'log.txt')

#     for epoch in range(config['train']['epochs']):
#         model.train()
#         epoch_loss = 0.0
#         for ecg, pcg in train_loader:
#             ecg, pcg = ecg.to(device), pcg.to(device)
#             optimizer.zero_grad()
#             pred = model(pcg)
#             loss = nn.functional.l1_loss(pred, ecg)
#             loss.backward()
#             optimizer.step()
#             epoch_loss += loss.item()
#         epoch_loss /= len(train_loader)

#         val_loss, val_r = evaluate(model, valid_loader, device)
#         print(f'Epoch {epoch:3d} | train_loss {epoch_loss:.4f} | val_loss {val_loss:.4f} | '
#              f'val_correlation {val_r:.4f}')

#         with open(log_path, 'a') as f:
#             f.write(json.dumps({'epoch': epoch, 'train_loss': epoch_loss,
#                                'val_loss': val_loss, 'val_correlation': val_r}) + '\n')

#         if val_r > best_val_r:
#             best_val_r = val_r
#             torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_correlation': val_r},
#                       os.path.join(output_dir, 'best_model.pth'))

#     print(f'Done. Best validation correlation: {best_val_r:.4f} '
#          f'(literature precedent for dedicated PCG->ECG models: r=0.78)')


# if __name__ == '__main__':
#     main()


"""
Train the PCG -> ECG generator on EPHNOGRAM paired data.

Usage:
    python main_train_pcg_to_ecg.py --config_path configs/pcg_to_ecg_v1.yaml \
        --output_dir outputs --exp_name pcg_to_ecg_v1
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from models.encoder import st_mem_vit_base
from models.pcg_to_ecg_generator import PCGToECGGenerator
from util.ephnogram_dataset import EphnogramPairedDataset


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--config_path', required=True)
    p.add_argument('--output_dir', default='outputs')
    p.add_argument('--exp_name', default='pcg_to_ecg_v1')
    args = p.parse_args()
    with open(args.config_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config['output_dir'] = args.output_dir
    config['exp_name'] = args.exp_name
    return config


@torch.no_grad()
def correlation(pred, target):
    """Pearson correlation, pooled across the whole batch -- same diagnostic that
    proved informative for the earlier reconstruction debugging. r near 0 would
    mean the generator isn't capturing real structure; the literature precedent
    (Karimi et al.) reports r=0.78 for their best dedicated model, so that's the
    realistic bar, not 1.0."""
    pred_flat = pred.detach().cpu().numpy().reshape(-1)
    target_flat = target.detach().cpu().numpy().reshape(-1)
    if pred_flat.std() < 1e-8 or target_flat.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(pred_flat, target_flat)[0, 1])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, total_r, n_batches = 0.0, 0.0, 0
    for ecg, pcg in loader:
        ecg, pcg = ecg.to(device), pcg.to(device)
        pred = model(pcg)
        loss = nn.functional.l1_loss(pred, ecg)
        total_loss += loss.item()
        total_r += correlation(pred, ecg)
        n_batches += 1
    model.train()
    return total_loss / max(n_batches, 1), total_r / max(n_batches, 1)


def main():
    config = get_parser()
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config.get('seed', 0))
    np.random.seed(config.get('seed', 0))

    output_dir = os.path.join(config['output_dir'], config['exp_name'])
    os.makedirs(output_dir, exist_ok=True)

    data_cfg = config['dataset']
    train_set = EphnogramPairedDataset(data_cfg['train_csv'], data_cfg['pkl_dir'],
                                       data_cfg['fs'], data_cfg['crop_length'], train=True)
    valid_set = EphnogramPairedDataset(data_cfg['valid_csv'], data_cfg['pkl_dir'],
                                       data_cfg['fs'], data_cfg['crop_length'], train=False)
    print(f'Train: {len(train_set)} paired crops | Valid: {len(valid_set)} paired crops')

    train_loader = DataLoader(train_set, batch_size=config['dataloader']['batch_size'],
                              shuffle=True, num_workers=config['dataloader']['num_workers'])
    valid_loader = DataLoader(valid_set, batch_size=config['dataloader']['batch_size'],
                              shuffle=False, num_workers=config['dataloader']['num_workers'])

    encoder = st_mem_vit_base(num_leads=config['model']['num_leads'],
                              num_modalities=config['model']['num_modalities'],
                              seq_len=config['model']['seq_len'],
                              patch_size=config['model']['patch_size'])
    ckpt = torch.load(config['encoder_path'], map_location='cpu')
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt
    msg = encoder.load_state_dict(state_dict, strict=False)
    print(f'Loaded pretrained encoder from {config["encoder_path"]}')
    print(f'  missing_keys: {msg.missing_keys}')
    print(f'  unexpected_keys: {msg.unexpected_keys}')

    model = PCGToECGGenerator(encoder, patch_size=config['model']['patch_size'],
                              decoder_depth=config['model'].get('decoder_depth', 4),
                              decoder_heads=config['model'].get('decoder_heads', 8),
                              freeze_encoder=config['model'].get('freeze_encoder', True)).to(device)

    # Differential learning rate: the decoder is randomly initialized and needs
    # large updates; the encoder (if unfrozen) is already well-trained and large
    # updates risk destroying what pretraining learned. encoder_lr_mult scales the
    # encoder's LR relative to the decoder's -- defaults to 0.1 (10x smaller),
    # a conservative standard starting point for fine-tuning a pretrained backbone
    # alongside a fresh head. Has no effect when freeze_encoder=True (encoder has
    # no trainable params in that case, this group is simply empty).
    encoder_lr_mult = config['train'].get('encoder_lr_mult', 0.1)
    decoder_params = list(model.decoder_blocks.parameters()) + \
                     list(model.decoder_head.parameters()) + list(model.decoder_norm.parameters())
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]

    param_groups = [{'params': decoder_params, 'lr': config['train']['lr']}]
    if encoder_params:
        param_groups.append({'params': encoder_params, 'lr': config['train']['lr'] * encoder_lr_mult})
        print(f'Encoder is being fine-tuned: {sum(p.numel() for p in encoder_params):,} params '
             f'at {encoder_lr_mult}x the decoder LR ({config["train"]["lr"] * encoder_lr_mult:.2e})')
    else:
        print('Encoder is frozen (no trainable encoder params)')

    optimizer = torch.optim.AdamW(param_groups, weight_decay=config['train'].get('weight_decay', 0.05))

    best_val_r = -1.0
    log_path = os.path.join(output_dir, 'log.txt')

    for epoch in range(config['train']['epochs']):
        model.train()
        epoch_loss = 0.0
        for ecg, pcg in train_loader:
            ecg, pcg = ecg.to(device), pcg.to(device)
            optimizer.zero_grad()
            pred = model(pcg)
            loss = nn.functional.l1_loss(pred, ecg)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(train_loader)

        val_loss, val_r = evaluate(model, valid_loader, device)
        print(f'Epoch {epoch:3d} | train_loss {epoch_loss:.4f} | val_loss {val_loss:.4f} | '
             f'val_correlation {val_r:.4f}')

        with open(log_path, 'a') as f:
            f.write(json.dumps({'epoch': epoch, 'train_loss': epoch_loss,
                               'val_loss': val_loss, 'val_correlation': val_r}) + '\n')

        if val_r > best_val_r:
            best_val_r = val_r
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_correlation': val_r},
                      os.path.join(output_dir, 'best_model.pth'))

    print(f'Done. Best validation correlation: {best_val_r:.4f} '
         f'(literature precedent for dedicated PCG->ECG models: r=0.78)')


if __name__ == '__main__':
    main()