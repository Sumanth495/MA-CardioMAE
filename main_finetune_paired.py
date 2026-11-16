"""
Stage 5: paired fine-tuning with modality dropout, on PhysioNet 2016 training-a.

Loads the Stage 4 pretrained encoder, wraps it in MultimodalClassifier, and
fine-tunes with per-sample random modality dropout. Reports validation accuracy
under three explicit scenarios each epoch -- both modalities, ECG-only, PCG-only
-- since that directly answers the thesis question (does the model stay usable
when a modality is missing), not just overall training loss.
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
from models.multimodal_classifier import MultimodalClassifier
from util.paired_dataset import PairedModalityDataset


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--config_path', required=True)
    p.add_argument('--output_dir', default='outputs')
    p.add_argument('--exp_name', default='finetune_paired_v1')
    args = p.parse_args()
    with open(args.config_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config['output_dir'] = args.output_dir
    config['exp_name'] = args.exp_name
    return config


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    results = {}
    for scenario in ['both', 'ecg_only', 'pcg_only']:
        correct, total = 0, 0
        for ecg, pcg, label in loader:
            ecg, pcg, label = ecg.to(device), pcg.to(device), label.to(device)
            if scenario == 'both':
                logits = model.forward_fixed_modality(ecg=ecg, pcg=pcg)
            elif scenario == 'ecg_only':
                logits = model.forward_fixed_modality(ecg=ecg)
            else:
                logits = model.forward_fixed_modality(pcg=pcg)
            pred = logits.argmax(dim=-1)
            correct += (pred == label).sum().item()
            total += label.shape[0]
        results[scenario] = correct / max(total, 1)
    model.train()
    return results


def main():
    config = get_parser()
    device = torch.device(config.get('device', 'cuda'))
    torch.manual_seed(config.get('seed', 0))
    np.random.seed(config.get('seed', 0))

    output_dir = os.path.join(config['output_dir'], config['exp_name'])
    os.makedirs(output_dir, exist_ok=True)

    data_cfg = config['dataset']
    train_set = PairedModalityDataset(data_cfg['train_csv'], data_cfg['pkl_dir'],
                                      data_cfg['fs'], data_cfg['crop_length'], train=True)
    valid_set = PairedModalityDataset(data_cfg['valid_csv'], data_cfg['pkl_dir'],
                                      data_cfg['fs'], data_cfg['crop_length'], train=False)
    print(f'Train: {len(train_set)} paired samples | Valid: {len(valid_set)} paired samples')

    train_loader = DataLoader(train_set, batch_size=config['dataloader']['batch_size'],
                              shuffle=True, num_workers=config['dataloader']['num_workers'])
    valid_loader = DataLoader(valid_set, batch_size=config['dataloader']['batch_size'],
                              shuffle=False, num_workers=config['dataloader']['num_workers'])

    encoder = st_mem_vit_base(num_leads=config['model']['num_leads'],
                              num_modalities=config['model']['num_modalities'],
                              seq_len=config['model']['seq_len'],
                              patch_size=config['model']['patch_size'])
    if config.get('encoder_path'):
        ckpt = torch.load(config['encoder_path'], map_location='cpu')
        state_dict = ckpt['model'] if 'model' in ckpt else ckpt
        msg = encoder.load_state_dict(state_dict, strict=False)
        print(f'Loaded pretrained encoder from {config["encoder_path"]}')
        print(f'  missing_keys: {msg.missing_keys}')
        print(f'  unexpected_keys: {msg.unexpected_keys}')

    model = MultimodalClassifier(encoder, num_classes=config['model']['num_classes'],
                                 modality_dropout_prob=config.get('modality_dropout_prob', 0.5)).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config['train']['lr'],
                                  weight_decay=config['train'].get('weight_decay', 0.05))
    criterion = nn.CrossEntropyLoss()

    best_both_acc = 0.0
    log_path = os.path.join(output_dir, 'log.txt')

    for epoch in range(config['train']['epochs']):
        model.train()
        epoch_loss = 0.0
        for ecg, pcg, label in train_loader:
            ecg, pcg, label = ecg.to(device), pcg.to(device), label.to(device)
            optimizer.zero_grad()
            logits = model(ecg, pcg, training=True)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * ecg.shape[0]
        epoch_loss /= len(train_set)

        val_results = evaluate(model, valid_loader, device)
        print(f'Epoch {epoch:3d} | train_loss {epoch_loss:.4f} | '
             f'val_acc both={val_results["both"]:.4f} ecg_only={val_results["ecg_only"]:.4f} '
             f'pcg_only={val_results["pcg_only"]:.4f}')

        with open(log_path, 'a') as f:
            f.write(json.dumps({'epoch': epoch, 'train_loss': epoch_loss, **val_results}) + '\n')

        if val_results['both'] > best_both_acc:
            best_both_acc = val_results['both']
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_results': val_results},
                      os.path.join(output_dir, 'best_model.pth'))

    torch.save({'model': model.state_dict(), 'epoch': config['train']['epochs'] - 1},
              os.path.join(output_dir, 'final_model.pth'))
    print(f'Done. Best both-modality val accuracy: {best_both_acc:.4f}')


if __name__ == '__main__':
    main()