"""
Stage 5 held-out evaluation: reports Accuracy, F1 macro, and AUROC under all
three modality-availability scenarios (both, ECG-only, PCG-only), on a test set
that was used for NEITHER weight updates NOR checkpoint selection -- unlike the
`val_acc` numbers printed during training, which picked best_model.pth by
validation performance and so are optimistic by construction (same lesson as
Stage 1-2's validation-peak vs. test-set gap).

Usage:
    python eval_paired.py \
        --config_path configs/finetune/paired_v1.yaml \
        --checkpoint outputs/finetune_paired_v1/best_model.pth \
        --test_csv data/paired_training_a/index/test.csv
"""
import argparse

import pandas as pd
import torch
import torchmetrics
import yaml
from torch.utils.data import DataLoader

from models.encoder import st_mem_vit_base
from models.multimodal_classifier import MultimodalClassifier
from util.paired_dataset import PairedModalityDataset


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--config_path', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--test_csv', required=True)
    return p.parse_args()


@torch.no_grad()
def evaluate_scenario(model, loader, device, num_classes, scenario):
    acc_fn = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes).to(device)
    f1_fn = torchmetrics.F1Score(task='multiclass', num_classes=num_classes, average='macro').to(device)
    auroc_fn = torchmetrics.AUROC(task='multiclass', num_classes=num_classes).to(device)

    for ecg, pcg, label in loader:
        ecg, pcg, label = ecg.to(device), pcg.to(device), label.to(device)
        if scenario == 'both':
            logits = model.forward_fixed_modality(ecg=ecg, pcg=pcg)
        elif scenario == 'ecg_only':
            logits = model.forward_fixed_modality(ecg=ecg)
        else:
            logits = model.forward_fixed_modality(pcg=pcg)
        probs = torch.softmax(logits, dim=-1)
        acc_fn.update(probs, label)
        f1_fn.update(probs, label)
        auroc_fn.update(probs, label)

    return {
        'Accuracy': acc_fn.compute().item(),
        'F1_macro': f1_fn.compute().item(),
        'AUROC': auroc_fn.compute().item(),
    }


def main():
    args = get_parser()
    with open(args.config_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')

    data_cfg = config['dataset']
    test_set = PairedModalityDataset(args.test_csv, data_cfg['pkl_dir'],
                                     data_cfg['fs'], data_cfg['crop_length'], train=False)
    test_loader = DataLoader(test_set, batch_size=config['dataloader']['batch_size'],
                             shuffle=False, num_workers=config['dataloader']['num_workers'])
    print(f'Test set: {len(test_set)} paired samples (held out from training and checkpoint selection)')

    encoder = st_mem_vit_base(num_leads=config['model']['num_leads'],
                              num_modalities=config['model']['num_modalities'],
                              seq_len=config['model']['seq_len'],
                              patch_size=config['model']['patch_size'])
    model = MultimodalClassifier(encoder, num_classes=config['model']['num_classes']).to(device)

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f'Loaded {args.checkpoint} (epoch {ckpt.get("epoch", "?")})')
    if 'val_results' in ckpt:
        print(f'  (was selected on validation: {ckpt["val_results"]})')

    rows = []
    for scenario in ['both', 'ecg_only', 'pcg_only']:
        metrics = evaluate_scenario(model, test_loader, device, config['model']['num_classes'], scenario)
        rows.append({'Scenario': scenario, **metrics})

    table = pd.DataFrame(rows)
    print('\n=== Stage 5 held-out test results ===')
    print(table.to_string(index=False))
    table.to_csv('stage5_test_results.csv', index=False)
    print('\nSaved to stage5_test_results.csv')


if __name__ == '__main__':
    main()