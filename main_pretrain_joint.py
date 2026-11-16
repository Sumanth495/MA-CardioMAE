# Joint ECG + PCG masked pretraining, with balanced per-step sampling to avoid
# the ~22:1 ECG:PCG dataset-size imbalance dominating the shared encoder's gradients.
# See engine_pretrain.py::train_one_epoch_joint for the balancing logic itself.

import argparse
import datetime
import json
import os
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import yaml
from torch.utils.tensorboard import SummaryWriter

import models
import util.misc as misc
from engine_pretrain import train_one_epoch_joint
from util.dataset import build_dataset, get_dataloader
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.optimizer import get_optimizer_from_config


def parse() -> dict:
    parser = argparse.ArgumentParser('Joint ECG+PCG self-supervised pre-training')
    parser.add_argument('--config_path',
                        default='./configs/pretrain/joint_ecg_pcg_TEMPLATE.yaml',
                        type=str, metavar='FILE', help='YAML config file path')
    parser.add_argument('--output_dir', default="", type=str, metavar='DIR')
    parser.add_argument('--exp_name', default="", type=str)
    parser.add_argument('--resume', default="", type=str, metavar='PATH')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N')

    args = parser.parse_args()
    with open(os.path.realpath(args.config_path), 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    for k, v in vars(args).items():
        if v:
            config[k] = v
    return config


def main(config):
    misc.init_distributed_mode(config['ddp'])

    print(f'job dir: {os.path.dirname(os.path.realpath(__file__))}')
    print(yaml.dump(config, default_flow_style=False, sort_keys=False))

    device = torch.device(config['device'])

    seed = config['seed'] + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # ECG dataset -- defines the epoch length (it's the larger pool: ~188K vs ~8.5K PCG)
    dataset_ecg = build_dataset(config['dataset_ecg'], split='train')
    ecg_loader = get_dataloader(dataset_ecg,
                                is_distributed=config['ddp']['distributed'],
                                mode='train',
                                **config['dataloader'])

    # PCG dataset -- cycled by train_one_epoch_joint since it's smaller than ECG
    dataset_pcg = build_dataset(config['dataset_pcg'], split='train')
    pcg_loader = get_dataloader(dataset_pcg,
                                is_distributed=config['ddp']['distributed'],
                                mode='train',
                                **config['dataloader'])

    print(f'ECG train samples: {len(dataset_ecg)} | PCG train samples: {len(dataset_pcg)} '
         f'| ratio: {len(dataset_ecg) / max(len(dataset_pcg), 1):.1f}:1')

    if misc.is_main_process() and config['output_dir']:
        output_dir = os.path.join(config['output_dir'], config['exp_name'])
        os.makedirs(output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=output_dir)
    else:
        output_dir = None
        log_writer = None

    wandb_config = config.get('wandb', {})
    if misc.is_main_process() and wandb_config.get('enabled', False):
        try:
            import wandb
            wandb.init(project=wandb_config.get('project', 'ma-cardiomae'),
                      entity=wandb_config.get('entity'),   # None uses your default wandb entity
                      name=config['exp_name'],
                      config=config)
            print(f"W&B logging enabled -- view live at {wandb.run.get_url()} "
                 f"(also viewable in the W&B mobile app)")
        except ImportError:
            print("wandb.enabled=true in config but wandb isn't installed "
                 "(pip install wandb) -- continuing without it")

    model_name = config['model_name']
    if model_name in models.__dict__:
        model = models.__dict__[model_name](**config['model'])
    else:
        raise ValueError(f'Unsupported model name: {model_name}')
    model.to(device)
    model_without_ddp = model
    print(f"Model = {model_without_ddp}")

    eff_batch_size = config['dataloader']['batch_size'] * config['train']['accum_iter'] * misc.get_world_size()
    if config['train']['lr'] is None:
        config['train']['lr'] = config['train']['blr'] * eff_batch_size / 256

    print(f"base lr: {config['train']['lr'] * 256 / eff_batch_size}")
    print(f"actual lr: {config['train']['lr']}")
    print(f"accumulate grad iterations: {config['train']['accum_iter']}")
    print(f"effective batch size: {eff_batch_size}")

    if config['ddp']['distributed']:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[config['ddp']['gpu']])
        model_without_ddp = model.module

    optimizer = get_optimizer_from_config(config['train'], model_without_ddp)
    print(optimizer)
    loss_scaler = NativeScaler()

    misc.load_model(config, model_without_ddp, optimizer, loss_scaler)

    pcg_loss_weight = config.get('pcg_loss_weight', 1.0)
    ecg_mask_ratio = config.get('mask_ratio_ecg', 0.75)
    pcg_mask_ratio = config.get('mask_ratio_pcg', 0.75)

    print(f"Start joint training for {config['train']['epochs']} epochs "
         f"(pcg_loss_weight={pcg_loss_weight}, ecg_mask_ratio={ecg_mask_ratio}, "
         f"pcg_mask_ratio={pcg_mask_ratio})")
    start_time = time.time()
    for epoch in range(config['start_epoch'], config['train']['epochs']):
        if config['ddp']['distributed']:
            ecg_loader.sampler.set_epoch(epoch)
        train_stats = train_one_epoch_joint(model,
                                            ecg_loader,
                                            pcg_loader,
                                            optimizer,
                                            device,
                                            epoch,
                                            loss_scaler,
                                            log_writer,
                                            config['train'],
                                            pcg_loss_weight=pcg_loss_weight,
                                            ecg_mask_ratio=ecg_mask_ratio,
                                            pcg_mask_ratio=pcg_mask_ratio)
        if output_dir and (epoch % 20 == 0 or epoch + 1 == config['train']['epochs']):
            misc.save_model(config,
                            os.path.join(output_dir, f'checkpoint-{epoch}.pth'),
                            epoch, model_without_ddp, optimizer, loss_scaler)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch}
        if output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(output_dir, 'log.txt'), 'a', encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + '\n')

    total_time = time.time() - start_time
    print(f'Training time {str(datetime.timedelta(seconds=int(total_time)))}')

    encoder = model_without_ddp.encoder
    if output_dir:
        misc.save_model(config, os.path.join(output_dir, 'encoder.pth'), epoch, encoder)

    if misc.is_main_process() and wandb_config.get('enabled', False):
        try:
            import wandb
            if wandb.run is not None:
                wandb.finish()
        except ImportError:
            pass


if __name__ == "__main__":
    config = parse()
    main(config)