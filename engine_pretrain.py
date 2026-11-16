# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# MAE: https://github.com/facebookresearch/mae
# --------------------------------------------------------

import math
import sys
from typing import Iterable

import torch

import util.misc as misc
import util.lr_sched as lr_sched

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


def train_one_epoch(model: torch.nn.Module,
                    data_loader: Iterable,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    loss_scaler,
                    log_writer=None,
                    config=None):
    model.train()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = config['accum_iter']

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, samples in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, config)

        samples = samples.type(torch.FloatTensor)
        samples = samples.to(device, non_blocking=True)

        # modality_idx: this run's fixed modality id (config['modality_idx']), broadcast
        # to every sample in the batch. Set to None (skip the modality embedding) if the
        # config doesn't define it, so plain single-modality configs still work unchanged.
        modality_idx = None
        if config is not None and config.get('modality_idx') is not None:
            modality_idx = torch.full((samples.shape[0],), config['modality_idx'],
                                      dtype=torch.long, device=device)

        with torch.cuda.amp.autocast():
            results = model(samples, modality_idx=modality_idx)
        loss = results.get('loss')
        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)
        loss = loss / accum_iter
        loss_scaler(loss,
                    optimizer,
                    parameters=model.parameters(),
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        lr = optimizer.param_groups[0]['lr']
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((epoch + data_iter_step / len(data_loader)) * 1000)
            log_writer.add_scalar('pretrain_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('Averaged stats:', metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


class _CappedCycler:
    """Cycles `loader` indefinitely (reshuffling on each pass, since DataLoader
    re-shuffles on every fresh __iter__ when shuffle=True) but reports a fixed
    length `n`, so it can be used directly with MetricLogger.log_every (which
    calls len() on its iterable) even though the true underlying loader is
    shorter than `n`."""
    def __init__(self, loader, n):
        self.loader = loader
        self.n = n

    def __len__(self):
        return self.n

    def __iter__(self):
        count = 0
        while count < self.n:
            for batch in self.loader:
                if count >= self.n:
                    return
                yield batch
                count += 1


def train_one_epoch_joint(model: torch.nn.Module,
                          ecg_loader: Iterable,
                          pcg_loader: Iterable,
                          optimizer: torch.optim.Optimizer,
                          device: torch.device,
                          epoch: int,
                          loss_scaler,
                          log_writer=None,
                          config=None,
                          pcg_loss_weight: float = 1.0,
                          ecg_mask_ratio: float = 0.75,
                          pcg_mask_ratio: float = 0.75):
    """
    Balanced joint ECG+PCG pretraining for one epoch.

    Unlike training on a single concatenated dataset (which would let the
    larger ECG pool dominate gradients roughly in proportion to its size,
    e.g. ~17-22x more ECG samples than PCG in this project depending on how
    much extra public PCG data has been collected), this pairs one ECG
    batch with one PCG batch on every optimizer step.

    By default (config['steps_per_epoch'] unset or 0), the epoch length is
    defined by `ecg_loader` (the larger dataset) and `pcg_loader` is cycled
    to keep supplying batches for the whole epoch. This means each PCG
    sample gets seen roughly (ECG pool size / PCG pool size) times per
    epoch -- e.g. ~17-22x -- which over many epochs can mean PCG-specific
    parameters see far more *repetitions* of the same ~8-11K samples than
    ECG's ~188K samples do, even though per-step gradient contribution is
    balanced. Setting config['steps_per_epoch'] to a smaller fixed number
    decouples epoch length from the ECG dataset's raw size: both loaders
    are then cycled to exactly that many steps, giving direct control over
    the ECG:PCG repetition ratio and total wall-clock time per epoch,
    instead of forcing a full pass over all ECG data every epoch. Across
    many epochs, cycling still eventually covers the full ECG pool, just
    spread over more epochs rather than one full pass each time.

    `pcg_loss_weight` scales the PCG loss term relative to ECG before the
    combined backward pass -- use this (in addition to the balanced
    sampling above) if PCG reconstruction loss is systematically harder or
    easier than ECG's and you want to explicitly re-balance their
    contribution to the shared encoder's gradients. Start at 1.0 and only
    change it based on observed per-modality loss curves (see the
    per-modality logging below).

    `ecg_mask_ratio` / `pcg_mask_ratio` -- ECG's masked-patch reconstruction
    can draw on BOTH temporal context (nearby time patches, same lead) AND
    cross-lead context (same time position, other leads -- since all 12
    leads are correlated projections of the same cardiac event). PCG is
    single-channel, so a masked PCG patch can only be reconstructed from
    temporal context -- there is no cross-lead redundancy to fall back on.
    Masking PCG at the same aggressive ratio as ECG (commonly 0.75) removes
    a larger share of the *exploitable* information than it does for ECG,
    making the pretext task needlessly hard and the training signal
    noisier. Both default to 0.75 here for backward compatibility, but a
    lower `pcg_mask_ratio` (~0.4-0.5 is a reasonable starting point,
    consistent with typical 1D/audio-domain MAE literature where redundancy
    is lower than image/multi-lead settings) is recommended -- then tune
    based on the actual PCG reconstruction loss curve: if it plateaus high
    or stays noisy, lower the ratio further.
    """
    model.train()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = config['accum_iter']
    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    def _infinite(loader):
        while True:
            for batch in loader:
                yield batch

    steps_per_epoch = config.get('steps_per_epoch') if config else None
    n_steps = steps_per_epoch if steps_per_epoch else len(ecg_loader)

    ecg_iterable = ecg_loader if n_steps == len(ecg_loader) else _CappedCycler(ecg_loader, n_steps)
    pcg_iter = _infinite(pcg_loader)

    for data_iter_step, ecg_samples in enumerate(
            metric_logger.log_every(ecg_iterable, print_freq, header)):

        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / n_steps + epoch, config)

        ecg_samples = ecg_samples.type(torch.FloatTensor).to(device, non_blocking=True)
        pcg_samples = next(pcg_iter).type(torch.FloatTensor).to(device, non_blocking=True)

        ecg_modality_idx = torch.zeros(ecg_samples.shape[0], dtype=torch.long, device=device)
        pcg_modality_idx = torch.ones(pcg_samples.shape[0], dtype=torch.long, device=device)

        with torch.cuda.amp.autocast():
            ecg_results = model(ecg_samples, mask_ratio=ecg_mask_ratio, modality_idx=ecg_modality_idx)
            ecg_loss = ecg_results['loss']
        with torch.cuda.amp.autocast():
            pcg_results = model(pcg_samples, mask_ratio=pcg_mask_ratio, modality_idx=pcg_modality_idx)
            pcg_loss = pcg_results['loss']

        loss_value = ecg_loss.item()
        pcg_loss_value = pcg_loss.item()
        if not math.isfinite(loss_value) or not math.isfinite(pcg_loss_value):
            print(f"Loss is {loss_value} (ecg) / {pcg_loss_value} (pcg), stopping training")
            sys.exit(1)

        # both modalities contribute to the same optimizer step, ECG first then PCG --
        # mirrors the existing accum_iter gradient-accumulation pattern, just accumulating
        # across modalities instead of across repeated mini-batches of one modality
        loss_scaler(ecg_loss / accum_iter, optimizer, parameters=model.parameters(),
                   update_grad=False)
        loss_scaler(pcg_loss_weight * pcg_loss / accum_iter, optimizer, parameters=model.parameters(),
                   update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        metric_logger.update(ecg_loss=loss_value)
        metric_logger.update(pcg_loss=pcg_loss_value)
        lr = optimizer.param_groups[0]['lr']
        metric_logger.update(lr=lr)

        ecg_loss_reduce = misc.all_reduce_mean(loss_value)
        pcg_loss_reduce = misc.all_reduce_mean(pcg_loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((epoch + data_iter_step / n_steps) * 1000)
            log_writer.add_scalar('pretrain_loss/ecg', ecg_loss_reduce, epoch_1000x)
            log_writer.add_scalar('pretrain_loss/pcg', pcg_loss_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)
        if _WANDB_AVAILABLE and wandb.run is not None and (data_iter_step + 1) % accum_iter == 0:
            wandb.log({'pretrain_loss/ecg': ecg_loss_reduce,
                      'pretrain_loss/pcg': pcg_loss_reduce,
                      'lr': lr,
                      'epoch': epoch + data_iter_step / n_steps})

    metric_logger.synchronize_between_processes()
    print('Averaged stats:', metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}