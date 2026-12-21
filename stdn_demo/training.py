"""按验证集 MAE 选择权重，训练入口不接收测试集。"""

import time
import os

import numpy as np
import torch
from torch.nn.functional import l1_loss
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from .upstream import DYNAMIC_PARAMETERS


def preview_subset(dataset, limit):
    indices = np.linspace(0, len(dataset) - 1, min(limit, len(dataset)), dtype=int)
    return Subset(dataset, indices.tolist())


def _epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.network.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for index, (history, target, calendar) in enumerate(loader):
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model.forward(history, calendar)
            loss = l1_loss(prediction, target.to(prediction.device))
            if not loss.isfinite().item():
                raise FloatingPointError("训练或验证损失无效。")
            if training:
                loss.backward()
                if index == 0:
                    network = model.network.module if isinstance(model.network, DistributedDataParallel) else model.network
                    for name in DYNAMIC_PARAMETERS:
                        gradient = getattr(network, name).grad
                        if gradient is None or not gradient.isfinite().all():
                            raise FloatingPointError(f"动态图梯度无效 {name}")
                optimizer.step()
            total += loss.item() * len(history)
    return total / len(loader.dataset)


def fit(model, train, validation, settings, checkpoint, seed, log):
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world_size = torch.distributed.get_world_size() if distributed else 1
    batch_size = settings.getint("batch_size")
    sampler = DistributedSampler(train, num_replicas=world_size, rank=rank,
                                 shuffle=True, seed=seed, drop_last=False) if distributed else None
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=min(4, os.cpu_count() or 1),
                              pin_memory=torch.cuda.is_available(),
                              persistent_workers=(os.cpu_count() or 1) > 1,
                              generator=torch.Generator().manual_seed(seed) if sampler is None else None)
    val_loader = DataLoader(validation, batch_size=batch_size,
                            num_workers=min(4, os.cpu_count() or 1),
                            pin_memory=torch.cuda.is_available(),
                            persistent_workers=(os.cpu_count() or 1) > 1)
    if distributed:
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        model.network = DistributedDataParallel(model.network,
                                                device_ids=[local_rank],
                                                output_device=local_rank,
                                                broadcast_buffers=True,
                                                find_unused_parameters=False)
    optimizer = torch.optim.Adam(model.network.parameters(), lr=settings.getfloat("learning_rate"))
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=settings.getint("decay_epoch"), gamma=0.9)
    best, best_epoch = float("inf"), 0
    started = time.perf_counter()
    for epoch in range(1, settings.getint("epochs") + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_loss = _epoch(model, train_loader, optimizer)
        val_loss = _epoch(model, val_loader) if rank == 0 else float("inf")
        if distributed:
            value = torch.tensor([val_loss], device=next(model.network.parameters()).device)
            torch.distributed.broadcast(value, src=0)
            val_loss = value.item()
        schedule.step()
        if rank == 0:
            log(f"epoch {epoch:03d} train MAE {train_loss:.4f} val MAE {val_loss:.4f} "
                f"elapsed {time.perf_counter() - started:.1f}s")
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            if rank == 0:
                network = model.network.module if distributed else model.network
                torch.save({
                    "state_dict": {key: value.cpu() for key, value in network.state_dict().items()},
                    "mean": model.mean,
                    "std": model.std,
                    "positions": model.positions.cpu(),
                    "best_epoch": epoch,
                }, checkpoint)
        elif epoch - best_epoch >= settings.getint("patience"):
            break
    if distributed:
        torch.distributed.barrier()
        model.network = model.network.module
    return best_epoch, best
