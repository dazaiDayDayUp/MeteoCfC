"""Shared training and checkpoint I/O for the physical CfC."""

from collections.abc import Callable
from pathlib import Path
import json

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from .config import ModelConfig, TrainingConfig
from .data import ChannelStats
from .model import MeteoCfC
from .verification import ResearchMetrics


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def select_device(config: TrainingConfig) -> torch.device:
    torch.set_num_threads(config.cpu_threads)
    if config.device != "auto":
        selected = torch.device(config.device)
    elif torch.cuda.is_available():
        available = [torch.cuda.mem_get_info(index)[0] for index in range(torch.cuda.device_count())]
        index = max(range(len(available)), key=available.__getitem__)
        selected = torch.device(f"cuda:{index}" if available[index] >= 4 * 2**30 else "cpu")
    else:
        selected = torch.device("cpu")
    if selected.type == "cuda":
        torch.cuda.set_device(selected)
        torch.set_float32_matmul_precision("high")
    return selected


def _loader(
    dataset: Dataset, batch_size: int, device: torch.device, *, shuffle_seed: int | None = None,
    workers: int = 0,
) -> DataLoader:
    generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=generator is not None,
        generator=generator, pin_memory=device.type == "cuda", num_workers=workers,
    )


def _move(batch: tuple[Tensor, Tensor], device: torch.device) -> tuple[Tensor, Tensor]:
    history, target = batch
    return history.to(device, non_blocking=True), target.to(device, non_blocking=True)


def _amp_enabled(device: torch.device, use_amp: bool) -> bool:
    return use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()


def _train_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    config: TrainingConfig, device: torch.device,
) -> float:
    model.train()
    total = torch.zeros((), device=device)
    samples = 0
    amp = _amp_enabled(device, config.amp)
    for batch in loader:
        history, future = _move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss = loss_fn(model(history), future)
        loss.backward()
        if config.gradient_clip:
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        count = history.shape[0]
        total += loss.detach() * count
        samples += count
    average = float(total.cpu()) / samples
    if not np.isfinite(average):
        raise ValueError("Non-finite training loss")
    return average


@torch.inference_mode()
def evaluate(dataset, stats, settings, device, model):
    metrics = ResearchMetrics(stats)
    model.eval()
    for batch in _loader(dataset, settings.batch_size, device, workers=settings.loader_workers):
        history, target = _move(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=_amp_enabled(device, settings.amp)):
            forecast = model(history)
        metrics.update(forecast, target)
    return metrics.result()


def load_forecaster(checkpoint: Path, device: torch.device) -> MeteoCfC:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig.from_checkpoint(saved["model"])
    model = MeteoCfC(config, ChannelStats(**saved["stats"]))
    model.load_state_dict(saved["state_dict"])
    return model.to(device, memory_format=torch.channels_last).eval()
