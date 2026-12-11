"""Train or reproduce verification of the retained six-hour physical CfC."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .acquisition.physical_context import DENSE_FIELDS, FIELD_ROWS, case_fields
from .config import HISTORY_MINUTES, ModelConfig, TrainingConfig, _read_yaml_mapping
from .context_fields import PHYSICAL_FIELDS
from .data import ChannelStats, HRRRDataset, load_bundle, read_archive
from .dense_history import DenseValidationDataset, MINUTES as DENSE_MINUTES
from .model import MeteoCfC
from .objective import BalancedFieldLoss, read_validation_references, validation_gate
from .overlap import OverlappingHistoryDataset, OverlappingHistoryForecaster
from .solar import SolarForecaster, SolarHistoryDataset
from .training import _loader, _train_epoch, atomic_checkpoint, atomic_json, evaluate, load_forecaster, select_device
from .windows import BASE_ORIGIN, window_minutes


DEFAULT_CONFIG = Path("configs/hrrr_6h_physical_context.yaml")


def file_hash(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def archive_inputs(cfg):
    archive = read_archive(Path(cfg["data_root"]))
    audit = read_json(cfg["dataset_audit"])
    if archive.fingerprint != audit["archive_sha256"]:
        raise ValueError("The source archive must match the audited training normalization")
    return archive, ChannelStats(**audit["training_channel_stats"])


def checked_cohort(cfg, archive):
    cohort = read_json(cfg["cohort"])
    physical = Path(cfg["physical_root"])
    manifest = read_json(physical / "manifest.json")
    dense_manifest = Path(cfg["dense_validation_root"]) / "manifest.json"
    if (cohort["stage"] != "formal" or cohort["archive_sha256"] != archive.fingerprint
            or (archive.retained_cohort_sha256 and archive.retained_cohort_sha256 != file_hash(cfg["cohort"]))
            or manifest["archive_sha256"] != archive.fingerprint
            or cohort["physical_plan_sha256"] != file_hash(physical / ".pipeline/plan.json")
            or manifest["plan_sha256"] != cohort["physical_plan_sha256"]
            or cohort["dense_validation_sha256"] != file_hash(dense_manifest)
            or manifest["physical_fields"] != list(map(list, PHYSICAL_FIELDS))
            or manifest["extra_training_fields"] != list(map(list, DENSE_FIELDS))):
        raise ValueError("The recorded archives must match the retained physical CfC")
    for split, year_count in (("train", 13312), ("val", 2926)):
        cases = cohort[split]
        available = {sample.cycle for sample in archive.samples[split] if sample.origin == BASE_ORIGIN}
        if (len(set(cases)) != year_count or len(cases) != year_count or cases != manifest[split]
                or not set(cases).issubset(available)
                or any(cohort["records"][cycle] != manifest["bundles"][cycle] for cycle in cases)):
            raise ValueError(f"The {split} windows must match the audited cohort")
    return cohort


def audit_context(cfg, cohort):
    physical = Path(cfg["physical_root"])
    dense = Path(cfg["dense_validation_root"])
    dense_records = read_json(dense / "manifest.json")["bundles"]
    cases = [(split, cycle) for split in ("train", "val") for cycle in cohort[split]]

    def check(item):
        split, cycle = item
        file = physical / split / f"{cycle}.npy"
        record = cohort["records"][cycle]
        if record["split"] != split or file.stat().st_size != record["bytes"] or file_hash(file) != record["sha256"]:
            raise ValueError(f"Physical history checksum failed for {cycle}")
        array = np.load(file, mmap_mode="r", allow_pickle=False)
        if array.shape != (len(case_fields(split)), *FIELD_ROWS) or array.dtype != np.dtype("<f4"):
            raise ValueError(f"Invalid physical history layout for {cycle}")
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite physical history for {cycle}")
        if split == "val" and file_hash(dense / split / f"{cycle}.npy") != dense_records[cycle]["sha256"]:
            raise ValueError(f"Dense validation history checksum failed for {cycle}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(check, cases):
            pass
    print(f"Verified {len(cohort['train']):,} training histories and {len(cohort['val']):,} validation histories.")


class DenseTrainingDataset(HRRRDataset):
    def __init__(self, samples, stats, site):
        super().__init__(samples, stats)
        self.site = site

    def __getitem__(self, index):
        sample = self.samples[index]
        anchors, leads = window_minutes(sample.origin)
        bundle = load_bundle(sample, verify=False)
        incoming = np.load(self.site / "train" / f"{sample.cycle}.npy", mmap_mode="r", allow_pickle=False)
        positions = {minute: i for i, minute in enumerate(sample.minutes)}
        results = np.empty((25, *bundle.shape[1:]), dtype=np.float32)
        results[np.asarray(anchors) // 15] = bundle[[positions[minute] for minute in anchors]]
        results[np.asarray(DENSE_MINUTES) // 15] = incoming[len(PHYSICAL_FIELDS):].reshape(len(DENSE_MINUTES), *bundle.shape[1:])
        future = bundle[[positions[minute] for minute in leads]]
        return torch.from_numpy(self._normalize(results)), torch.from_numpy(self._normalize(future))


class ContextDataset(Dataset):
    def __init__(self, weather, site, split):
        self.weather = weather
        self.site = site
        self.split = split

    def __len__(self):
        return len(self.weather)

    def __getitem__(self, index):
        history, target = self.weather[index]
        cycle = self.weather.samples[index].cycle
        fields = np.load(self.site / self.split / f"{cycle}.npy", mmap_mode="r", allow_pickle=False)
        packed = torch.cat((history.flatten(0, 1), torch.from_numpy(fields[:len(PHYSICAL_FIELDS)].copy())), dim=0)
        return packed, target


class ContextForecaster(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = OverlappingHistoryForecaster(SolarForecaster(model))

    def forward(self, packed):
        weather, physical = packed[:, :-len(PHYSICAL_FIELDS)], packed[:, -len(PHYSICAL_FIELDS):]
        return self.model(weather.unflatten(1, (len(HISTORY_MINUTES), -1)), physical_context=physical)


def matched_dataset(cfg, cohort, archive, stats, split):
    local = Path(cfg["physical_root"])
    by_cycle = {row.cycle: row for row in archive.samples[split] if row.origin == BASE_ORIGIN}
    samples = tuple(by_cycle[cycle] for cycle in cohort[split])
    source = (DenseTrainingDataset(samples, stats, local) if split == "train"
              else DenseValidationDataset(samples, stats, Path(cfg["dense_validation_root"])))
    weather = SolarHistoryDataset(source, tuple(minute - BASE_ORIGIN for minute in HISTORY_MINUTES))
    weather = OverlappingHistoryDataset(weather, archive.samples[split], stats)
    return ContextDataset(weather, local, split)


def verified_checkpoint(cfg, checkpoint, archive, stats):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = ModelConfig(**cfg["model"])
    if (saved["archive_sha256"] != archive.fingerprint or ChannelStats(**saved["stats"]) != stats
            or ModelConfig.from_checkpoint(saved["model"]) != expected):
        raise ValueError("Checkpoint architecture, source archive and normalization must match the run")
    if checkpoint.resolve() == Path(cfg["checkpoint"]).resolve():
        receipt = read_json(checkpoint.with_name("completed.json"))
        if file_hash(checkpoint) != receipt["checkpoint_sha256"] or file_hash(cfg["cohort"]) != receipt["cohort_sha256"]:
            raise ValueError("The published checkpoint or cohort checksum changed")


def verify_checkpoint(cfg, archive, stats, cohort, settings, checkpoint, output):
    verified_checkpoint(cfg, checkpoint, archive, stats)
    device = select_device(settings)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    model = ContextForecaster(load_forecaster(checkpoint, device))
    dataset = matched_dataset(cfg, cohort, archive, stats, "val")
    score = evaluate(dataset, stats, replace(settings, amp=False), device, model)
    result = {"validation_year": 2024, "count": len(dataset), "archive_sha256": archive.fingerprint,
              "cohort_sha256": file_hash(cfg["cohort"]), "checkpoint_sha256": file_hash(checkpoint),
              "validation": score}
    if output is not None:
        if output.exists():
            raise ValueError("Choose a new verification output file")
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(output, result)
    print(json.dumps({name: values["wape_percent"] for name, values in score["channels"].items()}, ensure_ascii=False))


def train(cfg, archive, stats, cohort, settings, directory):
    model_config = ModelConfig(**cfg["model"])
    device = select_device(settings)
    torch.manual_seed(settings.seed)
    initial = Path(cfg["initialize_from"])
    parent = torch.load(initial, map_location="cpu", weights_only=True)
    parent_sizes = {**parent["model"], "physical_context_width": model_config.physical_context_width}
    if (parent["archive_sha256"] != archive.fingerprint or ChannelStats(**parent["stats"]) != stats
            or ModelConfig.from_checkpoint(parent_sizes) != model_config):
        raise ValueError("The architecture must match the physical CfC initialization")
    model = MeteoCfC(model_config, stats).to(device, memory_format=torch.channels_last)
    missing, unexpected = model.load_state_dict(parent["state_dict"], strict=False)
    if unexpected or missing != [name for name in model.state_dict() if name.startswith("boundary_storm.")]:
        raise ValueError("Initialization may omit only the boundary-layer and storm conditioning weights")

    wrapped = ContextForecaster(model)
    training = matched_dataset(cfg, cohort, archive, stats, "train")
    validation = matched_dataset(cfg, cohort, archive, stats, "val")
    optimizer = torch.optim.AdamW([{"params": [params for name, params in model.named_parameters()
                                                if not name.startswith("boundary_storm.")]},
                                   {"params": list(model.boundary_storm.parameters()),
                                    "lr": settings.learning_rate * cfg["new_layer_lr_multiplier"]}],
                                  lr=settings.learning_rate, weight_decay=settings.weight_decay, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2,
                                                           min_lr=settings.min_learning_rate)
    objective = BalancedFieldLoss(stats, **cfg["objective"]).to(device)
    references = read_validation_references(Path(cfg["validation_references"]),
                                             Path(cfg["dataset_audit"]).parent, archive.fingerprint)
    recipe = {"model": asdict(model_config), "training": asdict(settings), "objective": cfg["objective"],
              "validation_gate": cfg["validation_gate"], "cohort_sha256": file_hash(cfg["cohort"]),
              "initialization_sha256": file_hash(initial), "archive_sha256": archive.fingerprint,
              "new_layer_lr_multiplier": cfg["new_layer_lr_multiplier"]}
    recipe["training"].pop("device")
    path = directory / "config.json"
    if not path.exists() and any(file.name != "runner.lock" for file in directory.iterdir()):
        raise ValueError("Choose an empty directory for a new training run")
    if path.exists() and read_json(path) != recipe:
        raise ValueError("Resume the run with its original configuration")
    atomic_json(path, recipe)
    latest = directory / "latest.pt"
    epochs, best, best_state = [], None, None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("The saved training state belongs to a different run")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epochs, best, best_state = state["epochs"], state["best"], state["best_state"]
    for epoch in range(len(epochs) + 1, settings.epochs + 1):
        if best and epoch - best["epoch"] > settings.patience:
            break
        start = monotonic()
        loader = _loader(training, settings.batch_size, device, workers=settings.loader_workers,
                         shuffle_seed=settings.seed + epoch)
        loss = _train_epoch(wrapped, loader, optimizer, objective, settings, device)
        score = evaluate(validation, stats, settings, device, wrapped)
        gate = validation_gate(score, references, cfg["validation_gate"])
        scheduler.step(gate["selection_score"])
        row = {"epoch": epoch, "training_loss": loss, "validation": score, "comparison": gate,
               "seconds": monotonic() - start}
        epochs.append(row)
        if best is None or (not gate["passed"], gate["selection_score"]) < (
                not best["comparison"]["passed"], best["comparison"]["selection_score"]):
            best = row
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        atomic_checkpoint(latest, {"recipe": recipe, "weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "scheduler": scheduler.state_dict(), "epochs": epochs, "best": best, "best_state": best_state})
        print(f"Epoch {epoch}/{settings.epochs} | {row['seconds']:.0f}s | WAPE {gate['wape_percent']}", flush=True)
    atomic_checkpoint(directory / "best.pt", {"state_dict": best_state, "model": asdict(model_config),
                      "stats": asdict(stats), "archive_sha256": archive.fingerprint, "best_epoch": best["epoch"],
                      "validation": best["validation"]})
    atomic_json(directory / "learning_curve.json", {"epochs": epochs, "best": best,
                                                     "parameters": sum(p.numel() for p in model.parameters())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "verify", "train"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "train" and args.output is None:
        parser.error("Training requires a run directory specified by --output")
    if args.mode != "verify" and args.checkpoint is not None:
        parser.error("--checkpoint is used only for verification")
    cfg = _read_yaml_mapping(args.config)
    settings = TrainingConfig(**cfg["training"])
    if args.device:
        settings = replace(settings, device=args.device)
    archive, stats = archive_inputs(cfg)
    cohort = checked_cohort(cfg, archive)
    if args.mode == "audit":
        audit_context(cfg, cohort)
    elif args.mode == "verify":
        checkpoint = args.checkpoint or Path(cfg["checkpoint"])
        verify_checkpoint(cfg, archive, stats, cohort, settings, checkpoint, args.output)
    else:
        published = Path(cfg["checkpoint"]).parent.parent.resolve()
        destination = args.output.resolve()
        if destination == published or published in destination.parents:
            parser.error("Use a separate directory for retraining")
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / "runner.lock").open("a") as lock:
            flock(lock, LOCK_EX | LOCK_NB)
            train(cfg, archive, stats, cohort, settings, destination)


if __name__ == "__main__":
    main()
