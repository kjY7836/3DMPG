"""
Mask-only pretraining script.

This file is intentionally independent from train_unified.py. It keeps the
shared data/model utilities, but the training logic only runs the mask task.

Default mask behavior for this script:
- mask 50% of atoms per molecule
- replace selected atom types with the MASK token
- keep the original 3D coordinates unchanged for masked atoms
"""
import argparse
import csv
import os
import random
from itertools import islice

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with 'pip install wandb' to enable logging.")

from data.lmdb_dataset import LMDBDataset
from models.unified_model import UnifiedPretrainingModel, compute_mask_loss
from utils.molecular_utils import (
    ATOM_TYPE_DICT,
    NUM_ATOM_TYPES,
    center_coordinates,
    ensure_3d_coords,
)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encoder_checkpoint_path(full_checkpoint_path: str) -> str:
    root, ext = os.path.splitext(full_checkpoint_path)
    return f"{root}_encoder{ext}"


def save_encoder_only_checkpoint(actual_model: nn.Module, full_checkpoint_path: str) -> str:
    encoder_state_dict = {
        f"encoder.{key}": value for key, value in actual_model.encoder.state_dict().items()
    }
    encoder_path = encoder_checkpoint_path(full_checkpoint_path)
    torch.save(encoder_state_dict, encoder_path)
    return encoder_path


def setup_distributed(args):
    args.distributed = bool(getattr(args, "distributed", False))
    if not args.distributed:
        args.rank = 0
        args.world_size = 1
        args.local_rank = 0
        return

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
    else:
        args.rank = 0
        args.world_size = 1
    args.local_rank = int(os.environ.get("LOCAL_RANK", 0))

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend="nccl", rank=args.rank, world_size=args.world_size)


def infer_checkpoint_type(checkpoint_path: str, resume_info: dict) -> str:
    ckpt_type = resume_info.get("checkpoint_type")
    if ckpt_type in {"step", "epoch"}:
        return ckpt_type
    filename = os.path.basename(checkpoint_path)
    return "epoch" if filename.startswith("epoch_") else "step"


class SkippingSampler(Sampler):
    """Wrap a sampler and skip the first N sample indices without loading data."""

    def __init__(self, base_sampler, skip_samples: int):
        self.base_sampler = base_sampler
        self.skip_samples = max(0, int(skip_samples))

    def __iter__(self):
        yield from islice(iter(self.base_sampler), self.skip_samples, None)

    def __len__(self):
        try:
            return max(0, len(self.base_sampler) - self.skip_samples)
        except TypeError:
            return 0


def atoms_to_indices(atoms_raw):
    if isinstance(atoms_raw, np.ndarray):
        if atoms_raw.dtype in (np.int32, np.int64):
            atoms = atoms_raw.astype(np.int32, copy=False)
            bad = (atoms < 0) | (atoms >= NUM_ATOM_TYPES)
            if bad.any():
                atoms = np.where(bad, ATOM_TYPE_DICT["OTHER"], atoms)
            return atoms
        return np.array(
            [ATOM_TYPE_DICT.get(str(atom), ATOM_TYPE_DICT["OTHER"]) for atom in atoms_raw],
            dtype=np.int32,
        )

    if isinstance(atoms_raw, (list, tuple)):
        if len(atoms_raw) == 0:
            return None
        if isinstance(atoms_raw[0], str):
            return np.array(
                [ATOM_TYPE_DICT.get(atom, ATOM_TYPE_DICT["OTHER"]) for atom in atoms_raw],
                dtype=np.int32,
            )
        atoms = np.array(atoms_raw, dtype=np.int32)
        bad = (atoms < 0) | (atoms >= NUM_ATOM_TYPES)
        if bad.any():
            atoms = np.where(bad, ATOM_TYPE_DICT["OTHER"], atoms)
        return atoms

    return None


def normalize_coordinate_list(coords_list, expected_atoms: int):
    if not isinstance(coords_list, (list, tuple)) or len(coords_list) == 0:
        return []

    coords_norm = []
    for coords in coords_list:
        arr = ensure_3d_coords(coords)
        if arr is None:
            continue
        if arr.ndim == 2 and arr.shape == (expected_atoms, 3) and np.isfinite(arr).all():
            coords_norm.append(arr.astype(np.float32, copy=False))
    return coords_norm


def process_raw_sample(raw):
    atoms = atoms_to_indices(raw.get("atoms"))
    if atoms is None or len(atoms) == 0:
        return None
    coords_norm = normalize_coordinate_list(raw.get("coordinates"), len(atoms))
    if len(coords_norm) == 0:
        return None
    return {"atoms": atoms, "coordinates": coords_norm}


def load_lmdb_into_memory(lmdb_path: str, max_samples=None, sample_ratio=1.0, seed=42):
    lmdb_dataset = LMDBDataset(lmdb_path, max_samples=max_samples)
    n = len(lmdb_dataset)
    if sample_ratio >= 1.0:
        chosen_indices = np.arange(n, dtype=np.int64)
    else:
        rng = np.random.RandomState(seed)
        k = max(1, int(n * sample_ratio))
        chosen_indices = np.sort(rng.choice(n, size=k, replace=False))

    out = []
    for idx in tqdm(chosen_indices, desc="Loading LMDB"):
        sample = process_raw_sample(lmdb_dataset[int(idx)])
        if sample is not None:
            out.append(sample)
    lmdb_dataset.close()
    print(f"Loaded {len(out)} molecules")
    return out


class LazyMaskLMDBDataset(Dataset):
    """Lazy LMDB dataset that returns PyG Data(x, pos) for mask-only training."""

    def __init__(
        self,
        lmdb_path,
        max_samples=None,
        deterministic=False,
        seed=42,
        center_coords=False,
    ):
        self.lmdb_path = lmdb_path
        self.max_samples = max_samples
        self.lmdb = LMDBDataset(self.lmdb_path, max_samples=self.max_samples)
        self._dataset_len = len(self.lmdb)
        self.deterministic = deterministic
        self.seed = seed
        self.center_coords = center_coords

    def _get_lmdb(self):
        if self.lmdb is None:
            self.lmdb = LMDBDataset(self.lmdb_path, max_samples=self.max_samples)
        return self.lmdb

    def __len__(self):
        return self._dataset_len

    def __getitem__(self, idx):
        raw = self._get_lmdb()[idx]
        atoms = atoms_to_indices(raw.get("atoms", []))
        coords_list = raw.get("coordinates", [])
        if atoms is None or len(atoms) == 0 or len(coords_list) == 0:
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))

        coords_idx = 0 if self.deterministic else torch.randint(0, len(coords_list), (1,)).item()
        coords = ensure_3d_coords(coords_list[coords_idx])
        if coords is None or coords.shape != (len(atoms), 3) or not np.isfinite(coords).all():
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))
        if self.center_coords:
            coords = center_coordinates(coords)
            if not np.isfinite(coords).all():
                return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))

        return Data(
            x=torch.tensor(atoms, dtype=torch.long),
            pos=torch.tensor(coords, dtype=torch.float32),
        )


class SimpleMaskDataset(Dataset):
    """In-memory dataset that returns PyG Data(x, pos)."""

    def __init__(self, data_list, deterministic=False, center_coords=False):
        self.data_list = data_list
        self.deterministic = deterministic
        self.center_coords = center_coords

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        sample = self.data_list[idx]
        atoms = sample["atoms"]
        coords_list = sample["coordinates"]
        if len(coords_list) == 0:
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))

        coords = coords_list[0] if self.deterministic else coords_list[torch.randint(0, len(coords_list), (1,)).item()]
        coords = np.asarray(coords, dtype=np.float32)
        if self.center_coords:
            coords = center_coordinates(coords)
        if coords.shape != (len(atoms), 3) or not np.isfinite(coords).all():
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))

        return Data(
            x=torch.tensor(atoms, dtype=torch.long),
            pos=torch.tensor(coords, dtype=torch.float32),
        )


def make_dummy_data() -> Data:
    return Data(
        x=torch.tensor([ATOM_TYPE_DICT["C"]], dtype=torch.long),
        pos=torch.zeros((1, 3), dtype=torch.float32),
    )


def invalid_batch(data) -> bool:
    if data is None or not hasattr(data, "x") or not hasattr(data, "pos"):
        return True
    if data.x.numel() == 0 or data.pos.numel() == 0:
        return True
    if data.pos.abs().sum().item() < 1e-12:
        return True
    if not bool(torch.isfinite(data.pos).all().item()):
        return True
    return False


def save_loss_to_csv(loss_log_file, epoch, step, mask_loss, token_loss, coord_loss, pair_loss, lr):
    file_exists = os.path.exists(loss_log_file)
    with open(loss_log_file, "a", newline="") as handle:
        writer = csv.writer(handle)
        if not file_exists:
            writer.writerow(
                [
                    "epoch",
                    "step",
                    "mask_loss",
                    "token_loss",
                    "coord_loss",
                    "pair_loss",
                    "learning_rate",
                ]
            )
        writer.writerow(
            [
                epoch,
                step,
                f"{mask_loss:.6f}",
                f"{token_loss:.6f}",
                f"{coord_loss:.6f}",
                f"{pair_loss:.6f}",
                f"{lr:.8f}",
            ]
        )


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, scaler=None, device=None):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    model_to_load = model.module if isinstance(model, DDP) else model
    model_state = model_to_load.state_dict()

    if all(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {key[len("module.") :]: value for key, value in state_dict.items()}

    for key in list(state_dict.keys()):
        if key in model_state and model_state[key].shape != state_dict[key].shape:
            print(
                f"[Info] Skipping shape-mismatched key {key}: "
                f"checkpoint {tuple(state_dict[key].shape)} -> model {tuple(model_state[key].shape)}"
            )
            del state_dict[key]

    missing, unexpected = model_to_load.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[Info] Missing keys initialized from current model: {missing}")
    if unexpected:
        print(f"[Info] Unexpected checkpoint keys ignored: {unexpected}")

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            print("  - Optimizer state loaded")
        except Exception as exc:
            print(f"  - Warning: failed to load optimizer state: {exc}")
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        try:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print("  - Scheduler state loaded")
        except Exception as exc:
            print(f"  - Warning: failed to load scheduler state: {exc}")
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        try:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
            print("  - Scaler state loaded")
        except Exception as exc:
            print(f"  - Warning: failed to load scaler state: {exc}")

    resume_info = {
        "step": int(checkpoint.get("step", checkpoint.get("global_step", 0))),
        "epoch": int(checkpoint.get("epoch", checkpoint.get("start_epoch", 0))),
        "checkpoint_type": checkpoint.get("checkpoint_type"),
        "best_loss": float(checkpoint.get("best_loss", checkpoint.get("val_loss", float("inf")))),
        "val_loss": float(checkpoint.get("val_loss", float("inf"))),
    }
    print("Checkpoint loaded successfully!")
    print(f"  - Step: {resume_info['step']}")
    print(f"  - Epoch: {resume_info['epoch']}")
    print(f"  - Best loss: {resume_info['best_loss']:.4f}")
    return resume_info


def validate_epoch(
    model,
    valid_loader,
    device,
    token_loss_weight=1.0,
    coord_loss_weight=5.0,
    pair_loss_weight=0.5,
    use_amp=False,
    rank=0,
    distributed=False,
    step=0,
    log_wandb=False,
):
    model.eval()
    sums = torch.zeros(4, device=device)
    count = torch.zeros(1, device=device)

    with torch.no_grad():
        for data in tqdm(valid_loader, desc="Validation", disable=rank != 0):
            is_dummy = invalid_batch(data)
            if is_dummy:
                data = make_dummy_data()
            data = data.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(data, task="mask")
                loss, token_loss, coord_loss, pair_loss = compute_mask_loss(
                    outputs,
                    token_weight=token_loss_weight,
                    coord_weight=coord_loss_weight,
                    pair_weight=pair_loss_weight,
                )

            if not is_dummy and bool(torch.isfinite(loss).item()):
                sums += torch.tensor(
                    [
                        float(loss.item()),
                        float(token_loss.item()),
                        float(coord_loss.item()),
                        float(pair_loss.item()),
                    ],
                    device=device,
                )
                count += 1

    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)

    denom = max(float(count.item()), 1.0)
    avg_loss, avg_token, avg_coord, avg_pair = (sums / denom).tolist()

    if rank == 0:
        print(
            f"\n[Step {step}] Validation Mask Loss: {avg_loss:.4f} "
            f"(token={avg_token:.4f}, coord={avg_coord:.4f}, pair={avg_pair:.4f})"
        )
    if log_wandb and WANDB_AVAILABLE and rank == 0:
        wandb.log(
            {
                "val/mask_loss": avg_loss,
                "val/token_loss": avg_token,
                "val/coord_loss": avg_coord,
                "val/pair_loss": avg_pair,
            },
            step=step,
        )

    return avg_loss


def train_epoch(
    model,
    train_loader,
    optimizer,
    device,
    scheduler=None,
    scaler=None,
    use_amp=False,
    token_loss_weight=1.0,
    coord_loss_weight=5.0,
    pair_loss_weight=0.5,
    global_step=0,
    resume_step=0,
    epoch=0,
    rank=0,
    train_print_interval=200,
    loss_log_interval=5000,
    loss_log_file=None,
    valid_loader=None,
    val_interval_steps=6000,
    best_loss=float("inf"),
    save_dir=None,
    log_wandb=False,
    wandb_log_interval=200,
    distributed=False,
):
    model.train()
    step = int(global_step)
    total_mask = torch.zeros((), device=device)
    n_mask = 0
    recent_losses = []
    recent_token = []
    recent_coord = []
    recent_pair = []
    consecutive_nonfinite_grad = 0

    def summarize_nonfinite_grads(limit=8):
        bad = []
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            has_nan = bool(torch.isnan(param.grad).any().item())
            has_inf = bool(torch.isinf(param.grad).any().item())
            if has_nan or has_inf:
                bad.append(f"{name}({'NaN' if has_nan else ''}{'+Inf' if has_inf else ''})")
                if len(bad) >= limit:
                    break
        return ", ".join(bad)

    def zero_nonfinite_gradients():
        for param in model.parameters():
            if param.grad is not None:
                param.grad.zero_()

    for data in tqdm(train_loader, desc="Training", disable=rank != 0):
        if step < resume_step:
            step += 1
            if step % 1000 == 0 and rank == 0:
                print(f"[Resume] Skipping batch... current step {step} / target {resume_step}")
            continue
        elif resume_step > 0 and step == resume_step and rank == 0:
            print(f"[Resume] Reached resume point at step {step}, starting normal training")

        is_dummy = invalid_batch(data)
        if is_dummy:
            if distributed:
                data = make_dummy_data()
            else:
                step += 1
                continue

        data = data.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(data, task="mask")
            loss, token_loss, coord_loss, pair_loss = compute_mask_loss(
                outputs,
                token_weight=token_loss_weight,
                coord_weight=coord_loss_weight,
                pair_weight=pair_loss_weight,
            )

        if is_dummy or not bool(torch.isfinite(loss).item()):
            if rank == 0 and not is_dummy:
                print(f"[Warning] Step {step}: non-finite loss. Using zero loss for DDP sync.")
            loss = sum(
                param.sum() * 0.0
                for param in model.parameters()
                if param.requires_grad
            )

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        if not bool(torch.isfinite(grad_norm).item()):
            consecutive_nonfinite_grad += 1
            if rank == 0 and (consecutive_nonfinite_grad <= 5 or consecutive_nonfinite_grad % 20 == 0):
                print(
                    f"[Warning] Step {step}: non-finite gradient norm. "
                    f"First bad grads: {summarize_nonfinite_grads()}"
                )
            zero_nonfinite_gradients()
            if use_amp and scaler is not None:
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            continue

        if use_amp and scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        consecutive_nonfinite_grad = 0

        if scheduler is not None:
            scheduler.step()

        if not is_dummy:
            total_mask += loss.detach()
            n_mask += 1
            recent_losses.append(float(loss.detach().item()))
            recent_token.append(float(token_loss.detach().item()))
            recent_coord.append(float(coord_loss.detach().item()))
            recent_pair.append(float(pair_loss.detach().item()))
            if len(recent_losses) > 1000:
                recent_losses.pop(0)
                recent_token.pop(0)
                recent_coord.pop(0)
                recent_pair.pop(0)

        if rank == 0 and step % train_print_interval == 0:
            print(
                f"[Step {step}] Train Mask Loss: {float(loss.detach().item()):.4f} "
                f"(token={float(token_loss.detach().item()):.4f}, "
                f"coord={float(coord_loss.detach().item()):.4f}, "
                f"pair={float(pair_loss.detach().item()):.4f}), "
                f"LR={optimizer.param_groups[0]['lr']:.3e}"
            )

        if log_wandb and WANDB_AVAILABLE and rank == 0 and step % wandb_log_interval == 0:
            wandb.log(
                {
                    "train/mask_loss": float(loss.detach().item()),
                    "train/token_loss": float(token_loss.detach().item()),
                    "train/coord_loss": float(coord_loss.detach().item()),
                    "train/pair_loss": float(pair_loss.detach().item()),
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                },
                step=step,
            )

        step += 1

        if loss_log_file is not None and rank == 0 and step % loss_log_interval == 0 and recent_losses:
            save_loss_to_csv(
                loss_log_file=loss_log_file,
                epoch=epoch,
                step=step,
                mask_loss=float(np.mean(recent_losses)),
                token_loss=float(np.mean(recent_token)),
                coord_loss=float(np.mean(recent_coord)),
                pair_loss=float(np.mean(recent_pair)),
                lr=optimizer.param_groups[0]["lr"],
            )

        if valid_loader is not None and step % val_interval_steps == 0:
            actual_model = model.module if isinstance(model, DDP) else model
            val_loss = validate_epoch(
                actual_model,
                valid_loader,
                device,
                token_loss_weight=token_loss_weight,
                coord_loss_weight=coord_loss_weight,
                pair_loss_weight=pair_loss_weight,
                use_amp=use_amp,
                rank=rank,
                distributed=distributed,
                step=step,
                log_wandb=log_wandb,
            )
            if rank == 0:
                is_best = val_loss < best_loss
                if is_best:
                    best_loss = val_loss
                if save_dir is not None:
                    save_step_checkpoint(
                        actual_model,
                        optimizer,
                        scheduler,
                        scaler,
                        save_dir,
                        step,
                        epoch,
                        val_loss,
                        best_loss,
                        is_best,
                    )

    avg_mask = total_mask.item() / max(n_mask, 1)
    return avg_mask, step, best_loss


def save_step_checkpoint(
    actual_model,
    optimizer,
    scheduler,
    scaler,
    save_dir,
    step,
    epoch,
    val_loss,
    best_loss,
    is_best,
):
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"step_{step}.pt")
    payload = {
        "step": step,
        "epoch": epoch,
        "checkpoint_type": "step",
        "model_state_dict": actual_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "val_loss": val_loss,
        "best_loss": best_loss,
        "best": is_best,
        "task_mode": "mask",
    }
    torch.save(payload, ckpt_path)
    encoder_path = save_encoder_only_checkpoint(actual_model, ckpt_path)
    print(f"Step checkpoint saved: full={ckpt_path}, encoder={encoder_path}")

    if is_best:
        best_path = os.path.join(save_dir, "best_mask_model_step.pt")
        torch.save(payload, best_path)
        best_encoder_path = save_encoder_only_checkpoint(actual_model, best_path)
        print(f"Best checkpoint saved: full={best_path}, encoder={best_encoder_path}")


def build_dataloaders(args):
    if args.use_lazy_loading:
        train_dataset = LazyMaskLMDBDataset(
            args.train_lmdb,
            max_samples=args.max_train_samples,
            deterministic=False,
            seed=args.seed,
            center_coords=args.center_coords,
        )
    else:
        train_data = load_lmdb_into_memory(
            args.train_lmdb,
            max_samples=args.max_train_samples,
            sample_ratio=args.sample_ratio,
            seed=args.seed,
        )
        train_dataset = SimpleMaskDataset(train_data, deterministic=False, center_coords=args.center_coords)

    train_sampler = None
    if args.distributed:
        from torch.utils.data.distributed import DistributedSampler

        train_sampler = DistributedSampler(train_dataset, shuffle=True)

    def worker_init_fn(worker_id):
        worker_seed = args.seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    if args.num_workers > 0:
        prefetch_factor = args.prefetch_factor
        if prefetch_factor is None:
            prefetch_factor = 4 if args.use_lazy_loading else 2
    else:
        prefetch_factor = None

    if args.persistent_workers is None:
        persistent_workers = args.num_workers > 0
    else:
        persistent_workers = bool(args.persistent_workers) and args.num_workers > 0

    def make_train_loader(sampler=None, shuffle=None):
        if shuffle is None:
            shuffle = sampler is None
        return DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory if args.pin_memory else (torch.cuda.is_available() and args.num_workers > 0),
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
            sampler=sampler,
            worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        )

    train_loader = make_train_loader(sampler=train_sampler, shuffle=(train_sampler is None))

    valid_loader = None
    if args.valid_lmdb and os.path.exists(args.valid_lmdb):
        if args.use_lazy_loading:
            valid_dataset = LazyMaskLMDBDataset(
                args.valid_lmdb,
                max_samples=args.max_valid_samples,
                deterministic=True,
                seed=args.seed,
                center_coords=args.center_coords,
            )
        else:
            valid_data = load_lmdb_into_memory(
                args.valid_lmdb,
                max_samples=args.max_valid_samples,
                sample_ratio=1.0,
                seed=args.seed,
            )
            valid_dataset = SimpleMaskDataset(valid_data, deterministic=True, center_coords=args.center_coords)

        valid_sampler = None
        if args.distributed:
            from torch.utils.data.distributed import DistributedSampler

            valid_sampler = DistributedSampler(valid_dataset, shuffle=False)

        valid_num_workers = min(args.num_workers, 2)
        valid_prefetch_factor = prefetch_factor if valid_num_workers > 0 else None
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=valid_num_workers,
            pin_memory=args.pin_memory,
            persistent_workers=valid_num_workers > 0,
            prefetch_factor=valid_prefetch_factor,
            sampler=valid_sampler,
            worker_init_fn=worker_init_fn if valid_num_workers > 0 else None,
        )
        if args.rank == 0:
            print(f"Validation dataset size: {len(valid_dataset)}")
    elif args.rank == 0:
        print("No validation dataset provided or file not found")

    if args.rank == 0:
        print(
            f"Training dataset size: {len(train_dataset)}, "
            f"num_workers={args.num_workers}, persistent_workers={persistent_workers}, "
            f"prefetch_factor={prefetch_factor}"
        )

    return train_loader, valid_loader, train_sampler, make_train_loader


def create_model(args, device):
    model = UnifiedPretrainingModel(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        r_cut=args.r_cut,
        rbf_kernels=args.rbf_kernels,
        rbf_start=args.rbf_start,
        rbf_std_width=args.rbf_std_width,
        dropout=args.dropout,
        use_gradient_checkpointing=args.gradient_checkpointing,
        use_lse=args.use_lse,
        lse_num_anchors=args.lse_num_anchors,
        lse_top_c=args.lse_top_c,
        lse_rbf_kernels=args.lse_rbf_kernels,
        lse_atom_emb_dim=args.lse_atom_emb_dim,
        lse_gate_init=args.lse_gate_init,
        lse_edge_chunk_size=args.lse_edge_chunk_size,
        mask_prob=args.mask_prob,
        noise_scale=args.noise_scale,
        min_fragment_ratio=args.min_fragment_ratio,
        max_fragment_ratio=args.max_fragment_ratio,
        leave_unmasked_prob=args.leave_unmasked_prob,
        random_token_prob=args.random_token_prob,
        num_pair_bins=args.num_pair_bins,
    ).to(device)
    return model


def main():
    parser = argparse.ArgumentParser("Mask-only pretraining")
    parser.add_argument("--train_lmdb", type=str, default="../pretraining_dataset/ligands/train.lmdb")
    parser.add_argument("--valid_lmdb", type=str, default="../pretraining_dataset/ligands/valid.lmdb")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_ratio", type=float, default=1.0)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_valid_samples", type=int, default=None)

    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--r_cut", type=float, default=6.0)
    parser.add_argument("--rbf_kernels", type=int, default=96)
    parser.add_argument("--rbf_start", type=float, default=0.0)
    parser.add_argument("--rbf_std_width", type=float, default=1.5)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--gradient_checkpointing", action="store_true")

    parser.add_argument("--use_lse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lse_num_anchors", type=int, default=2)
    parser.add_argument("--lse_top_c", type=int, default=12)
    parser.add_argument("--lse_rbf_kernels", type=int, default=32)
    parser.add_argument("--lse_atom_emb_dim", type=int, default=32)
    parser.add_argument("--lse_gate_init", type=float, default=-6.0)
    parser.add_argument("--lse_edge_chunk_size", type=int, default=2048)

    parser.add_argument(
        "--mask_prob",
        type=float,
        default=0.5,
        help="Fraction of atoms selected for token masking per molecule.",
    )
    parser.add_argument(
        "--noise_scale",
        type=float,
        default=0.0,
        help="Coordinate noise for selected atoms. Default 0.0 keeps 3D coordinates unchanged.",
    )
    parser.add_argument(
        "--leave_unmasked_prob",
        type=float,
        default=0.0,
        help="Among selected atoms, fraction that keeps original token. Default 0.0 masks every selected atom token.",
    )
    parser.add_argument(
        "--random_token_prob",
        type=float,
        default=0.0,
        help="Among selected atoms, fraction replaced by a random token. Default 0.0 uses only MASK token.",
    )
    parser.add_argument("--min_fragment_ratio", type=float, default=0.3)
    parser.add_argument("--max_fragment_ratio", type=float, default=0.7)
    parser.add_argument("--num_pair_bins", type=int, default=16)

    parser.add_argument("--token_loss_weight", type=float, default=1.0)
    parser.add_argument("--coord_loss_weight", type=float, default=5.0)
    parser.add_argument("--pair_loss_weight", type=float, default=0.5)

    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--save_dir", type=str, default="./checkpoints_mask")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--use_lazy_loading", action="store_true")
    parser.add_argument("--prefetch_factor", type=int, default=None)
    parser.add_argument(
        "--center_coords",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Center coordinates before training. Default false preserves raw LMDB 3D coordinates.",
    )
    parser.add_argument("--warmup_steps", type=int, default=None)

    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="cutmol_mask_pretraining")
    parser.add_argument("--wandb_name", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_log_interval", type=int, default=200)
    parser.add_argument("--train_print_interval", type=int, default=200)
    parser.add_argument("--loss_log_interval", type=int, default=5000)
    parser.add_argument("--loss_log_file", type=str, default="mask_training_losses.csv")
    parser.add_argument("--val_interval_steps", type=int, default=6000)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--resume_skip_mode",
        type=str,
        default="fast",
        choices=["fast", "slow"],
        help="fast skips sampler indices without LMDB reads when resuming from a step checkpoint.",
    )

    args = parser.parse_args()
    if not 0.0 <= args.mask_prob <= 1.0:
        parser.error("--mask_prob must be in [0, 1]")
    if args.noise_scale != 0.0:
        print(
            "Warning: --noise_scale is nonzero, so selected atom coordinates will be perturbed "
            "inside the model forward."
        )
    if args.random_token_prob + args.leave_unmasked_prob > 1.0:
        parser.error("--random_token_prob + --leave_unmasked_prob must be <= 1")
    if args.train_print_interval <= 0:
        parser.error("--train_print_interval must be positive")
    if args.loss_log_interval <= 0:
        parser.error("--loss_log_interval must be positive")
    if args.val_interval_steps <= 0:
        parser.error("--val_interval_steps must be positive")
    if args.warmup_steps is not None and args.warmup_steps <= 0:
        parser.error("--warmup_steps must be positive")

    setup_distributed(args)
    seed_all(args.seed)

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.distributed:
        device = torch.device("cuda", args.local_rank)
    if args.rank == 0:
        print(
            f"Device: {device}, distributed={args.distributed}, world_size={args.world_size}, "
            f"mask_prob={args.mask_prob}, noise_scale={args.noise_scale}, "
            f"leave_unmasked_prob={args.leave_unmasked_prob}, random_token_prob={args.random_token_prob}, "
            f"center_coords={args.center_coords}"
        )

    train_loader, valid_loader, train_sampler, make_train_loader = build_dataloaders(args)

    model = create_model(args, device)
    if args.distributed:
        model = DDP(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
        )

    if args.rank == 0:
        total_params = sum(param.numel() for param in model.parameters())
        trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
        print("Task mode: mask only")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    optimizer_kwargs = {"lr": args.lr, "weight_decay": args.weight_decay}
    if device.type == "cuda":
        optimizer_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
        if args.rank == 0 and optimizer_kwargs.get("fused"):
            print("[Optimizer] Using fused AdamW")
    except (TypeError, RuntimeError):
        optimizer_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
        if args.rank == 0:
            print("[Optimizer] Fused AdamW unavailable; using standard AdamW")

    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, growth_interval=2000) if args.use_amp else None

    steps_per_epoch = len(train_loader)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else max(1, int(total_steps * 0.05))

    def lr_lambda(step: int):
        if step < warmup_steps:
            return min(1.0, float(step + 1) / float(warmup_steps))
        decay_step = step - warmup_steps
        decay_total = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(decay_step) / float(decay_total))
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if args.rank == 0:
        print(f"Total steps: {total_steps}, warmup_steps={warmup_steps}")

    if args.use_wandb and WANDB_AVAILABLE and args.rank == 0:
        wandb_kwargs = {
            "project": args.wandb_project,
            "name": args.wandb_name or f"mask_{args.hidden_dim}d_{args.num_layers}l_p{args.mask_prob:g}",
            "config": vars(args),
        }
        if args.wandb_entity:
            wandb_kwargs["entity"] = args.wandb_entity
        try:
            wandb.init(**wandb_kwargs)
            print("Wandb initialized")
        except Exception as exc:
            print(f"Warning: Failed to initialize wandb: {exc}")
            args.use_wandb = False
    elif args.use_wandb and not WANDB_AVAILABLE and args.rank == 0:
        print("Warning: --use_wandb specified but wandb not installed.")

    os.makedirs(args.save_dir, exist_ok=True)
    best_loss = float("inf")
    global_step = 0
    start_epoch = 0
    resume_step = 0

    def configure_resume_position(resume_info):
        ckpt_type = infer_checkpoint_type(args.resume, resume_info)
        ckpt_step = int(resume_info["step"])
        ckpt_epoch = int(resume_info["epoch"])
        if ckpt_type == "epoch":
            return ckpt_step, ckpt_epoch, 0, ckpt_type
        resume_epoch = ckpt_step // max(steps_per_epoch, 1)
        epoch_start_step = resume_epoch * max(steps_per_epoch, 1)
        return epoch_start_step, resume_epoch, ckpt_step, ckpt_type

    if args.resume:
        if args.rank == 0 or args.distributed:
            resume_info = load_checkpoint(
                args.resume,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
            )
            global_step, start_epoch, resume_step, ckpt_type = configure_resume_position(resume_info)
            best_loss = resume_info["best_loss"]
            if args.rank == 0:
                print(
                    f"Resuming from {ckpt_type} checkpoint: "
                    f"epoch={start_epoch}, global_step={global_step}, resume_step={resume_step}"
                )

        if args.distributed:
            step_tensor = torch.tensor(global_step, device=device, dtype=torch.long)
            epoch_tensor = torch.tensor(start_epoch, device=device, dtype=torch.long)
            best_tensor = torch.tensor(best_loss, device=device, dtype=torch.float32)
            resume_tensor = torch.tensor(resume_step, device=device, dtype=torch.long)
            dist.broadcast(step_tensor, src=0)
            dist.broadcast(epoch_tensor, src=0)
            dist.broadcast(best_tensor, src=0)
            dist.broadcast(resume_tensor, src=0)
            global_step = int(step_tensor.item())
            start_epoch = int(epoch_tensor.item())
            best_loss = float(best_tensor.item())
            resume_step = int(resume_tensor.item())

    for epoch in range(start_epoch, args.epochs):
        if args.distributed and train_sampler is not None and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        current_resume_step = resume_step if (epoch == start_epoch and args.resume) else 0
        current_train_loader = train_loader
        current_global_step = global_step

        if current_resume_step > 0 and args.resume_skip_mode == "fast":
            skip_batches = int(current_resume_step - global_step)
            if skip_batches > 0 and train_sampler is not None:
                skip_samples = skip_batches * int(args.batch_size)
                fast_sampler = SkippingSampler(train_sampler, skip_samples)
                current_train_loader = make_train_loader(sampler=fast_sampler, shuffle=False)
                current_global_step = current_resume_step
                current_resume_step = 0
                if args.rank == 0:
                    print(
                        f"[Resume] Fast skip: skipped {skip_batches} batches "
                        f"({skip_samples} samples per rank), starting at step {current_global_step}"
                    )

        mask_l, global_step, best_loss = train_epoch(
            model=model,
            train_loader=current_train_loader,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler,
            scaler=scaler,
            use_amp=args.use_amp,
            token_loss_weight=args.token_loss_weight,
            coord_loss_weight=args.coord_loss_weight,
            pair_loss_weight=args.pair_loss_weight,
            global_step=current_global_step,
            resume_step=current_resume_step,
            epoch=epoch,
            rank=args.rank,
            train_print_interval=args.train_print_interval,
            loss_log_interval=args.loss_log_interval,
            loss_log_file=args.loss_log_file if args.rank == 0 else None,
            valid_loader=valid_loader,
            val_interval_steps=args.val_interval_steps,
            best_loss=best_loss,
            save_dir=args.save_dir if args.rank == 0 else None,
            log_wandb=args.use_wandb and args.rank == 0,
            wandb_log_interval=args.wandb_log_interval,
            distributed=args.distributed,
        )

        if args.rank == 0:
            print(f"Epoch {epoch + 1}: mask_loss={mask_l:.4f}")
            actual_model = model.module if isinstance(model, DDP) else model
            epoch_ckpt_path = os.path.join(args.save_dir, f"epoch_{epoch + 1}.pt")
            torch.save(
                {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "checkpoint_type": "epoch",
                    "model_state_dict": actual_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                    "scaler_state_dict": scaler.state_dict() if scaler else None,
                    "best_loss": best_loss,
                    "mask_loss": mask_l,
                    "task_mode": "mask",
                },
                epoch_ckpt_path,
            )
            epoch_encoder_path = save_encoder_only_checkpoint(actual_model, epoch_ckpt_path)
            print(f"Epoch checkpoints saved: full={epoch_ckpt_path}, encoder={epoch_encoder_path}")

    if args.rank == 0:
        print("Mask-only training completed!")
    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
