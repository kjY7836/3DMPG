from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

"""
python pointcloud/dockingV3/train_rt.py \
  --data_root pointcloud/docking/data/P-L \
  --out_dir pointcloud/dockingV3/checkpoints \
  --max_translate 5.0 \
  --batch_size 4 \
  --effective_batch_size 32 \
  --epochs 50

"""
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dockingV3.losses import make_oracle_local_rt, make_oracle_rt, rt_initializer_loss
from dockingV3.modeling import DEFAULT_INIT_WEIGHTS, RTInitializerConfig, RTInitializerModel
from dockingV3.pdbbind_dataset import PdbbindPLRTDataset, collate_rt_samples
from dockingV3.geometry import apply_rt, per_graph_rmsd


try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional.
    tqdm = None


def _to_device(batch: dict, device: torch.device) -> dict:
    out = dict(batch)
    non_blocking = device.type == "cuda"
    out["lig"] = out["lig"].to(device, non_blocking=non_blocking)
    out["pocket"] = out["pocket"].to(device, non_blocking=non_blocking)
    out["target_pos"] = out["target_pos"].to(device, non_blocking=non_blocking)
    return out


def _progress_iter(loader: DataLoader, desc: str, enabled: bool) -> Iterable[Any]:
    if enabled and tqdm is not None:
        return tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    return loader


def _check_optional_dependencies(args: argparse.Namespace) -> None:
    if float(args.lambda_ot) > 0 and importlib.util.find_spec("ot") is None:
        raise ImportError(
            "OT loss is enabled (--lambda_ot > 0), but POT is not installed. "
            "Install it in the active environment with `python -m pip install POT`, "
            "or disable OT with `--lambda_ot 0`."
        )


def _dataset_complex_ids(ds: PdbbindPLRTDataset) -> set[str]:
    return {path.name.lower() for path in ds.complex_dirs}


def _print_split_stats(name: str, split_file: str, ds: PdbbindPLRTDataset) -> None:
    requested_ids = ds.requested_complex_ids or set()
    missing_ids = sorted(ds.missing_complex_ids)
    print(
        f"{name} split: file={split_file}, requested={len(requested_ids)}, "
        f"available={len(ds)}, missing={len(missing_ids)}",
        flush=True,
    )
    if missing_ids:
        preview = ", ".join(missing_ids[:20])
        suffix = f", ... ({len(missing_ids) - 20} more)" if len(missing_ids) > 20 else ""
        print(f"warning: missing {name} split folders: {preview}{suffix}", flush=True)


def _get_optimizer_lr(opt: torch.optim.Optimizer) -> float:
    return float(opt.param_groups[0]["lr"])


def _set_optimizer_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = float(lr)


def _loader_kwargs(args: argparse.Namespace, *, shuffle: bool, batch_size: int) -> Dict[str, Any]:
    num_workers = max(0, int(args.num_workers))
    kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "collate_fn": collate_rt_samples,
        "num_workers": num_workers,
        "pin_memory": (not bool(args.no_pin_memory)) and str(args.device).startswith("cuda"),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = not bool(args.no_persistent_workers)
        kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
    return kwargs


def _cosine_decay_lr(epoch: int, args: argparse.Namespace) -> float:
    warmup_epochs = max(0.0, float(args.warmup_epochs))
    if warmup_epochs > 0 and float(epoch) <= warmup_epochs:
        return float(args.lr) * float(epoch) / warmup_epochs
    decay_epochs = max(1.0, float(args.epochs) - warmup_epochs)
    progress = min(1.0, max(0.0, (float(epoch) - warmup_epochs) / decay_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(args.min_lr) + (float(args.lr) - float(args.min_lr)) * cosine


def _oracle_rt_for_batch(
    batch: dict,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    r_local, t_local = make_oracle_local_rt(
        batch["lig"].pos,
        batch["target_pos"],
        batch["lig"].batch,
        batch["pocket"].pos,
        batch["pocket"].batch,
    )
    r_world, t_world = make_oracle_rt(batch["lig"].pos, batch["target_pos"], batch["lig"].batch)
    if r_local.numel() == 0 or t_local.numel() == 0:
        r_local, t_local = None, None
    if r_world.numel() == 0 or t_world.numel() == 0:
        r_world, t_world = None, None
    return r_local, t_local, r_world, t_world


def _oracle_pose_metrics(
    batch: dict, target_R_world: Optional[torch.Tensor], target_t_world: Optional[torch.Tensor]
) -> Dict[str, torch.Tensor]:
    if target_R_world is None or target_t_world is None:
        return {"oracle_rmsd_mean": batch["target_pos"].new_tensor(float("nan"))}
    oracle_pos = apply_rt(batch["lig"].pos, batch["lig"].batch, target_R_world, target_t_world)
    oracle_rmsd = per_graph_rmsd(oracle_pos, batch["target_pos"], batch["lig"].batch)
    return {"oracle_rmsd_mean": oracle_rmsd.mean().detach()}


def _metric_tensor(value: Any, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach()
    return torch.tensor(float(value), device=device)


def _metric_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def _materialize_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    return {k: _metric_float(v) for k, v in metrics.items()}


def _accumulate_metrics(sums: Dict[str, torch.Tensor], metrics: Dict[str, Any], bs: int, device: torch.device) -> None:
    for k, v in metrics.items():
        val = _metric_tensor(v, device)
        sums[k] = sums.get(k, torch.zeros((), device=val.device, dtype=val.dtype)) + val * int(bs)


def _finalize_metric_sums(sums: Dict[str, torch.Tensor], n: int) -> Dict[str, float]:
    denom = max(1, int(n))
    return {k: float((v / denom).detach().cpu().item()) for k, v in sums.items()}


def train_one_epoch(
    model: RTInitializerModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
    *,
    epoch: int,
    global_step: int,
    batch_writer: Optional[csv.DictWriter],
    batch_log_file: Optional[Any],
) -> tuple[Dict[str, float], int]:
    model.train()
    sums: Dict[str, torch.Tensor] = {}
    n = 0
    last_log_t = time.monotonic()
    log_interval = float(max(1.0e-6, args.loss_log_interval_sec))
    accum_steps = int(max(1, args.grad_accum_steps))
    opt.zero_grad(set_to_none=True)
    for batch_idx, batch in enumerate(_progress_iter(loader, f"epoch {epoch:03d} train", not args.no_progress), start=1):
        global_step += 1
        batch = _to_device(batch, device)
        out = model(batch["lig"], batch["pocket"])
        target_R, target_t, target_R_world, target_t_world = _oracle_rt_for_batch(batch)
        loss, metrics = rt_initializer_loss(
            out,
            batch["lig"].pos,
            batch["lig"].batch,
            batch["pocket"].pos,
            batch["pocket"].batch,
            batch["target_pos"],
            rec_all_atom_pos=batch["rec_all_atom_pos"],
            target_R=target_R,
            target_t=target_t,
            target_R_world=target_R_world,
            target_t_world=target_t_world,
            lambda_ot=args.lambda_ot,
            lambda_pose=args.lambda_pose,
            lambda_rt=args.lambda_rt,
            lambda_spread=args.lambda_spread,
            lambda_intersection=args.lambda_intersection,
            contact_cutoff=args.contact_cutoff,
            spread_min_dist=args.spread_min_dist,
            intersection_sigma=args.intersection_sigma,
            intersection_surface_ct=args.intersection_surface_ct,
        )
        metrics.update(_oracle_pose_metrics(batch, target_R_world, target_t_world))
        (loss / float(accum_steps)).backward()
        should_step = (batch_idx % accum_steps == 0) or (batch_idx == len(loader))
        if should_step:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.grad_clip,
                error_if_nonfinite=True,
            )
            opt.step()
            opt.zero_grad(set_to_none=True)
        bs = len(batch["complex_id"])
        n += bs
        _accumulate_metrics(sums, metrics, bs, device)
        now = time.monotonic()
        should_log = batch_idx == 1 or batch_idx == len(loader) or (now - last_log_t) >= log_interval
        if should_log:
            log_metrics = _materialize_metrics(metrics)
            row = {
                "wall_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "epoch": int(epoch),
                "global_step": int(global_step),
                "batch": int(batch_idx),
                "num_batches": int(len(loader)),
                "batch_size": int(bs),
                "grad_accum_steps": int(accum_steps),
                "optimizer_step": int(should_step),
                "lr": _get_optimizer_lr(opt),
                **log_metrics,
            }
            if batch_writer is not None and batch_log_file is not None:
                batch_writer.writerow(row)
                batch_log_file.flush()
            if tqdm is None or args.no_progress:
                print(
                    f"epoch {epoch:03d} batch {batch_idx:05d}/{len(loader):05d} "
                    f"loss={log_metrics.get('loss', 0):.4g} rmsd={log_metrics.get('rmsd_mean', 0):.3f} "
                    f"<2A={log_metrics.get('rmsd_lt_2_rate', 0) * 100:.1f}% "
                    f"<5A={log_metrics.get('rmsd_lt_5_rate', 0) * 100:.1f}% "
                    f"rt_t={log_metrics.get('rt_trans_err_mean', 0):.3f} "
                    f"rt_R={log_metrics.get('rt_rot_err_deg_mean', 0):.2f}deg",
                    flush=True,
                )
            last_log_t = now
    return _finalize_metric_sums(sums, n), global_step


@torch.no_grad()
def evaluate(model: RTInitializerModel, loader: DataLoader, device: torch.device, args: argparse.Namespace) -> Dict[str, float]:
    model.eval()
    sums: Dict[str, torch.Tensor] = {}
    n = 0
    for batch in _progress_iter(loader, "eval", not args.no_progress):
        batch = _to_device(batch, device)
        out = model(batch["lig"], batch["pocket"])
        target_R, target_t, target_R_world, target_t_world = _oracle_rt_for_batch(batch)
        loss, metrics = rt_initializer_loss(
            out,
            batch["lig"].pos,
            batch["lig"].batch,
            batch["pocket"].pos,
            batch["pocket"].batch,
            batch["target_pos"],
            rec_all_atom_pos=batch["rec_all_atom_pos"],
            target_R=target_R,
            target_t=target_t,
            target_R_world=target_R_world,
            target_t_world=target_t_world,
            lambda_ot=args.lambda_ot,
            lambda_pose=args.lambda_pose,
            lambda_rt=0.0,
            lambda_spread=args.lambda_spread,
            lambda_intersection=args.lambda_intersection,
            contact_cutoff=args.contact_cutoff,
            spread_min_dist=args.spread_min_dist,
            intersection_sigma=args.intersection_sigma,
            intersection_surface_ct=args.intersection_surface_ct,
        )
        metrics.update(_oracle_pose_metrics(batch, target_R_world, target_t_world))
        bs = len(batch["complex_id"])
        n += bs
        _accumulate_metrics(sums, metrics, bs, device)
    return _finalize_metric_sums(sums, n)


def main() -> None:
    p = argparse.ArgumentParser(description="Train DockingV3 RT initializer.")
    p.add_argument("--data_root", type=str, default=str(ROOT / "docking/data/r2020"))
    p.add_argument("--init_weights", type=str, default=str(DEFAULT_INIT_WEIGHTS))
    p.add_argument("--out_dir", type=str, default=str(ROOT / "dockingV3/checkpoints"))
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", "--batch_size_per_device", dest="batch_size", type=int, default=4)
    p.add_argument("--effective_batch_size", "--effective_batch_size_per_device", dest="effective_batch_size", type=int, default=32)
    p.add_argument("--grad_accum_steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=float, default=3.0)
    p.add_argument("--warmup_ratio", type=float, default=0.0)
    p.add_argument("--lr_scheduler", choices=["cosine", "plateau", "none"], default="cosine")
    p.add_argument("--lr_decay_factor", type=float, default=0.6)
    p.add_argument("--lr_decay_patience", type=int, default=5)
    p.add_argument("--min_lr", type=float, default=5e-6)
    p.add_argument("--no_lr_decay", action="store_true")
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--cross_heads", type=int, default=8)
    p.add_argument("--zero_gate_init", type=float, default=1e-4)
    p.add_argument("--no_update_coords", action="store_true")
    p.add_argument("--keypoint_slots", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--r_cut_lig", type=float, default=6.0)
    p.add_argument("--r_cut_receptor", "--r_cut_pocket", dest="r_cut_pocket", type=float, default=30.0)
    p.add_argument("--max_lig_neighbors", type=int, default=32)
    p.add_argument("--max_receptor_neighbors", type=int, default=10)
    p.add_argument("--receptor_kind", choices=["pocket", "protein"], default="protein")
    p.add_argument("--chain_selection", choices=["equibind", "all"], default="equibind")
    p.add_argument("--chain_radius", type=float, default=10.0)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--lambda_ot", type=float, default=1.0)
    p.add_argument("--lambda_pose", type=float, default=1.0)
    p.add_argument("--lambda_rt", type=float, default=0.05)
    p.add_argument("--lambda_spread", type=float, default=0.0)
    p.add_argument("--lambda_intersection", type=float, default=1.0)
    p.add_argument("--contact_cutoff", type=float, default=4.0)
    p.add_argument("--spread_min_dist", type=float, default=0.5)
    p.add_argument("--intersection_sigma", type=float, default=8.0)
    p.add_argument("--intersection_surface_ct", type=float, default=1.0)
    p.add_argument("--max_translate", type=float, default=5.0)
    p.add_argument("--train_split_file", type=str, default=str(ROOT / "dockingV3/data_splits/timesplit_no_lig_overlap_train.txt"))
    p.add_argument("--val_split_file", type=str, default=str(ROOT / "dockingV3/data_splits/timesplit_no_lig_overlap_val.txt"))
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--prefetch_factor", type=int, default=2)
    p.add_argument("--no_pin_memory", action="store_true")
    p.add_argument("--no_persistent_workers", action="store_true")
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--loss_log_interval_sec", type=float, default=30.0)
    p.add_argument("--no_progress", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if not 0.0 <= float(args.warmup_ratio) <= 1.0:
        raise ValueError("--warmup_ratio must be between 0 and 1")
    if args.warmup_ratio > 0:
        args.warmup_epochs = max(0.0, float(args.epochs) * float(args.warmup_ratio))
    _check_optional_dependencies(args)
    if args.grad_accum_steps <= 0:
        args.grad_accum_steps = int(max(1, math.ceil(float(args.effective_batch_size) / float(args.batch_size))))
    args.effective_batch_size = int(args.grad_accum_steps * args.batch_size)

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def build_split_dataset(split_file: str) -> PdbbindPLRTDataset:
        return PdbbindPLRTDataset(
            args.data_root,
            max_samples=args.max_samples or None,
            seed_conformer="training_random_rt",
            max_translate=args.max_translate,
            conformer_seed=args.seed,
            receptor_kind=args.receptor_kind,
            chain_selection=args.chain_selection,
            chain_radius=args.chain_radius,
            complex_id_list=split_file,
        )

    train_ds = build_split_dataset(args.train_split_file)
    val_ds = build_split_dataset(args.val_split_file)
    train_val_overlap = _dataset_complex_ids(train_ds) & _dataset_complex_ids(val_ds)
    if train_val_overlap:
        raise ValueError(f"train split overlaps val split: {sorted(train_val_overlap)[:10]}")
    train_loader = DataLoader(train_ds, **_loader_kwargs(args, shuffle=True, batch_size=args.batch_size))
    val_loader = DataLoader(val_ds, **_loader_kwargs(args, shuffle=False, batch_size=args.batch_size))
    print(f"PDBBind file splits: train={len(train_ds)}, val={len(val_ds)}", flush=True)
    _print_split_stats("train", args.train_split_file, train_ds)
    _print_split_stats("val", args.val_split_file, val_ds)
    print(
        "train perturbation: crystal_ligand_random_so3 + "
        f"uniform_ball_translation(max_radius={args.max_translate:g}A)",
        flush=True,
    )
    print(
        f"receptor input: kind={args.receptor_kind}, chain_selection={args.chain_selection}, "
        f"chain_radius={args.chain_radius:g}A, representation=C-alpha, "
        f"graph_radius={args.r_cut_pocket:g}A, max_neighbors={args.max_receptor_neighbors}",
        flush=True,
    )

    cfg = RTInitializerConfig(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        r_cut_lig=args.r_cut_lig,
        r_cut_pocket=args.r_cut_pocket,
        max_lig_neighbors=args.max_lig_neighbors,
        max_pocket_neighbors=args.max_receptor_neighbors,
        dropout=args.dropout,
        keypoint_slots=args.keypoint_slots,
        cross_heads=args.cross_heads,
        cross_dropout=args.dropout,
        zero_gate_init=args.zero_gate_init,
        update_coords=not args.no_update_coords,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )
    data_config = {
        "receptor_kind": str(args.receptor_kind),
        "chain_selection": str(args.chain_selection),
        "chain_radius": float(args.chain_radius),
        "receptor_representation": "ca",
        "r_cut_receptor": float(args.r_cut_pocket),
        "max_receptor_neighbors": int(args.max_receptor_neighbors),
        "contact_cutoff": float(args.contact_cutoff),
        "intersection_sigma": float(args.intersection_sigma),
        "intersection_surface_ct": float(args.intersection_surface_ct),
    }
    init = args.init_weights if args.init_weights else None
    model = RTInitializerModel(cfg, init_weights=init).to(torch.device(args.device))
    if model.init_info is not None:
        print(f"loaded init weights: {model.init_info['path']}")
        print(f"ligand loaded keys: {len(model.init_info['ligand']['loaded'])}")
        print(f"pocket loaded keys: {len(model.init_info['pocket']['loaded'])}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = None
    if args.no_lr_decay:
        args.lr_scheduler = "none"
    if args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min",
            factor=args.lr_decay_factor,
            patience=args.lr_decay_patience,
            min_lr=args.min_lr,
        )
    epoch_log_path = out_dir / "rt_train_log.csv"
    batch_log_path = out_dir / "rt_batch_loss_log.csv"
    metric_fields = [
        "loss",
        "loss_pose",
        "loss_ot",
        "loss_ot_lig",
        "loss_ot_pocket",
        "loss_rt",
        "loss_rt_t",
        "loss_rt_r",
        "loss_spread",
        "loss_intersection",
        "rmsd_mean",
        "rmsd_lt_2_rate",
        "rmsd_lt_5_rate",
        "oracle_rmsd_mean",
        "contact_atoms_mean",
        "contact_graphs",
        "intersection_graphs",
        "rt_rot_err_deg_mean",
        "rt_rot_err_deg_max",
        "rt_trans_err_mean",
        "rt_trans_err_max",
        "pred_t_norm_mean",
        "target_t_norm_mean",
        "rt_world_rot_err_deg_mean",
        "rt_world_trans_err_mean",
        "rt_world_trans_err_max",
        "pred_world_t_norm_mean",
        "target_world_t_norm_mean",
    ]
    with epoch_log_path.open("w", newline="") as f, batch_log_path.open("w", newline="") as bf:
        writer = csv.DictWriter(f, fieldnames=["epoch", "split", "lr", *metric_fields])
        batch_writer = csv.DictWriter(
            bf,
            fieldnames=[
                "wall_time",
                "epoch",
                "global_step",
                "batch",
                "num_batches",
                "batch_size",
                "grad_accum_steps",
                "optimizer_step",
                "lr",
                *metric_fields,
            ],
        )
        writer.writeheader()
        batch_writer.writeheader()
        f.flush()
        bf.flush()
        best = float("inf")
        global_step = 0
        print(f"epoch log: {epoch_log_path}", flush=True)
        print(f"batch loss log: {batch_log_path}", flush=True)
        print(
            f"gradient accumulation: batch_size={args.batch_size}, "
            f"grad_accum_steps={args.grad_accum_steps}, effective_batch_size={args.effective_batch_size}",
            flush=True,
        )
        print(
            f"dataloader: num_workers={args.num_workers}, "
            f"pin_memory={not args.no_pin_memory and str(args.device).startswith('cuda')}, "
            f"persistent_workers={args.num_workers > 0 and not args.no_persistent_workers}, "
            f"prefetch_factor={args.prefetch_factor if args.num_workers > 0 else 'n/a'}",
            flush=True,
        )
        print(
            f"lr schedule: base_lr={args.lr:g}, warmup_epochs={args.warmup_epochs:g}, "
            f"warmup_ratio={args.warmup_ratio:g}, "
            f"scheduler={args.lr_scheduler}, "
            f"decay={'off' if args.lr_scheduler == 'none' else (f'min_lr={args.min_lr:g}' if args.lr_scheduler == 'cosine' else f'factor={args.lr_decay_factor:g}, patience={args.lr_decay_patience}, min_lr={args.min_lr:g}')}",
            flush=True,
        )
        for ep in range(1, args.epochs + 1):
            if args.lr_scheduler == "cosine":
                _set_optimizer_lr(opt, _cosine_decay_lr(ep, args))
            elif args.warmup_epochs > 0:
                if ep <= args.warmup_epochs:
                    _set_optimizer_lr(opt, args.lr * float(ep) / float(args.warmup_epochs))
                elif float(ep - 1) <= float(args.warmup_epochs) < float(ep):
                    _set_optimizer_lr(opt, args.lr)
            tr, global_step = train_one_epoch(
                model,
                train_loader,
                opt,
                torch.device(args.device),
                args,
                epoch=ep,
                global_step=global_step,
                batch_writer=batch_writer,
                batch_log_file=bf,
            )
            current_lr = _get_optimizer_lr(opt)
            writer.writerow({"epoch": ep, "split": "train", "lr": current_lr, **tr})
            f.flush()
            print(
                f"epoch {ep:03d} train loss={tr.get('loss', 0):.4g} "
                f"rmsd={tr.get('rmsd_mean', 0):.3f} "
                f"<2A={tr.get('rmsd_lt_2_rate', 0) * 100:.1f}% "
                f"<5A={tr.get('rmsd_lt_5_rate', 0) * 100:.1f}% "
                f"lr={current_lr:.3g}",
                flush=True,
            )
            score = tr.get("rmsd_mean", float("inf"))
            if val_loader is not None:
                va = evaluate(model, val_loader, torch.device(args.device), args)
                writer.writerow({"epoch": ep, "split": "val", "lr": _get_optimizer_lr(opt), **va})
                f.flush()
                print(
                    f"epoch {ep:03d} val   loss={va.get('loss', 0):.4g} "
                    f"rmsd={va.get('rmsd_mean', 0):.3f} "
                    f"<2A={va.get('rmsd_lt_2_rate', 0) * 100:.1f}% "
                    f"<5A={va.get('rmsd_lt_5_rate', 0) * 100:.1f}%",
                    flush=True,
                )
                score = va.get("rmsd_mean", score)
            if score < best:
                best = score
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": cfg.__dict__,
                        "data_config": data_config,
                        "epoch": ep,
                        "score": best,
                    },
                    out_dir / "rt_initializer_best.pt",
                )
            if scheduler is not None and ep > max(0.0, float(args.warmup_epochs)):
                scheduler.step(score)
        torch.save(
            {
                "model": model.state_dict(),
                "config": cfg.__dict__,
                "data_config": data_config,
                "epoch": args.epochs,
            },
            out_dir / "rt_initializer_last.pt",
        )


if __name__ == "__main__":
    main()
