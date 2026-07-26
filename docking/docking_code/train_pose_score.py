from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from typing import Dict, List

import numpy as np
import torch
from torch import amp
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from docking.docking_code.losses import pose_score_loss
from docking.docking_code.modeling import DockingBackbone, PoseScoreModel
from docking.docking_code.pose_dataset import (
    ComplexBatchSampler,
    PoseGroupBatchSampler,
    PoseLmdbDataset,
    collate_pose_samples,
    debug_lmdb_record_shapes,
    debug_pose_dataset_rmsd_preview,
    evaluate_pose_score_from_logits,
)
from docking.docking_code.eval_casf_pose_score import CASF2016DockingDataset, _mean_spearman_score_neg_rmsd


def _default_unified_init() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code", "unified_init.pt")


def _per_epoch_checkpoint_path(save_path: str, epoch_1based: int) -> str:
    """在 save_path 主文件名后插入 _epochNNN，与 best 的 save_path 并存。"""
    root, ext = os.path.splitext(str(save_path))
    if not ext:
        ext = ".pt"
    return f"{root}_epoch{int(epoch_1based):03d}{ext}"


def _dataloader_worker_init(_worker_id: int) -> None:
    """降低 fork worker 里 OpenMP 与 torch-scatter/PyG 冲突导致段错误的概率。"""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Train docking pose-score")
    p.add_argument("--data_root", type=str, default="docking/data/protein_ligand_binding_pose_prediction")
    p.add_argument("--train_lmdb", type=str, default="")
    p.add_argument("--valid_lmdb", type=str, default="")
    p.add_argument("--save_path", type=str, default="checkpoints/pose_score.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader 子进程数。>0 可能更快，但在 PyG/collate + fork 下偶发 worker 段错误；默认 0 最稳",
    )
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--candidates_per_complex", type=int, default=6)
    p.add_argument("--rmsd_positive_thr", type=float, default=1.0)
    p.add_argument("--unified_init", type=str, default=_default_unified_init())
    p.add_argument("--no_unified_init", action="store_true")
    p.add_argument("--contact_cutoff", type=float, default=4.5)
    p.add_argument("--dist_dmax", type=float, default=8.0)
    p.add_argument("--pos_weight", type=float, default=1.0)
    p.add_argument("--auto_pos_weight", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--pos_weight_estimate_samples", type=int, default=20000)
    p.add_argument("--balanced_sampling", action="store_true")
    p.add_argument("--complex_batching", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--complexes_per_batch", type=int, default=4)
    p.add_argument("--lambda_bce", type=float, default=0.05)
    p.add_argument("--lambda_soft", type=float, default=0.2)
    p.add_argument("--lambda_rank_pair", type=float, default=1.0)
    p.add_argument("--lambda_rank_list", type=float, default=1.5)
    p.add_argument(
        "--lambda_native_top1",
        type=float,
        default=0.5,
        help="组内多类 CE：以 is_native 标出的 holo 为正确类，对 logits 做 softmax 交叉熵，显式优化 native 在组内排第一；0 关闭",
    )
    p.add_argument(
        "--lambda_best_rmsd_top1",
        type=float,
        default=0.0,
        help="组内多类 CE：以 RMSD 最小候选为正确类，优化 best-RMSD pose 排第一；更贴近 docking-power/top1_rmsd",
    )
    p.add_argument(
        "--lambda_rmsd_reg",
        type=float,
        default=0.0,
        help="连续质量辅助头：回归 log1p(RMSD)，类似 pRMSD 置信度监督；用于让 pose 表示显式编码几何质量",
    )
    p.add_argument("--rmsd_reg_max", type=float, default=20.0, help="RMSD 回归目标 clamp 上限，避免极端 decoy 主导辅助头")
    p.add_argument("--soft_tau", type=float, default=2.0)
    p.add_argument("--list_tau", type=float, default=1.5)
    p.add_argument("--rank_margin", type=float, default=0.2)
    p.add_argument("--rank_rmsd_gap", type=float, default=0.5)
    p.add_argument("--rank_pair_focus_rmsd", type=float, default=0.0, help=">0 时，仅比较至少一个 pose RMSD <= cutoff 的 pair")
    p.add_argument("--lambda_contact_start", type=float, default=0.3)
    p.add_argument("--lambda_contact_end", type=float, default=0.1)
    p.add_argument("--lambda_dist_start", type=float, default=0.3)
    p.add_argument("--lambda_dist_end", type=float, default=0.1)
    p.add_argument("--lambda_cross_dist_start", type=float, default=0.0)
    p.add_argument("--lambda_cross_dist_end", type=float, default=0.0)
    p.add_argument("--geom_rmsd_cutoff", type=float, default=0.0, help=">0 时 contact/dist/cross-dist 只监督 RMSD<=cutoff 的 pose")
    p.add_argument("--geom_rmsd_tau", type=float, default=2.0, help="几何辅助按 exp(-rmsd/tau) 加权")
    p.add_argument("--eval_topk", type=int, default=3)
    p.add_argument(
        "--pose_preview_n",
        type=int,
        default=0,
        help=">0 时在训练前打印 train/valid 前 N 个 complex 的候选 RMSD 与 lig/holo 形状（排查 LMDB 与 RMSD）",
    )
    p.add_argument(
        "--val_native_sanity",
        action="store_true",
        help="仅调试用：验证集也注入 candidate0=holo 且 pose_label_mode=native_first；会泄漏 holo 到 val，不可作真实泛化指标",
    )
    p.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="双塔 EMolGNet 每层启用 activation checkpoint，显著减显存、训练变慢",
    )
    p.add_argument("--max_grad_norm", type=float, default=1.0, help=">0 时在 optimizer step 前裁剪梯度范数，抑制 NaN/Inf")
    p.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="梯度累计步数：每 N 个 micro-batch 执行一次 optimizer step，用于显存不足时维持较大的有效 batch",
    )
    p.add_argument(
        "--train_log_csv",
        type=str,
        default="",
        help="可选：训练 step 级 CSV 日志路径，记录 loss 分项与训练状态",
    )
    p.add_argument("--train_log_every", type=int, default=100, help="每隔多少个训练 micro-step 追加一行 train_log_csv")
    p.add_argument(
        "--native_pose_train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="训练集 candidate0 使用 holo（正样本）；关闭则与旧版一致仅用 LMDB decoy",
    )
    p.add_argument(
        "--native_pose_valid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="验证集是否包含 holo 作为候选之一（legacy 下为 candidate0；stored_plus_native 下为池内一条）。"
        "默认开：主指标为 native_top1_rate / mean_native_rank；关闭则与旧版一致仅用 decoy，选模回退 topk_hit",
    )
    p.add_argument(
        "--pos_weight_max",
        type=float,
        default=200.0,
        help="auto pos_weight 上限，防止估计正例率极低时出现极端权重",
    )
    p.add_argument(
        "--pose_label_mode",
        type=str,
        default="native_first",
        choices=["rmsd", "native_first"],
        help="rmsd: 二值标签由 RMSD 与阈值决定；native_first: 训练集仅 candidate0(holo) 为正、其余为负（需 --native_pose_train，默认开）。"
        "验证集默认 rmsd（holo 仍可作为候选，见 --native-pose-valid）；仅当 --val_native_sanity 时为 native_first",
    )
    p.add_argument(
        "--random_decoy_prob",
        type=float,
        default=0.0,
        help="训练时对非 holo 首槽位，以此概率用刚体+高斯随机扰动替换 LMDB decoy，增加随机负样本（0~1，验证集固定为 0）",
    )
    p.add_argument(
        "--candidate_source",
        type=str,
        default="legacy",
        choices=["legacy", "stored", "stored_plus_native", "random_perturb", "mixed"],
        help="legacy/mixed: fixed slots+perturb fill; stored: LMDB decoys only; stored_plus_native: holo+decoys (CASF-style); random_perturb: perturb only",
    )
    p.add_argument(
        "--shuffle_within_complex",
        action="store_true",
        help="stored* modes: shuffle candidates within each complex each epoch",
    )
    p.add_argument("--min_decoys_per_complex", type=int, default=1, help="stored* modes: skip complex if fewer LMDB decoys")
    p.add_argument("--max_decoys_per_complex", type=int, default=0, help="if >0, use at most first K LMDB decoys per complex")
    p.add_argument("--val_candidate_source", type=str, default="", help="validation candidate_source; empty = same as train")
    p.add_argument(
        "--selection_metric",
        type=str,
        default="auto",
        choices=["auto", "native_top1", "topk_hit_rmsd", "casf_native_top1"],
        help="checkpoint 选模指标。casf_native_top1=若提供 --casf_valid_root，则用 CASF-style 外部验证保存",
    )
    p.add_argument("--selection_spearman_weight", type=float, default=0.05, help="native_top1 选模时 Spearman tie-break 权重")
    p.add_argument("--casf_valid_root", type=str, default="", help="可选：CASF-2016 原始目录；仅作外部监控，除非显式开启 --allow_casf_selection")
    p.add_argument("--casf_valid_codes", type=str, default="", help="可选：CASF 验证 PDB code 子集，逗号分隔；空则用 CoreSet.dat 全部")
    p.add_argument("--casf_valid_every", type=int, default=1, help="CASF 外部验证间隔 epoch；<=0 关闭")
    p.add_argument("--casf_valid_max_decoys_per_complex", type=int, default=0, help="CASF 外部验证每个 complex 最多 decoy 数；0=全部")
    p.add_argument("--casf_valid_min_decoys_per_complex", type=int, default=1)
    p.add_argument("--casf_valid_complexes_per_batch", type=int, default=1)
    p.add_argument(
        "--allow_casf_selection",
        action="store_true",
        help="显式允许用 --casf_valid_root 的指标保存 best；若 CASF 也是最终测试集，这会造成 benchmark tuning",
    )
    return p.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_lmdb(path: str, data_root: str, name: str) -> str:
    if path:
        return path
    return os.path.join(data_root, name)


def _resolve_existing_path(path: str) -> str:
    p = str(path).strip()
    if not p:
        return p
    if os.path.exists(p):
        return p
    q = os.path.join(_ROOT, p)
    if os.path.exists(q):
        return q
    return p


@torch.no_grad()
def evaluate(
    model: PoseScoreModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    topk: int,
    hit_rmsd_thr: float,
    include_spearman: bool = False,
) -> Dict[str, float]:
    model.eval()
    logits_all: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    rmsd_all: List[torch.Tensor] = []
    cidx_all: List[torch.Tensor] = []
    native_all: List[torch.Tensor] = []
    for batch in loader:
        lig = batch["lig"].to(device, non_blocking=True)
        pkt = batch["pocket"].to(device, non_blocking=True)
        y = batch["pose_label"].to(device, non_blocking=True)
        with amp.autocast(device.type, enabled=use_amp):
            out = model(lig, pkt)
        logits_all.append(out["pose_score_logits"].float().cpu())
        labels_all.append(y.float().cpu())
        rmsd_all.append(batch["rmsd"].float().cpu())
        cidx_all.append(batch["complex_index"].long().cpu())
        native_all.append(batch.get("is_native", torch.zeros_like(y)).float().cpu())
    logits = torch.cat(logits_all, dim=0) if logits_all else torch.empty(0)
    labels = torch.cat(labels_all, dim=0) if labels_all else torch.empty(0)
    rmsd = torch.cat(rmsd_all, dim=0) if rmsd_all else torch.empty(0)
    cidx = torch.cat(cidx_all, dim=0) if cidx_all else torch.empty(0, dtype=torch.long)
    is_native = torch.cat(native_all, dim=0) if native_all else None
    if is_native is not None and float(is_native.sum().item()) < 1e-8:
        is_native = None
    vm = evaluate_pose_score_from_logits(
        logits,
        labels,
        rmsd=rmsd,
        complex_index=cidx,
        topk=topk,
        hit_rmsd_thr=hit_rmsd_thr,
        is_native=is_native,
    )
    if include_spearman:
        vm["mean_spearman_score_neg_rmsd"] = float(_mean_spearman_score_neg_rmsd(logits, rmsd, cidx))
    return vm


def _val_native_rank_metrics_available(
    va: PoseLmdbDataset, val_src: str, va_sanity: bool, native_pose_valid: bool
) -> bool:
    """验证集 logits 排序里是否能唯一定义「holo / native」位置（用于 native_top1 等）。"""
    if va_sanity:
        return True
    if va.pool_mode:
        return str(val_src).strip().lower() == "stored_plus_native"
    return bool(native_pose_valid)


def _checkpoint_selection_score(
    vm: Dict[str, float],
    val_native_rank_ok: bool,
    selection_metric: str = "auto",
    spearman_weight: float = 0.05,
) -> float:
    """越大越好。默认可用 native 排序时以 native_top1 为主，否则回退 topk_hit - top1_rmsd。"""
    metric = str(selection_metric).strip().lower()
    if metric == "topk_hit_rmsd":
        return float(vm.get("topk_hit_rate", 0.0)) - 0.01 * float(vm.get("top1_rmsd", 0.0))
    if metric in ("native_top1", "casf_native_top1") or (metric == "auto" and val_native_rank_ok):
        nat1 = float(vm.get("native_top1_rate", 0.0))
        mnr = float(vm.get("mean_native_rank", 0.0))
        rho = float(vm.get("mean_spearman_score_neg_rmsd", 0.0))
        if not np.isfinite(rho):
            rho = 0.0
        return nat1 - 0.02 * max(0.0, mnr - 1.0) + float(spearman_weight) * rho - 0.002 * float(
            vm.get("top1_rmsd", 0.0)
        )
    return float(vm.get("topk_hit_rate", 0.0)) - 0.01 * float(vm.get("top1_rmsd", 0.0))


def _linear_epoch_schedule(ep: int, epochs: int, start: float, end: float) -> float:
    if epochs <= 1:
        return float(end)
    t = float(ep) / float(max(1, epochs - 1))
    return float(start) + (float(end) - float(start)) * t


def main() -> None:
    args = parse_args()
    # 主进程也限制 BLAS 线程，避免与 DataLoader 多进程叠加时更容易触发底层崩溃（GPU 训练仍主要用 CUDA）
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    seed_all(args.seed)
    train_lmdb = _resolve_lmdb(args.train_lmdb, args.data_root, "train.lmdb")
    valid_lmdb = _resolve_lmdb(args.valid_lmdb, args.data_root, "valid.lmdb")
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    _ds_kw = dict(
        candidates_per_complex=args.candidates_per_complex,
        rmsd_positive_thr=args.rmsd_positive_thr,
        random_decoy_prob=float(args.random_decoy_prob),
        candidate_source=str(args.candidate_source),
        shuffle_within_complex=bool(args.shuffle_within_complex),
        min_decoys_per_complex=int(args.min_decoys_per_complex),
        max_decoys_per_complex=int(args.max_decoys_per_complex),
    )
    tr = PoseLmdbDataset(
        train_lmdb,
        seed=args.seed,
        native_pose_candidate=bool(args.native_pose_train),
        pose_label_mode=str(args.pose_label_mode),
        **_ds_kw,
    )
    va_sanity = bool(args.val_native_sanity)
    val_src = str(args.val_candidate_source).strip() or str(args.candidate_source)
    if va_sanity:
        va = PoseLmdbDataset(
            valid_lmdb,
            seed=args.seed + 1,
            native_pose_candidate=True,
            pose_label_mode="native_first",
            random_decoy_prob=0.0,
            candidate_source="legacy",
            shuffle_within_complex=False,
            min_decoys_per_complex=int(args.min_decoys_per_complex),
            max_decoys_per_complex=int(args.max_decoys_per_complex),
            candidates_per_complex=args.candidates_per_complex,
            rmsd_positive_thr=args.rmsd_positive_thr,
        )
    else:
        va = PoseLmdbDataset(
            valid_lmdb,
            seed=args.seed + 1,
            native_pose_candidate=bool(args.native_pose_valid),
            pose_label_mode="rmsd",
            random_decoy_prob=0.0,
            candidate_source=val_src,
            shuffle_within_complex=False,
            min_decoys_per_complex=int(args.min_decoys_per_complex),
            max_decoys_per_complex=int(args.max_decoys_per_complex),
            candidates_per_complex=args.candidates_per_complex,
            rmsd_positive_thr=args.rmsd_positive_thr,
        )
    if tr.pool_mode and not args.complex_batching:
        raise ValueError("stored / stored_plus_native 必须与 --complex_batching 同开（同一 complex 候选须同批进 ranking loss）")
    if tr.pool_mode and float(args.random_decoy_prob) > 0.0:
        print(
            "warning: stored/stored_plus_native 下 LMDB 候选不经 random_decoy_prob 替换；"
            "该概率仅对 legacy 路径中非 holo 槽位生效，当前训练集已忽略该扰动"
        )
    max_cand = max(tr.max_candidates_in_any_group(), va.max_candidates_in_any_group())
    eval_k = max(1, min(int(args.eval_topk), int(max_cand)))
    if int(args.eval_topk) > int(max_cand):
        print(
            f"warning: --eval_topk={args.eval_topk} > max candidates per group ({max_cand}); "
            f"effective top-k for metrics = {eval_k}"
        )
    val_native_rank_ok = _val_native_rank_metrics_available(va, val_src, va_sanity, bool(args.native_pose_valid))
    if va_sanity:
        print(
            "warning: --val_native_sanity: 验证集也使用 candidate0=holo 且 pose_label_mode=native_first，"
            "仅用于排查数据/管线；不能当作泛化指标，亦不应写入正式实验报告"
        )
    elif args.native_pose_train:
        print("native_pose_train: 训练集 candidate0 = holo（与 --pose_label_mode 配合）")
    if not va_sanity:
        if bool(args.native_pose_valid):
            print(
                "native_pose_valid: 验证集包含 holo 候选（RMSD 标签）；"
                "选模主指标 native_top1_rate，辅 mean_native_rank（见每 epoch 日志 [val主指标]）"
            )
        else:
            print(
                "native_pose_valid: 关闭，验证集无 holo；native_top1 无定义，选模回退 topk_hit - 0.01*top1_rmsd"
            )
    if va.pool_mode and str(val_src).strip().lower() == "stored":
        print(
            "warning: 验证 candidate_source=stored 不含 holo；native_top1/mean_native_rank 无定义，"
            "选模回退 topk_hit。若需与 docking power 一致，请设 --val_candidate_source stored_plus_native"
        )
    pn = int(args.pose_preview_n)
    if pn > 0:
        debug_lmdb_record_shapes(tr, 0, "train_lmdb_raw")
        debug_pose_dataset_rmsd_preview(tr, pn, "train_pose")
        debug_lmdb_record_shapes(va, 0, "valid_lmdb_raw")
        debug_pose_dataset_rmsd_preview(va, pn, "valid_pose")
    if not va_sanity and len(va) > 0:
        val_pr = va.estimate_pos_rate(max_samples=min(5000, len(va)))
        print(f"valid sampled pos_rate (RMSD<={args.rmsd_positive_thr} labels) ≈ {val_pr:.4f}")
        if val_pr < 1e-5:
            print(
                "warning: 验证集几乎无 RMSD 正样本（不含 holo 槽位时常见），val_acc 易虚高、topk_hit 可能恒为 0；"
                "请检查 LMDB decoy / 坐标系，或开启 --native-pose-valid（默认开）、用 --pose_preview_n 排查"
            )
    if args.random_decoy_prob > 0.0:
        print(
            f"random_decoy_prob={args.random_decoy_prob}: 训练时非 holo 槽位以该概率用刚体+高斯扰动替换 LMDB decoy（numpy 几何，非 RDKit 多构象）"
        )
    if args.pose_label_mode == "native_first" and not args.native_pose_train:
        print("warning: --pose_label_mode native_first 建议配合 --native_pose_train，否则训练集无 holo 槽位，标签会退回 RMSD 规则")
    if (args.lambda_rank_pair > 0.0 or args.lambda_rank_list > 0.0) and (not args.complex_batching):
        print("warning: ranking loss is enabled but --no-complex_batching weakens same-complex comparisons")
    nw = max(0, int(args.num_workers))
    _dl_common: Dict[str, object] = {
        "num_workers": nw,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_pose_samples,
    }
    if nw > 0:
        _dl_common["persistent_workers"] = True
        _dl_common["prefetch_factor"] = 2
        _dl_common["worker_init_fn"] = _dataloader_worker_init
        print(f"DataLoader num_workers={nw} (若仍段错误，请改用 --num_workers 0)")
    else:
        print("DataLoader num_workers=0（主进程加载+collate，避免 worker 段错误）")

    if args.complex_batching:
        if tr.pool_mode:
            tr_groups = tr.group_flat_indices()
            va_groups = va.group_flat_indices()
            tr_batch_sampler = PoseGroupBatchSampler(
                tr_groups,
                complexes_per_batch=args.complexes_per_batch,
                shuffle=True,
                seed=args.seed,
            )
            va_batch_sampler = PoseGroupBatchSampler(
                va_groups,
                complexes_per_batch=args.complexes_per_batch,
                shuffle=False,
                seed=args.seed + 123,
            )
            tl = DataLoader(tr, batch_sampler=tr_batch_sampler, **_dl_common)
            vl = DataLoader(va, batch_sampler=va_batch_sampler, **_dl_common)
            print(
                f"complex batching (variable pool): candidate_source={args.candidate_source}, "
                f"n_train_groups={len(tr_groups)} n_val_groups={len(va_groups)}, "
                f"complexes_per_batch={args.complexes_per_batch}, max_cand/group={max_cand}"
            )
        else:
            tr_batch_sampler = ComplexBatchSampler(
                num_complexes=len(tr._db),
                candidates_per_complex=args.candidates_per_complex,
                complexes_per_batch=args.complexes_per_batch,
                shuffle=True,
                seed=args.seed,
            )
            va_batch_sampler = ComplexBatchSampler(
                num_complexes=len(va._db),
                candidates_per_complex=args.candidates_per_complex,
                complexes_per_batch=args.complexes_per_batch,
                shuffle=False,
                seed=args.seed + 123,
            )
            tl = DataLoader(tr, batch_sampler=tr_batch_sampler, **_dl_common)
            vl = DataLoader(va, batch_sampler=va_batch_sampler, **_dl_common)
            print(
                f"complex batching enabled: complexes_per_batch={args.complexes_per_batch}, "
                f"candidates_per_complex={args.candidates_per_complex}"
            )
    else:
        sampler = None
        if args.balanced_sampling:
            labels = np.asarray([tr[i].score_label for i in range(len(tr))], dtype=np.float32)
            pos = float(labels.mean()) if labels.size > 0 else 0.0
            neg = max(1e-6, 1.0 - pos)
            w_pos = 0.5 / max(pos, 1e-6)
            w_neg = 0.5 / neg
            weights = np.where(labels > 0.5, w_pos, w_neg).astype(np.float64)
            sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(weights), replacement=True)
            print(f"balanced sampling enabled (sample-level): pos_rate={pos:.4f}, w_pos={w_pos:.3f}, w_neg={w_neg:.3f}")
        tl = DataLoader(
            tr,
            batch_size=args.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            **_dl_common,
        )
        vl = DataLoader(
            va,
            batch_size=args.batch_size,
            shuffle=False,
            **_dl_common,
        )

    casf_loader = None
    casf_eval_k = int(args.eval_topk)
    casf_root = _resolve_existing_path(args.casf_valid_root)
    if str(args.selection_metric).strip().lower() == "casf_native_top1":
        if not casf_root:
            raise ValueError("--selection_metric casf_native_top1 需要提供 --casf_valid_root")
        if not bool(args.allow_casf_selection):
            raise ValueError(
                "--selection_metric casf_native_top1 会用 CASF 指标保存 checkpoint。"
                "如果 CASF 是最终测试集，这属于 benchmark tuning；"
                "确需调参/消融时请显式加 --allow_casf_selection。"
            )
    if casf_root and int(args.casf_valid_every) > 0:
        if not os.path.isdir(casf_root):
            raise FileNotFoundError(f"--casf_valid_root 不存在或不是目录: {casf_root}")
        casf_codes = [c.strip().lower() for c in str(args.casf_valid_codes).split(",") if c.strip()]
        casf_ds = CASF2016DockingDataset(
            casf_root,
            rmsd_positive_thr=float(args.rmsd_positive_thr),
            max_decoys_per_complex=int(args.casf_valid_max_decoys_per_complex),
            min_decoys_per_complex=int(args.casf_valid_min_decoys_per_complex),
            codes=casf_codes or None,
        )
        casf_groups = casf_ds.group_flat_indices()
        casf_max_cand = max(len(g) for g in casf_groups) if casf_groups else 1
        casf_eval_k = max(1, min(int(args.eval_topk), int(casf_max_cand)))
        casf_batch_sampler = PoseGroupBatchSampler(
            casf_groups,
            complexes_per_batch=max(1, int(args.casf_valid_complexes_per_batch)),
            shuffle=False,
            seed=int(args.seed) + 777,
        )
        casf_loader = DataLoader(casf_ds, batch_sampler=casf_batch_sampler, **_dl_common)
        print(
            f"CASF external validation enabled: root={casf_root}, n_groups={len(casf_groups)}, "
            f"len_flat={len(casf_ds)}, max_cand/group={casf_max_cand}, every={int(args.casf_valid_every)} epoch(s), "
            f"selection_allowed={bool(args.allow_casf_selection)}"
        )

    model = PoseScoreModel(
        DockingBackbone(
            interface_cutoff=args.dist_dmax,
            use_gradient_checkpointing=bool(args.gradient_checkpointing),
        )
    ).to(device)
    if args.gradient_checkpointing:
        print("gradient_checkpointing: enabled on ligand/pocket EMolGNet towers")
    if not args.no_unified_init and args.unified_init and os.path.isfile(args.unified_init):
        model.backbone.load_towers_from_unified_checkpoint(args.unified_init, strict=False)
        print(f"loaded unified init: {args.unified_init}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = amp.GradScaler("cuda", enabled=bool(args.amp and device.type == "cuda"))
    pos_rate_est = tr.estimate_pos_rate(max_samples=args.pos_weight_estimate_samples)
    pos_weight = float(args.pos_weight)
    if args.auto_pos_weight:
        pos = max(pos_rate_est, 1e-6)
        neg = max(1.0 - pos_rate_est, 1e-6)
        pos_weight = min(neg / pos, float(args.pos_weight_max))
        if pos_rate_est < 1e-5:
            print(
                f"warning: estimated train pos_rate={pos_rate_est:.6f} is extremely low; "
                f"check LMDB decoys / use --native_pose_train (default on) / --no-native_pose_train"
            )
        if pos_weight >= float(args.pos_weight_max) * 0.999:
            print(f"warning: pos_weight hit cap pos_weight_max={args.pos_weight_max}")
        print(f"auto pos_weight from pos_rate={pos_rate_est:.4f}: {pos_weight:.4f}")
    else:
        print(f"manual pos_weight={pos_weight:.4f}, estimated pos_rate={pos_rate_est:.4f}")
    best = -1e9
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    train_log_path = str(args.train_log_csv).strip()
    grad_accum_steps = max(1, int(args.grad_accum_steps))
    train_log_fields = [
        "global_step",
        "optimizer_step",
        "epoch",
        "step_in_epoch",
        "loss",
        "w_bce",
        "w_soft",
        "w_rank_pair",
        "w_rank_list",
        "w_native_top1",
        "w_best_rmsd_top1",
        "w_rmsd_reg",
        "w_geom",
        "w_cross_dist",
        "raw_bce",
        "raw_soft",
        "raw_rank_pair",
        "raw_rank_list",
        "raw_native_top1",
        "raw_best_rmsd_top1",
        "raw_rmsd_reg",
        "raw_contact",
        "raw_dist",
        "raw_cross_dist",
        "lambda_contact",
        "lambda_dist",
        "lambda_cross_dist",
        "pos_weight",
        "lr",
        "batch_size",
        "grad_accum_steps",
        "pos_rate_batch",
        "mean_rmsd_batch",
        "max_rmsd_batch",
    ]
    if train_log_path:
        os.makedirs(os.path.dirname(train_log_path) or ".", exist_ok=True)
        with open(train_log_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=train_log_fields).writeheader()
        print(f"train CSV log: {train_log_path} every {max(1, int(args.train_log_every))} step(s)")
    if grad_accum_steps > 1:
        print(
            f"gradient accumulation enabled: grad_accum_steps={grad_accum_steps}, "
            f"optimizer steps every {grad_accum_steps} micro-batch(es)"
        )
    global_step = 0
    optimizer_step = 0

    for ep in range(args.epochs):
        tr.set_epoch(ep)
        if va.pool_mode:
            va.set_epoch(0)
        if args.complex_batching and isinstance(
            tl.batch_sampler, (ComplexBatchSampler, PoseGroupBatchSampler)
        ):
            tl.batch_sampler.set_epoch(ep)
        if args.complex_batching and isinstance(
            vl.batch_sampler, (ComplexBatchSampler, PoseGroupBatchSampler)
        ):
            vl.batch_sampler.set_epoch(ep)
        model.train()
        pbar = tqdm(tl, desc=f"ep{ep+1}")
        tr_loss = 0.0
        nst = 0
        lambda_contact = _linear_epoch_schedule(ep, args.epochs, args.lambda_contact_start, args.lambda_contact_end)
        lambda_dist = _linear_epoch_schedule(ep, args.epochs, args.lambda_dist_start, args.lambda_dist_end)
        lambda_cross_dist = _linear_epoch_schedule(
            ep,
            args.epochs,
            args.lambda_cross_dist_start,
            args.lambda_cross_dist_end,
        )
        try:
            steps_in_epoch = len(tl)
        except TypeError:
            steps_in_epoch = None
        accum_count = 0
        accum_target = grad_accum_steps
        opt.zero_grad(set_to_none=True)
        for batch_i, batch in enumerate(pbar):
            if accum_count == 0:
                if steps_in_epoch is None:
                    accum_target = grad_accum_steps
                else:
                    accum_target = max(1, min(grad_accum_steps, int(steps_in_epoch) - int(batch_i)))
            lig = batch["lig"].to(device, non_blocking=True)
            pkt = batch["pocket"].to(device, non_blocking=True)
            y = batch["pose_label"].to(device, non_blocking=True)
            with amp.autocast(device.type, enabled=scaler.is_enabled()):
                out = model(lig, pkt)
                loss, md = pose_score_loss(
                    out,
                    y,
                    batch["holo_pos"].to(device, non_blocking=True),
                    batch["holo_pocket_pos"].to(device, non_blocking=True),
                    rmsd=batch["rmsd"].to(device, non_blocking=True),
                    complex_ids=batch["complex_id"],
                    complex_index=batch["complex_index"].to(device, non_blocking=True),
                    is_native=batch["is_native"].to(device, non_blocking=True),
                    pos_weight=pos_weight,
                    lambda_bce=args.lambda_bce,
                    lambda_soft=args.lambda_soft,
                    lambda_rank_pair=args.lambda_rank_pair,
                    lambda_rank_list=args.lambda_rank_list,
                    lambda_best_rmsd_top1=args.lambda_best_rmsd_top1,
                    lambda_rmsd_reg=args.lambda_rmsd_reg,
                    rmsd_reg_max=args.rmsd_reg_max,
                    soft_tau=args.soft_tau,
                    list_tau=args.list_tau,
                    rank_margin=args.rank_margin,
                    rank_rmsd_gap=args.rank_rmsd_gap,
                    rank_pair_focus_rmsd=args.rank_pair_focus_rmsd,
                    lambda_native_top1=args.lambda_native_top1,
                    lambda_contact=lambda_contact,
                    lambda_dist=lambda_dist,
                    lambda_cross_dist=lambda_cross_dist,
                    geom_rmsd_cutoff=args.geom_rmsd_cutoff,
                    geom_rmsd_tau=args.geom_rmsd_tau,
                    contact_cutoff=args.contact_cutoff,
                    dist_dmax=args.dist_dmax,
                )
            if not torch.isfinite(loss):
                print(f"warning: skip non-finite loss={float(loss.detach().float().cpu().item())}")
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                continue
            loss_to_backward = loss / float(accum_target)
            if scaler.is_enabled():
                scaler.scale(loss_to_backward).backward()
            else:
                loss_to_backward.backward()

            accum_count += 1
            end_of_epoch = steps_in_epoch is not None and (batch_i + 1) >= int(steps_in_epoch)
            do_step = accum_count >= accum_target or end_of_epoch
            if do_step:
                if scaler.is_enabled():
                    if float(args.max_grad_norm) > 0.0:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
                    scaler.step(opt)
                    scaler.update()
                else:
                    if float(args.max_grad_norm) > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
                    opt.step()
                opt.zero_grad(set_to_none=True)
                optimizer_step += 1
                accum_count = 0
            tr_loss += float(loss.item())
            nst += 1
            w_bce = float(args.lambda_bce) * float(md["loss_bce"])
            w_soft = float(args.lambda_soft) * float(md["loss_soft"])
            w_rpair = float(args.lambda_rank_pair) * float(md["loss_rank_pair"])
            w_rlist = float(args.lambda_rank_list) * float(md["loss_rank_list"])
            w_native = float(args.lambda_native_top1) * float(md.get("loss_native_top1", 0.0))
            w_best = float(args.lambda_best_rmsd_top1) * float(md.get("loss_best_rmsd_top1", 0.0))
            w_rmsd_reg = float(args.lambda_rmsd_reg) * float(md.get("loss_rmsd_reg", 0.0))
            w_geom = float(lambda_contact) * float(md["loss_contact"]) + float(lambda_dist) * float(md["loss_dist"])
            w_cross_dist = float(lambda_cross_dist) * float(md.get("loss_cross_dist", 0.0))
            global_step += 1
            log_every = max(1, int(args.train_log_every))
            if train_log_path and (global_step == 1 or global_step % log_every == 0):
                rmsd_cpu = batch["rmsd"].float()
                y_cpu = batch["pose_label"].float()
                row = {
                    "global_step": global_step,
                    "optimizer_step": optimizer_step,
                    "epoch": ep + 1,
                    "step_in_epoch": nst,
                    "loss": float(loss.item()),
                    "w_bce": w_bce,
                    "w_soft": w_soft,
                    "w_rank_pair": w_rpair,
                    "w_rank_list": w_rlist,
                    "w_native_top1": w_native,
                    "w_best_rmsd_top1": w_best,
                    "w_rmsd_reg": w_rmsd_reg,
                    "w_geom": w_geom,
                    "w_cross_dist": w_cross_dist,
                    "raw_bce": float(md["loss_bce"]),
                    "raw_soft": float(md["loss_soft"]),
                    "raw_rank_pair": float(md["loss_rank_pair"]),
                    "raw_rank_list": float(md["loss_rank_list"]),
                    "raw_native_top1": float(md.get("loss_native_top1", 0.0)),
                    "raw_best_rmsd_top1": float(md.get("loss_best_rmsd_top1", 0.0)),
                    "raw_rmsd_reg": float(md.get("loss_rmsd_reg", 0.0)),
                    "raw_contact": float(md["loss_contact"]),
                    "raw_dist": float(md["loss_dist"]),
                    "raw_cross_dist": float(md.get("loss_cross_dist", 0.0)),
                    "lambda_contact": float(lambda_contact),
                    "lambda_dist": float(lambda_dist),
                    "lambda_cross_dist": float(lambda_cross_dist),
                    "pos_weight": float(pos_weight),
                    "lr": float(opt.param_groups[0].get("lr", 0.0)),
                    "batch_size": int(y_cpu.numel()),
                    "grad_accum_steps": int(grad_accum_steps),
                    "pos_rate_batch": float(y_cpu.mean().item()) if y_cpu.numel() > 0 else 0.0,
                    "mean_rmsd_batch": float(rmsd_cpu.mean().item()) if rmsd_cpu.numel() > 0 else 0.0,
                    "max_rmsd_batch": float(rmsd_cpu.max().item()) if rmsd_cpu.numel() > 0 else 0.0,
                }
                with open(train_log_path, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=train_log_fields).writerow(row)
            pbar.set_postfix(
                loss=float(loss.item()),
                w_bce=f"{w_bce:.5g}",
                w_soft=f"{w_soft:.5g}",
                w_rpair=f"{w_rpair:.5g}",
                w_rlist=f"{w_rlist:.5g}",
                w_native=f"{w_native:.5g}",
                w_best=f"{w_best:.5g}",
                w_rmsd=f"{w_rmsd_reg:.5g}",
                w_geom=f"{w_geom:.5g}",
                w_xdist=f"{w_cross_dist:.5g}",
                opt_step=optimizer_step,
                accum=f"{accum_count}/{accum_target}",
            )

        vm = evaluate(
            model,
            vl,
            device,
            scaler.is_enabled(),
            topk=eval_k,
            hit_rmsd_thr=float(args.rmsd_positive_thr),
        )
        tr_m = tr_loss / max(1, nst)
        acc_note = ""
        if float(vm.get("pos_rate", 0.0)) < 1e-6:
            acc_note = " (val_acc 为逐点二分类参考；全负标签时易虚高)"
        nat1 = float(vm.get("native_top1_rate", 0.0))
        mnr = float(vm.get("mean_native_rank", 0.0))
        med_nr = float(vm.get("median_native_rank", 0.0))
        print(
            f"epoch {ep+1} train={tr_m:.4f} "
            f"[val主指标] native_top1={nat1:.4f} mean_native_rank={mnr:.3f} median_native_rank={med_nr:.3f} "
            f"top1_rmsd={vm.get('top1_rmsd', 0.0):.4f} top{eval_k}_hit={vm.get('topk_hit_rate', 0.0):.4f} "
            f"best_top{eval_k}_rmsd={vm.get('best_of_topk_rmsd', 0.0):.4f} "
            f"val_acc={vm['acc']:.4f}{acc_note} val_pos_rate={vm['pos_rate']:.4f} "
            f"lam_contact={lambda_contact:.3f} lam_dist={lambda_dist:.3f} lam_xdist={lambda_cross_dist:.3f}"
        )
        casf_vm = None
        do_casf_eval = (
            casf_loader is not None
            and int(args.casf_valid_every) > 0
            and ((ep + 1) % int(args.casf_valid_every) == 0 or ep == 0 or (ep + 1) == int(args.epochs))
        )
        if do_casf_eval:
            casf_vm = evaluate(
                model,
                casf_loader,
                device,
                scaler.is_enabled(),
                topk=casf_eval_k,
                hit_rmsd_thr=float(args.rmsd_positive_thr),
                include_spearman=True,
            )
            print(
                f"  [CASF外部验证] native_top1={casf_vm.get('native_top1_rate', 0.0):.4f} "
                f"mean_native_rank={casf_vm.get('mean_native_rank', 0.0):.3f} "
                f"median_native_rank={casf_vm.get('median_native_rank', 0.0):.3f} "
                f"top1_rmsd={casf_vm.get('top1_rmsd', 0.0):.4f} "
                f"top{casf_eval_k}_hit={casf_vm.get('topk_hit_rate', 0.0):.4f} "
                f"spearman={casf_vm.get('mean_spearman_score_neg_rmsd', 0.0):.4f}"
            )
        metric_name = str(args.selection_metric).strip().lower()
        select_vm = casf_vm if metric_name == "casf_native_top1" and casf_vm is not None else vm
        select_native_rank_ok = True if metric_name == "casf_native_top1" and casf_vm is not None else val_native_rank_ok
        if metric_name == "casf_native_top1" and casf_vm is None:
            sel_score = -1e9
        else:
            sel_score = _checkpoint_selection_score(
                select_vm,
                select_native_rank_ok,
                args.selection_metric,
                spearman_weight=float(args.selection_spearman_weight),
            )
        epoch_ckpt = _per_epoch_checkpoint_path(args.save_path, ep + 1)
        os.makedirs(os.path.dirname(epoch_ckpt) or ".", exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "args": vars(args),
                "val": vm,
                "casf_val": casf_vm,
                "selection_score": float(sel_score),
                "selection_metric": str(args.selection_metric),
                "epoch": int(ep + 1),
                "is_best_so_far": bool(sel_score > best),
            },
            epoch_ckpt,
        )
        print(f"  -> saved epoch ckpt {epoch_ckpt}")
        if sel_score > best:
            best = sel_score
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "val": vm,
                    "casf_val": casf_vm,
                    "selection_score": float(sel_score),
                    "selection_metric": str(args.selection_metric),
                },
                args.save_path,
            )
            print(f"  -> saved best {args.save_path}")

    if str(args.selection_metric).strip().lower() == "topk_hit_rmsd":
        tail = "topk_hit - 0.01*top1_rmsd"
    elif str(args.selection_metric).strip().lower() == "casf_native_top1":
        tail = "CASF native_top1 - 0.02*rank_penalty + spearman tie-break - 0.002*top1_rmsd"
    elif str(args.selection_metric).strip().lower() == "native_top1" or val_native_rank_ok:
        tail = "native_top1 - 0.02*rank_penalty + spearman tie-break - 0.002*top1_rmsd"
    else:
        tail = "topk_hit - 0.01*top1_rmsd"
    print(f"best selection score={best:.4f} ({tail})")


if __name__ == "__main__":
    main()
