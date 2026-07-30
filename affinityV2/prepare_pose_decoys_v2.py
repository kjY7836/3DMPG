from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent


def project_path(*parts: str) -> str:
    return str(PROJECT_ROOT.joinpath(*parts))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the Affinity V2 split and build its matching Vina pose-decoy LMDBs."
    )
    parser.add_argument("--kikd", action="store_true", help="Use Ki/Kd labels and Ki/Kd-specific output paths.")
    parser.add_argument("--pl_root", default=project_path("docking", "data", "r2020"))
    parser.add_argument(
        "--pl_index",
        default=project_path("docking", "data", "r2020", "index", "INDEX_general_PL.2020"),
    )
    parser.add_argument("--casf_root", default=project_path("docking", "data", "CASF-2016"))
    parser.add_argument("--split_dir", default="", help="Override the selected mode's split output directory.")
    parser.add_argument("--output_dir", default="", help="Override the selected mode's decoy LMDB directory.")
    parser.add_argument("--work_dir", default="", help="Override the selected mode's intermediate work directory.")
    parser.add_argument("--train_codes", default="", help="Use explicit train codes and skip split export.")
    parser.add_argument("--valid_codes", default="", help="Use explicit valid codes and skip split export.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--internal_test_fraction", type=float, default=0.0)
    parser.add_argument("--max_samples", type=int, default=None)

    parser.add_argument("--all_workers", type=int, default=64)
    parser.add_argument("--kikd_workers", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0, help="Override the selected mode's worker count.")
    parser.add_argument("--vina_bin", default="vina")
    parser.add_argument("--pythonsh", default="")
    parser.add_argument("--prepare_ligand4", default="")
    parser.add_argument("--prepare_receptor4", default="")
    parser.add_argument("--num_modes", type=int, default=40)
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--energy_range", type=float, default=8.0)
    parser.add_argument("--cpu", type=int, default=1)
    parser.add_argument("--command_timeout", type=float, default=1800.0)
    parser.add_argument("--min_decoys_per_complex", type=int, default=8)
    parser.add_argument("--max_decoys_per_complex", type=int, default=24)
    parser.add_argument("--near_per_complex", type=int, default=4)
    parser.add_argument("--hard_per_complex", type=int, default=8)
    parser.add_argument("--mid_per_complex", type=int, default=8)
    parser.add_argument("--far_per_complex", type=int, default=4)
    parser.add_argument("--max_best_rmsd", type=float, default=6.0)
    parser.add_argument("--min_near_hard_decoys", type=int, default=1)
    parser.add_argument("--near_max", type=float, default=2.0)
    parser.add_argument("--hard_max", type=float, default=4.0)
    parser.add_argument("--mid_max", type=float, default=8.0)
    parser.add_argument("--max_complexes", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--balance_decoy_bins",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args(argv)


def selected_paths(args: argparse.Namespace) -> tuple[str, str, str]:
    if args.kikd:
        split_dir = project_path("docking", "data", "affinity_v2_r2020_kikd_pose_splits")
        output_dir = project_path("docking", "data", "pdbbind_vina_pose_decoys_r2020_kikd")
        work_dir = project_path("docking", "data", "pdbbind_vina_pose_decoys_r2020_kikd_work")
    else:
        split_dir = project_path("docking", "data", "affinity_v2_r2020_pose_splits")
        output_dir = project_path("docking", "data", "pdbbind_vina_pose_decoys_r2020")
        work_dir = project_path("docking", "data", "pdbbind_vina_pose_decoys_r2020_work")
    return (
        args.split_dir or split_dir,
        args.output_dir or output_dir,
        args.work_dir or work_dir,
    )


def run_command(command: List[str]) -> None:
    subprocess.run(command, cwd=PACKAGE_DIR, check=True)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if bool(args.train_codes) != bool(args.valid_codes):
        raise ValueError("--train_codes and --valid_codes must be provided together")
    split_dir, output_dir, work_dir = selected_paths(args)

    if args.train_codes:
        train_codes = args.train_codes
        valid_codes = args.valid_codes
    else:
        export_command = [
            sys.executable,
            str(PACKAGE_DIR / "export_pose_split_codes.py"),
            "--pl_root",
            args.pl_root,
            "--pl_index",
            args.pl_index,
            "--casf_root",
            args.casf_root,
            "--output_dir",
            split_dir,
            "--seed",
            str(args.seed),
            "--val_fraction",
            str(args.val_fraction),
            "--internal_test_fraction",
            str(args.internal_test_fraction),
        ]
        if args.kikd:
            export_command.extend(["--affinity_label_types", "Ki,Kd"])
        if args.max_samples is not None:
            export_command.extend(["--max_samples", str(args.max_samples)])
        run_command(export_command)
        train_codes = str(Path(split_dir) / "train_codes.txt")
        valid_codes = str(Path(split_dir) / "val_codes.txt")

    workers = args.workers if args.workers > 0 else (args.kikd_workers if args.kikd else args.all_workers)
    build_command = [
        sys.executable,
        str(PACKAGE_DIR / "build_pdbbind_vina_train_valid_lmdb.py"),
        "--pdbbind_root",
        args.pl_root,
        "--output_dir",
        output_dir,
        "--work_dir",
        work_dir,
        "--train_codes",
        train_codes,
        "--valid_codes",
        valid_codes,
        "--exclude_casf_root",
        args.casf_root,
        "--vina_bin",
        args.vina_bin,
        "--num_modes",
        str(args.num_modes),
        "--exhaustiveness",
        str(args.exhaustiveness),
        "--energy_range",
        str(args.energy_range),
        "--workers",
        str(workers),
        "--cpu",
        str(args.cpu),
        "--command_timeout",
        str(args.command_timeout),
        "--min_decoys_per_complex",
        str(args.min_decoys_per_complex),
        "--max_decoys_per_complex",
        str(args.max_decoys_per_complex),
        "--near_per_complex",
        str(args.near_per_complex),
        "--hard_per_complex",
        str(args.hard_per_complex),
        "--mid_per_complex",
        str(args.mid_per_complex),
        "--far_per_complex",
        str(args.far_per_complex),
        "--max_best_rmsd",
        str(args.max_best_rmsd),
        "--min_near_hard_decoys",
        str(args.min_near_hard_decoys),
        "--near_max",
        str(args.near_max),
        "--hard_max",
        str(args.hard_max),
        "--mid_max",
        str(args.mid_max),
        "--max_complexes",
        str(args.max_complexes),
        "--balance_decoy_bins" if args.balance_decoy_bins else "--no-balance_decoy_bins",
    ]
    if args.pythonsh:
        build_command.extend(["--pythonsh", args.pythonsh])
    if args.prepare_ligand4:
        build_command.extend(["--prepare_ligand4", args.prepare_ligand4])
    if args.prepare_receptor4:
        build_command.extend(["--prepare_receptor4", args.prepare_receptor4])
    if args.force:
        build_command.append("--force")
    if args.dry_run:
        build_command.append("--dry_run")
    run_command(build_command)


if __name__ == "__main__":
    main()
