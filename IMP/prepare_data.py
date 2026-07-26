from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from IMP.data import IMPGroupedDataset, scan_extracted_dataset, write_manifest


IMP_DIR = Path(__file__).resolve().parent


CATEGORY_MEMBERS = {
    1: {
        "individual": "1Relaxed_Structures_Individual_Molecules.zip",
        "pairs": "1Relaxed_Structures_Molecular_Pairs.egg",
    },
    2: {
        "individual": "2Relaxed_Structures_Individual_Molecules.zip",
        "pairs": "2Relaxed_Structures_Molecular_Pairs.zip",
    },
    3: {
        "individual": "3Relaxed_Structures_Individual_Molecules.zip",
        "pairs": "3Relaxed_Structures_Molecular_Pairs.zip",
    },
}


def _extract_nested(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(destination)
        return
    if archive.suffix.lower() == ".egg":
        bsdtar = shutil.which("bsdtar")
        if bsdtar is None:
            raise RuntimeError("extracting category-1 .egg data requires the `bsdtar` command")
        try:
            subprocess.run([bsdtar, "-xf", str(archive), "-C", str(destination)], check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "bsdtar could not extract the category-1 EGG archive; extract it with an ALZip/EGG tool "
                "and place the raw {id}_{configuration}.xyz files under output/pairs"
            ) from exc
        return
    raise ValueError(f"unsupported nested archive: {archive}")


def prepare_archive(outer_archive: Path, category: int, output: Path, *, overwrite: bool = False) -> Path:
    members = CATEGORY_MEMBERS[int(category)]
    output = output.resolve()
    if output != IMP_DIR and IMP_DIR.resolve() not in output.parents:
        raise ValueError(f"prepared data must remain inside {IMP_DIR}, got {output}")
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"output is not empty: {output}; pass --overwrite only if replacement is intended")
    if output.exists() and overwrite:
        for name in ("individual", "pairs"):
            child = output / name
            if child.exists():
                shutil.rmtree(child)
        manifest = output / "manifest.jsonl"
        if manifest.exists():
            manifest.unlink()
    output.mkdir(parents=True, exist_ok=True)
    individual_dir = output / "individual"
    pair_dir = output / "pairs"
    individual_dir.mkdir(exist_ok=True)
    pair_dir.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="imp_prepare_") as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(outer_archive) as outer:
            names = set(outer.namelist())
            for member in members.values():
                if member not in names:
                    raise KeyError(f"{member!r} not found in {outer_archive}")
                outer.extract(member, staging)
        _extract_nested(staging / members["individual"], individual_dir)
        _extract_nested(staging / members["pairs"], pair_dir)

    groups = scan_extracted_dataset(output)
    manifest = output / "manifest.jsonl"
    write_manifest(groups, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract raw IMP XYZ data and build a grouped manifest")
    parser.add_argument("--archive", type=Path, required=True, help="One of the three category ZIP archives")
    parser.add_argument("--category", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate", action="store_true", help="Read and canonicalize every pair after extraction")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = prepare_archive(args.archive, args.category, args.output, overwrite=args.overwrite)
    groups = scan_extracted_dataset(args.output)
    print(f"prepared {len(groups)} molecular-pair groups; manifest={manifest}")
    if args.validate:
        dataset = IMPGroupedDataset(args.output, manifest=manifest, strict=True)
        for index in range(len(dataset)):
            dataset[index]
            if (index + 1) % 500 == 0:
                print(f"validated {index + 1}/{len(dataset)} groups", flush=True)
        print(f"validated all {len(dataset)} groups")


if __name__ == "__main__":
    main()
