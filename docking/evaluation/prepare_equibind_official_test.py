"""Prepare raw and processed PDBBind complexes for the EquiBind test split."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def link(source, target):
    if target.is_symlink():
        if target.resolve() == source.resolve():
            return
        target.unlink()
    target.symlink_to(source)


def reduce_protein(mode, source, output, log):
    with output.open("wb") as stream:
        result = subprocess.run(["reduce", mode, source], stdout=stream, stderr=log)
    if result.returncode:
        # Some Reduce builds return nonzero even after writing a complete PDB.
        if not any(line.startswith(b"END") for line in output.read_bytes().splitlines()[-50:]):
            result.check_returncode()
        print(f"Warning: reduce {mode} exited {result.returncode}. See {log.name}", file=sys.stderr)


def prepare(source, dest, cid):
    dest.mkdir(parents=True, exist_ok=True)
    raw = source / f"{cid}_protein.pdb"
    if not raw.is_file():
        raise FileNotFoundError(raw)
    link(raw, dest / raw.name)
    ligands = [source / f"{cid}_ligand.{ext}" for ext in ("sdf", "mol2")]
    if not any(path.is_file() for path in ligands):
        raise FileNotFoundError(f"Missing ligand SDF or MOL2 for {cid}")
    for ligand in ligands:
        if ligand.is_file():
            link(ligand, dest / ligand.name)

    processed = dest / f"{cid}_protein_processed.pdb"
    if processed.is_file() and processed.stat().st_size:
        return
    converted = dest / f"{cid}_protein_obabel.pdb"
    subprocess.run(["obabel", raw, "-O", converted], check=True)
    with TemporaryDirectory(dir=dest) as tmp, (dest / f"{cid}_reduce.log").open("wb") as log:
        trimmed = Path(tmp) / "trimmed.pdb"
        final = Path(tmp) / "processed.pdb"
        reduce_protein("-Trim", converted, trimmed, log)
        reduce_protein("-HIS", trimmed, final, log)
        final.replace(processed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = {p.name: p for p in args.source.resolve(strict=True).glob("*/*") if p.is_dir()}
    ids = args.split.read_text().split()
    for cid in ids:
        if cid not in sources:
            raise FileNotFoundError(f"Missing PDBBind complex {cid} under {args.source}")
        prepare(sources[cid], args.output / cid, cid)
    print(f"Prepared {len(ids)} EquiBind test complexes under {args.output}")


if __name__ == "__main__":
    main()
