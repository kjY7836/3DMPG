from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.data import Batch, Data

from IMP.data import IMPGroupedDataset
from IMP.geometry import apply_rt, canonicalize_pair_target
from IMP.losses import match_rt_candidates
from IMP.modeling import IMPModelConfig, IMPPoseModel
from IMP.train import _inject_rt_decoys


def _write_xyz(path: Path, symbols: list[str], pos: torch.Tensor) -> None:
    lines = [str(len(symbols)), "synthetic test"]
    lines.extend(
        f"{symbol} {float(x):.8f} {float(y):.8f} {float(z):.8f}"
        for symbol, (x, y, z) in zip(symbols, pos.tolist())
    )
    path.write_text("\n".join(lines) + "\n")


def test_canonicalization_recovers_pair_frame() -> None:
    a = torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.2, 1.0]])
    b = torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.7, 0.0]])
    angle = torch.tensor(0.7)
    rotation = torch.tensor(
        [[torch.cos(angle), -torch.sin(angle), 0.0], [torch.sin(angle), torch.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    target_a = apply_rt(a, rotation, torch.tensor([4.0, -2.0, 1.0]))
    target_b_canonical = apply_rt(b, torch.eye(3), torch.tensor([2.5, 1.5, 0.3]))
    target_b = apply_rt(target_b_canonical, rotation, torch.tensor([4.0, -2.0, 1.0]))
    result = canonicalize_pair_target(a, b, target_a, target_b)
    assert torch.allclose(result["target_a"], a, atol=1.0e-4)
    assert torch.allclose(result["target_b"], target_b_canonical, atol=1.0e-4)
    assert result["residual_b"].norm() < 1.0e-4


def test_dataset_splits_raw_pair_by_isolated_counts(tmp_path: Path) -> None:
    individual = tmp_path / "individual"
    pairs = tmp_path / "pairs"
    individual.mkdir()
    pairs.mkdir()
    a_symbols = ["C", "N", "H", "H"]
    b_symbols = ["O", "H", "H"]
    a = torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [-0.5, 0.8, 0.0], [-0.5, -0.8, 0.0]])
    b = torch.tensor([[0.0, 0.0, 0.0], [0.7, 0.4, 0.0], [-0.7, 0.4, 0.0]])
    _write_xyz(individual / "mol_1_1.xyz", a_symbols, a)
    _write_xyz(individual / "mol_1_2.xyz", b_symbols, b)
    target = torch.cat([a, b + torch.tensor([3.0, 0.5, 0.2])], dim=0)
    _write_xyz(pairs / "1_1.xyz", a_symbols + b_symbols, target)
    dataset = IMPGroupedDataset(tmp_path)
    sample = dataset[0]
    assert sample["targets"].shape == (1, 7, 3)
    assert sample["a"].x.numel() == 4
    assert sample["b"].x.numel() == 3


def test_dataset_normalizes_exact_reversed_molecule_blocks(tmp_path: Path) -> None:
    individual = tmp_path / "individual"
    pairs = tmp_path / "pairs"
    individual.mkdir()
    pairs.mkdir()
    a_symbols = ["N", "N", "O"]
    b_symbols = ["C", "O", "H", "H"]
    a = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.2, 0.9, 0.0]])
    b = torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [-0.4, 0.8, 0.0], [-0.4, -0.8, 0.0]])
    target_a = a
    target_b = b + torch.tensor([3.0, 0.5, 0.2])
    _write_xyz(individual / "mol_1_1.xyz", a_symbols, a)
    _write_xyz(individual / "mol_1_2.xyz", b_symbols, b)
    _write_xyz(
        pairs / "1_1.xyz",
        b_symbols + a_symbols,
        torch.cat([target_b, target_a], dim=0),
    )
    sample = IMPGroupedDataset(tmp_path, strict=True)[0]
    assert sample["targets"].shape == (1, 7, 3)
    assert torch.allclose(sample["targets"][0, :3], a, atol=1.0e-4)
    assert torch.allclose(sample["targets"][0, 3:], target_b, atol=1.0e-4)


def test_candidate_matching_is_permutation_invariant() -> None:
    a = Batch.from_data_list([Data(x=torch.tensor([1, 1, 1]), pos=torch.zeros(3, 3))])
    b_pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b = Batch.from_data_list([Data(x=torch.tensor([1, 1, 1]), pos=b_pos)])
    target_0 = torch.cat([a.pos, b_pos + 5.0], dim=0)
    target_1 = torch.cat([a.pos, b_pos + 2.0], dim=0)
    pred = torch.stack([b_pos + 2.0, b_pos + 5.0])
    match = match_rt_candidates(pred, a, b, [torch.stack([target_0, target_1])])
    assert match.matched_rmsd.max() < 1.0e-5
    assert match.selected_target_index[0].tolist() == [1, 0]


def test_small_model_rt_and_refiner_forward() -> None:
    torch.manual_seed(7)
    cfg = IMPModelConfig(
        hidden_dim=64,
        num_layers=2,
        refiner_layers=2,
        refiner_recycles=2,
        heads=4,
        cross_heads=4,
        rbf_kernels=16,
        max_candidates=3,
        keypoint_slots=4,
        dropout=0.0,
        max_num_neighbors=16,
    )
    model = IMPPoseModel(cfg, init_weights=None).eval()
    a = Batch.from_data_list(
        [Data(x=torch.tensor([1, 1, 2, 8]), pos=torch.randn(4, 3))]
    )
    b = Batch.from_data_list(
        [Data(x=torch.tensor([1, 7, 0]), pos=torch.randn(3, 3))]
    )
    with torch.no_grad():
        rt = model.forward_rt(a, b, num_candidates=3)
        assert rt["R"].shape == (1, 3, 3, 3)
        assert rt["pred_b_pos"].shape == (3, 3, 3)
        determinant = torch.det(rt["R"])
        assert torch.allclose(determinant, torch.ones_like(determinant), atol=1.0e-4)
        joint = model.build_joint_candidates(a, b, rt)
        refined = model.refine_joint_candidates(joint, add_noise=False)
        assert refined["refined_pos"].shape == joint["pos"].shape
        assert bool(torch.isfinite(refined["refined_pos"]).all())


def test_rt_decoy_moves_only_molecule_b() -> None:
    torch.manual_seed(11)
    joint = {
        "graph_batch": torch.zeros(5, dtype=torch.long),
        "segment": torch.tensor([0, 0, 1, 1, 1]),
        "proposal_per_graph": torch.tensor([0]),
    }
    pos = torch.randn(5, 3)
    decoy, selected = _inject_rt_decoys(
        joint,
        pos,
        ratio=1.0,
        max_angle_deg=180.0,
        max_translation=4.0,
    )
    assert selected.tolist() == [True]
    assert torch.equal(decoy[:2], pos[:2])
    assert not torch.allclose(decoy[2:], pos[2:])
