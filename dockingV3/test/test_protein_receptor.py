from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from dockingV3.geometry import rotation_geodesic
from dockingV3.losses import compute_ot_emd, intersection_loss
from dockingV3.pdbbind_dataset import _parse_protein_pdb
from dockingV3.test.test_rt_initializer import _equibind_receptor_pdb, _equibind_source_receptor_path


def _atom_line(serial: int, name: str, chain: str, resseq: int, xyz: tuple[float, float, float]) -> str:
    x, y, z = xyz
    return (
        f"ATOM  {serial:5d} {name:>4s} ALA {chain}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
    )


def _two_chain_pdb(path: Path) -> None:
    lines = []
    serial = 1
    for chain, origin in (("A", 0.0), ("B", 100.0)):
        for name, dx in (("N", 0.0), ("CA", 1.0), ("C", 2.0), ("O", 3.0)):
            lines.append(_atom_line(serial, name, chain, 1, (origin + dx, 0.0, 0.0)))
            serial += 1
    path.write_text("\n".join(lines) + "\n")


class ProteinReceptorTest(unittest.TestCase):
    def _protein_path(self, directory: str) -> Path:
        protein = Path(directory) / "toy_protein.pdb"
        _two_chain_pdb(protein)
        return protein

    def test_equibind_chain_selection_keeps_the_complete_near_chain(self) -> None:
        with TemporaryDirectory() as directory:
            protein = self._protein_path(directory)
            ligand = torch.tensor([[2.0, 1.0, 0.0], [3.0, 1.0, 0.0]])
            residue_types, ca_pos, all_pos, chains = _parse_protein_pdb(
                protein,
                ligand,
                chain_selection="equibind",
                chain_radius=10.0,
            )
        self.assertEqual(chains, ("A",))
        self.assertEqual(tuple(residue_types.shape), (1,))
        self.assertEqual(tuple(ca_pos.shape), (1, 3))
        self.assertEqual(tuple(all_pos.shape), (4, 3))

    def test_equibind_chain_selection_falls_back_to_nearest_chain(self) -> None:
        with TemporaryDirectory() as directory:
            protein = self._protein_path(directory)
            ligand = torch.tensor([[70.0, 0.0, 0.0]])
            _, _, _, chains = _parse_protein_pdb(
                protein,
                ligand,
                chain_selection="equibind",
                chain_radius=10.0,
            )
        self.assertEqual(chains, ("B",))

    def test_all_chain_selection_keeps_every_valid_chain(self) -> None:
        with TemporaryDirectory() as directory:
            protein = self._protein_path(directory)
            _, ca_pos, all_pos, chains = _parse_protein_pdb(
                protein,
                torch.zeros(1, 3),
                chain_selection="all",
                chain_radius=10.0,
            )
        self.assertEqual(chains, ("A", "B"))
        self.assertEqual(tuple(ca_pos.shape), (2, 3))
        self.assertEqual(tuple(all_pos.shape), (8, 3))

    def test_equibind_smina_receptor_keeps_the_selected_complete_chain(self) -> None:
        with TemporaryDirectory() as directory:
            protein = self._protein_path(directory)
            args = SimpleNamespace(
                model_chain_selection="equibind",
                model_chain_radius=10.0,
                smina_work_dir=directory,
            )
            selected = _equibind_receptor_pdb(
                protein,
                torch.tensor([[2.0, 1.0, 0.0], [3.0, 1.0, 0.0]]),
                "toy",
                args,
            )
            atom_lines = [line for line in selected.read_text().splitlines() if line.startswith("ATOM")]

        self.assertEqual(len(atom_lines), 4)
        self.assertEqual({line[21:22] for line in atom_lines}, {"A"})

    def test_equibind_source_receptor_uses_requested_processed_variant(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "toy_protein_processed.pdb"
            processed.write_text("END\n")
            args = SimpleNamespace(smina_protein_receptor_variant="processed")
            resolved = _equibind_source_receptor_path(root, "toy", args)

        self.assertEqual(resolved, processed)

    def test_intersection_uses_batched_receptor_graph_nodes(self) -> None:
        pred = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], requires_grad=True)
        lig_batch = torch.tensor([0, 1])
        receptor = torch.tensor([[0.1, 0.0, 0.0], [100.0, 0.0, 0.0]])
        receptor_batch = torch.tensor([0, 1])
        loss, metrics = intersection_loss(pred, lig_batch, receptor, receptor_batch, sigma=8.0, surface_ct=1.0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreater(float(loss.detach()), 0.0)
        self.assertEqual(metrics["intersection_graphs"], 2.0)
        self.assertIsNotNone(pred.grad)
        self.assertTrue(bool(torch.isfinite(pred.grad).all()))

    def test_ot_solver_normalizes_large_costs_without_changing_loss_scale(self) -> None:
        cost = torch.tensor([[1.0e20, 2.0e20], [2.0e20, 1.0e20]], requires_grad=True)
        loss, plan = compute_ot_emd(cost)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertAlmostEqual(float(plan.sum()), 1.0, places=6)
        self.assertGreater(float(plan[0, 0]), 0.0)
        self.assertGreater(float(plan[1, 1]), 0.0)
        self.assertAlmostEqual(float(loss.detach()), 1.0e20, delta=1.0e14)
        self.assertIsNotNone(cost.grad)
        self.assertTrue(bool(torch.isfinite(cost.grad).all()))

    def test_rotation_geodesic_has_finite_gradient_at_identical_rotations(self) -> None:
        pred = torch.eye(3).unsqueeze(0).requires_grad_(True)
        target = torch.eye(3).unsqueeze(0)
        loss = rotation_geodesic(pred, target).pow(2).mean()
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertIsNotNone(pred.grad)
        self.assertTrue(bool(torch.isfinite(pred.grad).all()))


if __name__ == "__main__":
    unittest.main()
