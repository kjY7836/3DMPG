from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch_geometric.data import Data

from dockingV3.pdbbind_dataset import (
    ATOM_TYPE,
    RTSample,
    _reorder_conformers_to_reference,
    _stable_conformer_seed,
    _training_random_rt,
)
from dockingV3.test import test_rt_initializer as rt


class _RecordingDataset:
    def __init__(self) -> None:
        self.calls = [0, 0]
        self.generated = {}

    def __len__(self) -> int:
        return len(self.calls)

    def __getitem__(self, idx: int) -> RTSample:
        call = self.calls[idx]
        self.calls[idx] += 1
        cid = f"complex_{idx}"
        native = torch.zeros((3, 3), dtype=torch.float32)
        seed = native + float(idx * 10 + call + 1)
        self.generated[(call, cid)] = seed.clone()
        return RTSample(
            lig=Data(x=torch.full((3,), int(ATOM_TYPE["C"])), pos=seed),
            pocket=Data(x=torch.zeros(3, dtype=torch.long), pos=torch.zeros((3, 3))),
            target_pos=native,
            rec_all_atom_pos=torch.zeros((3, 3)),
            complex_id=cid,
            ligand_path=f"{cid}.sdf",
        )


class _OffsetModel:
    def __call__(self, lig, pocket):
        return {
            "pred_pos": lig.pos + 100.0,
            "t": torch.full((1, 3), 100.0, dtype=lig.pos.dtype, device=lig.pos.device),
        }


class SharedSampleTest(unittest.TestCase):
    def test_training_random_rt_is_rigid_and_stays_inside_translation_ball(self) -> None:
        native = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
        )
        seed = _training_random_rt(native, 5.0)
        translation_radius = torch.linalg.vector_norm(seed.mean(dim=0) - native.mean(dim=0))
        self.assertLessEqual(float(translation_radius), 5.0)
        self.assertTrue(torch.allclose(torch.cdist(seed, seed), torch.cdist(native, native), atol=1.0e-5))

    def test_rt_test_defaults_to_pdbbind_timesplit(self) -> None:
        args = rt.parse_args([])
        self.assertEqual(Path(args.pdbbind_timesplit_file).name, "timesplit_test.txt")
        self.assertEqual(args.model_receptor_kind, "protein")
        self.assertEqual(args.model_protein_receptor_variant, "raw")
        self.assertEqual(args.smina_protein_receptor_variant, "processed")
        self.assertIsNone(args.protein_receptor_variant)
        self.assertEqual(args.smina_rmsd_method, "obrms")
        self.assertEqual(args.model_chain_selection, "equibind")
        self.assertEqual(args.model_chain_radius, 10.0)
        self.assertEqual(args.smina_receptor_kind, "equibind")
        self.assertFalse(hasattr(args, "dataset"))
        self.assertFalse(hasattr(args, "seed_conformer"))

    def test_alternate_ligand_conformers_are_restored_to_reference_order(self) -> None:
        source_native = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        reference_native = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        source_conformer = torch.tensor([[[20.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]])
        reordered = _reorder_conformers_to_reference(source_conformer, source_native, reference_native)
        expected = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]])
        self.assertTrue(torch.equal(reordered, expected))

    def test_conformer_seed_depends_on_complex_id_not_dataset_index(self) -> None:
        first = _stable_conformer_seed(13, "5zcu")
        second = _stable_conformer_seed(13, "5zcu")
        other = _stable_conformer_seed(13, "5ze6")
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertGreater(first, 0)

    def test_obrms_output_parser(self) -> None:
        self.assertAlmostEqual(rt._parse_obrms_rmsd("RMSD native:pose.pdb 2.3456\n"), 2.3456)

    def test_alternate_ligand_reorder_tolerates_sdf_mol2_coordinate_drift(self) -> None:
        source_native = torch.tensor([[0.15, 0.0, 0.0], [1.0, 0.15, 0.0], [2.0, 0.0, 0.15]])
        reference_native = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        atom_types = torch.tensor([ATOM_TYPE["H"], ATOM_TYPE["C"], ATOM_TYPE["N"]])
        source_conformer = torch.tensor([[[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [12.0, 0.0, 0.0]]])
        reordered = _reorder_conformers_to_reference(
            source_conformer,
            source_native,
            reference_native,
            source_atom_types=atom_types,
            reference_atom_types=atom_types,
        )
        self.assertTrue(torch.equal(reordered, source_conformer))

    def test_alternate_ligand_reorder_allows_large_hydrogen_drift_only(self) -> None:
        source_native = torch.tensor([[1.5, 0.0, 0.0], [1.0, 0.15, 0.0], [2.0, 0.0, 0.0]])
        reference_native = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        atom_types = torch.tensor([ATOM_TYPE["H"], ATOM_TYPE["C"], ATOM_TYPE["N"]])
        source_conformer = torch.tensor([[[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [12.0, 0.0, 0.0]]])
        reordered = _reorder_conformers_to_reference(
            source_conformer,
            source_native,
            reference_native,
            source_atom_types=atom_types,
            reference_atom_types=atom_types,
        )
        self.assertTrue(torch.equal(reordered, source_conformer))

        with self.assertRaisesRegex(ValueError, "heavy atom order"):
            _reorder_conformers_to_reference(
                source_conformer,
                source_native,
                reference_native,
                source_atom_types=torch.tensor([ATOM_TYPE["C"], ATOM_TYPE["H"], ATOM_TYPE["N"]]),
                reference_atom_types=torch.tensor([ATOM_TYPE["C"], ATOM_TYPE["H"], ATOM_TYPE["N"]]),
            )

    def test_alternate_ligand_reorder_discards_extra_source_hydrogens(self) -> None:
        source_native = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
        )
        reference_native = source_native[:3].clone()
        source_atom_types = torch.tensor([ATOM_TYPE["C"], ATOM_TYPE["N"], ATOM_TYPE["H"], ATOM_TYPE["H"]])
        reference_atom_types = source_atom_types[:3].clone()
        source_conformer = torch.tensor(
            [[[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [12.0, 0.0, 0.0], [15.0, 0.0, 0.0]]]
        )

        reordered = _reorder_conformers_to_reference(
            source_conformer,
            source_native,
            reference_native,
            source_atom_types=source_atom_types,
            reference_atom_types=reference_atom_types,
        )

        self.assertTrue(torch.equal(reordered, source_conformer[:, :3]))

    def test_alternate_ligand_reorder_rejects_extra_source_heavy_atoms(self) -> None:
        source_native = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
        )
        reference_native = source_native[:3].clone()
        source_atom_types = torch.tensor([ATOM_TYPE["C"], ATOM_TYPE["N"], ATOM_TYPE["H"], ATOM_TYPE["O"]])
        reference_atom_types = source_atom_types[:3].clone()

        with self.assertRaisesRegex(ValueError, "must all be hydrogens"):
            _reorder_conformers_to_reference(
                source_native.unsqueeze(0),
                source_native,
                reference_native,
                source_atom_types=source_atom_types,
                reference_atom_types=reference_atom_types,
            )

    def _run(self, *, run_smina: bool, run_model_smina: bool, smina_only: bool):
        ds = _RecordingDataset()
        captured = {}
        args = SimpleNamespace(
            no_progress=True,
            num_repeats=2,
            run_smina=run_smina,
            run_model_smina=run_model_smina,
            seed=13,
            smina_jobs=1,
            smina_bin="smina",
            smina_only=smina_only,
            smina_receptor_kind="protein",
            smina_protocol="pdbqt",
            diffdock_data_root="",
        )

        def fake_model_rows(batch, out, *, repeat):
            cid = str(batch["complex_id"][0])
            captured[("model", repeat, cid)] = batch["lig"].pos.detach().cpu().clone()
            return [{"method": "model", "repeat": repeat, "complex_id": cid}]

        def fake_smina(**kwargs):
            cid = str(kwargs["complex_id"])
            captured[("smina", kwargs["repeat"], cid)] = kwargs["seed_pos"].clone()
            return {"method": "smina", "repeat": kwargs["repeat"], "complex_id": cid}

        def fake_model_smina(**kwargs):
            cid = str(kwargs["complex_id"])
            captured[("model_smina", kwargs["repeat"], cid)] = kwargs["init_pos"].clone()
            return {"method": "model_smina", "repeat": kwargs["repeat"], "complex_id": cid}

        with (
            patch.object(rt, "_resolve_smina_bin", return_value="smina"),
            patch.object(rt, "_complex_dir", return_value=Path(".")),
            patch.object(rt, "_receptor_path", return_value=Path("receptor.pdb")),
            patch.object(rt, "_symmetry_permutations", return_value=[torch.arange(3)]),
            patch.object(rt, "_rows_from_batch", side_effect=fake_model_rows),
            patch.object(rt, "_run_smina_global", side_effect=fake_smina),
            patch.object(rt, "_run_smina_pose", side_effect=fake_model_smina),
        ):
            rows = rt.run_smina_eval(_OffsetModel(), ds, args, torch.device("cpu"))

        return ds, captured, rows

    def test_diffdock_model_smina_uses_dataset_ligand_template(self) -> None:
        ds = _RecordingDataset()
        ds.calls = [0]
        captured = {}
        args = SimpleNamespace(
            no_progress=True,
            num_repeats=1,
            run_smina=True,
            run_model_smina=True,
            seed=13,
            smina_jobs=1,
            smina_bin="smina",
            smina_only=True,
            smina_receptor_kind="protein",
            smina_protocol="diffdock",
            diffdock_data_root="",
            no_smina_diffdock_rdkit_init=True,
        )

        diffdock_ligand = Path("complex_0_sdf_has_extra_h.sdf")

        def fake_smina(**kwargs):
            captured["smina"] = kwargs
            return {"method": "smina", "repeat": kwargs["repeat"], "complex_id": kwargs["complex_id"]}

        def fake_model_smina(**kwargs):
            captured["model_smina"] = kwargs
            return {"method": "model_smina", "repeat": kwargs["repeat"], "complex_id": kwargs["complex_id"]}

        with (
            patch.object(rt, "_resolve_smina_bin", return_value="smina"),
            patch.object(rt, "_complex_dir", return_value=Path(".")),
            patch.object(rt, "_diffdock_baseline_paths", return_value=(Path("receptor.pdb"), diffdock_ligand, "dataset")),
            patch.object(rt, "_ligand_pos_and_heavy_mask", return_value=(torch.zeros((4, 3)), torch.ones(4, dtype=torch.bool))),
            patch.object(rt, "_symmetry_permutations", return_value=[torch.arange(3)]),
            patch.object(rt, "_run_smina_global", side_effect=fake_smina),
            patch.object(rt, "_run_smina_pose", side_effect=fake_model_smina),
        ):
            rt.run_smina_eval(_OffsetModel(), ds, args, torch.device("cpu"))

        self.assertEqual(captured["smina"]["ligand_template"], diffdock_ligand)
        self.assertEqual(captured["smina"]["target_pos"].shape, (4, 3))
        self.assertEqual(captured["model_smina"]["ligand_template"], Path("complex_0.sdf"))
        self.assertEqual(captured["model_smina"]["target_pos"].shape, (3, 3))
        self.assertEqual(captured["model_smina"]["heavy_mask"].numel(), 3)

    def test_smina_branches_share_each_repeat_complex_sample(self) -> None:
        ds, captured, rows = self._run(run_smina=True, run_model_smina=True, smina_only=False)
        self.assertEqual(ds.calls, [2, 2])
        self.assertEqual(len(rows), 12)
        for repeat in range(2):
            for idx in range(2):
                cid = f"complex_{idx}"
                seed = ds.generated[(repeat, cid)]
                self.assertTrue(torch.equal(captured[("model", repeat, cid)], seed))
                self.assertTrue(torch.equal(captured[("smina", repeat, cid)], seed))
                self.assertTrue(torch.equal(captured[("model_smina", repeat, cid)], seed + 100.0))

    def test_smina_only_model_smina_skips_direct_model_rows(self) -> None:
        ds, captured, rows = self._run(run_smina=False, run_model_smina=True, smina_only=True)
        self.assertEqual(ds.calls, [2, 2])
        self.assertEqual({row["method"] for row in rows}, {"model_smina"})
        self.assertFalse(any(key[0] == "model" for key in captured))

    def test_seed_smina_also_uses_shared_model_baseline_sample(self) -> None:
        ds, captured, rows = self._run(run_smina=True, run_model_smina=False, smina_only=False)
        self.assertEqual(ds.calls, [2, 2])
        self.assertEqual({row["method"] for row in rows}, {"model", "smina"})
        for repeat in range(2):
            for idx in range(2):
                cid = f"complex_{idx}"
                seed = ds.generated[(repeat, cid)]
                self.assertTrue(torch.equal(captured[("model", repeat, cid)], seed))
                self.assertTrue(torch.equal(captured[("smina", repeat, cid)], seed))

    def test_model_smina_uses_predicted_ligand_bounding_box(self) -> None:
        init_pos = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [2.0, 3.0, 4.0]])
        heavy = torch.ones(3, dtype=torch.bool)
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                smina_work_dir=tmp,
                smina_model_box="predicted",
                smina_model_box_padding=5.0,
                smina_autobox_add=4.0,
                smina_num_modes=10,
                smina_exhaustiveness=8,
                smina_cpu=0,
                smina_seed=-1,
                smina_timeout=30.0,
                keep_smina_inputs=False,
                smina_protocol="pdbqt",
            )
            with (
                patch.object(rt, "_prepare_receptor_pdbqt", return_value=Path(tmp) / "receptor.pdbqt"),
                patch.object(rt, "_write_rdkit_pdb_pose"),
                patch.object(rt, "_prepare_ligand_pdbqt"),
                patch.object(rt, "_prepared_to_native_heavy_order", return_value=torch.arange(3)),
                patch.object(rt, "_symmetry_heavy_rmsd", return_value=0.0),
                patch.object(rt, "_symmetry_heavy_oracle_rmsd", return_value=0.0),
                patch.object(rt, "_ranked_pose_metrics", return_value={}),
                patch.object(rt, "_pdbqt_affinity", return_value=-1.0),
                patch.object(rt.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="")) as run,
            ):
                row = rt._run_smina_pose(
                    method="model_smina",
                    smina_bin="smina",
                    ligand_template=Path("ligand.sdf"),
                    receptor=Path("receptor.pdb"),
                    init_pos=init_pos,
                    target_pos=init_pos,
                    heavy_mask=heavy,
                    sym_perms=[torch.arange(3)],
                    complex_id="complex",
                    repeat=0,
                    idx=0,
                    input_source="dataset",
                    args=args,
                )

        cmd = run.call_args.args[0]
        autobox_i = cmd.index("--autobox_ligand")
        padding_i = cmd.index("--autobox_add")
        self.assertTrue(cmd[autobox_i + 1].endswith("00000_model_smina_input.pdbqt"))
        self.assertEqual(cmd[padding_i + 1], "5")
        self.assertEqual(row["smina_mode"], "predicted_ligand_autobox")
        self.assertEqual(row["smina_box_center_x"], 2.0)
        self.assertEqual(row["smina_box_center_y"], 3.0)
        self.assertEqual(row["smina_box_center_z"], 4.0)
        self.assertEqual(row["smina_box_size_x"], 12.0)
        self.assertEqual(row["smina_box_size_y"], 12.0)
        self.assertEqual(row["smina_box_size_z"], 12.0)

    def test_smina_pose_atom_count_mismatch_returns_failed_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                smina_work_dir=tmp,
                smina_model_box="predicted",
                smina_model_box_padding=5.0,
                smina_autobox_add=4.0,
                smina_num_modes=10,
                smina_exhaustiveness=8,
                smina_cpu=0,
                smina_seed=-1,
                smina_timeout=30.0,
                keep_smina_inputs=False,
                smina_protocol="diffdock",
                smina_no_gpu=False,
            )
            row = rt._run_smina_pose(
                method="model_smina",
                smina_bin="gnina",
                ligand_template=Path("ligand.sdf"),
                receptor=Path("receptor.pdb"),
                init_pos=torch.zeros((2, 3)),
                target_pos=torch.zeros((3, 3)),
                heavy_mask=torch.ones(3, dtype=torch.bool),
                sym_perms=[torch.arange(3)],
                complex_id="complex",
                repeat=0,
                idx=0,
                input_source="dataset",
                args=args,
            )

        self.assertEqual(row["smina_status"], "failed")
        self.assertIn("init_pos/heavy mask atom count mismatch", row["smina_error"])

    def test_seed_smina_keeps_receptor_bounding_box(self) -> None:
        init_pos = torch.zeros((3, 3))
        heavy = torch.ones(3, dtype=torch.bool)
        receptor_coords = torch.tensor([[0.0, 0.0, 0.0], [10.0, 20.0, 30.0]])
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                smina_work_dir=tmp,
                smina_model_box="predicted",
                smina_model_box_padding=5.0,
                smina_autobox_add=4.0,
                smina_num_modes=10,
                smina_exhaustiveness=8,
                smina_cpu=0,
                smina_seed=-1,
                smina_timeout=30.0,
                keep_smina_inputs=False,
                smina_protocol="pdbqt",
            )
            receptor_pdbqt = Path(tmp) / "receptor.pdbqt"
            with (
                patch.object(rt, "_pdb_all_coords", return_value=receptor_coords),
                patch.object(rt, "_prepare_receptor_pdbqt", return_value=receptor_pdbqt),
                patch.object(rt, "_write_rdkit_pdb_pose"),
                patch.object(rt, "_prepare_ligand_pdbqt"),
                patch.object(rt, "_prepared_to_native_heavy_order", return_value=torch.arange(3)),
                patch.object(rt, "_symmetry_heavy_rmsd", return_value=0.0),
                patch.object(rt, "_symmetry_heavy_oracle_rmsd", return_value=0.0),
                patch.object(rt, "_ranked_pose_metrics", return_value={}),
                patch.object(rt, "_pdbqt_affinity", return_value=-1.0),
                patch.object(rt.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="")) as run,
            ):
                row = rt._run_smina_pose(
                    method="smina",
                    smina_bin="smina",
                    ligand_template=Path("ligand.sdf"),
                    receptor=Path("receptor.pdb"),
                    init_pos=init_pos,
                    target_pos=init_pos,
                    heavy_mask=heavy,
                    sym_perms=[torch.arange(3)],
                    complex_id="complex",
                    repeat=0,
                    idx=0,
                    input_source="dataset",
                    args=args,
                )

        cmd = run.call_args.args[0]
        autobox_i = cmd.index("--autobox_ligand")
        padding_i = cmd.index("--autobox_add")
        self.assertEqual(cmd[autobox_i + 1], str(receptor_pdbqt))
        self.assertEqual(cmd[padding_i + 1], "4")
        self.assertEqual(row["smina_mode"], "receptor_autobox")
        self.assertEqual(row["smina_box_size_x"], 18.0)
        self.assertEqual(row["smina_box_size_y"], 28.0)
        self.assertEqual(row["smina_box_size_z"], 38.0)


if __name__ == "__main__":
    unittest.main()
