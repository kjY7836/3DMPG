"""Check the single-property training interface and explicit hydrogen pipeline."""
import tempfile
from unittest.mock import patch
import unittest
import sys
from pathlib import Path

from rdkit import Chem

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ADMET.smiles_to_3d import generate_conformers
from ADMET import run_all_tasks
from ADMET.train import ADMET3DDataset, TASKS, parse_args


class PaperSettingsTest(unittest.TestCase):
    def test_hydrogen_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ethanol.sdf"
            mol = generate_conformers("CCO", num_confs=1)
            Chem.MolToMolFile(mol, str(path))
            loaded = ADMET3DDataset._read_sdf(path)
            self.assertEqual(sum(a.GetAtomicNum() == 1 for a in loaded.GetAtoms()), 6)

    def test_single_property_defaults(self):
        self.assertEqual(len(TASKS), 11)
        for task in TASKS:
            with self.subTest(task=task):
                args = parse_args(["--task", task])
                self.assertEqual(args.test_conformer_mode, "mean")
                self.assertEqual(args.split_seed, 42)
                self.assertEqual(args.lr_decay, 0.995)
                self.assertEqual(args.patience, 40)
        ames = parse_args(["--task", "ames"])
        self.assertEqual((ames.ranking_weight, ames.ema_decay), (0.03, 0.99))
        self.assertEqual(ames.classification_threshold_mode, "val_f1")
        ppb = parse_args(["--task", "ppb"])
        self.assertEqual((ppb.trainable_encoder_layers, ppb.regression_head), (4, "sigmoid"))
        self.assertTrue(ppb.frozen_encoder_eval)

    def test_scis_selected_runs(self):
        logd = parse_args(["--task", "logd"])
        self.assertEqual((logd.epochs, logd.lr, logd.dropout, logd.weight_decay),
                         (110, 1e-4, 0.15, 1e-5))
        bbb = parse_args(["--task", "bbb"])
        self.assertEqual((bbb.lr_schedule, bbb.ema_decay, bbb.val_conformer_mode),
                         ("cosine", 0.99, "mean"))
        self.assertEqual(bbb.classification_threshold_mode, "val_f1")
        self.assertTrue(bbb.fixed_test_threshold)
        self.assertEqual(bbb.classification_threshold, 0.5)
        self.assertFalse(parse_args(["--task", "ames"]).fixed_test_threshold)
        self.assertEqual(parse_args(["--task", "solubility"]).seed, 45)
        self.assertEqual(parse_args(["--task", "mouse_mic_cl"]).seed, 43)

    def test_batch_matches_individual(self):
        with patch("sys.argv", ["run_all_tasks.py", "--device", "cpu"]):
            args = run_all_tasks.parse_args()
        self.assertEqual(set(args.tasks), set(TASKS))
        for task in TASKS:
            with self.subTest(task=task):
                command = run_all_tasks.build_command(task, run_all_tasks.TASK_CONFIGS[task], args)
                self.assertEqual(parse_args(command[2:]),
                                 parse_args(["--task", task, "--device", "cpu"]))

    def test_explicit_overrides(self):
        with patch("sys.argv", ["run_all_tasks.py", "--train-seed", "0",
                               "--num-workers", "0", "--eval-batch-size", "8"]):
            args = run_all_tasks.parse_args()
        command = run_all_tasks.build_command("solubility", run_all_tasks.TASK_CONFIGS["solubility"], args)
        resolved = parse_args(command[2:])
        self.assertEqual((resolved.seed, resolved.num_workers, resolved.eval_batch_size), (0, 0, 8))
        self.assertEqual(resolved.split_seed, 42)


if __name__ == "__main__":
    unittest.main()
