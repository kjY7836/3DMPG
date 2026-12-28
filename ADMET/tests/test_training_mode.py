"""Regression checks for dropout in partially frozen ADMET encoders."""
import unittest
import sys
from pathlib import Path

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ADMET.train import (
    ADMETFineTuner,
    configure_encoder_trainability,
    make_scheduler,
    set_training_mode,
    train_epoch,
)


class FrozenEncoderModeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ADMETFineTuner(
            hidden_dim=16, num_layers=3, heads=4, rbf_kernels=8,
            dropout=0.4, use_gradient_checkpointing=True,
        )
        self.loader = DataLoader([
            Data(
                x=torch.tensor([0, 1, 2]),
                pos=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                y=torch.tensor([value]),
            ) for value in (0.2, 0.8)
        ], batch_size=2)

    def test_frozen_prefix_is_deterministic_with_trainable_dropout_enabled(self):
        configure_encoder_trainability(self.model, 1)
        set_training_mode(self.model, frozen_encoder_eval=True)
        outputs = []
        hook = self.model.encoder.layers[1].register_forward_hook(
            lambda _module, _inputs, output: outputs.append(
                tuple(tensor.detach().clone() for tensor in output)
            )
        )
        batch = next(iter(self.loader))
        try:
            with torch.no_grad():
                self.model(batch)
                self.model(batch)
        finally:
            hook.remove()
        # Include coordinates and pair features, not just node embeddings.
        for left, right in zip(outputs[0], outputs[1]):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertFalse(self.model.encoder.layers[0].training)
        self.assertFalse(self.model.encoder.layers[1].training)
        self.assertTrue(self.model.encoder.layers[2].training)
        self.assertTrue(self.model.head.training)
        self.assertTrue(self.model.encoder.layers[2].ffn[2].training)

    def test_epoch_restores_frozen_mode_after_validation_and_preserves_gradients(self):
        configure_encoder_trainability(self.model, 1)
        frozen_before = self.model.encoder.layers[0].lin_q.weight.detach().clone()
        head_before = self.model.head[0].weight.detach().clone()
        optimizer = torch.optim.Adam(
            (p for p in self.model.parameters() if p.requires_grad), lr=1e-3,
        )
        scheduler = make_scheduler(optimizer, 2, 0, 1, 1)
        for _ in range(2):
            self.model.eval()  # evaluate() leaves the entire model in this mode.
            loss = train_epoch(
                self.model, self.loader, optimizer, scheduler, nn.MSELoss(),
                torch.device("cpu"), target_mean=0., target_std=1., grad_clip=5.,
                log_interval=0, description="test", show_progress=False,
                frozen_encoder_eval=True,
            )
            self.assertTrue(torch.isfinite(torch.tensor(loss)))
            self.assertFalse(self.model.encoder.layers[0].training)
            self.assertTrue(self.model.encoder.layers[-1].training)
        torch.testing.assert_close(self.model.encoder.layers[0].lin_q.weight, frozen_before)
        self.assertFalse(torch.equal(self.model.head[0].weight, head_before))
        self.assertTrue(all(p.grad is None for p in self.model.encoder.layers[0].parameters()))
        grads = [p.grad for p in self.model.encoder.layers[-1].parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        self.assertTrue(any(grad.abs().sum() > 0 for grad in grads))

    def test_full_freeze_full_finetune_and_legacy_opt_out(self):
        configure_encoder_trainability(self.model, 0)
        set_training_mode(self.model, frozen_encoder_eval=True)
        self.assertTrue(all(not module.training for module in self.model.encoder.modules()))
        self.assertTrue(self.model.head.training)

        configure_encoder_trainability(self.model, -1)
        set_training_mode(self.model, frozen_encoder_eval=True)
        self.assertTrue(all(module.training for module in self.model.modules()))

        configure_encoder_trainability(self.model, 1)
        set_training_mode(self.model, frozen_encoder_eval=False)
        self.assertTrue(all(module.training for module in self.model.modules()))


if __name__ == "__main__":
    unittest.main()
