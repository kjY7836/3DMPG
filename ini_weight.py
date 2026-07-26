"""Save initialized encoder weights from the current UnifiedPretrainingModel.

Mirrors the EMolGNet hyper-parameters used by models/unified_model.py and writes
an encoder-only checkpoint with encoder.* keys by default. This default can be
loaded by affinity / dockingV3 and is also recognized by the conformation
generation fine-tuner, which maps encoder.* to backbone.encoder.*. Use
--no-keep-prefix only when a bare EMolGNet encoder state_dict is required.
"""

import argparse
from typing import Dict

import torch
from models.unified_model import UnifiedPretrainingModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate an initialized checkpoint that only contains encoder weights."
    )
    parser.add_argument(
        "--output",
        default="unified_encoder_init_prefixed.pt",
        help="Output checkpoint path.",
    )
    parser.add_argument(
        "--keep-prefix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep keys as encoder.* so downstream loaders can recognize the checkpoint. "
            "Use --no-keep-prefix to save model.encoder.state_dict() with bare EMolGNet keys."
        ),
    )
    parser.add_argument("--hidden-dim", "--hidden_dim", dest="hidden_dim", type=int, default=512)
    parser.add_argument("--num-layers", "--num_layers", dest="num_layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--r-cut", "--r_cut", dest="r_cut", type=float, default=5.0)
    parser.add_argument("--max-num-neighbors", "--max_num_neighbors", dest="max_num_neighbors", type=int, default=32)
    parser.add_argument("--rbf-kernels", "--rbf_kernels", dest="rbf_kernels", type=int, default=96)
    parser.add_argument("--rbf-start", "--rbf_start", dest="rbf_start", type=float, default=0.0)
    parser.add_argument("--rbf-std-width", "--rbf_std_width", dest="rbf_std_width", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--gradient-checkpointing",
        "--gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_true",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model = UnifiedPretrainingModel(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        r_cut=args.r_cut,
        max_num_neighbors=args.max_num_neighbors,
        rbf_kernels=args.rbf_kernels,
        rbf_start=args.rbf_start,
        rbf_std_width=args.rbf_std_width,
        dropout=args.dropout,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )

    if args.keep_prefix:
        encoder_state_dict: Dict[str, torch.Tensor] = {
            key: value
            for key, value in model.state_dict().items()
            if key.startswith("encoder.")
        }
    else:
        encoder_state_dict = model.encoder.state_dict()

    torch.save(encoder_state_dict, args.output)
    print(f"saved encoder-only weights to {args.output}")
    print(f"num tensors: {len(encoder_state_dict)}")
    print(
        "config: "
        f"hidden_dim={args.hidden_dim}, layers={args.num_layers}, heads={args.heads}, "
        f"r_cut={args.r_cut}, rbf_kernels={args.rbf_kernels}, dropout={args.dropout}, "
        f"keep_prefix={args.keep_prefix}"
    )


if __name__ == "__main__":
    main()
