from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
from torch_geometric.data import Batch, Data

from affinityV2.data import AffinityRow, assert_disjoint_split_codes, make_native_split
from affinityV2.metrics import pose_ranking_metrics
from affinityV2.model import (
    AffinityScorerModel,
    SemanticEncoder,
    conditional_pose_contrastive_loss,
    cross_modal_alignment_loss,
    cross_modal_infonce_loss,
    set_requires_grad,
)
from affinityV2.pose_data import AffinityPoseGroup, collate_affinity_pose_groups


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def main() -> None:
    torch.manual_seed(7)
    duplicate_rows = [
        AffinityRow("same", "/tmp/same-a", 7.0),
        AffinityRow("same", "/tmp/same-b", 7.0),
        AffinityRow("other", "/tmp/other", 6.0),
        AffinityRow("casf", "/tmp/casf", 8.0),
    ]
    duplicate_splits = make_native_split(duplicate_rows, {"casf"}, seed=7, val_fraction=0.5)
    assert_disjoint_split_codes(duplicate_rows, duplicate_splits)
    same_memberships = [
        name for name, indices in duplicate_splits.items() if any(duplicate_rows[i].complex_id == "same" for i in indices)
    ]
    assert_true(len(same_memberships) == 1, "duplicate complex codes must stay in one split")

    model = AffinityScorerModel(
        hidden_dim=64,
        num_layers=2,
        heads=4,
        rbf_kernels=16,
        pair_dim=32,
        pair_rbf_kernels=8,
        atom_pair_emb_dim=16,
        residue_emb_dim=16,
        max_pairs_per_graph=64,
        y_mean=6.0,
        y_std=1.5,
    )
    model.eval()

    assert_true(model.encoder_lig.update_coords is False, "ligand intra encoder must disable coordinate updates")
    assert_true(model.encoder_pocket.update_coords is False, "pocket intra encoder must disable coordinate updates")
    assert_true(all(layer.update_coords is False for layer in model.encoder_lig.layers), "all ligand layers must keep coordinates fixed")
    assert_true(all(layer.update_coords is False for layer in model.encoder_pocket.layers), "all pocket layers must keep coordinates fixed")
    assert_true(hasattr(model, "contrastive_head"), "V2 must define a projection head for native/decoy contrastive learning")
    assert_true(not hasattr(model, "pose_head"), "V2 must not use the legacy scalar pose head")
    assert_true(not hasattr(model, "contact_head"), "V2 must not define a contact auxiliary head")
    assert_true(not hasattr(model, "dist_bin_head"), "V2 must not define a native-distance auxiliary head")

    lig_pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.4, 0.0]],
        dtype=torch.float32,
    )
    pocket_pos = torch.tensor(
        [[2.5, 0.0, 0.0], [3.0, 1.0, 0.0], [8.5, 0.0, 0.0], [2.0, -1.0, 0.0]],
        dtype=torch.float32,
    )
    ligand_graph = Data(
        x=torch.tensor([1, 2, 3]),
        pos=lig_pos.clone(),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
        edge_attr=torch.tensor([0, 0, 1, 1], dtype=torch.long),
    )
    lig = Batch.from_data_list([ligand_graph])
    pocket = Batch.from_data_list(
        [
            Data(
                x=torch.tensor([1, 2, 3, 6]),
                pos=pocket_pos.clone(),
                residue_type=torch.tensor([0, 4, 20, 10]),
                residue_id=torch.tensor([0, 0, 1, 2]),
            )
        ]
    )
    with torch.no_grad():
        out = model(lig, pocket)
        out_without_bonds = model(
            Batch.from_data_list([Data(x=ligand_graph.x, pos=ligand_graph.pos)]),
            pocket,
        )

    assert_true(torch.equal(lig.pos.cpu(), lig_pos), "forward must not mutate ligand coordinates")
    assert_true(torch.equal(pocket.pos.cpu(), pocket_pos), "forward must not mutate pocket coordinates")
    assert_true(out["affinity_pred"].shape == (1,), "affinity_pred must be graph-level pK")
    assert_true(out["affinity_pred_norm"].shape == (1,), "affinity_pred_norm must be graph-level normalized pK")
    assert_true(out["contrastive_z"].shape == (1, 128), "contrastive_z must be a graph-level normalized projection")
    assert_true(
        torch.allclose(out["contrastive_z"].norm(dim=-1), torch.ones(1), atol=1e-5),
        "contrastive_z must be L2 normalized",
    )
    assert_true(out["z_node"].shape == (1, 256), "z_node must be [B, 256]")
    assert_true(out["z_pair"].shape == (1, 256), "z_pair must be [B, 256]")
    assert_true(out["z_complex"].shape == (1, 512), "z_complex must be [B, 512]")
    assert_true("contact_logits" not in out and "dist_logits" not in out, "V2 must not add contact or distance heads")
    assert_true(int(out["valid_pair"].sum().item()) > 0, "toy complex should contain at least one valid native cross pair")
    assert_true(
        torch.allclose(out["affinity_pred"], out_without_bonds["affinity_pred"]),
        "3D affinity model must not consume training-only ligand bonds",
    )

    semantic_encoder = SemanticEncoder(hidden_dim=64, num_layers=2, residue_rbf_kernels=8)
    semantic_encoder.eval()
    with torch.no_grad():
        semantic_out = semantic_encoder(lig, pocket)
        changed_bond_lig = Batch.from_data_list(
            [
                Data(
                    x=ligand_graph.x,
                    edge_index=ligand_graph.edge_index,
                    edge_attr=torch.tensor([1, 1, 0, 0], dtype=torch.long),
                )
            ]
        )
        changed_semantic_out = semantic_encoder(changed_bond_lig, pocket)
    assert_true("affinity_pred" not in semantic_out, "semantic branch must not predict affinity")
    assert_true(not hasattr(semantic_encoder, "affinity_head"), "semantic branch must not define an affinity head")
    assert_true(semantic_out["semantic_z"].shape == (1, 128), "semantic encoder projection must be [B, 128]")
    assert_true(
        torch.allclose(semantic_out["semantic_z"].norm(dim=-1), torch.ones(1), atol=1e-5),
        "semantic encoder projection must be normalized",
    )
    assert_true(
        not torch.allclose(semantic_out["semantic_z"], changed_semantic_out["semantic_z"]),
        "2D bond types must affect the semantic encoder",
    )

    poses = torch.tensor(
        [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.6, 0.8]],
        requires_grad=True,
    )
    semantic = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    complex_index = torch.tensor([0, 0, 1, 1])
    is_native = torch.tensor([True, False, True, False])
    triplet_loss = conditional_pose_contrastive_loss(
        poses,
        semantic,
        complex_index,
        is_native,
        margin=0.4,
        temperature=0.1,
    )
    triplet_loss.backward()
    assert_true(float(triplet_loss.item()) > 0.0, "near-native decoys inside the margin must produce conditional loss")
    assert_true(poses.grad is not None and float(poses.grad.abs().sum().item()) > 0.0, "conditional loss must update 3D poses")
    aligned = cross_modal_alignment_loss(semantic, semantic)
    assert_true(float(aligned.item()) == 0.0, "identical cross-modal projections must have zero alignment loss")
    nce = cross_modal_infonce_loss(semantic, semantic, temperature=0.1)
    assert_true(float(nce.item()) < 1e-3, "well-separated matching complexes must have low InfoNCE loss")

    model.set_training_stage("stage1")
    assert_true(not any(p.requires_grad for p in model.encoder_lig.parameters()), "V1-aligned Stage 1 must freeze ligand encoder")
    assert_true(not any(p.requires_grad for p in model.encoder_pocket.parameters()), "V1-aligned Stage 1 must freeze pocket encoder")
    assert_true(not any(p.requires_grad for p in model.contrastive_head.parameters()), "contrastive head must stay frozen in Stage 1")
    set_requires_grad(semantic_encoder, False)
    assert_true(not any(p.requires_grad for p in semantic_encoder.parameters()), "semantic branch must stay frozen in Stage 1")
    model.set_training_stage("stage1", unfreeze_all=True)
    assert_true(any(p.requires_grad for p in model.encoder_lig.parameters()), "random-init training must be able to unfreeze ligand encoder")
    assert_true(any(p.requires_grad for p in model.encoder_pocket.parameters()), "random-init training must be able to unfreeze pocket encoder")
    model.set_training_stage("stage2")
    set_requires_grad(semantic_encoder, True)
    assert_true(any(p.requires_grad for p in model.contrastive_head.parameters()), "contrastive head must train in Stage 2")
    model.train()
    semantic_encoder.train()
    model.zero_grad(set_to_none=True)
    semantic_encoder.zero_grad(set_to_none=True)
    second_ligand = ligand_graph.clone()
    second_ligand.x = torch.tensor([3, 2, 1])
    second_ligand.edge_attr = torch.tensor([1, 1, 0, 0])
    second_pocket = pocket.to_data_list()[0].clone()
    second_pocket.x = torch.tensor([6, 3, 2, 1])
    second_pocket.residue_type = torch.tensor([10, 20, 4, 0])
    stage2_lig = Batch.from_data_list([ligand_graph.clone(), second_ligand])
    stage2_pocket = Batch.from_data_list([pocket.to_data_list()[0].clone(), second_pocket])
    stage2_out = model(stage2_lig, stage2_pocket)
    stage2_semantic_out = semantic_encoder(stage2_lig, stage2_pocket)
    stage2_nce = cross_modal_infonce_loss(stage2_out["contrastive_z"], stage2_semantic_out["semantic_z"])
    stage2_nce.backward()
    assert_true(
        any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.contrastive_head.parameters()),
        "Stage-2 InfoNCE must update the 3D projection head",
    )
    assert_true(
        any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in semantic_encoder.projection_head.parameters()),
        "Stage-2 InfoNCE must update the semantic projection head",
    )
    assert_true(
        any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.cross_blocks.parameters()),
        "Stage-2 InfoNCE must update the shared 3D backbone",
    )
    model.set_training_stage("calibration")
    assert_true(not any(p.requires_grad for p in model.contrastive_head.parameters()), "contrastive head must stay frozen in calibration")

    no_decoy_loss = conditional_pose_contrastive_loss(
        torch.tensor([[1.0, 0.0]], requires_grad=True),
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([0]),
        torch.tensor([True]),
    )
    assert_true(float(no_decoy_loss.item()) == 0.0, "native-only groups must have zero contrastive loss")
    metrics = pose_ranking_metrics(
        torch.tensor([1.0, 0.5, 1.0, 0.4]),
        complex_index,
        is_native,
        torch.tensor([0.0, 3.0, 0.0, 5.0]),
    )
    assert_true(metrics["rank_accuracy"] == 1.0, "toy native poses should outrank their decoys")
    assert_true(metrics["margin_accuracy"] == 1.0, "toy native-decoy gaps should satisfy the evaluation margin")

    group = AffinityPoseGroup(
        ligands=[
            Data(x=torch.tensor([1, 2, 3]), pos=lig_pos.clone(), complex_id="toy"),
            Data(x=torch.tensor([1, 2, 3]), pos=lig_pos.clone() + torch.tensor([0.5, 0.0, 0.0])),
        ],
        pockets=[
            Data(
                x=torch.tensor([1, 2, 3, 6]),
                pos=pocket_pos.clone(),
                residue_type=torch.tensor([0, 4, 20, 10]),
                residue_id=torch.tensor([0, 0, 1, 2]),
            ),
            Data(
                x=torch.tensor([1, 2, 3, 6]),
                pos=pocket_pos.clone(),
                residue_type=torch.tensor([0, 4, 20, 10]),
                residue_id=torch.tensor([0, 0, 1, 2]),
            ),
        ],
        y_pk=7.0,
        affinity_type_id=1,
        rmsd=[0.0, 3.0],
        is_native=[True, False],
        complex_id="toy",
        semantic_ligand=ligand_graph.clone(),
        semantic_pocket=pocket.to_data_list()[0].clone(),
    )
    pose_batch = collate_affinity_pose_groups([group])
    assert_true(int(pose_batch["is_native"].sum().item()) == 1, "pose group collate must preserve one native")
    assert_true(pose_batch["y_pk"].shape == (2,), "pose-group pK labels must align with flattened poses")
    assert_true(torch.equal(pose_batch["affinity_type_id"], torch.tensor([1, 1])), "pose-group label types must align with flattened poses")
    assert_true(pose_batch["semantic_lig"].num_graphs == 1, "collate must provide one semantic ligand per complex")
    assert_true(pose_batch["semantic_pocket"].num_graphs == 1, "collate must provide one semantic pocket per complex")
    assert_true(pose_batch["semantic_lig"].edge_index.size(1) == 4, "semantic ligand batch must preserve bonds")
    assert_true(getattr(pose_batch["lig"], "edge_attr", None) is None, "flattened 3D poses must not expose ligand bonds")

    model.set_training_stage("stage2b")
    set_requires_grad(semantic_encoder, True)
    model.train()
    semantic_encoder.train()
    model.zero_grad(set_to_none=True)
    semantic_encoder.zero_grad(set_to_none=True)
    anchor_out = model(pose_batch["lig"], pose_batch["pocket"])
    semantic_out = semantic_encoder(pose_batch["semantic_lig"], pose_batch["semantic_pocket"])
    backbone_loss = conditional_pose_contrastive_loss(
        anchor_out["contrastive_z"],
        semantic_out["semantic_z"],
        pose_batch["complex_index"],
        pose_batch["is_native"],
        margin=2.0,
        temperature=0.1,
    )
    backbone_loss.backward()
    assert_true(any(p.grad is not None for p in model.contrastive_head.parameters()), "Stage-2B conditional loss must update the projection head")
    assert_true(any(p.grad is not None for p in model.cross_blocks.parameters()), "Stage-2B conditional loss must update the affinity backbone")
    assert_true(any(p.grad is not None for p in model.encoder_lig.parameters()), "Stage-2B conditional loss must update trainable encoder layers")
    assert_true(any(p.grad is not None for p in semantic_encoder.parameters()), "Stage-2B conditional loss must update the semantic encoder")
    assert_true(all(p.grad is None for p in model.affinity_head.parameters()), "conditional loss must not directly update the scalar affinity head")
    model.set_training_stage("stage3")
    set_requires_grad(semantic_encoder, False)
    assert_true(not any(p.requires_grad for p in model.contrastive_head.parameters()), "Stage-3 affinity fine-tuning must freeze contrastive head")
    assert_true(not any(p.requires_grad for p in semantic_encoder.parameters()), "Stage-3 affinity fine-tuning must freeze semantic encoder")
    print("Affinity V2 design check passed.")


if __name__ == "__main__":
    main()
