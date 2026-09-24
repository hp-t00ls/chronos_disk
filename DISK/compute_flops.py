"""
compute_flops.py
================
Post-hoc FLOPs estimator for DISK, HierarchicalDISK, and AlternSTTransformer.

Usage:
    python compute_flops.py \
        --checkpoint /path/to/model_epochXXX \
        --config     /path/to/.hydra/config.yaml \
        --dataset    INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper \
        --basedir    /home/hippolyte/projects/my_DISK

Requirements:
    pip install fvcore
"""

import argparse
import os
import sys
import torch
import yaml
import json
from omegaconf import OmegaConf
from fvcore.nn import FlopCountAnalysis

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_cfg_from_yaml(path: str):
    with open(path) as f:
        raw = yaml.safe_load(f)
    return OmegaConf.create(raw)

from fvcore.nn.jit_handles import get_shape

def sdpa_flop_jit(inputs, outputs):
    """
    Custom FLOP estimator for aten::scaled_dot_product_attention
    inputs[0] is the Query tensor with shape (Batch, Heads, SeqLen, HeadDim)
    """
    query_shape = get_shape(inputs[0])
    if len(query_shape) < 4:
        return 0
        
    B, H, L, D = query_shape[0], query_shape[1], query_shape[2], query_shape[3]
    
    # QK^T requires (B * H * L * L * D) fused multiply-adds
    # Attn * V requires (B * H * L * L * D) fused multiply-adds
    total_flops = 2 * (B * H * L * L * D)
    return total_flops

def build_dummy_input(B, T, K, C, device):
    """
    Returns (x, missing_mask) matching what feed_forward sends to the model.
    x            : (B, T, K, C)   float32
    missing_mask : (B, T, K)      long (0 = present, 1 = missing)
    """
    x            = torch.randn(B, T, K, C, device=device)
    missing_mask = torch.zeros(B, T, K, dtype=torch.long, device=device)
    return x, missing_mask


def fmt(n: int) -> str:
    if n >= 1e12: return f"{n/1e12:.2f} TFLOPs"
    if n >= 1e9:  return f"{n/1e9:.2f}  GFLOPs"
    if n >= 1e6:  return f"{n/1e6:.2f}  MFLOPs"
    return f"{n:,} FLOPs"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the saved model checkpoint directory.")
    parser.add_argument("--config",     required=True,
                        help="Path to the Hydra config.yaml used during training.")
    parser.add_argument("--dataset",    required=True,
                        help="Dataset name (must match datasets/ folder).")
    parser.add_argument("--basedir",    default=".",
                        help="Project root (default: current directory).")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs",     type=int, default=None,
                        help="Override number of epochs (reads from config if omitted).")
    parser.add_argument("--steps_per_epoch", type=int, default=None,
                        help="Override steps/epoch (reads from dataset size if omitted).")
    parser.add_argument("--device",     default="cpu")
    args = parser.parse_args()

    sys.path.insert(0, args.basedir)

    # ── Load config ──────────────────────────────────────────────────────────
    cfg = load_cfg_from_yaml(args.config)
    device = torch.device(args.device)

    # ── Load dataset constants ────────────────────────────────────────────────
    constant_file_path = os.path.join(
        args.basedir, "datasets", args.dataset, "constants.py"
    )
    from DISK.utils.utils import read_constant_file
    dataset_constants = read_constant_file(constant_file_path)
    print("dataset_constants.DIVIDER =", dataset_constants.DIVIDER)
    
    # ── Build model ───────────────────────────────────────────────────────────
    from DISK.utils.train_fillmissing import construct_NN_model
    skeleton_file_path = None
    if cfg.dataset.get("skeleton_file"):
        skeleton_file_path = os.path.join(
            args.basedir, "datasets", cfg.dataset.skeleton_file
        )
    model = construct_NN_model(cfg, dataset_constants, skeleton_file_path, device)

    is_w0_frozen = False
    frozen_forward_flops = 0

    if cfg.network.type == 'hierarchical_disk' and getattr(cfg.network, 'freeze_w0', False):
        if hasattr(model, 'pk_encoder'):
            for param in model.pk_encoder.parameters():
                param.requires_grad = False
            is_w0_frozen = True
            print("[INFO] freeze_w0=True: froze model.pk_encoder parameters.")

    elif cfg.network.type == 'chronos_disk' and getattr(cfg.network, 'freeze_time_attn', False):
        for block in model.blocks:
            for param in block.time_attn.parameters():
                param.requires_grad = False
        is_w0_frozen = True   # reuse the flag — means "some module is frozen"
        print("[INFO] freeze_time_attn=True: froze all block.time_attn parameters.")

   # Determine expected dummy input shapes depending on model class
    if cfg.network.type == "hierarchical_disk":
        T = model.pk_encoder.max_seq_len
        K = model.transformer_model.proj_input.n_keypoints
        C = model.pk_encoder.in_proj.in_features  # Coordinates + Mask channel (4)

    elif hasattr(model, "proj_input"):
        # Standard TransformerModel path
        T = model.proj_input.max_seq_len
        K = model.proj_input.n_keypoints
        C = model.proj_input.input_size

    elif cfg.network.type == "chronos_disk" or hasattr(model, "n_keypoints"):
        # AlternSTTransformer path (using your cleaned-up Option B code)
        T = model.max_seq_len
        K = model.n_keypoints
        C = model.input_size   # in_proj.in_features; the patch embedding has no such layer

    else:
        raise ValueError(f"Cannot infer input shape for model type: {cfg.network.type}")
    
    B = args.batch_size
    
    B = args.batch_size
    
    print(f"[FLOPS-DUMMY] B={B}, T={T}, K={K}, C={C}")

    # ── Load checkpoint weights ───────────────────────────────────────────────
    ckpt_path = None
    for item in os.listdir(args.checkpoint):
        if item.startswith("model_epoch") and not item.endswith("txt"):
            ckpt_path = os.path.join(args.checkpoint, item)
            break
    if ckpt_path:
        from DISK.utils.utils import load_checkpoint
        load_checkpoint(model, None, ckpt_path, device, scheduler=None, cfg=cfg)
        print(f"[INFO] Loaded weights from: {ckpt_path}")
    else:
        print("[WARNING] No checkpoint found, using random weights.")

    model.eval()
    model.to(device)

    # ── Dummy input ───────────────────────────────────────────────────────────
    x, missing_mask = build_dummy_input(B, T, K, C, device)

    # ── FLOPs per forward pass ────────────────────────────────────────────────
    flops_per_forward = None

    flops_analysis = FlopCountAnalysis(model, (x, missing_mask))
    
    # Teach fvcore how to count the native attention blocks
    flops_analysis.set_op_handle("aten::scaled_dot_product_attention", sdpa_flop_jit)

    # Now you can safely leave warnings on to monitor other gaps
    flops_analysis.unsupported_ops_warnings(True)
    flops_analysis.uncalled_modules_warnings(True)
    
    flops_per_forward = flops_analysis.total()

    print("\n>>> OPERATOR BREAKDOWN:")
    for op, count in flops_analysis.by_operator().items():
        print(f"  {op:<25}: {fmt(count)}")

    print(f"\n{'='*55}")
    print(f"  FLOPs per FORWARD pass (batch={B}): {fmt(flops_per_forward)}")
    print(f"  FLOPs per FORWARD pass (per sample): {fmt(flops_per_forward // B)}")

    # ── Parameter count ───────────────────────────────────────────────────────
    total_params   = sum(p.numel() for p in model.parameters())
    trainable      = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen         = total_params - trainable

    print(f"\n{'='*55}")
    print(f"  PARAMETER COUNT")
    print(f"  Total params    : {total_params:,}")
    print(f"  Trainable       : {trainable:,}  ({100*trainable/total_params:.1f}%)")
    print(f"  Frozen          : {frozen:,}  ({100*frozen/total_params:.1f}%)")

    # ── Estimate TOTAL training FLOPs ─────────────────────────────────────────
    if flops_per_forward is not None:
        epochs         = args.epochs or cfg.training.epochs
        # steps per epoch = dataset size / batch_size
        # if not given, try to infer from dataset
        steps_per_epoch = args.steps_per_epoch
        if steps_per_epoch is None:
            try:
                from DISK.utils.dataset_utils import load_datasets
                from DISK.utils.transforms import init_transforms
                transforms, _ = init_transforms(
                    cfg, dataset_constants.KEYPOINTS, dataset_constants.DIVIDER,
                    dataset_constants.SEQ_LENGTH, args.basedir, "/tmp"
                )
                train_ds, _, _ = load_datasets(
                    dataset_name=args.dataset,
                    dataset_constants=dataset_constants,
                    transform=transforms,
                    dataset_type="supervised",
                    suffix="_w-0-nans",
                    root_path=args.basedir,
                    outputdir="/tmp",
                    skeleton_file=skeleton_file_path,
                    label_type="all",
                    verbose=0,
                )
                print("X shape:", train_ds[0]["X"].shape)
                steps_per_epoch = max(1, len(train_ds) // B)
                print(f"\n  Dataset size    : {len(train_ds):,} samples")
            except Exception as e:
                print(f"\n[WARNING] Could not load dataset to infer steps/epoch: {e}")
                print("          Pass --steps_per_epoch manually.")
                steps_per_epoch = None

        if steps_per_epoch is not None:
            total_steps = epochs * steps_per_epoch

            # ── CALCULATE PEFT BACKWARD PASS OVERHEAD ──
            flops_per_step_fwd = flops_per_forward
            
            # Check if we are dealing with a chronos model freezing time attention
            is_time_attn_frozen = cfg.network.type == "chronos_disk" and cfg.network.get("freeze_time_attn", False)
            
            if is_time_attn_frozen:
                module_dict = flops_analysis.by_module()
                # Sum up the forward pass cost of all time_attn submodules
                time_attn_fwd_flops = sum(v for k, v in module_dict.items() if k.endswith("time_attn"))
                
                # Non-frozen layers cost 2x, internal frozen layers cost 1x
                # Formula: 2 * (Total) - 1 * (Frozen)
                flops_per_step_bwd = (2 * flops_per_forward) - time_attn_fwd_flops
                print(f"[INFO] Detected frozen time_attn. Adjusted backward pass footprint.")
            else:
                # Default fallback rule of thumb
                flops_per_step_bwd = 2 * flops_per_forward
                
            flops_per_step_total = flops_per_step_fwd + flops_per_step_bwd
            total_training_flops = flops_per_step_total * total_steps

            print(f"\n{'='*55}")
            print(f"  TOTAL TRAINING FLOPs ESTIMATE")
            print(f"  Epochs              : {epochs:,}")
            print(f"  Steps per epoch     : {steps_per_epoch:,}")
            print(f"  Total steps         : {total_steps:,}")
            print(f"  FLOPs/step (fwd)    : {fmt(flops_per_step_fwd)}")
            print(f"  FLOPs/step (bwd≈2×) : {fmt(flops_per_step_bwd)}")
            print(f"  FLOPs/step (total)  : {fmt(flops_per_step_total)}")
            print(f"\n  >>> TOTAL TRAINING   : {fmt(total_training_flops)}")

            # ── Save results ──────────────────────────────────────────────────
            results = {
                "model_type"              : cfg.network.type,
                "dataset"                 : args.dataset,
                "batch_size"              : B,
                "seq_len"                 : T,
                "n_keypoints"             : K,
                "epochs"                  : epochs,
                "steps_per_epoch"         : steps_per_epoch,
                "total_steps"             : total_steps,
                "params_total"            : total_params,
                "params_trainable"        : trainable,
                "params_frozen"           : frozen,
                "flops_per_forward_batch" : flops_per_forward,
                "flops_per_sample_fwd"    : flops_per_forward // B,
                "flops_per_step_total"    : flops_per_step_total,
                "total_training_flops"    : total_training_flops,
                "total_training_flops_fmt": fmt(total_training_flops),
            }
            out_path = os.path.join(args.checkpoint, "flops_estimate.json")
            with open(out_path, "w") as f:
                json.dump(results, f, indent=4)
            print(f"\n  Saved to: {out_path}")

    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()