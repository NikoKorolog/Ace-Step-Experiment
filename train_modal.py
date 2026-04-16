#!/usr/bin/env python3
"""
ACE-Step LoRA Training on Modal (A100)

Runs the fixed-mode LoRA training on an A100 GPU in Modal, then automatically
downloads the resulting LoRA weights to ~/Downloads/<output-name>.

Prerequisites:
    1. Preprocessed tensors in the 'acestep-tensors' volume:
           modal run preprocess_modal.py \\
               --audio-path "female_choir" \\
               --output-subdir "female_choir_preprocessed"

    2. Model checkpoints in 'acestep-checkpoints' volume:
           modal run modal_app.py::download_models

Usage:
    modal run train_modal.py \\
        --tensors-subdir "female_choir_preprocessed" \\
        --output-name "female_choir_lora"

    # With custom hyperparameters:
    modal run train_modal.py \\
        --tensors-subdir "female_choir_preprocessed" \\
        --output-name "female_choir_lora" \\
        --rank 32 \\
        --lr 5e-5 \\
        --epochs 200
"""

import modal
from pathlib import Path
from modal_app import image, volume as checkpoints_volume, CHECKPOINTS_DIR

# ---------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------
tensors_volume = modal.Volume.from_name("acestep-tensors", create_if_missing=True)
lora_volume = modal.Volume.from_name("acestep-lora", create_if_missing=True)

TENSORS_DIR = "/app/tensors"
LORA_DIR = "/app/lora_output"

app = modal.App("acestep-train", image=image)


# ---------------------------------------------------------------------------
# GPU training function
# ---------------------------------------------------------------------------

@app.function(
    gpu="A100-40GB",
    volumes={
        CHECKPOINTS_DIR: checkpoints_volume,
        TENSORS_DIR: tensors_volume,
        LORA_DIR: lora_volume,
    },
    timeout=86400,  # 24 hours max
)
def train_lora_gpu(
    tensors_subdir: str,
    output_name: str,
    model_variant: str = "turbo",
    rank: int = 64,
    alpha: int = 128,
    lr: float = 1e-4,
    epochs: int = 100,
    batch_size: int = 1,
    gradient_accumulation: int = 4,
    save_every: int = 10,
    cfg_ratio: float = 0.15,
    resume_from: str = "",
):
    """Run fixed-mode LoRA training on A100. Tensors come from the
    'acestep-tensors' volume; weights are saved to the 'acestep-lora' volume."""
    import argparse
    import os

    dataset_dir = os.path.join(TENSORS_DIR, tensors_subdir)
    output_dir = os.path.join(LORA_DIR, output_name)
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Tensor directory not found: {dataset_dir}\n"
            f"Run preprocessing first: modal run preprocess_modal.py "
            f"--audio-path ... --output-subdir {tensors_subdir}"
        )

    print(f"[INFO] Dataset:             {dataset_dir}")
    print(f"[INFO] Output:              {output_dir}")
    print(f"[INFO] Model variant:       {model_variant}")
    print(f"[INFO] Rank / alpha:        {rank} / {alpha}")
    print(f"[INFO] LR:                  {lr}")
    print(f"[INFO] Epochs:              {epochs}")
    print(f"[INFO] Batch / grad accum:  {batch_size} / {gradient_accumulation}")
    print(f"[INFO] Save every:          {save_every} epochs")
    print(f"[INFO] CFG ratio:           {cfg_ratio}")

    # Debug: show how Modal resolves the volume path
    tensors_realpath = os.path.realpath(TENSORS_DIR)
    dataset_realpath = os.path.realpath(dataset_dir)
    print(f"[DEBUG] TENSORS_DIR realpath:  {tensors_realpath}")
    print(f"[DEBUG] dataset_dir realpath:  {dataset_realpath}")
    pt_files = [f for f in os.listdir(dataset_dir) if f.endswith(".pt")] if os.path.isdir(dataset_dir) else []
    print(f"[DEBUG] .pt files in dataset:  {len(pt_files)}")

    # path_safety._SAFE_ROOT is set at module import time from os.getcwd().
    # In Modal containers the cwd is /root, so _SAFE_ROOT defaults to /root,
    # rejecting paths under /app.  Additionally, _resolve uses realpath() which
    # follows FUSE volume symlinks outside /app.
    # Fix: patch _resolve to use abspath (no symlink following), then reset
    # the safe root to /app so all volume paths (/app/tensors, /app/lora_output,
    # /app/checkpoints) pass the check.
    import acestep.training.path_safety as _path_safety
    _path_safety._resolve = lambda p: os.path.normpath(os.path.abspath(p))
    _path_safety.set_safe_root("/app")   # cwd in Modal is /root; volumes are under /app

    # Build the args namespace that run_fixed expects (mirrors CLI defaults)
    args = argparse.Namespace(
        subcommand="fixed",
        plain=True,
        yes=True,
        _from_wizard=False,
        # Model
        checkpoint_dir=CHECKPOINTS_DIR,
        model_variant=model_variant,
        base_model=None,
        # Data
        dataset_dir=dataset_dir,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
        # Training
        learning_rate=lr,
        batch_size=batch_size,
        gradient_accumulation=gradient_accumulation,
        epochs=epochs,
        warmup_steps=100,
        weight_decay=0.01,
        max_grad_norm=1.0,
        seed=42,
        shift=3.0,
        num_inference_steps=8,
        optimizer_type="adamw",
        scheduler_type="cosine",
        gradient_checkpointing=False,
        offload_encoder=False,
        cfg_ratio=cfg_ratio,
        # Adapter
        adapter_type="lora",
        rank=rank,
        alpha=alpha,
        dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        attention_type="both",
        # LoKR (unused but expected by build_configs)
        lokr_linear_dim=64,
        lokr_linear_alpha=128,
        lokr_factor=-1,
        lokr_decompose_both=False,
        lokr_use_tucker=False,
        lokr_use_scalar=False,
        lokr_weight_decompose=False,
        # Output / checkpointing
        output_dir=output_dir,
        save_every=save_every,
        resume_from=os.path.join(LORA_DIR, resume_from) if resume_from else None,
        # Logging
        log_dir=None,
        log_every=10,
        log_heavy_every=50,
        sample_every_n_epochs=0,
        # Preprocessing fields (unused here but expected by build_configs)
        preprocess=False,
        audio_dir=None,
        dataset_json=None,
        tensor_output=None,
        max_duration=240.0,
        # Device
        device="cuda",
        precision="bf16",
    )

    from acestep.training_v2.cli.train_fixed import run_fixed
    exit_code = run_fixed(args)
    if exit_code != 0:
        raise RuntimeError(f"Training exited with code {exit_code} — check logs above for [FAIL] messages")

    lora_volume.commit()
    print(f"[OK] LoRA weights committed to Modal volume 'acestep-lora/{output_name}'")

    # Collect the list of output files to report back
    output_files = []
    for root, _dirs, filenames in os.walk(output_dir):
        for fname in sorted(filenames):
            rel = os.path.relpath(os.path.join(root, fname), LORA_DIR)
            output_files.append(rel)

    return {"output_name": output_name, "files": output_files}


# ---------------------------------------------------------------------------
# Local entrypoint — runs training then downloads the result
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    tensors_subdir: str,
    output_name: str = "lora_output",
    model_variant: str = "turbo",
    rank: int = 64,
    alpha: int = 128,
    lr: float = 1e-4,
    epochs: int = 100,
    batch_size: int = 1,
    gradient_accumulation: int = 4,
    save_every: int = 10,
    cfg_ratio: float = 0.15,
    resume_from: str = "",
):
    """
    Train a LoRA adapter on Modal (A100) and download the result to ~/Downloads.

    Args:
        --tensors-subdir       Subdir inside 'acestep-tensors' with .pt files (required)
        --output-name          Name for the LoRA output (default: lora_output)
        --model-variant        turbo / base / sft (default: turbo)
        --rank                 LoRA rank (default: 64)
        --alpha                LoRA alpha (default: 128)
        --lr                   Learning rate (default: 1e-4)
        --epochs               Max training epochs (default: 100)
        --batch-size           Batch size (default: 1)
        --gradient-accumulation  Gradient accumulation steps (default: 4)
        --save-every           Save checkpoint every N epochs (default: 10)
        --cfg-ratio            CFG dropout probability (default: 0.15)
        --resume-from          Checkpoint path inside acestep-lora volume to resume from
                               e.g. "female_choir_lora_300ep/checkpoints/epoch_190_loss_0.7184"
    """
    print(f"\n{'='*60}")
    print("  ACE-Step LoRA Training on Modal  [A100-40GB]")
    print(f"{'='*60}")
    print(f"  Input tensors: acestep-tensors/{tensors_subdir}")
    print(f"  LoRA output:   acestep-lora/{output_name}")
    print(f"  Variant:       {model_variant}")
    print(f"  Rank / alpha:  {rank} / {alpha}")
    print(f"  LR:            {lr}   Epochs: {epochs}")
    print(f"  Batch / accum: {batch_size} / {gradient_accumulation}")
    if resume_from:
        print(f"  Resume from:   acestep-lora/{resume_from}")
    print(f"{'='*60}\n")

    result = train_lora_gpu.remote(
        tensors_subdir=tensors_subdir,
        output_name=output_name,
        model_variant=model_variant,
        rank=rank,
        alpha=alpha,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
        gradient_accumulation=gradient_accumulation,
        save_every=save_every,
        cfg_ratio=cfg_ratio,
        resume_from=resume_from,
    )

    print(f"\n{'='*60}")
    print("  Training complete — downloading LoRA weights")
    print(f"{'='*60}")

    import subprocess
    # modal volume get <vol> <remote_dir> <local_parent> creates <local_parent>/<remote_dir>/
    # So pass ~/Downloads as the destination to get ~/Downloads/<output_name>/
    downloads_dir = Path.home() / "Downloads"
    local_dir = downloads_dir / output_name

    dl = subprocess.run(
        ["modal", "volume", "get", "--force", "acestep-lora", output_name, str(downloads_dir)],
        capture_output=False,
    )

    if dl.returncode == 0:
        files = [f for f in local_dir.rglob("*") if f.is_file()]
        print(f"\n{'='*60}")
        print(f"  Done — {len(files)} file(s) saved to:")
        print(f"  {local_dir}")
        print(f"{'='*60}")
    else:
        print(f"\n[WARN] Automatic download failed (exit {dl.returncode}).")
        print(f"       Run manually:")
        print(f"       modal volume get --force acestep-lora {output_name} ~/Downloads/")

    print()
    print("[INFO] To load this LoRA in ACE-Step, point --lora-path to:")
    print(f"       {local_dir}")
