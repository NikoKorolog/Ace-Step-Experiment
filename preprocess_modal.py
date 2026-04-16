#!/usr/bin/env python3
"""
ACE-Step Preprocessing on Modal

Runs the two-pass preprocessing pipeline on a Modal GPU.
Audio files are read from within the checkpoints volume (no separate upload needed
if your audio is already there).

Usage:
    # Preprocess audio already in the acestep-checkpoints volume
    modal run preprocess_modal.py \\
        --audio-path "female_choir" \\
        --output-subdir "female_choir_preprocessed"

    # To upload a local folder to the checkpoints volume first:
    modal volume put acestep-checkpoints \\
        "/Volumes/DATASET 1 Drive/Music Data Sets/SUNO-DATA CHOIRS/female_choir" \\
        female_choir

    # Download tensors back to your Mac after preprocessing
    modal volume get acestep-tensors female_choir_preprocessed ~/Downloads/female_choir_preprocessed

Tensors are saved to the Modal volume "acestep-tensors" under the subdir
you specify. The checkpoints volume "acestep-checkpoints" is reused from
the main app (run `modal run modal_app.py::download_models` first if needed).
"""

import modal
from modal_app import image, volume as checkpoints_volume, CHECKPOINTS_DIR

# ---------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------
tensors_volume = modal.Volume.from_name("acestep-tensors", create_if_missing=True)

TENSORS_DIR = "/app/tensors"

app = modal.App("acestep-preprocess", image=image)


# ---------------------------------------------------------------------------
# GPU function
# ---------------------------------------------------------------------------

@app.function(
    gpu="A10G",
    volumes={
        CHECKPOINTS_DIR: checkpoints_volume,
        TENSORS_DIR: tensors_volume,
    },
    timeout=7200,
)
def preprocess_gpu(
    audio_path: str,
    output_subdir: str,
    model_variant: str = "turbo",
    max_duration: float = 240.0,
    max_files: int = 0,
    dataset_json: str = "",
):
    """Two-pass preprocessing on GPU. Reads audio from within the checkpoints volume."""
    import os
    from acestep.training_v2.preprocess import preprocess_audio_files

    # Audio lives inside the already-mounted checkpoints volume
    full_audio_path = os.path.join(CHECKPOINTS_DIR, audio_path).rstrip("/")
    output_dir = os.path.join(TENSORS_DIR, output_subdir)
    os.makedirs(output_dir, exist_ok=True)

    # Resolve dataset JSON path (relative to audio folder if not absolute)
    resolved_json = None
    if dataset_json:
        resolved_json = dataset_json if os.path.isabs(dataset_json) else os.path.join(full_audio_path, dataset_json)
    elif os.path.isfile(os.path.join(full_audio_path, "dataset.json")):
        resolved_json = os.path.join(full_audio_path, "dataset.json")

    print(f"[INFO] Audio path:     {full_audio_path}")
    print(f"[INFO] Output dir:     {output_dir}")
    print(f"[INFO] Model variant:  {model_variant}")
    print(f"[INFO] Max duration:   {max_duration}s")
    print(f"[INFO] Dataset JSON:   {resolved_json or '(none — filename/caption defaults)'}")

    result = preprocess_audio_files(
        audio_dir=full_audio_path,
        output_dir=output_dir,
        checkpoint_dir=CHECKPOINTS_DIR,
        variant=model_variant,
        max_duration=max_duration,
        max_files=max_files if max_files > 0 else None,
        dataset_json=resolved_json,
    )

    tensors_volume.commit()
    print(f"[OK] Tensors committed to volume: {output_dir}")
    return result


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

@app.function(
    gpu="A10G",
    volumes={
        CHECKPOINTS_DIR: checkpoints_volume,
        TENSORS_DIR: tensors_volume,
    },
    timeout=7200,
)
def complete_pass2_gpu(
    output_subdir: str,
    model_variant: str = "turbo",
):
    """Run Pass 2 only on existing .tmp.pt files left by an incomplete preprocessing run."""
    import os
    from pathlib import Path
    from acestep.training_v2.preprocess import _pass2_heavy

    out_path = Path(TENSORS_DIR) / output_subdir
    intermediates = sorted(out_path.glob("*.tmp.pt"))

    if not intermediates:
        print(f"[INFO] No .tmp.pt files found in {out_path} — nothing to do.")
        return {"completed": 0}

    print(f"[INFO] Found {len(intermediates)} .tmp.pt files to complete (Pass 2)")

    completed, failed = _pass2_heavy(
        intermediates=intermediates,
        out_path=out_path,
        checkpoint_dir=CHECKPOINTS_DIR,
        variant=model_variant,
        device="cuda",
        precision="bf16",
        progress_callback=None,
        cancel_check=None,
    )

    tensors_volume.commit()
    print(f"[OK] Pass 2 complete: {completed} succeeded, {failed} failed")
    return {"completed": completed, "failed": failed}


@app.local_entrypoint()
def complete_pass2(
    output_subdir: str,
    model_variant: str = "turbo",
):
    """Complete Pass 2 for an output subdir that only has .tmp.pt files."""
    print(f"\n[INFO] Completing Pass 2 for: acestep-tensors/{output_subdir}")
    result = complete_pass2_gpu.remote(
        output_subdir=output_subdir,
        model_variant=model_variant,
    )
    print(f"[OK] {result['completed']} files completed, {result.get('failed', 0)} failed")
    print(f"\n[INFO] Tensors ready — you can now run:")
    print(f"       modal run train_modal.py --tensors-subdir \"{output_subdir}\" --output-name \"...\"")


@app.local_entrypoint()
def main(
    audio_path: str,
    output_subdir: str = "default",
    model_variant: str = "turbo",
    max_duration: float = 240.0,
    max_files: int = 0,
    dataset_json: str = "",
):
    """
    Preprocess audio from within the 'acestep-checkpoints' Modal volume on a GPU.

    Args:
        --audio-path       Path inside 'acestep-checkpoints' to the audio folder (required)
        --output-subdir    Subdir name inside 'acestep-tensors' for output (default: default)
        --model-variant    turbo / base / sft (default: turbo)
        --max-duration     Max clip length in seconds (default: 240)
        --dataset-json     Filename (or absolute path) of dataset JSON with lyrics/captions.
                           If omitted, auto-detected as 'dataset.json' inside the audio folder.
    """
    print(f"\n{'='*60}")
    print("  ACE-Step Preprocessing on Modal")
    print(f"{'='*60}")
    print(f"  Audio path:    acestep-checkpoints/{audio_path}")
    print(f"  Output subdir: acestep-tensors/{output_subdir}")
    print(f"  Model variant: {model_variant}")
    print(f"  Max duration:  {max_duration}s")
    if dataset_json:
        print(f"  Dataset JSON:  {dataset_json}")
    print(f"{'='*60}\n")

    result = preprocess_gpu.remote(
        audio_path=audio_path,
        output_subdir=output_subdir,
        model_variant=model_variant,
        max_duration=max_duration,
        max_files=max_files,
        dataset_json=dataset_json,
    )

    print(f"\n{'='*60}")
    print("  Preprocessing complete")
    print(f"{'='*60}")
    print(f"  Processed: {result['processed']}/{result['total']}")
    if result.get("failed"):
        print(f"  Failed:    {result['failed']}")
    print(f"\n[INFO] Tensors saved to Modal volume 'acestep-tensors/{output_subdir}'")
    print()
    print("[INFO] To download tensors to your Mac:")
    print(f"       modal volume get acestep-tensors {output_subdir} ~/Downloads/{output_subdir}")
