"""
ACE-Step Gradio UI on Modal

FIRST TIME SETUP — run this once to download models into the volume:
    modal run modal_app.py::download_models

Then deploy the web server:
    modal deploy modal_app.py

Access the live URL printed after deployment.

GPU options: A10G (24 GB), A100-40GB, A100-80GB, H100
Adjust `gpu=` below based on which LM model you want to use:
  - No LM / 0.6B  → A10G is fine
  - 1.7B LM       → A10G is fine
  - 4B LM         → A100-40GB recommended
"""

import modal

# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install(
        "git",
        "ffmpeg",
        "libsndfile1",
        "libsm6",
        "libxext6",
        "libxrender-dev",
        "build-essential",
        "wget",
        "curl",
        "ninja-build",
    )
    # Install PyTorch first (large wheel, separate layer for better caching)
    .run_commands(
        "pip install --no-cache-dir "
        "torch==2.10.0+cu128 "
        "torchvision==0.25.0+cu128 "
        "torchaudio==2.10.0+cu128 "
        "--extra-index-url https://download.pytorch.org/whl/cu128"
    )
    # Core Python dependencies
    .pip_install(
        "transformers>=4.51.0,<4.58.0",
        "diffusers",
        "gradio==6.2.0",
        "matplotlib>=3.7.5",
        "scipy>=1.10.1",
        "soundfile>=0.13.1",
        "loguru>=0.7.3",
        "einops>=0.8.1",
        "accelerate>=1.12.0",
        "fastapi>=0.110.0",
        "uvicorn[standard]>=0.27.0",
        "numba>=0.63.1",
        "vector-quantize-pytorch>=1.27.15",
        "torchao>=0.14.1,<0.16.0",
        "toml",
        "modelscope",
        "safetensors==0.7.0",
        "peft>=0.18.0",
        "lycoris-lora",
        "lightning>=2.0.0",
        "tensorboard>=2.0.0",
        "python-dotenv",
        "typer-slim>=0.21.1",
        "diskcache",
        "hatchling",
        "xxhash",
    )
    # Copy the repo into /app
    # flash-attn is intentionally omitted — it takes 1+ hour to compile from
    # source with no pre-built wheel for torch 2.10+cu128.
    # The LM backend is set to "pt" (pure PyTorch) which doesn't need it.
    .add_local_dir(
        ".",
        "/app",
        copy=True,
        ignore=[
            ".git",
            ".venv",
            "**/__pycache__",
            "**/*.pyc",
            "checkpoints",        # kept in the persistent Volume
            "gradio_outputs",
            "node_modules",
            "*.7z",
            "*.zip",
        ],
    )
    # Install the bundled nano-vllm package and the main ace-step package
    .run_commands(
        "pip install --no-cache-dir -e /app/acestep/third_parts/nano-vllm",
        "pip install --no-cache-dir -e /app",
    )
)

# ---------------------------------------------------------------------------
# Persistent volume for model checkpoints (~20-40 GB)
# Re-used across all runs so models are only downloaded once.
# ---------------------------------------------------------------------------
volume = modal.Volume.from_name("acestep-checkpoints", create_if_missing=True)

CHECKPOINTS_DIR = "/app/checkpoints"
GRADIO_PORT = 7860

# ---------------------------------------------------------------------------
# Modal App
# ---------------------------------------------------------------------------
app = modal.App("acestep-gradio", image=image)


@app.function(
    volumes={CHECKPOINTS_DIR: volume},
    timeout=3600,   # downloads can take a while
)
def download_models():
    """
    One-time setup: downloads model weights into the persistent volume.

    Run with:
        modal run modal_app.py::download_models

    Downloads:
      - acestep-v15-turbo  (DiT model, ~10 GB)
      - acestep-5Hz-lm-1.7B-v4-fix  (LM model, ~4 GB)

    After this completes the web server will start without needing to download.
    """
    import subprocess
    import os

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    # Download the main DiT model + default LM (acestep-v15-turbo + 1.7B LM)
    # No args = downloads the main model bundle. --dir points to the volume mount.
    print("Downloading main model bundle (DiT + LM)...")
    subprocess.run(
        [
            "python", "-m", "acestep.model_downloader",
            "--dir", CHECKPOINTS_DIR,
        ],
        cwd="/app",
        check=True,
    )

    # Persist changes to the volume
    volume.commit()
    print("Done! Models are saved to the volume. You can now deploy the web server.")


@app.function(
    gpu="A100-40GB",      # 40 GB VRAM — more headroom for DiT + LM
    volumes={CHECKPOINTS_DIR: volume},
    timeout=3600,         # allow long generation sessions
)
@modal.web_server(GRADIO_PORT, startup_timeout=300)
def run_gradio():
    """
    Starts the ACE-Step Gradio interface and exposes it on GRADIO_PORT.
    Run `download_models` first so the volume is pre-populated.
    """
    import subprocess
    import os

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    cmd = [
        "python",
        "acestep/acestep_v15_pipeline.py",
        "--server-name", "0.0.0.0",
        "--port", str(GRADIO_PORT),
        "--download-source", "huggingface",
        # "vllm" backend: uses nano-vllm + flash-attn (auto-installed by nano-vllm).
        "--backend", "vllm",
        # Models pre-initialize on container startup so they are ready when
        # the UI loads. This adds ~3 min to cold start but eliminates the
        # "Initialize Service" step and prevents lazy-init race conditions.
        "--init_service", "true",
        "--config_path", "acestep-v15-turbo",
        "--lm_model_path", "acestep-5Hz-lm-1.7B-v4-fix",
        # Uncomment to add HTTP basic auth:
        # "--auth-username", "admin",
        # "--auth-password", "changeme",
    ]

    subprocess.Popen(cmd, cwd="/app")


# ---------------------------------------------------------------------------
# CLI generation — modal run modal_app.py::generate
# ---------------------------------------------------------------------------

lora_volume = modal.Volume.from_name("acestep-lora", create_if_missing=True)
LORA_DIR = "/app/lora_output"


@app.function(
    gpu="A10G",                        # 24 GB — sufficient for turbo inference
    volumes={
        CHECKPOINTS_DIR: volume,
        LORA_DIR: lora_volume,
    },
    timeout=3600,
    min_containers=1,                  # keep container alive between CLI calls
)
def _generate_stream(
    caption: str,
    lyrics: str = "[Instrumental]",
    duration: float = 60.0,
    bpm: int = 0,
    key_scale: str = "",
    inference_steps: int = 8,
    guidance_scale: float = 7.0,
    seed: int = -1,
    lora_name: str = "",
    lora_scale: float = 1.0,
    src_audio_bytes: bytes = b"",
    src_audio_ext: str = ".wav",
    cover_strength: float = 0.8,
    cover_noise: float = 0.0,
):
    """Generator function: yields status dicts, then a final dict with audio bytes."""
    import io
    import os
    import queue as _queue
    import tempfile
    import threading

    yield {"status": "loading_model", "msg": "Loading model..."}

    from acestep.handler import AceStepHandler

    handler = AceStepHandler()
    status_msg, success = handler.initialize_service(
        project_root=CHECKPOINTS_DIR,
        config_path="acestep-v15-turbo",
        device="cuda",
        use_flash_attention=True,
        prefer_source="huggingface",
    )
    if not success:
        yield {"status": "error", "msg": f"Model load failed: {status_msg}"}
        return

    yield {"status": "model_ready", "msg": "Model loaded"}

    if lora_name:
        lora_path = os.path.join(LORA_DIR, lora_name, "final")
        if not os.path.isdir(lora_path):
            lora_path = os.path.join(LORA_DIR, lora_name)
        load_msg = handler.add_lora(lora_path, adapter_name=lora_name)
        handler.set_use_lora(True)
        handler.set_lora_scale(lora_name, lora_scale)
        yield {"status": "lora_ready", "msg": f"LoRA: {load_msg}"}

    # Write uploaded source audio to a temp file (remix mode)
    tmp_src_file = None
    src_audio_path = None
    task_type = "text2music"
    if src_audio_bytes:
        tmp_src_file = tempfile.NamedTemporaryFile(suffix=src_audio_ext, delete=False)
        tmp_src_file.write(src_audio_bytes)
        tmp_src_file.close()
        src_audio_path = tmp_src_file.name
        task_type = "cover"
        yield {"status": "generating", "msg": f"Remixing {duration}s of audio...", "progress": 0.0}
    else:
        yield {"status": "generating", "msg": f"Generating {duration}s of audio...", "progress": 0.0}

    # Run generation in a thread so the progress callback can feed the generator
    progress_q: _queue.Queue = _queue.Queue()
    result_holder: list = [None]
    error_holder: list = [None]

    def _run():
        try:
            def _cb(ratio, desc=""):
                progress_q.put(("progress", float(ratio), str(desc)))

            gen_kwargs = dict(
                captions=caption,
                lyrics=lyrics or "[Instrumental]",
                audio_duration=duration,
                bpm=bpm if bpm > 0 else None,
                key_scale=key_scale,
                inference_steps=inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                use_random_seed=(seed < 0),
                progress=_cb,
                task_type=task_type,
            )
            if src_audio_path:
                gen_kwargs["src_audio"] = src_audio_path
                gen_kwargs["audio_cover_strength"] = cover_strength
                gen_kwargs["cover_noise_strength"] = cover_noise

            result_holder[0] = handler.generate_music(**gen_kwargs)
        except Exception as exc:
            error_holder[0] = exc
        finally:
            progress_q.put(("done", 0.0, ""))
            if tmp_src_file:
                try:
                    os.unlink(tmp_src_file.name)
                except OSError:
                    pass

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    while True:
        kind, ratio, desc = progress_q.get()
        if kind == "done":
            break
        yield {"status": "generating", "msg": desc or "Generating...", "progress": ratio}

    thread.join()

    if error_holder[0]:
        yield {"status": "error", "msg": str(error_holder[0])}
        return

    result = result_holder[0]
    if not result or not result.get("success"):
        yield {"status": "error", "msg": result.get("error", "Unknown generation error") if result else "No result"}
        return

    audio_data = result["audios"][0]
    import soundfile as sf
    import numpy as np
    audio_np = audio_data["tensor"].cpu().float().numpy()
    if audio_np.ndim == 2:
        audio_np = audio_np.T  # soundfile expects (samples, channels)
    buf = io.BytesIO()
    sf.write(buf, audio_np, audio_data["sample_rate"], format="WAV")
    buf.seek(0)

    yield {
        "status": "complete",
        "msg": "Done",
        "audio_bytes": buf.getvalue(),
        "sample_rate": audio_data["sample_rate"],
        "seed": result.get("extra_outputs", {}).get("seed_value", seed),
    }


@app.local_entrypoint()
def generate(
    caption: str = "",
    lyrics: str = "[Instrumental]",
    duration: float = 60.0,
    bpm: int = 0,
    key_scale: str = "",
    inference_steps: int = 8,
    guidance_scale: float = 7.0,
    seed: int = -1,
    lora: str = "",
    lora_scale: float = 1.0,
    output: str = "",
    src_audio: str = "",
    cover_strength: float = 0.8,
    cover_noise: float = 0.0,
):
    """
    Generate (or remix) music from the command line and save it locally.

    Args:
        --caption          Text description / remix instructions (required for generation)
        --lyrics           Lyrics string; use \\n for newlines (default: [Instrumental])
        --duration         Duration in seconds (default: 60.0)
        --bpm              Beats per minute, 0 = auto (default: 0)
        --key-scale        Musical key e.g. "C Major" (default: auto)
        --inference-steps  Diffusion steps, 8 for turbo (default: 8)
        --guidance-scale   CFG strength 1-15 (default: 7.0)
        --seed             Random seed, -1 = random (default: -1)
        --lora             LoRA name in acestep-lora volume e.g. "female_choir_lora"
        --lora-scale       LoRA influence 0-1 (default: 1.0)
        --output           Local output path (default: ~/Downloads/acestep_output.wav)
        --src-audio        Local audio file to remix (enables Remix/Cover mode)
        --cover-strength   How closely to follow source structure 0-1 (default: 0.8)
        --cover-noise      Variation amount 0-1 (default: 0.0)
    """
    import sys
    from pathlib import Path

    try:
        from rich.console import Console
        from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
        _rich = True
    except ImportError:
        _rich = False

    # Validate inputs
    if not caption and not src_audio:
        print("[FAIL] --caption is required (unless remixing with --src-audio)")
        sys.exit(1)

    # Load source audio bytes locally before sending to Modal
    src_audio_bytes = b""
    src_audio_ext = ".wav"
    if src_audio:
        src_path = Path(src_audio)
        if not src_path.exists():
            print(f"[FAIL] --src-audio file not found: {src_audio}")
            sys.exit(1)
        src_audio_bytes = src_path.read_bytes()
        src_audio_ext = src_path.suffix or ".wav"

    out_path = Path(output).expanduser() if output else Path.home() / "Downloads" / "acestep_output.wav"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    console = Console() if _rich else None

    def _print(msg):
        if console:
            console.print(msg)
        else:
            print(msg)

    mode = "Remix" if src_audio_bytes else "Generation"
    _print(f"\n[bold]ACE-Step CLI {mode}[/bold]" if _rich else f"\nACE-Step CLI {mode}")
    if caption:
        _print(f"  Caption:  {caption[:70]}")
    if src_audio:
        _print(f"  Source:   {src_audio}  (strength {cover_strength}, noise {cover_noise})")
    if lora:
        _print(f"  LoRA:     {lora}  (scale {lora_scale})")
    _print(f"  Duration: {duration}s   Steps: {inference_steps}   CFG: {guidance_scale}")
    _print(f"  Output:   {out_path}\n")

    if _rich:
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=30),
            TaskProgressColumn(),
            console=console,
            transient=False,
        )
        overall = progress.add_task("Launching container...", total=None)
        gen_task = None
        progress.start()
    else:
        progress = None

    def _update(msg, pct=None):
        if progress:
            progress.update(overall, description=msg)
            if gen_task is not None and pct is not None:
                progress.update(gen_task, completed=int(pct * 100))
        else:
            print(f"  {msg}" + (f" ({int(pct*100)}%)" if pct is not None else ""))

    nonlocal_gen_task = [None]

    try:
        for update in _generate_stream.remote_gen(
            caption=caption,
            lyrics=lyrics,
            duration=duration,
            bpm=bpm,
            key_scale=key_scale,
            inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            lora_name=lora,
            lora_scale=lora_scale,
            src_audio_bytes=src_audio_bytes,
            src_audio_ext=src_audio_ext,
            cover_strength=cover_strength,
            cover_noise=cover_noise,
        ):
            status = update["status"]
            msg = update.get("msg", "")

            if status == "error":
                if progress:
                    progress.stop()
                _print(f"\n[red][FAIL][/red] {msg}" if _rich else f"\n[FAIL] {msg}")
                sys.exit(1)

            elif status == "loading_model":
                _update("Loading model...")

            elif status == "model_ready":
                _update("[green]Model loaded[/green]" if _rich else "Model loaded")
                if progress:
                    nonlocal_gen_task[0] = progress.add_task("Waiting for generation...", total=100)

            elif status == "lora_ready":
                _update(f"[green]{msg}[/green]" if _rich else msg)

            elif status == "generating":
                pct = update.get("progress", 0.0)
                desc = f"Generating... {int(pct * 100)}%" if pct > 0 else "Generating..."
                _update(desc)
                if nonlocal_gen_task[0] is not None and progress:
                    progress.update(nonlocal_gen_task[0], completed=int(pct * 100), description=desc)

            elif status == "complete":
                if progress:
                    progress.stop()
                audio_bytes = update["audio_bytes"]
                actual_seed = update.get("seed", seed)
                with open(out_path, "wb") as f:
                    f.write(audio_bytes)
                _print(f"\n[green][OK][/green] Saved to: {out_path}" if _rich else f"\n[OK] Saved to: {out_path}")
                _print(f"     Seed: {actual_seed}")

    except Exception as exc:
        if progress:
            progress.stop()
        _print(f"\n[FAIL] {exc}")
        sys.exit(1)
