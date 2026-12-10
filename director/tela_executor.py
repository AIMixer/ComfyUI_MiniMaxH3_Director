"""Tela-backed segment executor for the Director timeline.

The stock executor samples through ComfyUI's MODEL/CLIP objects. Tela is a
separate engine: it wants file paths, loads its own text encoder, and runs as
a subprocess. This module keeps the Director's planning (timeline, segments,
reference pictures) and replaces only the sampling step.

Usage from a node:

    plan = build_director_plan(timeline_data, ...)
    frames, audio = execute_director_plan_tela(
        plan,
        checkpoint="H3\\model.safetensors",
        text_encoder="qwen3vl_32b_minimax_h3_int4.safetensors",
        video_vae="minimax_h3_video_vae_int8_convrot.safetensors",
        audio_vae="minimax_h3_audio_vae_fp32.safetensors",
        ...
    )

The result is a single concatenated IMAGE batch plus the decoded AUDIO dict,
mirroring what the stock Director returns.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

from .plan import DirectorPlan, SegmentPlan


def _resolve_model(category: str, name: str) -> Path:
    import folder_paths

    resolved = folder_paths.get_full_path(category, name)
    if resolved is None:
        raise ValueError(f"{category}: '{name}' not found in ComfyUI model folders.")
    return Path(resolved).resolve()


def _shared_runtime_candidates():
    """Yield directories that may hold a shared tela-v*/ runtime."""
    import os
    import folder_paths

    configured = os.environ.get("TELA_HOME")
    if configured:
        yield Path(configured).expanduser()
    seen = set()
    for category in ("diffusion_models", "unet", "vae", "loras"):
        try:
            folders = folder_paths.get_folder_paths(category)
        except Exception:
            continue
        for folder in folders:
            # Try models/../tela-runtime and models/tela-runtime (the real folder may be
            # reached through a junction, so check both depths).
            for depth in (3, 2, 1):
                base = Path(folder)
                for _ in range(depth - 1):
                    base = base.parent
                candidate = base / "tela-runtime"
                key = str(candidate).lower()
                if key in seen:
                    continue
                seen.add(key)
                yield candidate
            continue
            key = str(candidate).lower()
            if key in seen:
                continue
            seen.add(key)
            yield candidate


def _find_tela() -> Path:
    """Locate tela.exe: shared runtime first, then Mie-Tela, then PATH."""
    candidates = []

    # 0) Shared runtime (TELA_HOME, or tela-runtime next to the model folders)
    for shared in _shared_runtime_candidates():
        payload_path = shared / "active.json"
        if not payload_path.is_file():
            continue
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        version = payload.get("active")
        if not version:
            continue
        exe = shared / f"tela-{version}" / "bin" / "tela.exe"
        if exe.is_file():
            candidates.append(exe)

    # 1) Mie-Tela's managed runtime
    import folder_paths

    custom_nodes = Path(folder_paths.base_path) / "custom_nodes"
    mie = custom_nodes / "ComfyUI-Mie-Tela"
    active = mie / ".runtime" / "mie-tela-active.json"
    if active.is_file():
        try:
            version = json.loads(active.read_text(encoding="utf-8")).get("active")
            if version:
                exe = mie / ".runtime" / f"tela-{version}" / "bin" / "tela.exe"
                if exe.is_file():
                    candidates.append(exe)
        except (OSError, json.JSONDecodeError):
            pass

    # 2) any other tela-v* runtime
    runtime_root = mie / ".runtime"
    if runtime_root.is_dir():
        for folder in sorted(runtime_root.glob("tela-v*"), reverse=True):
            exe = folder / "bin" / "tela.exe"
            if exe.is_file():
                candidates.append(exe)

    # 3) PATH
    found = shutil.which("tela")
    if found:
        candidates.append(Path(found))

    if not candidates:
        raise FileNotFoundError(
            "tela.exe not found. Install ComfyUI-Mie-Tela and run Tela Check Runtime first."
        )
    return candidates[0].resolve()


def _save_reference(tensor, path: Path) -> Path | None:
    """Write one IMAGE frame to PNG for --ref."""
    from PIL import Image
    import numpy as np

    if tensor is None:
        return None
    frame = tensor[0] if tensor.ndim == 4 else tensor
    frame = frame.detach().cpu().float().clamp(0, 1)
    if frame.shape[-1] == 1:
        frame = frame.repeat(1, 1, 3)
    else:
        frame = frame[..., :3]
    pixels = (frame.numpy() * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)
    return path


def _segment_command(
    *,
    executable: Path,
    checkpoint: Path,
    text_encoder: Path,
    video_vae: Path,
    audio_vae: Path,
    prompt_file: Path,
    output: Path,
    width: int,
    height: int,
    frames: int,
    steps: int,
    seed: int,
    sampler: str,
    shift_video: float,
    shift_audio: float,
    vram_budget: str,
    references,
    loras=(),
    audio_mode: str = "generate",
):
    command = [
        str(executable), "render",
        "--checkpoint", str(checkpoint),
        "--text-encoder", str(text_encoder),
        "--video-vae", str(video_vae),
        "--video-vae-decode", str(video_vae),
        "--audio-vae", str(audio_vae),
        "--prompt", f"@{prompt_file}",
        "--width", str(width), "--height", str(height), "--frames", str(frames),
        "--steps", str(steps), "--seed", str(seed), "--sampler", sampler,
        "--shift", f"{shift_video:g}/{shift_audio:g}", "--cfg", "1.0",
        "--audio", audio_mode,
        "--vram-budget", vram_budget, "--preview", "off", "--lora", "none",
        "-o", str(output),
    ]
    for lora in loras:
        command.extend(["--lora", str(lora)])
    for reference in references:
        command.extend(["--ref", str(reference)])
    return command


def _read_video_frames(path: Path, expected: int) -> torch.Tensor:
    """Decode an mp4 into an IMAGE batch using ffmpeg."""
    import numpy as np

    probe = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", str(path),
    ]
    meta = json.loads(subprocess.run(probe, capture_output=True, text=True, check=True).stdout)
    stream = (meta.get("streams") or [{}])[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"ffprobe could not read a video stream from {path.name}")

    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    frame_bytes = width * height * 3
    count = len(raw) // frame_bytes
    if count == 0:
        raise RuntimeError(f"ffmpeg decoded no frames from {path.name}")
    array = np.frombuffer(raw[: count * frame_bytes], dtype=np.uint8)
    array = array.reshape(count, height, width, 3).astype(np.float32) / 255.0
    return torch.from_numpy(array)


def execute_director_plan_tela(
    plan: DirectorPlan,
    *,
    checkpoint: str,
    text_encoder: str,
    video_vae: str,
    audio_vae: str,
    steps: int = 6,
    sampler: str = "euler",
    seed: int = 0,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    vram_budget: str = "8gb",
    on_progress=None,
):
    """Render every segment of the plan through Tela and stitch the results.

    Returns (images, audio) where images is a [F, H, W, 3] float batch and audio
    is the decoded AUDIO dict from the first segment's soundtrack (or None).
    """
    executable = _find_tela()
    checkpoint_path = _resolve_model("diffusion_models", checkpoint)
    encoder_path = _resolve_model("text_encoders", text_encoder)
    video_vae_path = _resolve_model("vae", video_vae)
    audio_vae_path = _resolve_model("vae", audio_vae)

    work = Path(tempfile.mkdtemp(prefix="h3-tela-director-"))
    rendered: list[torch.Tensor] = []
    audio_out = None

    try:
        total = len(plan.segments)
        for order, seg in enumerate(plan.segments, start=1):
            if on_progress is not None:
                on_progress(order, total, seg)

            prompt_file = work / f"prompt-{order}.txt"
            prompt_file.write_text(seg.prompt or plan.global_prompt or "", encoding="utf-8")

            references = []
            for index, ref in enumerate(seg.refs or plan.global_refs or [], start=1):
                saved = _save_reference(ref.tensor, work / f"ref-{order}-{index}.png")
                if saved is not None:
                    references.append(saved)
            if seg.reference_video_start_frame is not None and seg.ref_videos:
                saved = _save_reference(seg.ref_videos[0].tensor[0:1], work / f"first-{order}.png")
                if saved is not None:
                    references.append(saved)

            output = work / f"segment-{order}.mp4"
            command = _segment_command(
                executable=executable,
                checkpoint=checkpoint_path,
                text_encoder=encoder_path,
                video_vae=video_vae_path,
                audio_vae=audio_vae_path,
                prompt_file=prompt_file,
                output=output,
                width=plan.width,
                height=plan.height,
                frames=max(seg.frame_count, 5),
                steps=steps,
                seed=seed + order,
                sampler=sampler,
                shift_video=shift_video,
                shift_audio=shift_audio,
                vram_budget=vram_budget,
                references=references,
                audio_mode=seg.audio_mode or "generate",
            )
            log = work / f"segment-{order}.log"
            with log.open("wb") as handle:
                proc = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, cwd=work)
            if proc.returncode != 0 or not output.is_file():
                tail = log.read_text(encoding="utf-8", errors="replace")[-1200:] if log.is_file() else ""
                raise RuntimeError(
                    f"Tela failed on segment {order}/{total} (exit {proc.returncode}).\n{tail}"
                )

            rendered.append(_read_video_frames(output, seg.frame_count))

        images = torch.cat(rendered, dim=0) if len(rendered) > 1 else rendered[0]
        return images, audio_out
    finally:
        shutil.rmtree(work, ignore_errors=True)
