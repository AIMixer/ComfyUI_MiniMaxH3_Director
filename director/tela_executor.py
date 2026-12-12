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


def _load_refine_request_module():
    """Mie-Tela's request packer, loaded by path (its folder name is not importable)."""
    import importlib.util

    custom_nodes = Path(__file__).resolve().parents[2]
    for candidate in sorted(custom_nodes.glob("ComfyUI-Mie-Tela*")):
        module_path = candidate / "refine_request.py"
        if module_path.is_file():
            spec = importlib.util.spec_from_file_location("_mmx_mie_tela_refine_request", module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("Mie-Tela refine_request.py not found; Tela refine needs that plugin.")


def _refine_latent_tela(
    *,
    executable: Path,
    checkpoint_path: Path,
    video,
    audio,
    positive,
    sigmas,
    seed: int,
    sampler: str,
    shift_video: float,
    shift_audio: float,
    vram_budget: str,
    work_dir: Path,
):
    """Second sampling pass on the raw H3 latent, entirely inside Tela.

    The first pass already lives as a latent, so nothing is decoded or re-encoded
    here: the latent goes into the request, Tela returns a refined latent.
    """
    import safetensors.torch as st

    module = _load_refine_request_module()
    request = module.build_request(
        video, audio, positive, sigmas, seed, sampler, shift_video, audio_shift=shift_audio
    )
    request_path = work_dir / "refine-request.safetensors"
    st.save_file(request, request_path)
    output = work_dir / "refined.safetensors"
    command = [
        str(executable), "render",
        "--request", request_path.name, "-o", output.name,
        "--checkpoint", str(checkpoint_path),
        "--audio", "none", "--preview", "off",
        "--vram-budget", vram_budget, "--lora", "none",
    ]
    proc = subprocess.run(command, cwd=work_dir, capture_output=True, text=True)
    log = (proc.stderr or "") or (proc.stdout or "")
    if proc.returncode != 0 or not output.is_file():
        raise RuntimeError(f"Tela refine failed (exit {proc.returncode}).\n{log[-1500:]}")
    return st.load_file(output)["video"].unsqueeze(0)


def _load_h3_clip(text_encoder_path: Path):
    """Load the H3 Qwen3-VL text encoder the same way ComfyUI's CLIPLoader does."""
    import comfy.sd
    from comfy.sd import CLIPType

    return comfy.sd.load_clip(
        ckpt_paths=[str(text_encoder_path)],
        embedding_directory=None,
        clip_type=CLIPType.MINIMAX,
    )


def _load_h3_vae(vae_path: Path):
    import comfy.sd
    import comfy.utils

    return comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path), safe_load=True))


def _build_h3_conditioning(*, clip, video_vae, audio_vae, prompt, width, height, frames, task_key="t2v"):
    """Encode prompt + geometry into H3 conditioning without any external wiring."""
    from ..nodes.conditioning import run_minimax_conditioning

    positive, negative, latent, _hint = run_minimax_conditioning(
        clip=clip,
        vae=video_vae,
        audio_vae=audio_vae,
        prompt=prompt,
        width=width,
        height=height,
        length=frames,
        task_key=task_key,
        ref_image_size="match",
    )
    return positive, negative, latent


def _tela_runtime_root(executable: Path) -> Path:
    """Folder that holds Tela's assets/ (tela.exe lives in bin/)."""
    adjacent = executable.parent
    if (adjacent / "assets").is_dir():
        return adjacent
    return adjacent.parent


def _find_tela_worker() -> Path:
    """Mie-Tela's latent worker: renders through h3.dll and writes a .npz latent."""
    here = Path(__file__).resolve()
    custom_nodes = here.parents[2]
    for candidate in sorted(custom_nodes.glob("ComfyUI-Mie-Tela*")):
        worker = candidate / "latent_worker.py"
        if worker.is_file():
            return worker
    raise FileNotFoundError("Mie-Tela latent_worker.py not found; latent output needs that plugin.")


def _knots_for_steps(steps: int) -> str:
    steps = max(1, int(steps))
    return ",".join(f"{max(0.0, 1.0 - i / steps):g}" for i in range(steps + 1))


def render_latent_via_worker(
    *,
    executable: Path,
    checkpoint: Path,
    text_encoder: Path,
    video_vae: Path,
    audio_vae: Path,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    steps: int,
    seed: int,
    sampler: str,
    shift_video: float,
    shift_audio: float,
    vram_budget: str,
    work_dir: Path,
) -> dict:
    """One Tela pass that returns a raw H3 latent instead of an mp4.

    Uses Mie-Tela's latent worker (ctypes into h3.dll) because tela.exe's own
    render entry point only writes mp4/png. The returned dict holds the video
    latent, the decoded audio waveform and (when available) preview frames, so a
    second sampling pass can start from the latent without a VAE round trip.
    """
    import sys

    root = _tela_runtime_root(executable)
    tokenizer = root / "assets" / "qwen2-tokenizer"
    if not (tokenizer / "vocab.json").is_file():
        raise FileNotFoundError(f"Tela tokenizer missing: {tokenizer}")
    config = {
        "library": str(executable.parent / "h3.dll"),
        "tokenizer": str(tokenizer),
        "checkpoint": str(checkpoint),
        "text_encoder": str(text_encoder),
        "video_vae": str(video_vae),
        "audio_vae": str(audio_vae),
        "sampler": sampler,
        "knots": _knots_for_steps(steps),
        "explicit_schedule": False,
        "loras": [],
        "shift": f"{shift_video:g}/{shift_audio:g}",
        "audio_mode": "generate",
        "first_frame": None,
        "last_frame": None,
        "references": [],
        "prompt": prompt,
        "width": width,
        "height": height,
        "frames": frames,
        "seed": seed,
        "vram_budget": vram_budget,
        "preview": True,
        "vae_tileshare": False,
        "force_single_pass": False,
        "window_settings": None,
        "strict_runtime_options": False,
        "spark": None,
        "progress_file": str(work_dir / "progress.json"),
    }
    config_path = work_dir / "render.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = work_dir / "latent.npz"
    worker = _find_tela_worker()
    proc = subprocess.run(
        [sys.executable, str(worker), str(config_path), str(output)],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    log = (proc.stderr or "") or (proc.stdout or "")
    if proc.returncode != 0 or not output.is_file():
        raise RuntimeError(f"Tela latent worker failed (exit {proc.returncode}).\n{log[-1500:]}")
    import numpy as np

    with np.load(output, allow_pickle=False) as data:
        return {
            "latent": data["latent"],
            "audio": data["audio"],
            "audio_rate": int(data["audio_rate"]),
            "frames": data["frames"] if "frames" in data else None,
        }


def _refine_sigmas(steps: int, denoise: float):
    import torch

    steps = max(1, int(steps))
    denoise = min(1.0, max(0.0, float(denoise)))
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    return schedule * denoise


def _execute_segments_with_refine(
    plan: DirectorPlan,
    *,
    executable: Path,
    checkpoint_path: Path,
    encoder_path: Path,
    video_vae_path: Path,
    audio_vae_path: Path,
    steps: int,
    sampler: str,
    seed: int,
    shift_video: float,
    shift_audio: float,
    vram_budget: str,
    refine: dict,
    work_dir: Path,
    on_progress=None,
):
    """One Tela pass to a raw latent per segment, optional refine on that latent, then decode."""
    import numpy as np

    clip = _load_h3_clip(encoder_path)
    video_vae = _load_h3_vae(video_vae_path)
    audio_vae = _load_h3_vae(audio_vae_path) if audio_vae_path else None
    refine_enabled = bool(refine.get("enabled", True))
    refine_steps = int(refine.get("steps") or 3)
    refine_denoise = float(refine.get("denoise", 0.35))
    refine_sampler = str(refine.get("sampler") or sampler)
    sigmas = _refine_sigmas(refine_steps, refine_denoise)

    frames_out = []
    audio_chunks = []
    audio_rate = 32000
    total = len(plan.segments)

    for order, seg in enumerate(plan.segments, start=1):
        if on_progress is not None:
            on_progress(order, total, seg)
        prompt = seg.prompt or plan.global_prompt or ""
        first = render_latent_via_worker(
            executable=executable,
            checkpoint=checkpoint_path,
            text_encoder=encoder_path,
            video_vae=video_vae_path,
            audio_vae=audio_vae_path,
            prompt=prompt,
            width=plan.width,
            height=plan.height,
            frames=max(int(seg.frame_count), 5),
            steps=steps,
            seed=seed + order,
            sampler=sampler,
            shift_video=shift_video,
            shift_audio=shift_audio,
            vram_budget=vram_budget,
            work_dir=work_dir,
        )
        latent_np = torch.from_numpy(first["latent"]).unsqueeze(0).float()
        positive, _negative, _placeholder = _build_h3_conditioning(
            clip=clip,
            video_vae=video_vae,
            audio_vae=audio_vae,
            prompt=prompt,
            width=plan.width,
            height=plan.height,
            frames=max(int(seg.frame_count), 5),
            task_key=str(getattr(seg, "task_key", "") or "t2v"),
        )
        if refine_enabled:
            latent_np = _refine_latent_tela(
                executable=executable,
                checkpoint_path=checkpoint_path,
                video=latent_np,
                audio=None,
                positive=positive,
                sigmas=sigmas,
                seed=seed + order,
                sampler=refine_sampler,
                shift_video=shift_video,
                shift_audio=shift_audio,
                vram_budget=vram_budget,
                work_dir=work_dir,
            )
        decoded = video_vae.decode(latent_np)
        keep = int(seg.frame_count)
        frames_out.append(decoded[:keep] if decoded.shape[0] > keep else decoded)
        waveform = first.get("audio")
        if waveform is not None:
            audio_chunks.append(torch.from_numpy(np.asarray(waveform)).float())
            audio_rate = int(first.get("audio_rate") or audio_rate)

    images = torch.cat(frames_out, dim=0) if len(frames_out) > 1 else frames_out[0]
    audio = None
    if audio_chunks:
        wave = torch.cat(audio_chunks, dim=0)
        if wave.ndim == 2:
            wave = wave.transpose(0, 1).unsqueeze(0)
        audio = {"waveform": wave.contiguous(), "sample_rate": audio_rate}
    return images, audio


def _run_vsr_pass(frames, pack):
    """Apply one RelayVSR pass to the stitched clip (pixels in, pixels out)."""
    try:
        from .relay_vsr.sample import apply_segment_relay_vsr
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise RuntimeError(f"RelayVSR pass requested but relay_vsr is unavailable: {exc}") from exc
    return apply_segment_relay_vsr(frames, pack)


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
    vsr=None,
    refine=None,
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

    if refine:
        # Latent-direct route: one Tela pass per segment renders a latent, the
        # optional refine samples that latent again, and only then do we decode.
        try:
            return _execute_segments_with_refine(
                plan,
                executable=executable,
                checkpoint_path=checkpoint_path,
                encoder_path=encoder_path,
                video_vae_path=video_vae_path,
                audio_vae_path=audio_vae_path,
                steps=steps,
                sampler=sampler,
                seed=seed,
                shift_video=shift_video,
                shift_audio=shift_audio,
                vram_budget=vram_budget,
                refine=refine,
                work_dir=work,
                on_progress=on_progress,
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)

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
        if vsr:
            images = _run_vsr_pass(images, vsr)
        return images, audio_out
    finally:
        shutil.rmtree(work, ignore_errors=True)
