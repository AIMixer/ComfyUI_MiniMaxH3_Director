"""Viggle Remake path for v2v. Used only when the segment switch is on.

Reimplements the official Remake graph (bypass LoRA, keyframe-until, fixed
euler sigmas, noise burn-in) inside this package. It does not import or
register ComfyUI-Viggle-Remake nodes. Switch off never reaches this module's
sampler, so stock v2v stays on the existing conditioning path.

Frame rule: the user's cut is the export length. Internally each window is
17n+5 and inside 90–345, then cropped back. Clips shorter than 90 are extended
with later source frames, or the last frame if the file ends.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.director.viggle_remake")

FPS = 24
AUDIO_SR = 32000
AUDIO_LATENT_FPS = 40
MIN_FRAMES = 90
MAX_FRAMES = 345
WINDOW = 294  # 17*17+5
PREFIX = 17
KEYFRAME_UNTIL = 0.9
MAX_PINS = 4
WRAPPER_KEY = "viggle_remake_keyframe_until"

# Official schedules from the Viggle Remake ComfyUI graph. Six euler steps.
SWAP_SIGMAS = (1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0)
EDIT_SIGMAS = (1.0, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.0)


def align_17(n: int) -> int:
    """Smallest 17k+5 that is >= n. Same grid as MiniMax, floor 5."""
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def video_latent_count(frame_count: int) -> int:
    n = int(frame_count)
    if n <= 5:
        return 2
    return ((n - 5) // 17) * 5 + 2


@dataclass(frozen=True)
class RemakeWindow:
    user_start: int
    keep: int
    prefix: int
    sample_frames: int


def plan_windows(user_frames: int) -> list[RemakeWindow]:
    """Split a user cut into legal Remake windows. Export length stays user_frames.

    Up to 345 frames stays one window, padded to the next 17n+5 (and at least 90).
    Longer cuts use 294-frame windows. Later windows borrow a 17-frame prefix from
    the previous take so the join is on the model's grid, then that prefix is dropped.
    """
    total = max(1, int(user_frames))
    if total <= MAX_FRAMES:
        sample = align_17(max(total, MIN_FRAMES))
        if sample > MAX_FRAMES:
            sample = MAX_FRAMES
        return [RemakeWindow(0, total, 0, sample)]

    windows: list[RemakeWindow] = []
    cursor = 0
    prefix = 0
    while cursor < total:
        remain = total - cursor
        room = MAX_FRAMES - prefix
        keep = min(remain, WINDOW, room)
        sample = 0
        while keep >= 1:
            need = prefix + keep
            sample = align_17(max(need, MIN_FRAMES))
            if MIN_FRAMES <= sample <= MAX_FRAMES and sample >= need:
                break
            keep -= 1
        else:
            raise ValueError(
                f"Viggle Remake cannot place frames at offset {cursor} "
                f"(remain={remain}, prefix={prefix})."
            )
        windows.append(
            RemakeWindow(
                user_start=cursor,
                keep=keep,
                prefix=prefix,
                sample_frames=sample,
            )
        )
        cursor += keep
        prefix = PREFIX
    return windows


def read_remake_settings(seg_data: dict | None, timeline: dict | None) -> dict:
    """Absent keys stay off, so old workflows do not enter this path."""
    data = seg_data if isinstance(seg_data, dict) else {}
    output = {}
    if isinstance(timeline, dict):
        raw_out = timeline.get("output")
        if isinstance(raw_out, dict):
            output = raw_out
    if "remakeEnabled" in data:
        enabled = bool(data.get("remakeEnabled"))
    else:
        enabled = bool(output.get("remakeEnabled", False))
    mode = str(data.get("remakeMode") or output.get("remakeMode") or "edit")
    if mode not in ("swap", "edit"):
        mode = "edit"
    return {
        "enabled": enabled,
        "mode": mode,
        "pins": [],
    }


def normalize_pins(pins, user_frames: int) -> list[dict]:
    """One image per pin, frame index inside the user's segment. Empty is refs-only."""
    if not pins:
        return []
    out: list[dict] = []
    limit = max(1, int(user_frames))
    for i, pin in enumerate(pins):
        if not isinstance(pin, dict):
            raise ValueError(f"Viggle Remake pin {i + 1} is not an image.")
        image = str(
            pin.get("imageFile") or pin.get("fileName") or pin.get("file") or ""
        ).strip()
        if not image:
            raise ValueError(f"Viggle Remake pin {i + 1} has no image file.")
        try:
            frame = int(pin.get("frame", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Viggle Remake pin {i + 1} has a bad frame index.") from exc
        if frame < 0 or frame >= limit:
            raise ValueError(
                f"Viggle Remake pin {i + 1} frame {frame} is outside 0–{limit - 1}."
            )
        out.append({"imageFile": image, "frame": frame})
    if len(out) > MAX_PINS:
        raise ValueError(f"Viggle Remake accepts at most {MAX_PINS} pins.")
    return out


def remake_cache_identity(seg) -> dict | None:
    """Cache key fragment. None when the switch is off, so old fingerprints stay put."""
    if not bool(getattr(seg, "remake_enabled", False)):
        return None
    pins = []
    for pin in getattr(seg, "remake_pins", None) or []:
        if not isinstance(pin, dict):
            continue
        pins.append({
            "frame": int(pin.get("frame", 0) or 0),
            "file": str(pin.get("imageFile") or pin.get("file") or ""),
        })
    mode = str(getattr(seg, "remake_mode", "edit") or "edit")
    ident = {
        "mode": "swap" if mode == "swap" else "edit",
        "pins": pins,
    }
    stamp = str(getattr(seg, "remake_model_stamp", "") or "")
    if stamp:
        ident["model"] = stamp
    return ident


def sigmas_for_mode(mode: str):
    return SWAP_SIGMAS if str(mode) == "swap" else EDIT_SIGMAS


def stamps(nf: int) -> list[float]:
    """Official 2 fps text labels. The first block of a normal clip is 0.2 seconds."""
    idx: list[int] = []
    cursor = 0.0
    limit = int(nf)
    while round(cursor) < limit:
        picked = int(round(cursor))
        if not idx or picked > idx[-1]:
            idx.append(picked)
        cursor += FPS / 2.0
    times = [i / 2.0 for i in range(len(idx))]
    if len(times) % 2:
        times.append(times[-1] if times else 0.0)
    return [(times[i] + times[i + 1]) / 2.0 for i in range(0, len(times), 2)]


def _snap32(n: int) -> int:
    n = int(n)
    if n <= 32:
        return 32
    return max(32, (n // 32) * 32)


# Official Remake graphs diffuse inside 1280×736 or 736×1280. A director
# export can be larger. Sampling the source latent and the target together
# at that size fills a 32GB card and the first of the six steps does not return.
OFFICIAL_LONG = 1280
OFFICIAL_SHORT = 736


def _snap32_into(value: float, limit: int) -> int:
    snapped = int(float(value) / 32.0 + 0.5) * 32
    if snapped > int(limit):
        snapped = (int(limit) // 32) * 32
    return max(32, snapped)


def fit_remake_canvas(width: int, height: int) -> tuple[int, int]:
    """Diffusion size for Remake. Small canvases stay put. Large ones fit the official box.

    Aspect is kept. The decoded frames are scaled back to the director size later.
    """
    w = max(32, int(width))
    h = max(32, int(height))
    if w >= h:
        box_w, box_h = OFFICIAL_LONG, OFFICIAL_SHORT
    else:
        box_w, box_h = OFFICIAL_SHORT, OFFICIAL_LONG
    scale = min(1.0, box_w / float(w), box_h / float(h))
    return _snap32_into(w * scale, box_w), _snap32_into(h * scale, box_h)


def _fit_length(frames, n: int):
    import torch

    n = int(n)
    if int(frames.shape[0]) >= n:
        return frames[:n]
    last = frames[-1:]
    pad = last.repeat(n - int(frames.shape[0]), 1, 1, 1)
    return torch.cat([frames, pad], dim=0)


def _resize(image, width: int, height: int, crop: str):
    import comfy.utils

    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, int(width), int(height), "lanczos", crop)
    return samples.movedim(1, -1)


def _as_5d(lat):
    import torch

    if isinstance(lat, dict):
        lat = lat.get("samples", lat)
    if not torch.is_tensor(lat):
        raise ValueError("VAE encode did not return a tensor.")
    if lat.ndim == 4:
        lat = lat.unsqueeze(2) if lat.shape[1] in (16, 24, 32) else lat.unsqueeze(0)
        if lat.ndim == 4:
            lat = lat.unsqueeze(0)
    if lat.ndim != 5:
        raise ValueError(f"Unexpected VAE latent rank {lat.ndim}.")
    return lat


def _load_source_frames(plan, abs_start: int, n: int):
    from ..lib.video_io import load_timeline_segment

    n = int(n)
    start = max(0, int(abs_start))
    total = int(getattr(plan, "source_total_frames", 0) or 0)
    if total <= 0:
        total = int(getattr(plan, "total_frames", 0) or 0)
    end = start + n
    if total > 0:
        end = min(total, end)
    frames = None
    if end > start:
        try:
            frames = load_timeline_segment(plan.raw, start, end)
        except ValueError:
            frames = None
    if frames is None or int(getattr(frames, "shape", [0])[0]) <= 0:
        clip = getattr(plan, "source_video", None)
        if clip is not None and int(clip.shape[0]) > 0:
            frames = clip[:1]
        else:
            raise ValueError(
                "Viggle Remake could not read source frames for this segment."
            )
    return _fit_length(frames, n)


def _snap_short_edge(image):
    h = int(image.shape[-3] if image.ndim == 4 else image.shape[0])
    w = int(image.shape[-2] if image.ndim == 4 else image.shape[1])
    # [B,H,W,C] or [H,W,C]
    if image.ndim == 3:
        h, w = int(image.shape[0]), int(image.shape[1])
    else:
        h, w = int(image.shape[1]), int(image.shape[2])
    short = max(1, min(h, w))
    target = max(32, int(round(short / 32.0) * 32))
    scale = target / float(short)
    nh = max(32, int(round(h * scale / 32.0) * 32))
    nw = max(32, int(round(w * scale / 32.0) * 32))
    batch = image.unsqueeze(0) if image.ndim == 3 else image[:1]
    return _resize(batch, nw, nh, "disabled")


def _encode_held_audio(audio_vae, audio, nf: int):
    import torch
    import torch.nn.functional as F

    audio_t = max(1, int(round(int(nf) / float(FPS) * AUDIO_LATENT_FPS)))
    if audio_vae is None or not isinstance(audio, dict) or audio.get("waveform") is None:
        return torch.zeros(1, 32, 2, audio_t)
    wave = audio["waveform"]
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    sr = int(audio.get("sample_rate") or AUDIO_SR)
    if sr != AUDIO_SR:
        import comfy.audio

        wave = comfy.audio.resample(wave.float(), sr, AUDIO_SR)
    need = int(round(int(nf) / float(FPS) * AUDIO_SR))
    pad_to = int(round((int(nf) + 1) / float(FPS) * AUDIO_SR))
    if int(wave.shape[-1]) > need:
        wave = wave[..., :need].contiguous()
    if int(wave.shape[-1]) < pad_to:
        wave = F.pad(wave, (0, pad_to - int(wave.shape[-1])))
    rem = int(wave.shape[-1]) % 800
    if rem:
        wave = F.pad(wave, (0, 800 - rem))
    encoded = audio_vae.encode(wave[:1].movedim(1, -1))
    if isinstance(encoded, dict):
        encoded = encoded.get("samples", encoded)
    if encoded.ndim == 3:
        encoded = encoded.unsqueeze(0)
    if int(encoded.shape[-1]) < audio_t:
        encoded = F.pad(encoded, (0, audio_t - int(encoded.shape[-1])))
    return encoded[..., :audio_t]


def _prefix_video_latents(vae, frames, prefix_n: int):
    """Encode the previous window's tail and keep the first 5m video latents."""
    m = int(prefix_n) // 17
    if m <= 0:
        return None
    pad = frames[-1:].repeat(5, 1, 1, 1)
    clip = _fit_length(torch_cat(frames[: int(prefix_n)], pad), 17 * m + 5)
    encoded = _as_5d(vae.encode(clip[..., :3]))
    keep = 5 * m
    if int(encoded.shape[2]) < keep:
        return None
    return encoded[:, :, :keep]


def torch_cat(a, b):
    import torch

    return torch.cat([a, b], dim=0)


def chained_model_stamp(model) -> str:
    """Identity of the model wired into the node, including a chained LoRA."""
    uid = getattr(model, "patches_uuid", None)
    n = len(getattr(model, "patches", None) or {})
    return f"{uid}:{n}"


def _keyframe_until_wrapper(executor, x, timestep, context, transformer_options=None, minimax_payload=None, **kwargs):
    payload = minimax_payload
    if isinstance(payload, dict) and payload.get("keyframes"):
        try:
            sigma = float(timestep.flatten()[0]) / 1000.0
        except Exception:
            sigma = 1.0
        if sigma < KEYFRAME_UNTIL:
            refs = list(payload.get("refs") or [])
            payload = dict(payload)
            payload["keyframes"] = None
            payload["layout"] = None
            payload["cond_video_latents"] = [r["latent"] for r in refs if isinstance(r, dict) and "latent" in r]
            payload["cond_audio_latents"] = [
                r["audio_latent"] for r in refs
                if isinstance(r, dict) and r.get("audio_latent") is not None
            ]
    return executor(x, timestep, context, transformer_options, minimax_payload=payload, **kwargs)


def _prepare_model(model):
    """Clone the incoming model so the keyframe wrapper is not left on the graph model."""
    from comfy.patcher_extension import WrappersMP

    patched = model.clone()
    patched.add_wrapper_with_key(
        WrappersMP.DIFFUSION_MODEL,
        WRAPPER_KEY,
        _keyframe_until_wrapper,
    )
    return patched


def _resample_count(frames, n_out: int):
    """Pick n_out frames spread across this clip. Same length is returned as-is."""
    import torch

    n_out = max(1, int(n_out))
    n = int(frames.shape[0])
    if n == n_out:
        return frames
    if n <= 1:
        return frames[:1].repeat(n_out, 1, 1, 1)
    idx = [min(n - 1, int(round(i * (n - 1) / (n_out - 1)))) for i in range(n_out)]
    return frames[idx]


def _with_picture_line(prompt: str, n_pics: int) -> str:
    """Name the painted frame when the prompt never mentions it."""
    text = prompt or ""
    if n_pics <= 0 or "<Picture" in text:
        return text
    return text.rstrip() + (
        "\n\n<Picture 1> 是 <Video 1> 里同一帧擦掉叠层之后的画面："
        "构图、人物、动作和光与那一帧相同，叠层原来的位置是干净的画面。"
    )


def _tokenize_pieces(clip, pieces: list[str]):
    """Official order: each label is tokenized alone, then the lists are joined."""
    merged = []
    key = None
    for piece in pieces:
        tok = clip.tokenize(piece)
        if key is None:
            key = "qwen3vl_32b" if "qwen3vl_32b" in tok else next(iter(tok))
        batch = tok[key][0]
        merged.extend(batch)
    if key is None:
        key = "qwen3vl_32b"
        merged = [(151643, 1.0)]
    return {key: [merged]}


def _build_conditioning(clip, vae, prompt: str, source, pins: list[dict], *, width: int, height: int):
    """Official Remake conditioning: text labels, then the full source as a video latent.

    The source frames are not embedded as 2 fps vision tokens. Motion stays in the
    VAE latent on minimax_refs. The prompt text is appended unchanged.
    """
    source = source[..., :3]
    video_lat = _as_5d(vae.encode(source))
    refs = [{
        "kind": "video",
        "latent_t": int(video_lat.shape[2]),
        "latent_h": int(height) // 16,
        "latent_w": int(width) // 16,
        "ref_audio_t": 0,
        "latent": video_lat,
        "audio_latent": None,
    }]
    keyframes = []
    labels = ["<Video 1>: ", *["<%.1f seconds>" % s for s in stamps(int(source.shape[0]))]]
    for i, pin in enumerate(pins):
        image = pin.get("image")
        if image is None:
            from .plan import load_reference_tensor

            image = load_reference_tensor({"imageFile": pin.get("imageFile") or ""})
        if image is None:
            raise ValueError(
                f"Viggle Remake could not load pin image: {pin.get('imageFile') or i + 1}"
            )
        ref_img = _snap_short_edge(image)
        z = _as_5d(vae.encode(ref_img[..., :3]))
        refs.append({
            "kind": "image",
            "latent_h": int(z.shape[-2]),
            "latent_w": int(z.shape[-1]),
            "latent": z,
        })
        labels.append("<Picture %d>: " % (i + 1))
        if "frame_in_window" in pin:
            crop = "disabled" if i == 0 else "center"
            painted = _resize(image[:1], width, height, crop)
            keyframes.append({
                "resolved_frame_index": int(pin["frame_in_window"]),
                "latent": _as_5d(vae.encode(painted[..., :3])),
            })
    labels.append(_with_picture_line(prompt or "", len(pins)))
    cond = clip.encode_from_tokens_scheduled(_tokenize_pieces(clip, labels))
    import node_helpers

    values = {"minimax_refs": refs}
    if keyframes:
        values["minimax_keyframes"] = keyframes
    cond = node_helpers.conditioning_set_values(cond, values)
    return cond, refs, keyframes


def _empty_av(width: int, height: int, nf: int, audio_latent):
    import comfy.model_management
    import comfy.nested_tensor
    import torch

    device = comfy.model_management.intermediate_device()
    video = torch.zeros(
        [1, 24, video_latent_count(nf), height // 16, width // 16],
        device=device,
    )
    audio = audio_latent.to(device)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    return comfy.nested_tensor.NestedTensor((video, audio)), video


def _noise_mask(video, audio, prefix_latents):
    import comfy.nested_tensor
    import torch

    vmask = torch.ones(video.shape, device=video.device, dtype=torch.float32)
    if prefix_latents is not None:
        n = min(int(prefix_latents.shape[2]), int(video.shape[2]))
        video[:, :, :n] = prefix_latents[:, :, :n].to(device=video.device, dtype=video.dtype)
        vmask[:, :, :n] = 0
    amask = torch.zeros(audio.shape, device=audio.device, dtype=torch.float32)
    return comfy.nested_tensor.NestedTensor((vmask, amask.to(device=video.device)))


class _RemakeNoise:
    """Burn one CPU generator through cond shapes, then draw the target noise."""

    def __init__(self, seed: int, skip_shapes: list[tuple]) -> None:
        import torch

        self.seed = int(seed or 0)
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(self.seed)
        for shape in skip_shapes:
            torch.randn(shape, generator=self._gen)

    def generate_noise(self, input_latent):
        import comfy.nested_tensor
        import torch

        samples = input_latent["samples"]
        parts = [
            torch.randn(tuple(t.shape), generator=self._gen, dtype=torch.float32)
            for t in samples.unbind()
        ]
        return comfy.nested_tensor.NestedTensor(tuple(parts))


def _sample_window(model, positive, latent_samples, noise_mask, *, mode: str, seed: int, skip_shapes, on_step=None):
    import torch
    from comfy_extras.nodes_custom_sampler import (
        BasicGuider,
        KSamplerSelect,
        SamplerCustomAdvanced,
    )

    def _unpack(out):
        if hasattr(out, "args"):
            return out.args
        if isinstance(out, (tuple, list)):
            return out
        return (out,)

    guider = _unpack(BasicGuider.execute(model, positive))[0]
    sampler = _unpack(KSamplerSelect.execute("euler"))[0]
    sigmas = torch.tensor(sigmas_for_mode(mode), dtype=torch.float32)
    noise = _RemakeNoise(seed, skip_shapes)
    orig_sample = guider.sample

    def sample_wrapped(noise_in, latent_image, sampler_in, sigmas_in, **kwargs):
        inner_cb = kwargs.get("callback")

        def callback(step, x0, x, total_steps):
            if on_step is not None:
                try:
                    on_step(int(step), int(total_steps))
                except Exception as exc:
                    log.debug("Viggle Remake step progress skipped: %s", exc)
            if inner_cb is not None:
                inner_cb(step, x0, x, total_steps)

        kwargs["callback"] = callback
        return orig_sample(noise_in, latent_image, sampler_in, sigmas_in, **kwargs)

    guider.sample = sample_wrapped
    try:
        sampled = SamplerCustomAdvanced.execute(
            noise, guider, sampler, sigmas, {
                "samples": latent_samples,
                "noise_mask": noise_mask,
            },
        )
    finally:
        guider.sample = orig_sample
    return _unpack(sampled)[0]


def _decode_video(samples, vae):
    from nodes import VAEDecode

    images, = VAEDecode().decode(vae, samples)
    return images


def _window_source_audio(plan, abs_start: int, nf: int):
    try:
        from ..lib.audio_io import extract_timeline_audio

        return extract_timeline_audio(
            plan.raw,
            int(abs_start),
            int(abs_start) + int(nf),
            float(getattr(plan, "frame_rate", FPS) or FPS),
            audio_cache=getattr(plan, "audio_decode_cache", None),
        )
    except Exception as exc:
        log.info("Viggle Remake source audio for the latent was skipped: %s", exc)
        return None


def run_v2v_remake_segment(plan, seg, *, model, vae, audio_vae, clip, seed: int, on_progress=None):
    """Sample one v2v segment on the Remake path and crop back to the user cut.

    Returns (frames [N,H,W,C], audio dict for the user range, report note).
    Audio is the timeline's own track for that range, not a decoded model track.
    """
    import torch

    if vae is None or clip is None:
        raise ValueError("Viggle Remake needs the video VAE and CLIP.")
    user_frames = max(1, int(seg.frame_count))
    src_fps = float(getattr(plan, "frame_rate", FPS) or FPS)
    if src_fps <= 0:
        src_fps = float(FPS)
    # Official Remake is 24 fps. A 30 fps timeline must be resampled, not treated as 24.
    n24 = max(1, int(round(user_frames * float(FPS) / src_fps)))
    mode = "swap" if str(getattr(seg, "remake_mode", "edit")) == "swap" else "edit"
    pins = normalize_pins(getattr(seg, "remake_pins", None) or [], n24)
    model_use = _prepare_model(model)

    out_w = int(plan.width)
    out_h = int(plan.height)
    canvas_w, canvas_h = fit_remake_canvas(out_w, out_h)
    if (canvas_w, canvas_h) != (_snap32(out_w), _snap32(out_h)):
        log.info(
            "Viggle Remake samples at %sx%s and scales back to %sx%s",
            canvas_w, canvas_h, out_w, out_h,
        )
    raw = _load_source_frames(plan, int(seg.start_frame), user_frames).float()
    if float(raw.detach().max()) > 1.5:
        raw = raw / 255.0
    windows = plan_windows(n24)
    clip24 = _resample_count(raw, n24)
    on_canvas = _resize(clip24, canvas_w, canvas_h, "center")
    kept = []
    prev_kept = None
    for w_i, window in enumerate(windows):
        # Stay inside this cut. Frames past it are a held last frame, not the next segment.
        origin = max(0, int(window.user_start) - int(window.prefix))
        source = _fit_length(on_canvas[origin:], window.sample_frames)
        audio_start = int(seg.start_frame) + int(round(origin * src_fps / float(FPS)))
        audio_len = max(1, int(round(window.sample_frames * src_fps / float(FPS))))
        remain = user_frames - min(user_frames, max(0, audio_start - int(seg.start_frame)))
        audio_len = max(1, min(audio_len, remain if remain > 0 else 1))
        window_pins = []
        for pin in pins:
            item = {"imageFile": pin["imageFile"], "frame": int(pin["frame"])}
            local = int(pin["frame"]) - int(window.user_start) + int(window.prefix)
            if 0 <= local < int(window.sample_frames):
                item["frame_in_window"] = local
            window_pins.append(item)
        positive, refs, keyframes = _build_conditioning(
            clip, vae, getattr(seg, "prompt", "") or "", source, window_pins,
            width=canvas_w, height=canvas_h,
        )
        audio_lat = _encode_held_audio(
            audio_vae, _window_source_audio(plan, audio_start, audio_len),
            window.sample_frames,
        )
        samples, video = _empty_av(canvas_w, canvas_h, window.sample_frames, audio_lat)
        prefix_latents = None
        if window.prefix > 0 and prev_kept is not None and int(prev_kept.shape[0]) >= window.prefix:
            tail = prev_kept[-window.prefix:]
            if int(tail.shape[1]) != canvas_h or int(tail.shape[2]) != canvas_w:
                tail = _resize(tail, canvas_w, canvas_h, "disabled")
            prefix_latents = _prefix_video_latents(vae, tail, window.prefix)
        video_ref = samples.unbind()[0]
        audio_ref = samples.unbind()[1]
        if prefix_latents is not None:
            import comfy.nested_tensor

            n = min(int(prefix_latents.shape[2]), int(video_ref.shape[2]))
            video_ref = video_ref.clone()
            video_ref[:, :, :n] = prefix_latents[:, :, :n].to(
                device=video_ref.device, dtype=video_ref.dtype,
            )
            samples = comfy.nested_tensor.NestedTensor((video_ref, audio_ref))
        mask = _noise_mask(video_ref, audio_ref, prefix_latents)
        skip = [tuple(r["latent"].shape) for r in refs if "latent" in r]
        skip.extend(tuple(k["latent"].shape) for k in keyframes)
        def _on_step(step, total, _w=w_i, _n=max(1, len(windows))):
            if on_progress is None:
                return
            done = (_w + (int(step) + 1) / max(1, int(total))) / _n
            on_progress(min(1.0, done))

        if on_progress is not None:
            on_progress(w_i / max(1, len(windows)))
        sampled = _sample_window(
            model_use, positive, samples, mask,
            mode=mode, seed=int(seed) + w_i, skip_shapes=skip, on_step=_on_step,
        )
        decoded = _decode_video(sampled, vae)
        if int(decoded.shape[0]) < window.sample_frames:
            decoded = _fit_length(decoded, window.sample_frames)
        piece = decoded[window.prefix: window.prefix + window.keep]
        if int(piece.shape[0]) < window.keep:
            piece = _fit_length(piece, window.keep)
        piece = piece[: window.keep].detach().cpu().float()
        if int(piece.shape[1]) != out_h or int(piece.shape[2]) != out_w:
            piece = _resize(piece, out_w, out_h, "disabled").cpu().float()
        kept.append(piece)
        prev_kept = piece
        del decoded, sampled, samples, positive

    frames = kept[0] if len(kept) == 1 else torch.cat(kept, dim=0)
    frames = _fit_length(frames, n24)[:n24]
    frames = _resample_count(frames, user_frames).contiguous()
    audio = _export_audio(plan, seg)
    note = (
        f"Viggle Remake {mode}, graph model, "
        f"windows={len(windows)}, keep={user_frames}, canvas={canvas_w}x{canvas_h}, euler, "
        "refine/continuity/shift skipped, basic guider, source audio"
    )
    return frames, audio, note


def _export_audio(plan, seg) -> dict:
    """User-range source audio only. Borrowed pad frames are not muxed."""
    try:
        from ..lib.audio_io import extract_timeline_audio

        audio = extract_timeline_audio(
            plan.raw,
            int(seg.start_frame),
            int(seg.end_frame),
            float(getattr(plan, "frame_rate", FPS) or FPS),
            audio_cache=getattr(plan, "audio_decode_cache", None),
        )
        if isinstance(audio, dict) and audio.get("waveform") is not None:
            return audio
    except Exception as exc:
        log.info("Viggle Remake export audio fell back to empty: %s", exc)
    return {}
