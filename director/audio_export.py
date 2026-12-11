"""Build ComfyUI AUDIO outputs for MiniMax H3 Director runs.

Prefers model-generated audio from AV latent decode; falls back to source-video extract.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from ..lib.audio_io import (
    diagnose_source_audio_failure,
    extract_timeline_audio,
    frames_to_audio_samples,
    load_reference_audio,
)

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.audio_export")

SILENT_SAMPLE_RATE = 44100

AUDIO_MODE_GENERATE = "generate"
AUDIO_MODE_SOURCE = "source"
AUDIO_MODE_MUTE = "mute"
VIDEO_EDIT_AUDIO_TASKS = frozenset({"v2v", "rv2v", "r2v"})


def _execution_audio_cache(plan) -> dict[str, dict[str, Any]]:
    """PCM cache owned by this DirectorPlan / current execution only."""
    cache = getattr(plan, "audio_decode_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(plan, "audio_decode_cache", cache)
    return cache


def task_passes_source_audio(task_key: str) -> bool:
    # v2v/rv2v: source-timeline extract; others may fall back after empty model audio.
    return task_key in {"i2v", "fl2v", "r2v", "v2v", "rv2v"}


def _alias_audio_mode(raw) -> str:
    key = str(raw or AUDIO_MODE_GENERATE).strip().lower()
    aliases = {
        "generate": AUDIO_MODE_GENERATE,
        "generated": AUDIO_MODE_GENERATE,
        "model": AUDIO_MODE_GENERATE,
        "source": AUDIO_MODE_SOURCE,
        "original": AUDIO_MODE_SOURCE,
        "passthrough": AUDIO_MODE_SOURCE,
        "mute": AUDIO_MODE_MUTE,
        "silent": AUDIO_MODE_MUTE,
        "silence": AUDIO_MODE_MUTE,
    }
    return aliases.get(key, AUDIO_MODE_GENERATE)


def _audio_override_enabled(raw) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return raw != 0
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "on", "yes"}
    return False


def segment_audio_settings(data) -> tuple[bool, str]:
    """Return (override_on, mode) from a timeline segment dict.

    Override off (or a missing field) means the group follows the global mode.
    """
    if not isinstance(data, dict):
        return False, AUDIO_MODE_GENERATE
    on = _audio_override_enabled(data.get("audioOverride", data.get("audio_override", False)))
    mode = _alias_audio_mode(data.get("audioMode", data.get("audio_mode", AUDIO_MODE_GENERATE)))
    return on, mode


def resolve_audio_mode(plan) -> str:
    """Return generate | source | mute from timeline.output.audioMode.

    ``source`` is honored for v2v/rv2v (source-video extract) and r2v
    (per-segment reference audio). Other tasks (including mixed) treat it
    as generate.
    """
    out = (getattr(plan, "raw", None) or {}).get("output") or {}
    raw = out.get("audioMode")
    if raw is None:
        raw = out.get("audio_mode")
    mode = _alias_audio_mode(raw)
    task_key = str(getattr(plan, "global_task_key", "") or "")
    if mode == AUDIO_MODE_SOURCE and task_key not in VIDEO_EDIT_AUDIO_TASKS:
        return AUDIO_MODE_GENERATE
    return mode


def resolve_segment_audio_mode(plan, seg=None) -> str:
    """Per-group mode when that group turned its switch on, otherwise global.

    ``source`` is still limited to v2v/rv2v/r2v. A t2v group set to source
    falls back to generate, same as the global control.
    """
    if seg is not None and getattr(seg, "audio_override", False):
        mode = _alias_audio_mode(getattr(seg, "audio_mode", AUDIO_MODE_GENERATE))
        task_key = str(
            getattr(seg, "task_key", "") or getattr(plan, "global_task_key", "") or ""
        )
        if mode == AUDIO_MODE_SOURCE and task_key not in VIDEO_EDIT_AUDIO_TASKS:
            return AUDIO_MODE_GENERATE
        return mode
    return resolve_audio_mode(plan)


def _normalize_audio(audio: dict[str, Any] | None) -> dict[str, Any] | None:
    """Force reference audio to 44.1 kHz stereo before mux (any input format)."""
    if audio is None or not _audio_has_samples(audio):
        return audio
    wave = audio["waveform"]
    sr = int(audio.get("sample_rate") or SILENT_SAMPLE_RATE)
    try:
        import torchaudio
        if not isinstance(wave, torch.Tensor) or wave.ndim != 3:
            return audio
        if sr != SILENT_SAMPLE_RATE:
            wave = torchaudio.functional.resample(wave, sr, SILENT_SAMPLE_RATE)
            sr = SILENT_SAMPLE_RATE
        ch = int(wave.shape[1])
        if ch < 2:
            wave = wave.repeat(1, 2, 1)
        elif ch > 2:
            wave = wave[:, :2, :]
        return {"waveform": wave.contiguous(), "sample_rate": sr}
    except Exception as exc:
        log.warning("参考音频归一化到 44.1k 立体声失败（%s）；按原始格式 mux。", exc)
        return audio


def _materialize_ref_audio(ref, plan=None) -> dict[str, Any] | None:
    """Use in-memory PCM, or re-decode from audio_path after a segment release."""
    audio = getattr(ref, "audio", None)
    if _audio_has_samples(audio):
        return audio
    path = str(getattr(ref, "audio_path", "") or "").strip()
    if not path:
        return None
    cache = _execution_audio_cache(plan) if plan is not None else None
    audio = load_reference_audio(path, cache=cache)
    if _audio_has_samples(audio):
        try:
            ref.audio = audio
        except Exception:
            pass
        return audio
    return None


def _is_shared_ref_audio(ref, plan) -> bool:
    """True when ``ref`` is the global/common (公共参数) audio, not the group's own.

    Plans hand the same shared objects to every group, so identity is enough
    and a group's own upload of the same file keeps starting at its head.
    """
    return any(shared is ref for shared in (getattr(plan, "global_ref_audios", None) or []))


def _skip_audio_frames(audio: dict[str, Any], frames: int, fps: float) -> dict[str, Any]:
    """Drop the first ``frames`` worth of samples (may leave an empty clip)."""
    sr = int(audio.get("sample_rate") or SILENT_SAMPLE_RATE)
    skip = frames_to_audio_samples(frames, fps, sr)
    if skip <= 0:
        return audio
    wave = audio["waveform"]
    return {"waveform": wave[..., skip:].contiguous(), "sample_rate": sr}


def _ref_audio_for_segment(seg, plan=None) -> dict[str, Any] | None:
    """First usable standalone reference audio (``<Audio N>``).

    A shared (common) clip is one track for the whole timeline, so each group
    gets its own window of it from ``start_frame``. A group's own clip still
    starts from its head.
    """
    for ref in (getattr(seg, "ref_audios", None) or []):
        audio = _materialize_ref_audio(ref, plan)
        if _audio_has_samples(audio):
            audio = _normalize_audio(audio)
            start = int(getattr(seg, "start_frame", 0) or 0)
            if plan is not None and start > 0 and _is_shared_ref_audio(ref, plan):
                fps = float(getattr(plan, "frame_rate", 24) or 24)
                audio = _skip_audio_frames(audio, start, fps)
                if not _audio_has_samples(audio):
                    return None
            return audio
    return None


def _ref_video_audio_for_segment(seg, plan=None) -> dict[str, Any] | None:
    """Soundtrack embedded in the group's reference video (r2v ``<Video N>``).

    Standalone ``<Audio N>`` is a timbre clip. 使用原声 keeps the picture's
    own track first, then falls back to that clip.
    """
    cache = _execution_audio_cache(plan) if plan is not None else None
    for video in (getattr(seg, "ref_videos", None) or []):
        meta = getattr(video, "meta", None) or {}
        block = dict(meta) if isinstance(meta, dict) else {}
        if not (block.get("videoFile") or block.get("fileName")):
            rel = str(getattr(video, "video_file", "") or "").strip()
            if rel:
                block["videoFile"] = rel
        if not (block.get("videoFile") or block.get("fileName")):
            continue
        try:
            from ..lib.video_io import resolve_video_path

            path = resolve_video_path(block)
        except Exception:
            continue
        audio = load_reference_audio(path, cache=cache)
        if _audio_has_samples(audio):
            return _normalize_audio(audio)
    for ref in (getattr(seg, "ref_video_audios", None) or []):
        audio = _materialize_ref_audio(ref, plan)
        if _audio_has_samples(audio):
            return _normalize_audio(audio)
    return None


def _original_pcm(plan, seg, extracted: dict[str, Any] | None) -> tuple[dict[str, Any] | None, str]:
    """Pick 原声 PCM: timeline source, then reference-video track, then ``<Audio N>``."""
    if _audio_has_samples(extracted):
        return extracted, "timeline"
    video = _ref_video_audio_for_segment(seg, plan)
    if _audio_has_samples(video):
        return video, "video"
    ref = _ref_audio_for_segment(seg, plan)
    if _audio_has_samples(ref):
        return ref, "ref-audio"
    return None, "silent"


def _remember_source_origin(seg, origin: str) -> None:
    try:
        seg._source_audio_origin = origin
    except Exception:
        pass


def empty_audio_dict(sample_rate: int = SILENT_SAMPLE_RATE) -> dict[str, Any]:
    return {"waveform": torch.zeros(1, 1, 0), "sample_rate": int(sample_rate)}


def prepare_segment_audio_for_file_export(
    plan,
    seg,
    *,
    audio_dict: dict[str, Any] | None,
    frame_count: int,
) -> dict[str, Any] | None:
    """Return AUDIO to mux into a per-segment mp4, or None for video-only.

    Matches the group's resolved mode (per-group switch, else global
    ``audioMode``): mute → None; generate prefers model audio (source extract
    fallback when the task allows); source extracts timeline audio.
    """
    mode = resolve_segment_audio_mode(plan, seg)
    if mode == AUDIO_MODE_MUTE:
        return None

    fps = float(getattr(plan, "frame_rate", 24) or 24)
    n_frames = max(0, int(frame_count))
    if n_frames <= 0:
        return None

    if mode == AUDIO_MODE_GENERATE and _audio_has_samples(audio_dict):
        sr = int(audio_dict.get("sample_rate") or SILENT_SAMPLE_RATE)
        return _pad_or_trim_audio_to_frames(
            audio_dict, frame_count=n_frames, fps=fps, sample_rate=sr
        )

    # source mode, or generate with empty model audio on tasks that can pass source.
    if mode == AUDIO_MODE_SOURCE or (
        mode == AUDIO_MODE_GENERATE and task_passes_source_audio(str(getattr(plan, "global_task_key", "") or ""))
    ):
        timeline = getattr(plan, "raw", None) or {}
        start = int(getattr(seg, "start_frame", 0) or 0)
        end = int(getattr(seg, "end_frame", start + n_frames) or (start + n_frames))
        extracted = extract_timeline_audio(
            timeline, start, end, fps, audio_cache=_execution_audio_cache(plan),
        )
        # r2v has no timeline source video. 原声 is the reference video's
        # own track; a standalone ref audio is only the timbre fallback.
        original, origin = _original_pcm(plan, seg, extracted)
        _remember_source_origin(seg, origin)
        if _audio_has_samples(original):
            sr = int(original.get("sample_rate") or SILENT_SAMPLE_RATE)
            return _pad_or_trim_audio_to_frames(
                original, frame_count=n_frames, fps=fps, sample_rate=sr
            )
    return None


def _coerce_audio_output(audio: dict[str, Any] | None, *, sample_rate: int) -> dict[str, Any]:
    if audio is None:
        return empty_audio_dict(sample_rate)
    wave = audio.get("waveform")
    if not isinstance(wave, torch.Tensor) or wave.numel() <= 0:
        return empty_audio_dict(int(audio.get("sample_rate") or sample_rate))
    return audio


def _audio_has_samples(audio: dict[str, Any] | None) -> bool:
    return (
        isinstance(audio, dict)
        and isinstance(audio.get("waveform"), torch.Tensor)
        and int(audio["waveform"].numel()) > 0
    )


def _pad_or_trim_audio_to_frames(
    audio: dict[str, Any] | None,
    *,
    frame_count: int,
    fps: float,
    sample_rate: int = SILENT_SAMPLE_RATE,
) -> dict[str, Any]:
    fps = float(fps or 24.0)
    frame_count = max(0, int(frame_count))

    if audio is None or not isinstance(audio.get("waveform"), torch.Tensor):
        sr = int(sample_rate)
        target_samples = frames_to_audio_samples(frame_count, fps, sr)
        if target_samples <= 0:
            return empty_audio_dict(sr)
        return {
            "waveform": torch.zeros(1, 2, target_samples),
            "sample_rate": sr,
        }

    wave = audio["waveform"]
    sr = int(audio.get("sample_rate") or sample_rate)
    if sr <= 0:
        sr = sample_rate
    target_samples = frames_to_audio_samples(frame_count, fps, sr)
    if wave.ndim != 3:
        return _coerce_audio_output(audio, sample_rate=sr)
    channels = int(wave.shape[1])
    have = int(wave.shape[-1])
    if target_samples <= 0:
        return empty_audio_dict(sr)
    if have == target_samples:
        return {"waveform": wave, "sample_rate": sr}
    if have > target_samples:
        return {"waveform": wave[..., :target_samples].contiguous(), "sample_rate": sr}
    pad = torch.zeros(1, channels, target_samples - have, dtype=wave.dtype, device=wave.device)
    return {"waveform": torch.cat([wave, pad], dim=-1), "sample_rate": sr}


def _fit_waveform_length(wave: torch.Tensor, n_samples: int) -> torch.Tensor:
    n_samples = max(0, int(n_samples))
    have = int(wave.shape[-1])
    if have == n_samples:
        return wave
    if n_samples <= 0:
        return wave[..., :0]
    if have > n_samples:
        return wave[..., :n_samples].contiguous()
    pad = torch.zeros(
        *wave.shape[:-1], n_samples - have, dtype=wave.dtype, device=wave.device,
    )
    return torch.cat([wave, pad], dim=-1)


def _resample_waveform(wave: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    """Change sample rate without changing pitch or duration."""
    src_sr = int(src_sr)
    dst_sr = int(dst_sr)
    if src_sr == dst_sr or wave.numel() == 0 or src_sr <= 0 or dst_sr <= 0:
        return wave
    try:
        import torchaudio

        return torchaudio.functional.resample(wave.float(), src_sr, dst_sr)
    except Exception as exc:
        log.warning("音频重采样 %s→%s 失败（%s）；改用线性插值。", src_sr, dst_sr, exc)
        n = max(1, int(round(int(wave.shape[-1]) * dst_sr / src_sr)))
        return torch.nn.functional.interpolate(
            wave.float(), size=n, mode="linear", align_corners=False,
        )


def _align_audio_channels(wave: torch.Tensor, channels: int) -> torch.Tensor:
    """Ensure waveform is [1, C, T] with C == channels (duplicate mono / trim extra)."""
    if wave.ndim != 3:
        return wave
    have = int(wave.shape[1])
    if have == channels:
        return wave
    if have == 1 and channels > 1:
        return wave.expand(1, channels, -1).contiguous()
    if have > channels:
        return wave[:, :channels, :].contiguous()
    # Pad missing channels with zeros.
    pad = torch.zeros(1, channels - have, wave.shape[-1], dtype=wave.dtype, device=wave.device)
    return torch.cat([wave, pad], dim=1)


def _ui_segment_frame_counts(plan) -> list[int]:
    """UI / plan segment lengths (fallback when export chunk lengths unavailable)."""
    counts = []
    for seg in list(getattr(plan, "segments", None) or []):
        fc = int(getattr(seg, "frame_count", 0) or 0)
        if fc <= 0:
            fc = max(
                0,
                int(getattr(seg, "end_frame", 0) or 0)
                - int(getattr(seg, "start_frame", 0) or 0),
            )
        counts.append(max(0, fc))
    return counts


def _segment_frame_counts_for_audio(
    plan,
    n_audios: int,
    total_frames: int,
    *,
    frame_counts: list[int] | None = None,
) -> list[int]:
    """Per-segment frame lengths used to stitch generated audio under「全部导出」.

    Prefer explicit ``frame_counts`` (actual export chunk lengths). Never silently
    even-split the whole timeline across a partial audio list — that desyncs A/V
    after「选择运行」partial re-runs.
    """
    if frame_counts is not None and len(frame_counts) == n_audios:
        return [max(0, int(c)) for c in frame_counts]

    ui_counts = _ui_segment_frame_counts(plan)
    if len(ui_counts) == n_audios and sum(ui_counts) > 0:
        return ui_counts

    if n_audios <= 0:
        return []

    log.warning(
        "Audio clip count (%d) does not match export/plan segment counts "
        "(export_counts=%s, plan_segments=%d). Filling missing slots with silence "
        "by UI segment lengths where possible — re-run all segments once to refresh "
        "audio cache if sync looks wrong.",
        n_audios,
        None if frame_counts is None else len(frame_counts),
        len(ui_counts),
    )
    if ui_counts:
        # Align by index into the plan; pad/truncate to n_audios.
        out = list(ui_counts[:n_audios])
        while len(out) < n_audios:
            out.append(ui_counts[-1] if ui_counts else 0)
        return out

    # Last resort only when plan has no segments.
    n = max(1, n_audios)
    base = max(0, int(total_frames)) // n
    rem = max(0, int(total_frames)) - base * n
    return [base + (1 if i < rem else 0) for i in range(n)]


def _merge_generated_segment_audios(
    plan,
    segment_audios: list,
    *,
    total_frames: int,
    fps: float,
    frame_counts: list[int] | None = None,
) -> dict[str, Any]:
    """Concatenate per-segment AV audio into one timeline for merged video export.

    Pieces keep their own rate until here. Generated clips are often 32 kHz and
    reference-video audio is often 44.1 kHz. Concatenating the raw samples and
    stamping the first rate on the result plays the later piece at the wrong
    pitch. Resample every piece onto the timeline rate first.
    """
    sr = SILENT_SAMPLE_RATE
    for gen in segment_audios:
        if _audio_has_samples(gen):
            sr = int(gen.get("sample_rate") or sr) or SILENT_SAMPLE_RATE
            break
    counts = _segment_frame_counts_for_audio(
        plan, len(segment_audios), total_frames, frame_counts=frame_counts,
    )
    parts: list[torch.Tensor] = []
    max_ch = 2
    for i, gen in enumerate(segment_audios):
        fc = counts[i] if i < len(counts) else 0
        part = _pad_or_trim_audio_to_frames(
            gen if _audio_has_samples(gen) else None,
            frame_count=fc,
            fps=fps,
            sample_rate=sr,
        )
        wave = part.get("waveform")
        part_sr = int(part.get("sample_rate") or sr)
        if isinstance(wave, torch.Tensor) and wave.ndim == 3 and wave.numel() > 0:
            if part_sr != sr:
                wave = _resample_waveform(wave, part_sr, sr)
            wave = _fit_waveform_length(wave, frames_to_audio_samples(fc, fps, sr))
            max_ch = max(max_ch, int(wave.shape[1]))
            parts.append(wave)
        else:
            n = frames_to_audio_samples(fc, fps, sr)
            parts.append(torch.zeros(1, 2, max(0, n)))
    if not parts:
        return empty_audio_dict(sr)
    parts = [_align_audio_channels(p, max_ch) for p in parts]
    merged = torch.cat(parts, dim=-1)
    return _pad_or_trim_audio_to_frames(
        {"waveform": merged, "sample_rate": sr},
        frame_count=total_frames,
        fps=fps,
        sample_rate=sr,
    )


def output_segment_indices(plan, segment_indices: list[int] | None = None) -> list[int]:
    """Timeline indexes aligned with the current ``images_out`` slots.

    ``segment_indices`` is the kept subset after 分段导出 drops released
    posters. Without it, every run segment is included in timeline order.
    """
    if segment_indices is not None:
        return [int(i) for i in segment_indices]
    raw = getattr(plan, "run_indices", None)
    if raw is not None:
        return sorted(int(i) for i in raw)
    return list(range(len(getattr(plan, "segments", None) or [])))


def _slot_frame_count(tensor, segment_frame_counts, index: int, seg) -> int:
    if segment_frame_counts is not None and index < len(segment_frame_counts):
        n_frames = int(segment_frame_counts[index] or 0)
        if n_frames > 0:
            return n_frames
    n_frames = int(getattr(tensor, "shape", [0])[0] or 0)
    if n_frames > 0:
        return n_frames
    return int(getattr(seg, "frame_count", 0) or 0)


def _build_mixed_audio_outputs(
    plan,
    images_out: list,
    *,
    export_segments: bool,
    output_frame_end: int | None,
    segment_audios: list | None,
    segment_frame_counts: list[int] | None,
    segment_indices: list[int] | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """One resolved mode per group: generate, source, or mute, then merge if needed."""
    fps = float(plan.frame_rate or 24.0)
    segs = list(getattr(plan, "segments", None) or [])
    indices = output_segment_indices(plan, segment_indices if export_segments else None)
    source_fallback: str | None = None

    def _piece(i: int, seg, tensor) -> dict[str, Any]:
        nonlocal source_fallback
        gen = segment_audios[i] if segment_audios and i < len(segment_audios) else None
        n_frames = _slot_frame_count(tensor, segment_frame_counts, i, seg)
        audio = prepare_segment_audio_for_file_export(
            plan, seg, audio_dict=gen if isinstance(gen, dict) else None, frame_count=n_frames,
        )
        if resolve_segment_audio_mode(plan, seg) == AUDIO_MODE_SOURCE:
            origin = str(getattr(seg, "_source_audio_origin", "") or "silent")
            notes = getattr(plan, "_audio_group_mux", None)
            if not isinstance(notes, list):
                notes = []
                try:
                    plan._audio_group_mux = notes
                except Exception:
                    notes = None
            if notes is not None:
                number = int(getattr(seg, "timeline_index", getattr(seg, "index", i))) + 1
                notes.append(f"#{number}={origin}")
            if origin == "silent" or audio is None:
                source_fallback = "silent"
        if audio is None:
            return empty_audio_dict(SILENT_SAMPLE_RATE)
        return audio

    per_image = export_segments or (
        len(images_out) > 1 and len(images_out) == len(indices)
    )
    if per_image:
        outputs: list[dict[str, Any]] = []
        for i, tensor in enumerate(images_out):
            if i >= len(indices) or not (0 <= indices[i] < len(segs)):
                outputs.append(empty_audio_dict(SILENT_SAMPLE_RATE))
                continue
            outputs.append(_piece(i, segs[indices[i]], tensor))
        return outputs, source_fallback

    pieces: list[dict[str, Any]] = []
    counts: list[int] = []
    for i, idx in enumerate(indices):
        if not (0 <= idx < len(segs)):
            pieces.append(empty_audio_dict(SILENT_SAMPLE_RATE))
            counts.append(0)
            continue
        seg = segs[idx]
        n_frames = _slot_frame_count(None, segment_frame_counts, i, seg)
        counts.append(n_frames)
        pieces.append(_piece(i, seg, None))
    end = 0
    if images_out and hasattr(images_out[0], "shape"):
        end = int(images_out[0].shape[0] or 0)
    if end <= 0:
        end = int(output_frame_end if output_frame_end is not None else getattr(plan, "total_frames", 0) or 0)
    if end <= 0:
        end = sum(counts)
    merged = _merge_generated_segment_audios(
        plan, pieces, total_frames=end, fps=fps, frame_counts=counts,
    )
    if len(images_out) <= 1:
        return [merged], source_fallback
    return [merged] + [empty_audio_dict(SILENT_SAMPLE_RATE) for _ in images_out[1:]], source_fallback


def build_director_audio_outputs(
    plan,
    images_out: list,
    *,
    export_segments: bool,
    output_frame_end: int | None = None,
    segment_audios: list | None = None,
    segment_frame_counts: list[int] | None = None,
    segment_indices: list[int] | None = None,
    audio_mode: str | None = None,
    segment_audio_modes: list[str] | None = None,
    mute_audio: bool = False,
) -> tuple[list[dict[str, Any]], str | None]:
    """Return (AUDIO list, source_fallback).

    source_fallback is None or "silent" when audioMode=source could not
    extract a usable track (falls back to mute, never model audio).

    ``segment_frame_counts`` should match ``segment_audios`` and the export
    chunk lengths (post continuity trim) so partial re-runs stay in sync.
    ``segment_indices`` must stay aligned with ``images_out`` after released
    posters are dropped, so the remaining clip uses its own source audio.
    ``segment_audio_modes`` is set only when groups disagree with the global
    mode; each entry follows the same order as ``segment_audios``.
    """
    fps = float(plan.frame_rate or 24.0)
    mode = AUDIO_MODE_MUTE if mute_audio else (audio_mode or resolve_audio_mode(plan))
    modes = [str(item) for item in segment_audio_modes] if segment_audio_modes else None
    if modes and any(item != mode for item in modes):
        log.info(
            "Director audio mode: mixed (global=%s, groups=%s, task=%s)",
            mode, ",".join(modes), getattr(plan, "global_task_key", ""),
        )
        return _build_mixed_audio_outputs(
            plan,
            images_out,
            export_segments=export_segments,
            output_frame_end=output_frame_end,
            segment_audios=segment_audios,
            segment_frame_counts=segment_frame_counts,
            segment_indices=segment_indices,
        )
    log.info("Director audio mode: %s (task=%s)", mode, getattr(plan, "global_task_key", ""))

    if mode == AUDIO_MODE_MUTE:
        return [empty_audio_dict(SILENT_SAMPLE_RATE) for _ in images_out], None

    # Prefer model audio only in generate mode.
    if mode == AUDIO_MODE_GENERATE and segment_audios:
        # 「全部导出」合并画面时 images_out 只有 1 条，必须把各组音频按时间轴拼接，
        # 否则只会用第 1 组音频并静音填充后半段（第二组及之后无声）。
        # Also merge when a single clip is present but we still have a full
        # timeline audio table (partial re-run + cached audio restore).
        merge_all = (
            len(images_out) == 1
            and (
                len(segment_audios) > 1
                or (
                    segment_frame_counts is not None
                    and len(segment_frame_counts) == len(segment_audios)
                    and len(segment_audios) >= 1
                    and len(list(getattr(plan, "segments", None) or [])) > 1
                )
            )
        )
        if merge_all:
            n_frames = int(getattr(images_out[0], "shape", [0])[0] or 0)
            if n_frames <= 0:
                n_frames = int(output_frame_end or getattr(plan, "total_frames", 0) or 0)
            merged = _merge_generated_segment_audios(
                plan,
                segment_audios,
                total_frames=n_frames,
                fps=fps,
                frame_counts=segment_frame_counts,
            )
            if _audio_has_samples(merged):
                log.info(
                    "Merged %d segment audio clip(s) for export=all (%d frames).",
                    len(segment_audios), n_frames,
                )
                return [merged], None

        outputs: list[dict[str, Any]] = []
        for i, tensor in enumerate(images_out):
            gen = segment_audios[i] if i < len(segment_audios) else None
            if _audio_has_samples(gen):
                if segment_frame_counts is not None and i < len(segment_frame_counts):
                    n_frames = int(segment_frame_counts[i] or 0)
                else:
                    n_frames = 0
                if n_frames <= 0:
                    n_frames = int(getattr(tensor, "shape", [0])[0] or 0)
                sr = int(gen.get("sample_rate") or SILENT_SAMPLE_RATE)
                outputs.append(
                    _pad_or_trim_audio_to_frames(gen, frame_count=n_frames, fps=fps, sample_rate=sr)
                )
            else:
                outputs.append(empty_audio_dict(SILENT_SAMPLE_RATE))
        if any(_audio_has_samples(a) for a in outputs):
            return outputs, None

    silent_sample_rate = SILENT_SAMPLE_RATE
    # source mode always extracts; generate falls back to source when task allows.
    if mode != AUDIO_MODE_SOURCE and not task_passes_source_audio(plan.global_task_key):
        return [empty_audio_dict(silent_sample_rate) for _ in images_out], None

    timeline = plan.raw or {}
    source_fallback: str | None = None

    if export_segments:
        seg_indices = output_segment_indices(plan, segment_indices)
        outputs = []
        for i, tensor in enumerate(images_out):
            if i >= len(seg_indices):
                outputs.append(empty_audio_dict(silent_sample_rate))
                continue
            seg = plan.segments[seg_indices[i]]
            extracted = extract_timeline_audio(
                timeline,
                seg.start_frame,
                seg.end_frame,
                fps,
                audio_cache=_execution_audio_cache(plan),
            )
            if mode == AUDIO_MODE_SOURCE:
                extracted, origin = _original_pcm(plan, seg, extracted)
                _remember_source_origin(seg, origin)
            if mode == AUDIO_MODE_SOURCE and not _audio_has_samples(extracted):
                hint = diagnose_source_audio_failure(
                    timeline, seg.start_frame, seg.end_frame, fps
                )
                # Soft fallback: silent only (do not substitute model audio).
                log.warning(
                    "声音=使用原声，但片段 #%s 无源音轨（%s）；已回退为静音。",
                    seg.index + 1, hint,
                )
                extracted = None
                source_fallback = "silent"
            audio = _coerce_audio_output(extracted, sample_rate=silent_sample_rate)
            if segment_frame_counts is not None and i < len(segment_frame_counts):
                n_frames = int(segment_frame_counts[i] or 0)
            else:
                n_frames = 0
            if n_frames <= 0:
                n_frames = int(getattr(tensor, "shape", [0])[0] or seg.frame_count or 0)
            sr = int(audio.get("sample_rate") or silent_sample_rate)
            outputs.append(
                _pad_or_trim_audio_to_frames(
                    audio, frame_count=n_frames, fps=fps, sample_rate=sr
                )
            )
        return outputs, source_fallback

    end = max(0, int(output_frame_end if output_frame_end is not None else plan.total_frames))
    if images_out and hasattr(images_out[0], "shape"):
        end = max(end, int(images_out[0].shape[0]))
    extracted = (
        extract_timeline_audio(
            timeline, 0, end, fps, audio_cache=_execution_audio_cache(plan),
        )
        if end > 0
        else None
    )
    if mode == AUDIO_MODE_SOURCE and not _audio_has_samples(extracted):
        # Multi-segment source: each group's reference-video track, else its
        # standalone ref audio. Groups with neither become silence.
        refs = []
        for seg in (getattr(plan, "segments", None) or []):
            clip, origin = _original_pcm(plan, seg, None)
            _remember_source_origin(seg, origin)
            refs.append(clip)
        if any(a is not None for a in refs):
            extracted = _merge_generated_segment_audios(
                plan, refs, total_frames=end, fps=fps,
            )
    if mode == AUDIO_MODE_SOURCE and not _audio_has_samples(extracted):
        hint = diagnose_source_audio_failure(timeline, 0, end, fps)
        # Soft fallback after a successful video run: silent only (no model audio).
        log.warning(
            "声音=使用原声，但源视频无音轨（%s）；已回退为静音。",
            hint,
        )
        extracted = None
        source_fallback = "silent"
    merged = _coerce_audio_output(extracted, sample_rate=silent_sample_rate)
    sr = int(merged.get("sample_rate") or silent_sample_rate)
    merged = _pad_or_trim_audio_to_frames(
        merged, frame_count=end, fps=fps, sample_rate=sr
    )
    out = [merged] if len(images_out) == 1 else [empty_audio_dict(silent_sample_rate) for _ in images_out]
    return out, source_fallback


def source_audio_report_note(
    plan,
    audio_out: list,
    *,
    export_segments: bool,
    output_frame_end: int | None = None,
    used_generated_audio: bool = False,
    audio_mode: str | None = None,
    source_fallback: str | None = None,
    segment_indices: list[int] | None = None,
    segment_audio_modes: list[str] | None = None,
) -> str:
    mode = audio_mode or resolve_audio_mode(plan)
    modes = [str(item) for item in segment_audio_modes] if segment_audio_modes else None
    if modes and any(item != mode for item in modes):
        idxs = segment_indices if segment_indices is not None else output_segment_indices(plan)
        parts = []
        for i, item in enumerate(modes):
            if item == mode:
                continue
            number = int(idxs[i]) + 1 if i < len(idxs) else i + 1
            parts.append(f"#{number}={item}")
        listed = ", ".join(parts) if parts else "custom"
        notes = getattr(plan, "_audio_group_mux", None) or []
        track = f" Track: {', '.join(notes)}." if notes else ""
        silent = ""
        if source_fallback == "silent":
            silent = " 没有原声的组是静音，不会回退成模型对白。"
        return (
            f"\n\nAudio: per-group overrides ({listed}); "
            f"other groups follow global {mode}.{track}{silent}"
        )
    if mode == AUDIO_MODE_MUTE:
        return "\n\nAudio: muted (silent output)."
    if mode == AUDIO_MODE_SOURCE:
        if source_fallback == "silent" or not any(_audio_has_samples(a) for a in audio_out):
            fps = float(plan.frame_rate or 24.0)
            timeline = plan.raw or {}
            if export_segments and plan.segments:
                seg_indices = output_segment_indices(plan, segment_indices)
                seg = plan.segments[seg_indices[0]] if seg_indices else plan.segments[0]
                start, end = int(seg.start_frame), int(seg.end_frame)
            else:
                start = 0
                end = max(
                    0,
                    int(output_frame_end if output_frame_end is not None else plan.total_frames),
                )
            hint = diagnose_source_audio_failure(timeline, start, end, fps)
            return f"\n\nSource audio: none — {hint} (fell back to silent)."
        return (
            "\n\nSource audio: extracted from input video "
            "(frame-aligned PCM cut, length = picture / timeline fps)."
        )
    if used_generated_audio and any(_audio_has_samples(a) for a in audio_out):
        return (
            "\n\nGenerated audio: decoded from MiniMax H3 AV latent "
            "(frame-aligned to picture / timeline fps)."
        )
    if mode != AUDIO_MODE_SOURCE and not task_passes_source_audio(plan.global_task_key):
        return ""
    if mode != AUDIO_MODE_SOURCE and any(_audio_has_samples(a) for a in audio_out):
        return (
            "\n\nSource audio: extracted from input video "
            "(frame-aligned PCM cut, length = picture / timeline fps)."
        )

    fps = float(plan.frame_rate or 24.0)
    timeline = plan.raw or {}
    if export_segments and plan.segments:
        seg_indices = output_segment_indices(plan, segment_indices)
        seg = plan.segments[seg_indices[0]] if seg_indices else plan.segments[0]
        start, end = int(seg.start_frame), int(seg.end_frame)
    else:
        start = 0
        end = max(0, int(output_frame_end if output_frame_end is not None else plan.total_frames))
    hint = diagnose_source_audio_failure(timeline, start, end, fps)
    return f"\n\nSource audio: none — {hint}."
