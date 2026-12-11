"""Per-channel tone (histogram/CDF) match for MiniMax H3 Director segment seams.

Drop this file into the Director repo as ``director/continuity_tone_match.py``
and hook it from ``match_export_opening_grade`` in
``director/segment_continuity.py`` (see the PATCH doc that ships with it).
Pure torch, no new dependencies. Never modifies its inputs in place.

Root cause (measured 2026-12-07 on a real r2v join, frames 191 -> 192):
the next segment does not just get darker -- its contrast *stretches*
(std +6% on every channel, blacks lifted, highlights pushed, slight
S-curve) while the per-channel means barely move. The Director's existing
seam fixes cannot correct that:

* ``match_export_opening_grade``: a low-frequency residual pull (box blur 64,
  weight 0.70 over 12 frames) -- it moves local brightness, not the tone
  curve.
* ``_additive_opening_luma`` (concat): a uniform per-frame offset -- it fixes
  mean brightness, not contrast.

A per-channel CDF (histogram) match maps the new segment's opening tone onto
the previous tail's tone. That is exactly the correction validated on the
real frames: luma median step -3.1 -> -0.4 levels, midtone -0.4 -> -0.5,
all luma quantiles within 0.8 levels (v6 video, 2026-12-07).

v2 (2026-12-07, evening re-check) -- BUG FIX vs the v1 file shipped earlier
today: v1's ``match_opening_tone_to_prev`` only ever touched the first
``frames`` (12) frames of a segment. Its loop was ``for i in range(n)``
where ``n = min(frames, body.shape[0])``, and nothing ever wrote to
``out[n:]``. So ``TONE_MATCH_TAIL = 1.0`` did NOT correct the whole
segment -- it only held full strength through the first 12 frames, and
frames 13+ went out uncorrected, leaving the compounding drift the patch
was meant to break. The PATCH doc's claim that "the same CDF map corrects
every frame of the segment" was wrong for v1.

v2 keeps the LUT built from the opening window only (first 12 frames vs
the previous tail's last 12 -- the content-matched, validated part), but
applies that LUT to ALL frames of the segment: weight ramps from 1.0 at
frame 0 to TONE_MATCH_TAIL by frame 11, then HOLDS the tail strength for
every later frame. With TAIL = 1.0 that is a flat full correction across
the whole segment, which is what the v6 video correction did. With
TAIL = 0.0 it degrades gracefully to the old seam-only behaviour.

Install: copy THIS file into the Director repo as
``director/continuity_tone_match.py``, REPLACING the v1 file of the same
name. The paste-ready ``match_export_opening_grade_FIXED.py`` needs no
change -- its hook call (``frames=n``, n = 12) now means "12-frame
reference/ramp window", and the module applies to the whole segment.
"""

from __future__ import annotations

import logging

import torch

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.continuity_tone_match")

# Opening window, in frames, over which the tone correction ramps from full
# strength (frame 0) down to TONE_MATCH_TAIL. Matches the existing export
# grade window (CONTINUITY_EXPORT_GRADE_FRAMES = 12).
TONE_MATCH_FRAMES = 12
# Strength of the correction at frame 0 (1.0 = full CDF match).
TONE_MATCH_WEIGHT = 1.0
# Strength kept after the ramp window ends. DEFAULT 1.0 (whole-segment
# correction) -- the darkening is NOT an opening-only transient. It persists
# through the whole clip, and it *compounds*: each new segment is pinned from
# the previous segment's (already darkened) tail, and the model darkens it
# further, so by the ~8th segment the tone is very bad. With TAIL = 1.0 the
# whole segment is corrected back to the previous tail's tone, and because
# the corrected chunk is what gets stored as the next segment's reference
# (executor_core.py stores the graded chunk in completed_outputs), the anchor
# stays at the original tone instead of drifting down one step per segment.
# The residual drift is then only the per-join correction error (~0.4 levels
# measured on real frames), not a full darkening step per segment. Set this
# to 0.0 only if a segment's tone genuinely recovers on its own after the
# opening -- for this r2v path it does not.
TONE_MATCH_TAIL = 1.0
# Reference frames taken from the previous segment's tail.
TONE_MATCH_REF_FRAMES = 12
# Quantile control points for the CDF map. 17 = the setting validated on real
# frames 191 -> 192 (2026-12-07).
TONE_MATCH_POINTS = 17
# Spatial subsample stride when building the tone distributions (speed only;
# the distributions need the tone, not individual pixels).
TONE_MATCH_STRIDE = 4


def _channel_quantiles(values: torch.Tensor, n_points: int) -> torch.Tensor:
    """Per-channel levels at evenly spaced quantiles (0..1)."""
    q = torch.linspace(0.0, 1.0, int(n_points), device=values.device, dtype=torch.float32)
    return torch.quantile(values.float(), q)


def _cdf_lut(src_q: torch.Tensor, ref_q: torch.Tensor, bins: int = 256) -> torch.Tensor:
    """256-entry LUT: input level (0..1) -> matched level (0..1).

    src_q/ref_q are the source/guide quantile curves. For each bin centre we
    find where it sits on the source curve and read the guide curve at the
    same quantile. Monotonic by construction.
    """
    centers = (torch.arange(bins, device=src_q.device, dtype=torch.float32) + 0.5) / float(bins)
    idx = torch.searchsorted(src_q, centers).clamp(1, len(src_q) - 1)
    lo, hi = src_q[idx - 1], src_q[idx]
    rlo, rhi = ref_q[idx - 1], ref_q[idx]
    t = ((centers - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)
    return (rlo + t * (rhi - rlo)).clamp(0.0, 1.0)


def match_opening_tone_to_prev(
    body: torch.Tensor,
    guide: torch.Tensor,
    *,
    frames: int = TONE_MATCH_FRAMES,
    weight0: float = TONE_MATCH_WEIGHT,
    tail: float = TONE_MATCH_TAIL,
    ref_frames: int = TONE_MATCH_REF_FRAMES,
    points: int = TONE_MATCH_POINTS,
) -> torch.Tensor:
    """CDF tone-match ``body`` to the tail of ``guide`` (v2: whole segment).

    The CDF map (LUT) is built from the opening ``frames`` frames of body
    vs the last ``ref_frames`` frames of guide, then applied to every frame
    of body: weight ramps from ``weight0`` at frame 0 to ``tail`` by the
    end of the opening window, then holds ``tail`` for the rest of the
    segment. With tail=1.0 the whole segment is corrected; with tail=0.0
    only the opening is (v1 behaviour, which was a bug when tail=1.0 was
    claimed to correct the whole segment).

    body: new segment, [F,H,W,C] float in [0,1]. guide: previous segment
    export, same format. Returns a new tensor; inputs are not modified.
    No-op when either is empty, a channel is (near-)constant, or weight0 <= 0.
    """
    if body is None or guide is None:
        return body
    if int(body.shape[0]) < 1 or int(guide.shape[0]) < 1:
        return body
    if int(body.shape[-1]) < 1 or int(guide.shape[-1]) < 1:
        return body
    if int(frames) < 1 or float(weight0) <= 0:
        return body
    if guide.device != body.device:
        guide = guide.to(device=body.device)

    n = min(int(frames), int(body.shape[0]))
    opening = body[:n].clone()
    ref_n = min(int(ref_frames), int(guide.shape[0]))
    ref = guide[-ref_n:]

    stride = max(1, int(TONE_MATCH_STRIDE))
    src_s = opening[:, ::stride, ::stride, :].reshape(-1, int(opening.shape[-1])).float()
    ref_s = ref[:, ::stride, ::stride, :].reshape(-1, int(ref.shape[-1])).float()

    out = body.clone()
    total = int(body.shape[0])
    channels = min(int(opening.shape[-1]), int(ref.shape[-1]))
    for ch in range(channels):
        src_q = _channel_quantiles(src_s[:, ch], int(points))
        ref_q = _channel_quantiles(ref_s[:, ch], int(points))
        # Identical tones, or a (near-)constant channel: no meaningful map.
        if torch.allclose(src_q, ref_q, atol=1e-4):
            continue
        if float((src_q[-1] - src_q[0]).item()) < 1e-4:
            continue
        if float((ref_q[-1] - ref_q[0]).item()) < 1e-4:
            continue
        lut = _cdf_lut(src_q, ref_q)
        # v2 FIX: build the LUT from the opening window, but apply it to the
        # WHOLE segment. v1 mapped only ``opening`` (body[:n]) and looped
        # ``for i in range(n)``, so frames n..end were never written and
        # TONE_MATCH_TAIL=1.0 only held full strength through frame 11.
        # The drift persists through the whole clip, so later frames must
        # keep the tail strength instead of dropping back to uncorrected.
        idx = (body[..., ch] * 255.0).round().clamp(0, 255).long()
        mapped = lut[idx]
        for i in range(total):
            # Ramp over the opening window, then hold the tail strength.
            u = float(i) / float(max(1, n - 1)) if i < n else 1.0
            w = float(weight0) * (1.0 - u) + float(tail) * u
            if w <= 0:
                continue
            out[i, ..., ch] = (
                body[i, ..., ch] * (1.0 - w) + mapped[i] * w
            ).to(dtype=out.dtype)
    log.info(
        "Segment continuity: opening tone match %df weight=%.2f tail=%.2f",
        n, float(weight0), float(tail),
    )
    return out
