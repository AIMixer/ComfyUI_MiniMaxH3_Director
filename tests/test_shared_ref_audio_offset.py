"""Shared (common) reference audio used as 原声 must follow the timeline.

A song uploaded once in the common parameters is the same clip in every
group. With audioMode=source, group N has to play that clip from its own
start frame, not from the head of the file again.

Run with the repo's parent directory and ComfyUI on PYTHONPATH, using the
ComfyUI Python that has torch.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import torch
    from ComfyUI_MiniMaxH3_Director.director.audio_export import (
        build_director_audio_outputs,
        prepare_segment_audio_for_file_export,
    )
    from ComfyUI_MiniMaxH3_Director.director.plan import SegmentRefAudio
except ImportError as exc:
    torch = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

FPS = 25.0
SR = 44100  # Reference audio is normalized to 44.1 kHz; stay there.
SEG_FRAMES = 10
SEG_SAMPLES = int(SR * SEG_FRAMES / FPS)  # 17640


def _ramp_audio(seconds):
    """Mono clip whose sample value is its own index, so offsets are visible."""
    n = int(seconds * SR)
    wave = torch.arange(n, dtype=torch.float32).reshape(1, 1, n)
    return {"waveform": wave, "sample_rate": SR}


def _seg(index, ref_audios):
    start = index * SEG_FRAMES
    return SimpleNamespace(
        index=index,
        start_frame=start,
        end_frame=start + SEG_FRAMES,
        frame_count=SEG_FRAMES,
        task_key="r2v",
        audio_override=False,
        audio_mode="generate",
        ref_audios=list(ref_audios[index]),
        ref_videos=[],
        ref_video_audios=[],
    )


def _plan(per_segment_refs, shared):
    segs = [_seg(i, per_segment_refs) for i in range(len(per_segment_refs))]
    return SimpleNamespace(
        frame_rate=FPS,
        global_task_key="r2v",
        run_indices=list(range(len(segs))),
        total_frames=SEG_FRAMES * len(segs),
        raw={"output": {"audioMode": "source"}},
        segments=segs,
        global_ref_audios=list(shared),
        audio_decode_cache={},
    )


def _no_timeline_audio(*_args, **_kwargs):
    return None


@unittest.skipIf(torch is None, f"package import unavailable: {_IMPORT_ERROR}")
class SharedRefAudioOffsetTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch(
            "ComfyUI_MiniMaxH3_Director.director.audio_export.extract_timeline_audio",
            _no_timeline_audio,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _shared_plan(self):
        shared = SegmentRefAudio(index=0, audio=_ramp_audio(1.2))
        return _plan([[shared], [shared], [shared]], [shared])

    def test_merged_export_keeps_shared_clip_continuous(self):
        plan = self._shared_plan()
        images = [torch.zeros(30, 2, 2, 3)]
        outputs, fallback = build_director_audio_outputs(
            plan, images, export_segments=False, audio_mode="source",
        )
        self.assertIsNone(fallback)
        wave = outputs[0]["waveform"]
        self.assertEqual(int(outputs[0]["sample_rate"]), SR)
        self.assertEqual(int(wave.shape[-1]), 3 * SEG_SAMPLES)
        # Second group starts where the first ended, not at the head again.
        self.assertEqual(float(wave[0, 0, SEG_SAMPLES]), float(SEG_SAMPLES))
        last = 3 * SEG_SAMPLES - 1
        self.assertEqual(float(wave[0, 0, last]), float(last))

    def test_segment_export_uses_each_groups_window(self):
        plan = self._shared_plan()
        images = [torch.zeros(SEG_FRAMES, 2, 2, 3) for _ in range(3)]
        outputs, fallback = build_director_audio_outputs(
            plan, images, export_segments=True, audio_mode="source",
        )
        self.assertIsNone(fallback)
        firsts = [float(o["waveform"][0, 0, 0]) for o in outputs]
        self.assertEqual(firsts, [0.0, float(SEG_SAMPLES), float(2 * SEG_SAMPLES)])

    def test_segment_mp4_export_uses_group_window(self):
        plan = self._shared_plan()
        audio = prepare_segment_audio_for_file_export(
            plan, plan.segments[2], audio_dict=None, frame_count=SEG_FRAMES,
        )
        self.assertEqual(float(audio["waveform"][0, 0, 0]), float(2 * SEG_SAMPLES))

    def test_group_own_ref_audio_still_starts_at_head(self):
        own = [SegmentRefAudio(index=0, audio=_ramp_audio(0.4)) for _ in range(3)]
        plan = _plan([[own[0]], [own[1]], [own[2]]], [])
        images = [torch.zeros(SEG_FRAMES, 2, 2, 3) for _ in range(3)]
        outputs, _ = build_director_audio_outputs(
            plan, images, export_segments=True, audio_mode="source",
        )
        firsts = [float(o["waveform"][0, 0, 0]) for o in outputs]
        self.assertEqual(firsts, [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
