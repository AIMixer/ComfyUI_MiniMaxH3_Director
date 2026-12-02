"""Per-group audio switch: off follows the global mode, on uses the group mode.

Run with the repo's parent directory and ComfyUI on sys.path, using the
ComfyUI Python that has torch.
"""

import json
import unittest
from types import SimpleNamespace

try:
    import torch
    from ComfyUI_MiniMaxH3_Director.director.audio_export import (
        AUDIO_MODE_GENERATE,
        AUDIO_MODE_MUTE,
        AUDIO_MODE_SOURCE,
        build_director_audio_outputs,
        prepare_segment_audio_for_file_export,
        resolve_segment_audio_mode,
        segment_audio_settings,
    )
except ImportError as exc:
    torch = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _seg(index, *, override=False, mode="generate", task="r2v"):
    return SimpleNamespace(
        index=index,
        start_frame=index * 24,
        end_frame=(index + 1) * 24,
        frame_count=24,
        task_key=task,
        audio_override=override,
        audio_mode=mode,
        ref_audios=[],
    )


def _plan(mode="generate", task="r2v", segments=None):
    return SimpleNamespace(
        frame_rate=24.0,
        global_task_key=task,
        run_indices=[0, 1],
        total_frames=48,
        raw={"output": {"audioMode": mode}},
        segments=segments or [],
        audio_decode_cache={},
    )


@unittest.skipIf(torch is None, f"torch/package missing: {_IMPORT_ERROR}")
class SegmentAudioOverrideTest(unittest.TestCase):
    def test_missing_switch_follows_global(self):
        on, mode = segment_audio_settings({})
        self.assertFalse(on)
        self.assertEqual(mode, AUDIO_MODE_GENERATE)
        plan = _plan("source")
        seg = _seg(0, override=False, mode="mute")
        self.assertEqual(resolve_segment_audio_mode(plan, seg), AUDIO_MODE_SOURCE)

    def test_switch_on_uses_group_mode(self):
        on, mode = segment_audio_settings({"audioOverride": True, "audioMode": "mute"})
        self.assertTrue(on)
        self.assertEqual(mode, AUDIO_MODE_MUTE)
        plan = _plan("generate")
        seg = _seg(1, override=True, mode="mute")
        self.assertEqual(resolve_segment_audio_mode(plan, seg), AUDIO_MODE_MUTE)

    def test_source_on_non_video_edit_task_falls_back(self):
        plan = _plan("generate", task="t2v")
        seg = _seg(0, override=True, mode="source", task="t2v")
        self.assertEqual(resolve_segment_audio_mode(plan, seg), AUDIO_MODE_GENERATE)

    def test_r2v_batch_plan_keeps_group_source(self):
        from ComfyUI_MiniMaxH3_Director.director.audio_export import resolve_segment_audio_mode
        from ComfyUI_MiniMaxH3_Director.director.plan import build_director_plan

        timeline = {
            "version": 5,
            "timelineMode": "prompt_batch",
            "editMode": "segment",
            "frameRate": 24,
            "totalFrames": 49,
            "global": {"taskType": "r2v", "prompt": ""},
            "output": {"mode": "fixed", "width": 848, "height": 480, "audioMode": "generate"},
            "segments": [{
                "id": "g1",
                "start": 0,
                "length": 49,
                "frameCount": 49,
                "durationSec": 2,
                "prompt": "hello",
                "taskType": "",
                "refs": [],
                "refAudios": [],
                "refVideos": [],
                "audioOverride": True,
                "audioMode": "source",
            }],
        }
        plan = build_director_plan(
            json.dumps(timeline),
            global_task_type="r2v",
            global_prompt="",
            total_frames=49,
            frame_rate=24,
            width=848,
            height=480,
            ref_max_size=848,
        )
        self.assertTrue(plan.segments[0].audio_override)
        self.assertEqual(resolve_segment_audio_mode(plan, plan.segments[0]), AUDIO_MODE_SOURCE)

    def test_mixed_export_keeps_each_group(self):
        segs = [
            _seg(0, override=False, mode="generate"),
            _seg(1, override=True, mode="mute"),
        ]
        plan = _plan("generate", segments=segs)
        wave = torch.ones(1, 2, 800)
        images = [torch.zeros(24, 4, 4, 3), torch.zeros(24, 4, 4, 3)]
        outputs, fallback = build_director_audio_outputs(
            plan,
            images,
            export_segments=True,
            segment_audios=[{"waveform": wave, "sample_rate": 44100}, {"waveform": wave, "sample_rate": 44100}],
            segment_frame_counts=[24, 24],
            segment_indices=[0, 1],
            audio_mode="generate",
            segment_audio_modes=["generate", "mute"],
        )
        self.assertIsNone(fallback)
        self.assertGreater(int(outputs[0]["waveform"].numel()), 0)
        self.assertEqual(int(outputs[1]["waveform"].numel()), 0)

    def test_source_group_uses_reference_video_not_model_audio(self):
        video = {"waveform": torch.full((1, 2, 44100), 0.5), "sample_rate": 44100}
        ref = {"waveform": torch.full((1, 2, 44100), -0.25), "sample_rate": 44100}
        gen = {"waveform": torch.ones(1, 2, 44100), "sample_rate": 44100}
        segs = [
            _seg(0, override=False, mode="generate"),
            _seg(1, override=True, mode="source"),
        ]
        segs[1].ref_video_audios = [SimpleNamespace(index=0, audio=video, audio_path="")]
        segs[1].ref_audios = [SimpleNamespace(index=0, audio=ref, audio_path="")]
        plan = _plan("generate", segments=segs)
        outputs, fallback = build_director_audio_outputs(
            plan,
            [torch.zeros(48, 4, 4, 3)],
            export_segments=False,
            segment_audios=[gen, gen],
            segment_frame_counts=[24, 24],
            audio_mode="generate",
            segment_audio_modes=["generate", "source"],
        )
        wave = outputs[0]["waveform"]
        self.assertEqual(int(wave.shape[-1]), 88200)
        self.assertAlmostEqual(float(wave[0, 0, 100].item()), 1.0, places=3)
        self.assertAlmostEqual(float(wave[0, 0, 44100 + 100].item()), 0.5, places=3)
        self.assertIsNone(fallback)
        self.assertIn("#2=video", plan._audio_group_mux)

    def test_mixed_merge_resamples_source_onto_generated_rate(self):
        # Model audio is 32 kHz. Reference video is 44.1 kHz. A 440 Hz tone
        # must stay 440 Hz after the merge, not play back at 32/44.1 speed.
        gen = {"waveform": torch.ones(1, 2, 32000), "sample_rate": 32000}
        t = torch.arange(44100, dtype=torch.float32) / 44100.0
        tone = torch.sin(2 * 3.14159265 * 440.0 * t).view(1, 1, -1).repeat(1, 2, 1)
        video = {"waveform": tone, "sample_rate": 44100}
        segs = [
            _seg(0, override=False, mode="generate"),
            _seg(1, override=True, mode="source"),
        ]
        segs[1].ref_video_audios = [SimpleNamespace(index=0, audio=video, audio_path="")]
        plan = _plan("generate", segments=segs)
        outputs, _fallback = build_director_audio_outputs(
            plan,
            [torch.zeros(48, 4, 4, 3)],
            export_segments=False,
            segment_audios=[gen, gen],
            segment_frame_counts=[24, 24],
            audio_mode="generate",
            segment_audio_modes=["generate", "source"],
        )
        wave = outputs[0]["waveform"]
        self.assertEqual(int(outputs[0]["sample_rate"]), 32000)
        self.assertEqual(int(wave.shape[-1]), 64000)
        tail = wave[0, 0, 32000:].detach().cpu()
        crossings = int(torch.sum((tail[:-1] < 0) & (tail[1:] >= 0)).item())
        self.assertGreater(crossings, 400)
        self.assertLess(crossings, 480)

    def test_source_group_falls_back_to_standalone_ref_audio(self):
        ref = {"waveform": torch.full((1, 2, 44100), -0.25), "sample_rate": 44100}
        seg = _seg(0, override=True, mode="source")
        seg.ref_audios = [SimpleNamespace(index=0, audio=ref, audio_path="")]
        plan = _plan("generate", segments=[seg])
        out = prepare_segment_audio_for_file_export(
            plan,
            seg,
            audio_dict={"waveform": torch.ones(1, 2, 44100), "sample_rate": 44100},
            frame_count=24,
        )
        self.assertAlmostEqual(float(out["waveform"][0, 0, 100].item()), -0.25, places=3)
        self.assertEqual(seg._source_audio_origin, "ref-audio")


if __name__ == "__main__":
    unittest.main()
