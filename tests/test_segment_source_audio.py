"""分段导出丢掉前面的画面后，原声要跟留下的那一段对齐。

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
        output_segment_indices,
    )
except ImportError as exc:
    torch = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _seg(index, start, end):
    return SimpleNamespace(
        index=index,
        start_frame=start,
        end_frame=end,
        frame_count=end - start,
        ref_audios=[],
    )


def _plan():
    return SimpleNamespace(
        frame_rate=24.0,
        global_task_key="v2v",
        run_indices=[0, 1],
        total_frames=96,
        raw={"output": {"audioMode": "source"}},
        segments=[_seg(0, 0, 48), _seg(1, 48, 96)],
        audio_decode_cache={},
    )


@unittest.skipIf(torch is None, f"package import unavailable: {_IMPORT_ERROR}")
class SegmentSourceAudioTests(unittest.TestCase):
    def test_kept_last_slot_uses_that_segments_source_range(self):
        plan = _plan()
        kept = [output_segment_indices(plan)[i] for i in (1,)]
        images = [torch.zeros(40, 4, 4, 3)]
        calls = []

        def _extract(_timeline, start, end, _fps, audio_cache=None):
            del audio_cache
            calls.append((int(start), int(end)))
            return {"waveform": torch.ones(1, 1, 800), "sample_rate": 44100}

        with mock.patch(
            "ComfyUI_MiniMaxH3_Director.director.audio_export.extract_timeline_audio",
            _extract,
        ):
            outputs, fallback = build_director_audio_outputs(
                plan,
                images,
                export_segments=True,
                segment_indices=kept,
                audio_mode="source",
            )

        self.assertIsNone(fallback)
        self.assertEqual(calls, [(48, 96)])
        self.assertEqual(len(outputs), 1)
        wave = outputs[0]["waveform"]
        self.assertGreater(int(wave.shape[-1]), 0)


if __name__ == "__main__":
    unittest.main()
