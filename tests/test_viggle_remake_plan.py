"""Viggle Remake frame plan and the off-switch cache contract. No GPU."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[1]
_COMFY = Path(r"E:\portables\ComfyUI_MiniMaxH3\ComfyUI")
sys.path.insert(0, str(_ROOT.parent))
if _COMFY.is_dir():
    sys.path.insert(0, str(_COMFY))

from ComfyUI_MiniMaxH3_Director.director.viggle_remake import (
    MAX_FRAMES,
    MIN_FRAMES,
    fit_remake_canvas,
    normalize_pins,
    plan_windows,
    read_remake_settings,
    remake_cache_identity,
    stamps,
)


def _on_grid(n: int) -> bool:
    return n >= MIN_FRAMES and n <= MAX_FRAMES and (n - 5) % 17 == 0


class RemakePlanTests(unittest.TestCase):
    def test_large_export_samples_inside_the_official_box(self):
        self.assertEqual(fit_remake_canvas(736, 1280), (736, 1280))
        self.assertEqual(fit_remake_canvas(1280, 736), (1280, 736))
        self.assertEqual(fit_remake_canvas(2880, 2176), (960, 736))
        self.assertEqual(fit_remake_canvas(1920, 1080), (1280, 736))

    def test_short_clip_pads_then_keeps_user_length(self):
        windows = plan_windows(24)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].keep, 24)
        self.assertEqual(windows[0].prefix, 0)
        self.assertEqual(windows[0].sample_frames, 90)
        self.assertTrue(_on_grid(windows[0].sample_frames))

    def test_mid_length_snaps_up_without_splitting(self):
        windows = plan_windows(300)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].keep, 300)
        self.assertEqual(windows[0].sample_frames, 311)
        self.assertTrue(_on_grid(311))

    def test_long_clip_splits_and_keeps_sum_to_user_length(self):
        user = 400
        windows = plan_windows(user)
        self.assertGreater(len(windows), 1)
        self.assertEqual(sum(w.keep for w in windows), user)
        self.assertEqual(windows[0].prefix, 0)
        self.assertEqual(windows[0].keep, 294)
        self.assertGreater(windows[1].prefix, 0)
        self.assertEqual(windows[1].prefix % 17, 0)
        for window in windows:
            self.assertTrue(_on_grid(window.sample_frames))
            self.assertGreaterEqual(window.sample_frames, window.prefix + window.keep)

    def test_stamps_match_official_pair_average(self):
        labels = stamps(90)
        self.assertEqual("%.1f" % labels[0], "0.2")
        self.assertTrue(all(a < b for a, b in zip(labels, labels[1:])))

    def test_absent_switch_is_off(self):
        spec = read_remake_settings({}, {})
        self.assertFalse(spec["enabled"])
        self.assertEqual(spec["mode"], "edit")
        self.assertEqual(spec["pins"], [])

    def test_output_switch_applies_to_v2v_segment_data(self):
        spec = read_remake_settings(
            {"remakePins": [{"imageFile": "a.png", "frame": 3}]},
            {"output": {"remakeEnabled": True, "remakeMode": "swap", "remakeLora": "edit.safetensors"}},
        )
        self.assertTrue(spec["enabled"])
        self.assertEqual(spec["mode"], "swap")
        self.assertNotIn("lora", spec)
        self.assertEqual(spec["pins"], [])
        ignored = read_remake_settings(
            {},
            {"output": {"remakeEnabled": True, "remakeRef": "clean.png"}},
        )
        self.assertEqual(ignored["pins"], [])

    def test_pin_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            normalize_pins([{"imageFile": "a.png", "frame": 12}], 10)

    def test_off_switch_has_no_cache_identity(self):
        seg = SimpleNamespace(remake_enabled=False, remake_mode="edit", remake_lora="x", remake_pins=[])
        self.assertIsNone(remake_cache_identity(seg))
        bare = SimpleNamespace()
        self.assertIsNone(remake_cache_identity(bare))

    def test_on_switch_changes_fingerprint_only_then(self):
        from ComfyUI_MiniMaxH3_Director.director.segment_cache import (
            _segment_identity_fingerprint,
        )

        def seg(**extra):
            base = dict(
                index=0,
                start_frame=0,
                end_frame=24,
                prompt="keep the room",
                negative_prompt="",
                task_key="v2v",
                refs=[],
                ref_audios=[],
                ref_videos=[],
                reference_video_meta={},
                reference_video_start_frame=0,
                ref_image_size="match",
                continuity_from_prev=True,
            )
            base.update(extra)
            return SimpleNamespace(**base)

        plan = SimpleNamespace(
            width=832,
            height=480,
            frame_rate=24.0,
            output_mode="long_edge",
            ref_max_size=848,
            continuity_enabled=False,
            continuity_overlap_frames=0,
            continuity_mode="guide",
            continuity_redraw=0.1,
            continuity_keep_tail=True,
            raw={},
            external_groups_witness=None,
        )
        off = _segment_identity_fingerprint(seg(), plan)
        explicit = _segment_identity_fingerprint(seg(remake_enabled=False), plan)
        self.assertEqual(off, explicit)
        self.assertNotIn("remake", off)
        on = _segment_identity_fingerprint(
            seg(remake_enabled=True, remake_mode="edit", remake_lora="edit.safetensors", remake_merged=False, remake_pins=[]),
            plan,
        )
        self.assertIn("remake", on)
        self.assertNotEqual(off, on)


if __name__ == "__main__":
    unittest.main()
