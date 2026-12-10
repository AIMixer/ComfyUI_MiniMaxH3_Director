"""MiniMax H3 Director (Tela) — same timeline UI, Tela as the sampling engine.

The stock MiniMaxH3Director samples through ComfyUI's MODEL/CLIP objects. This
node keeps the whole timeline/segment/planning stack and swaps only the engine:
every segment is rendered by the external Tela runtime, which a separate
process loads from file paths.

Node inputs therefore differ only in the model slots: instead of MODEL/CLIP/VAE
objects you pick checkpoint / text_encoder / video_vae / audio_vae by filename,
because Tela takes paths and builds its own model.
"""

from __future__ import annotations

import folder_paths

from ..director.tela_executor import execute_director_plan_tela
from .director_common import prepare_director_plan, timeline_required_inputs

_CATEGORY = "MiniMaxH3"

_DEFAULT_CHECKPOINT = "Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors"
_DEFAULT_ENCODER = "qwen3vl_32b_minimax_h3_int4.safetensors"
_DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
_DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"


def _combo(category: str, default: str | None = None, tooltip: str = ""):
    names = folder_paths.get_filename_list(category) or []
    if default and default in names:
        names = [default, *[n for n in names if n != default]]
    meta = {"tooltip": tooltip} if tooltip else {}
    return (names or [""], meta)


class MiniMaxH3DirectorTela:
    """Timeline Director whose segments are rendered by the Tela runtime."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": _combo(
                    "diffusion_models", _DEFAULT_CHECKPOINT,
                    "H3 diffusion model file. Tela loads it directly (no UNETLoader needed).",
                ),
                "text_encoder": _combo(
                    "text_encoders", _DEFAULT_ENCODER,
                    "Qwen3-VL 32B text encoder file.",
                ),
                "video_vae": _combo(
                    "vae", _DEFAULT_VIDEO_VAE,
                    "H3 video VAE (used for both encode and decode).",
                ),
                "audio_vae": _combo(
                    "vae", _DEFAULT_AUDIO_VAE,
                    "H3 audio VAE.",
                ),
                **timeline_required_inputs(),
                "steps": (
                    "INT",
                    {"default": 6, "min": 1, "max": 100,
                     "tooltip": "Tela sampling steps. Turbo LoRAs usually want 4-8."},
                ),
                "sampler": (
                    "STRING",
                    {"default": "euler",
                     "tooltip": (
                         "Any Tela sampler: lcm, euler, piflow, res_2s, euler_ancestral, "
                         "res_multistep, dpmpp_2m, dpmpp_2m_sde, er_sde, dpmpp_3m_sde."
                     )},
                ),
                "vram_budget": (
                    "STRING",
                    {"default": "8gb",
                     "tooltip": "auto, or a hard cap such as 6gb / 8gb / 12gb / 7230mb."},
                ),
                "shift_video": (
                    "FLOAT",
                    {"default": 12.0, "min": 0.0, "max": 100.0, "step": 0.1},
                ),
                "shift_audio": (
                    "FLOAT",
                    {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1},
                ),
            },
            "optional": {
                "i2v_groups": ("MMX_DIR_GROUP", {"tooltip": "External i2v/t2v group(s)."}),
                "r2v_groups": ("MMX_DIR_GROUP", {"tooltip": "External r2v group(s)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "INT")
    RETURN_NAMES = ("images", "audio", "fps", "frame_count")
    FUNCTION = "execute"
    CATEGORY = _CATEGORY

    def execute(
        self,
        checkpoint,
        text_encoder,
        video_vae,
        audio_vae,
        task_type,
        global_prompt,
        frame_rate,
        width,
        height,
        ref_max_size,
        total_frames,
        timeline_data,
        steps=6,
        sampler="euler",
        vram_budget="8gb",
        shift_video=12.0,
        shift_audio=3.0,
        unique_id=None,
        i2v_groups=None,
        r2v_groups=None,
    ):
        plan = prepare_director_plan(
            timeline_data=timeline_data,
            task_type=task_type,
            global_prompt=global_prompt,
            total_frames=total_frames,
            frame_rate=frame_rate,
            width=width,
            height=height,
            ref_max_size=ref_max_size,
            unique_id=unique_id,
            i2v_groups=i2v_groups,
            r2v_groups=r2v_groups,
        )

        images, audio = execute_director_plan_tela(
            plan,
            checkpoint=checkpoint,
            text_encoder=text_encoder,
            video_vae=video_vae,
            audio_vae=audio_vae,
            steps=steps,
            sampler=sampler,
            vram_budget=vram_budget,
            shift_video=shift_video,
            shift_audio=shift_audio,
        )

        return (images, audio, float(plan.frame_rate), int(images.shape[0]))
