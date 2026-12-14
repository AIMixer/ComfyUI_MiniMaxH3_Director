"""ComfyUI MiniMax H3 Director — timeline plugin for MiniMax-H3 AV generation.

Based on ComfyUI official MiniMax H3 support (PR #15224 / #15228).
Licensed under the Apache License, Version 2.0. See LICENSE.
"""

from .nodes.conditioning import (
    MiniMaxH3DirectorConditioning,
    MiniMaxH3DirectorPlannerConditioning,
)
from .nodes.director import MiniMaxH3Director
from .nodes.director_tela import MiniMaxH3DirectorTela
from .nodes.director_refine import MiniMaxH3DirectorRefine
from .nodes.director_selflift import MiniMaxH3DirectorSelfLift
from .nodes.director_semantic_bridge import MiniMaxH3DirectorSemanticBridge
from .nodes.director_face_refine import MiniMaxH3DirectorFaceRefine
from .nodes.director_relay_vsr import MiniMaxH3DirectorRelayVSR
from .nodes.director_groups import (
    MiniMaxH3DirectorGroupImageToVideo,
    MiniMaxH3DirectorGroupReferenceToVideo,
    MiniMaxH3DirectorGroupsCombine,
)

NODE_CLASS_MAPPINGS = {
    "MiniMaxH3Director": MiniMaxH3Director,
    "MiniMaxH3DirectorRefine": MiniMaxH3DirectorRefine,
    "MiniMaxH3DirectorSelfLift": MiniMaxH3DirectorSelfLift,
    "MiniMaxH3DirectorSemanticBridge": MiniMaxH3DirectorSemanticBridge,
    "MiniMaxH3DirectorFaceRefine": MiniMaxH3DirectorFaceRefine,
    "MiniMaxH3DirectorRelayVSR": MiniMaxH3DirectorRelayVSR,
    "MiniMaxH3DirectorTela": MiniMaxH3DirectorTela,
    # Legacy type id kept so older workflows still load.
    "ComfyMiniMaxH3Director": MiniMaxH3Director,
    "MiniMaxH3DirectorConditioning": MiniMaxH3DirectorConditioning,
    "MiniMaxH3DirectorPlannerConditioning": MiniMaxH3DirectorPlannerConditioning,
    "MiniMaxH3DirectorGroupImageToVideo": MiniMaxH3DirectorGroupImageToVideo,
    "MiniMaxH3DirectorGroupReferenceToVideo": MiniMaxH3DirectorGroupReferenceToVideo,
    # Must stay in NODE_CLASS_MAPPINGS: ComfyUI skips comfy_entrypoint when
    # NODE_CLASS_MAPPINGS is present (if/elif in load_custom_node).
    "MiniMaxH3DirectorGroupsCombine": MiniMaxH3DirectorGroupsCombine,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3Director": "MiniMaxH3Director",
    "MiniMaxH3DirectorRefine": "MiniMax H3 Director Refine",
    "MiniMaxH3DirectorSelfLift": "MiniMax H3 Director SelfLift",
    "MiniMaxH3DirectorSemanticBridge": "MiniMax H3 Director Semantic Bridge",
    "MiniMaxH3DirectorFaceRefine": "MiniMax H3 Director FaceRefine",
    "MiniMaxH3DirectorRelayVSR": "MiniMax H3 Director RelayVSR",
    "MiniMaxH3DirectorTela": "MiniMax H3 Director (Tela)",
    "ComfyMiniMaxH3Director": "MiniMaxH3Director",
    "MiniMaxH3DirectorConditioning": "MiniMax H3 Director Conditioning",
    "MiniMaxH3DirectorPlannerConditioning": "MiniMax H3 Director Planner Conditioning",
    "MiniMaxH3DirectorGroupImageToVideo": "MiniMax H3 Director Group (Image to Video)",
    "MiniMaxH3DirectorGroupReferenceToVideo": "MiniMax H3 Director Group (Reference to Video)",
    "MiniMaxH3DirectorGroupsCombine": "MiniMax H3 Director Groups Combine",
}

WEB_DIRECTORY = "./web/js"

import logging

_log = logging.getLogger("ComfyUI-MiniMaxH3-Director")

try:
    from .director.http_routes import register_routes as _register_director_routes

    if not _register_director_routes():
        _log.warning(
            "MiniMax H3 Director HTTP routes deferred (PromptServer not ready). "
            "Restart ComfyUI if /minimax/director/* returns 404."
        )
except Exception as _director_routes_exc:
    _log.warning("MiniMax H3 Director HTTP routes failed to load: %s", _director_routes_exc)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
