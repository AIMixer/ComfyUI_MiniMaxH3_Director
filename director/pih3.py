"""pi-H3 v1.5 (2/4 steps, DWD) support for MiniMax H3 Director.

Drop this file into the Director repo as ``director/pih3.py`` (the patch
script does it for you). It is only imported when the Director node's
``pih3_steps`` dropdown is set to "2 steps" or "4 steps"; with "off" the
Director behaves exactly as before.

What pi-H3 mode does
--------------------
* Loads the pi-H3 v1.5 DWD adapter (INT8 ConvRot) from ``models/loras`` onto
  the segment model, using ComfyUI-piFlow's own loader
  (``LakonLabAdapterLoader``). The adapter is a LakonLab adapter, NOT a
  stock ComfyUI LoRA: its weights are diffusers-style keys plus a ``dwd_``
  pixel head, so the Director's normal LoRA loader cannot load it.
* Forces 2 or 4 euler steps with the manual sigmas below. These are exactly
  the sigmas the pi-Flow Scheduler produces for pi-H3 1.5 (shift 12,
  max_raw_t 1.0, final_step_size_scale 0.5) -- verified 2026-12-08:
      2 steps: raw_t = linspace(1.0, 0.5/1.5, 2)      -> [1.0, 6/7, 0]
      4 steps: raw_t = linspace(1.0, 0.5/3.5, 4)      -> [1.0, 30/31, 9/10, 2/3, 0]
  The Director's own steps / scheduler / sigmas input are overridden.
* Decodes the video with piFlow's DWD Decode (the DWD head predicts pixels
  directly at the last sampling step, so the video VAE decoder is skipped).
  Audio is still decoded with the audio VAE, unchanged.

Requirements
------------
* ComfyUI-piFlow installed (https://github.com/Lakonik/ComfyUI-piFlow),
  in ``ComfyUI/custom_nodes/ComfyUI-piFlow``. It is imported lazily, only
  when pi-H3 mode is on, so the Director still loads without it.
* The DWD adapter file in ``ComfyUI/models/loras``:
      2 steps: pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors
      4 steps: pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors
  from https://huggingface.co/Lakonik/pi-H3 (pi-H3 1.5).
* Base model, text encoder and VAEs are the same as the standard Director
  setup (INT8 ConvRot base, Qwen3-VL-32B NVFP4 encoder, video + audio VAE).
  The video VAE is still needed: it encodes the first/last frames.

Notes / limits (v1)
-------------------
* pi-H3 mode is for the standard single-stage first pass. Refine, if wired,
  uses its own sigmas (wire the same manual sigmas to the Refine node's
  sigmas port); a custom Refine.refine_model without the adapter falls back
  to VAE decode for that pass (logged as a warning).
* The DWD head fires on the positive pass at the last step, so keep cfg at
  1.0 (BasicGuider, the Director default) unless you know what you are doing.
* The segment-continuity tone-match patch (continuity_tone_match_v2.py)
  still applies: it works on decoded frames, after DWD decode.
* v3 continuity (2026-12-08): in pi-H3/DWD mode the motion-context pin is
  built from the previous segment's DWD-decoded tail frames, VAE-encoded
  (the "pixels" path), NOT from the raw latent tail. pi-H3 was trained with
  VAE-encoded image conditioning (first/last frame), not raw latent pins, so
  the latent pin does not anchor the continuation in DWD mode and the seam
  jumps. The VAE-encoded DWD frames are the conditioning format pi-H3 knows
  how to follow. With pih3_steps="off" the pin is unchanged (latent tail).
* Not tested on ComfyUI/GPU here (no ComfyUI on this machine). Test with a
  short 1-segment run first, then a 2-segment continuity run.
"""

from __future__ import annotations

import logging

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.director.pih3")

# Manual sigmas, exactly as specified for pi-H3 v1.5. See the module docstring
# for the derivation; they match the pi-Flow Scheduler output (shift 12,
# max_raw_t 1.0, final_step_size_scale 0.5).
PIH3_SIGMAS_2 = [1.0, 0.857143, 0.0]
PIH3_SIGMAS_4 = [1.0, 0.96774, 0.90000, 0.66667, 0.0]

# DWD adapters (INT8 ConvRot, ComfyUI only). Saved under models/loras/.
PIH3_ADAPTER_FILES = {
    2: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
    4: "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
}

PIH3_SAMPLER = "euler"
PIH3_ADAPTER_STRENGTH = 1.0
PIH3_HF_REPO = "Lakonik/pi-H3"
PIH3_PIFLOW_REPO = "https://github.com/Lakonik/ComfyUI-piFlow"


def parse_pih3_steps(value):
    """Normalize the Director node's pih3_steps dropdown to 0 (off), 2 or 4."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        n = int(value)
        return n if n in (2, 4) else 0
    s = str(value).strip().lower()
    if s in ("off", "none", "0", "", "false"):
        return 0
    if s.startswith("2"):
        return 2
    if s.startswith("4"):
        return 4
    return 0


def pih3_sigmas(steps):
    """Manual sigma list for a pi-H3 step count (2 or 4)."""
    n = parse_pih3_steps(steps)
    if n == 2:
        return list(PIH3_SIGMAS_2)
    if n == 4:
        return list(PIH3_SIGMAS_4)
    raise ValueError("pi-H3 steps must be 2 or 4, got %r" % (steps,))


def pih3_adapter_file(steps):
    """DWD adapter filename for a pi-H3 step count (2 or 4)."""
    n = parse_pih3_steps(steps)
    if n not in PIH3_ADAPTER_FILES:
        raise ValueError("pi-H3 steps must be 2 or 4, got %r" % (steps,))
    return PIH3_ADAPTER_FILES[n]


def _load_piflow():
    """Return (LakonLabAdapterLoader, DWDDecode) from ComfyUI-piFlow.

    Finds the piFlow package ComfyUI already loaded (by its file location),
    else imports it, else loads it from the file path under custom_nodes.
    Raises a clear RuntimeError if ComfyUI-piFlow is not installed.

    NOTE (v2 fix, 2026-12-08): a plain hasattr() scan of sys.modules is NOT
    used here. Some ComfyUI modules (notably comfy.ops) answer ANY attribute
    name with a lazy _OpNamespace object via a catch-all __getattr__, so
    hasattr() is True for names they do not really have. The v1 scan matched
    such a module and returned its _OpNamespace as the "loader", which then
    failed with "TypeError: '_OpNamespace' object is not callable". The
    loader/decoder must be real classes (isinstance check), and the module
    must be the piFlow package (found by its file path).
    """
    import importlib
    import os
    import sys

    def _classes_from(mod):
        if mod is None:
            return None
        loader = getattr(mod, "LakonLabAdapterLoader", None)
        decoder = getattr(mod, "DWDDecode", None)
        # The real ones are classes; a lazy _OpNamespace is not a type.
        if isinstance(loader, type) and isinstance(decoder, type):
            return loader, decoder
        return None

    # 1. The piFlow package ComfyUI already loaded: find it by file location.
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        f = getattr(mod, "__file__", "") or ""
        if "ComfyUI-piFlow" in f.replace("\\", "/"):
            found = _classes_from(mod)
            if found is not None:
                return found
    # 2. Exact module name (ComfyUI registers custom nodes under the folder name).
    found = _classes_from(sys.modules.get("ComfyUI-piFlow"))
    if found is not None:
        return found
    # 3. Normal import (works once ComfyUI has loaded the custom node).
    try:
        found = _classes_from(importlib.import_module("ComfyUI-piFlow"))
        if found is not None:
            return found
    except Exception:
        pass
    # 4. Load it from the file path: custom_nodes/ComfyUI-piFlow.
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))  # director/
    custom_nodes = os.path.dirname(os.path.dirname(here))  # custom_nodes/
    candidates = [os.path.join(custom_nodes, "ComfyUI-piFlow")]
    try:
        for name in sorted(os.listdir(custom_nodes)):
            if name.startswith("ComfyUI-piFlow") and os.path.isfile(
                os.path.join(custom_nodes, name, "lakonlab_loaders.py")
            ):
                candidates.append(os.path.join(custom_nodes, name))
    except OSError:
        pass
    piflow_dir = None
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "lakonlab_loaders.py")):
            piflow_dir = cand
            break
    if piflow_dir is None:
        raise RuntimeError(
            "MiniMax H3 Director: pi-H3 mode needs ComfyUI-piFlow, but it was not found under %s. "
            "Install it first (git clone %s into ComfyUI/custom_nodes) and restart ComfyUI."
            % (custom_nodes, PIH3_PIFLOW_REPO)
        )
    init_py = os.path.join(piflow_dir, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        "ComfyUI-piFlow", init_py, submodule_search_locations=[piflow_dir]
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            "MiniMax H3 Director: could not load ComfyUI-piFlow from %s." % init_py
        )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["ComfyUI-piFlow"] = pkg
    spec.loader.exec_module(pkg)
    found = _classes_from(pkg)
    if found is None:
        raise RuntimeError(
            "MiniMax H3 Director: ComfyUI-piFlow was loaded from %s but did not expose "
            "LakonLabAdapterLoader / DWDDecode. Update ComfyUI-piFlow." % piflow_dir
        )
    return found


def apply_pih3_adapter(model, steps, strength=PIH3_ADAPTER_STRENGTH):
    """Return ``model`` with the pi-H3 v1.5 DWD adapter patched in.

    Loads the INT8 ConvRot DWD safetensors from ``models/loras`` via
    piFlow's LakonLabAdapterLoader (diffusers-key LoRA + ``dwd_`` pixel
    head). The base model is never mutated -- the loader clones it.
    """
    n = parse_pih3_steps(steps)
    if n not in (2, 4):
        return model
    Loader, _ = _load_piflow()
    fname = pih3_adapter_file(n)
    try:
        patched = Loader().load_adapter(model, fname, float(strength))
    except Exception as exc:
        raise RuntimeError(
            "MiniMax H3 Director: could not load the pi-H3 %d-step DWD adapter '%s' "
            "from models/loras (%s). Download it from https://huggingface.co/%s "
            "and save it to ComfyUI/models/loras/%s."
            % (n, fname, exc, PIH3_HF_REPO, fname)
        ) from exc
    out = patched[0] if isinstance(patched, (tuple, list)) else patched
    log.info("pi-H3: %d-step DWD adapter applied: %s", n, fname)
    return out


def decode_pih3_video(samples):
    """Decode a sampled AV latent's video with piFlow's DWD Decode.

    Returns the IMAGE tensor (frames in [0, 1]) the DWD head predicted at
    the last sampling step. Audio is NOT decoded here -- the Director still
    decodes audio from the same latent with the audio VAE.
    """
    _, DWDDecode = _load_piflow()
    out = DWDDecode().decode(samples)
    images = out[0] if isinstance(out, (tuple, list)) else out
    return images
