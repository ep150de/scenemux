"""Studio pipeline lane helpers: director / stills / video routing."""

from __future__ import annotations

from typing import Any, Dict, Optional

DIRECTOR_CHOICES = ("cloud_llm", "home_agent", "hermes")
STILLS_CHOICES = ("comfy", "home_agent", "fal", "ncnn_vulkan")
VIDEO_CHOICES = ("comfy_cloud", "comfy_local", "home_agent", "fal", "ncnn_vulkan")
# Which model renders storyboard/identity stills when the stills lane is Comfy.
# ``auto`` picks MiniMax-H3-Image only when the local Comfy host has the weights,
# the ``MiniMaxH3ImageConditioning`` node, and enough VRAM; otherwise Z-Image.
# ``h3image_ncnn`` uses the standalone Vulkan binary (nihui/h3image-ncnn-vulkan).
STILL_MODEL_CHOICES = ("auto", "zimage", "h3image", "h3image_ncnn")
VIDEO_MODEL_CHOICES = (
    "minimax-h3",
    "ltx23",
    "fasth3",
    "hybrid_ltx",
    "hybrid_fast",
)

PRESETS: Dict[str, Dict[str, str]] = {
    "cloud": {
        "pipeline_director": "cloud_llm",
        "pipeline_stills": "comfy",
        "pipeline_video": "comfy_cloud",
        "video_model": "minimax-h3",
    },
    "playground": {
        "pipeline_director": "home_agent",
        "pipeline_stills": "comfy",
        "pipeline_video": "comfy_local",
        "video_model": "ltx23",
    },
    "playground_agent": {
        "pipeline_director": "home_agent",
        "pipeline_stills": "home_agent",
        "pipeline_video": "home_agent",
        "video_model": "minimax-h3",
    },
    "hybrid": {
        "pipeline_director": "home_agent",
        "pipeline_stills": "home_agent",
        "pipeline_video": "comfy_local",
        "video_model": "minimax-h3",
    },
    "hybrid_fast": {
        "pipeline_director": "home_agent",
        "pipeline_stills": "comfy",
        "pipeline_video": "comfy_local",
        "video_model": "hybrid_fast",
    },
    "fast_draft": {
        "pipeline_director": "cloud_llm",
        "pipeline_stills": "comfy",
        "pipeline_video": "comfy_local",
        "video_model": "fasth3",
    },
    # Local Vulkan MiniMax-H3 (nihui/h3-ncnn-vulkan) — any GPU, no Comfy/CUDA
    "ncnn_vulkan": {
        "pipeline_director": "cloud_llm",
        "pipeline_stills": "ncnn_vulkan",
        "pipeline_video": "ncnn_vulkan",
        "video_model": "minimax-h3",
    },
}


def normalize_video_model(raw: Any) -> str:
    vm = str(raw or "minimax-h3").strip().lower().replace(" ", "_")
    aliases = {
        "minimax-h3": "minimax-h3",
        "minimax_h3": "minimax-h3",
        "minimaxh3": "minimax-h3",
        "h3": "minimax-h3",
        "ref2va": "minimax-h3",
        "ltx23": "ltx23",
        "ltx-23": "ltx23",
        "ltx_23": "ltx23",
        "ltx": "ltx23",
        "fasth3": "fasth3",
        "fast-h3": "fasth3",
        "fast_h3": "fasth3",
        "fastvideo": "fasth3",
        "hybrid_ltx": "hybrid_ltx",
        "hybrid-ltx": "hybrid_ltx",
        "hybridltx": "hybrid_ltx",
        "hybrid_fast": "hybrid_fast",
        "hybrid-fast": "hybrid_fast",
        "hybridfast": "hybrid_fast",
    }
    mapped = aliases.get(vm, vm)
    if mapped not in VIDEO_MODEL_CHOICES:
        return "minimax-h3"
    return mapped


def normalize_still_model(raw: Any) -> str:
    """Normalize a Comfy stills model choice (auto / zimage / h3image)."""
    sm = str(raw or "").strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    aliases = {
        "": "auto",
        "auto": "auto",
        "default": "auto",
        "zimage": "zimage",
        "zimageturbo": "zimage",
        "turbo": "zimage",
        "h3image": "h3image",
        "minimaxh3image": "h3image",
        "h3img": "h3image",
        "h3": "h3image",
        "h3imagencnn": "h3image_ncnn",
        "h3imagencnnvulkan": "h3image_ncnn",
        "ncnn": "h3image_ncnn",
        "ncnnvulkan": "h3image_ncnn",
    }
    return aliases.get(sm, "auto")


def is_perf_scene(scene_type: Any) -> bool:
    stype = str(scene_type or "").strip().upper()
    return stype in ("PERF", "PERFORMANCE") or stype.startswith("PERF")


def resolve_scene_engine(
    video_model: str,
    scene_type: Any = None,
    *,
    has_image: bool = True,
    override: Any = None,
) -> str:
    """Pick concrete engine for one scene (no hybrid wrappers).

    ``override`` may be a concrete engine (minimax-h3 / fasth3 / ltx23) set
    per-scene in the studio Advanced tools.
    """
    raw_ov = str(override or "").strip().lower()
    if raw_ov in ("", "auto", "default", "none"):
        engine = None
    else:
        ov = normalize_video_model(override)
        if ov in ("minimax-h3", "fasth3", "ltx23"):
            engine = ov
        else:
            engine = None

    if engine is None:
        vm = normalize_video_model(video_model)
        if vm == "hybrid_ltx":
            engine = "minimax-h3" if is_perf_scene(scene_type) else "ltx23"
        elif vm == "hybrid_fast":
            engine = "minimax-h3" if is_perf_scene(scene_type) else "fasth3"
        else:
            engine = vm

    # LTX IA2V needs a still; fall back to FastH3 T2V / I2V
    if engine == "ltx23" and not has_image:
        return "fasth3"
    return engine


def normalize_pipeline(session: Dict[str, Any], request: Dict[str, Any]) -> Dict[str, str]:
    """Resolve pipeline lanes from request, session, legacy booleans, or comfy_backend."""
    # Explicit lanes win
    director = str(
        request.get("pipeline_director")
        or session.get("pipeline_director")
        or ""
    ).strip().lower()
    stills = str(
        request.get("pipeline_stills")
        or session.get("pipeline_stills")
        or ""
    ).strip().lower()
    video = str(
        request.get("pipeline_video")
        or session.get("pipeline_video")
        or ""
    ).strip().lower()

    # Legacy Home Agent flags
    if not director:
        if request.get("use_home_agent_llm") is True or session.get("use_home_agent_llm"):
            director = "home_agent"
        else:
            director = "cloud_llm"
    if not stills:
        if request.get("use_home_agent_stills") is True or session.get(
            "use_home_agent_stills"
        ):
            stills = "home_agent"
        else:
            stills = "comfy"
    if not video:
        comfy = str(
            request.get("comfy_backend")
            or session.get("comfy_backend")
            or "cloud"
        ).strip().lower()
        if comfy == "cloud":
            video = "comfy_cloud"
        else:
            video = "comfy_local"

    if director not in DIRECTOR_CHOICES:
        director = "cloud_llm"
    if stills not in STILLS_CHOICES:
        stills = "comfy"
    if video not in VIDEO_CHOICES:
        video = "comfy_cloud"

    video_model = normalize_video_model(
        request.get("video_model")
        or session.get("video_model")
        or request.get("video_backend")
        or "minimax-h3"
    )

    return {
        "pipeline_director": director,
        "pipeline_stills": stills,
        "pipeline_video": video,
        "video_model": video_model,
    }


def comfy_backend_for_video(pipeline_video: str) -> str:
    if pipeline_video == "comfy_cloud":
        return "cloud"
    if pipeline_video == "fal":
        return "cloud"  # FAL is separate; Comfy unused for video
    if pipeline_video == "ncnn_vulkan":
        return "local"  # ncnn binary; Comfy optional for stills only
    return "local"


def needs_home_agent(lanes: Dict[str, str]) -> bool:
    return (
        lanes.get("pipeline_director") == "home_agent"
        or lanes.get("pipeline_stills") == "home_agent"
        or lanes.get("pipeline_video") == "home_agent"
    )


def needs_comfy_url(lanes: Dict[str, str]) -> bool:
    if lanes.get("pipeline_video") == "comfy_local":
        return True
    if lanes.get("pipeline_stills") == "comfy" and lanes.get("pipeline_video") not in (
        "comfy_cloud",
        "fal",
        "ncnn_vulkan",
    ):
        return True
    return False


def needs_fal_key(lanes: Dict[str, str]) -> bool:
    return (
        lanes.get("pipeline_video") == "fal"
        or lanes.get("pipeline_stills") == "fal"
    )


def needs_ncnn_vulkan(lanes: Dict[str, str]) -> bool:
    return (
        lanes.get("pipeline_video") == "ncnn_vulkan"
        or lanes.get("pipeline_stills") == "ncnn_vulkan"
    )


def apply_preset(name: str) -> Optional[Dict[str, str]]:
    key = (name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return PRESETS.get(key)


def engine_label(engine: str) -> str:
    return {
        "minimax-h3": "MiniMax H3 Ref2VA",
        "ltx23": "LTX-2.3 IA2V",
        "fasth3": "FastH3 8-step",
        "h3-ncnn": "H3 ncnn Vulkan",
        "ncnn_vulkan": "H3 ncnn Vulkan",
    }.get(engine, engine)
