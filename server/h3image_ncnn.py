"""Local MiniMax-H3-Image via nihui/h3image-ncnn-vulkan (any Vulkan GPU).

Companion to ``server/h3_ncnn.py``. Standalone binary — no Comfy/CUDA/PyTorch.
Docs: https://github.com/nihui/h3image-ncnn-vulkan
Models: https://huggingface.co/nihui-szyl/h3-image-ncnn (~94 GB)
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

LOG = logging.getLogger("scenemux.h3image_ncnn")
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/tmp/vidmuse/outputs"))


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def default_binary() -> Optional[Path]:
    override = _env("H3IMAGE_NCNN_BINARY") or _env("H3IMAGE_NCNN_VULKAN")
    if override:
        p = Path(override).expanduser()
        return p if p.is_file() else None
    which = shutil.which("h3image-ncnn-vulkan") or shutil.which(
        "h3image-ncnn-vulkan.exe"
    )
    return Path(which) if which else None


def default_model_dir() -> Optional[Path]:
    override = _env("H3IMAGE_NCNN_MODEL_DIR")
    if override:
        p = Path(override).expanduser()
        return p if p.is_dir() else None
    binary = default_binary()
    if binary:
        sibling = binary.parent / "models" / "h3image"
        if sibling.is_dir():
            return sibling
    return None


def configured() -> bool:
    return default_binary() is not None


def _snap32(n: int) -> int:
    return max(32, (int(n) // 32) * 32)


def _canvas(width: int, height: int, megapixels: float = 1.0) -> tuple[int, int]:
    """Aspect-preserving canvas near ``megapixels`` (H3-Image prefers ≥1 MP)."""
    w0, h0 = max(1, width), max(1, height)
    aspect = w0 / float(h0)
    area = max(0.25, megapixels) * 1024 * 1024
    w = (area * aspect) ** 0.5
    h = w / aspect
    return _snap32(round(w)), _snap32(round(h))


class H3ImageNcnnError(RuntimeError):
    def __init__(self, message: str, *, code: str = "h3image_ncnn"):
        super().__init__(message)
        self.code = code


class H3ImageNcnnVulkanClient:
    """Async wrapper around ``h3image-ncnn-vulkan``."""

    def __init__(
        self,
        binary: Optional[str | Path] = None,
        model_dir: Optional[str | Path] = None,
        gpu: Optional[int] = None,
    ):
        bin_path = Path(binary).expanduser() if binary else default_binary()
        if bin_path is None:
            raise H3ImageNcnnError(
                "h3image-ncnn-vulkan not found — set H3IMAGE_NCNN_BINARY",
                code="config",
            )
        self.binary = bin_path
        self.model_dir = (
            Path(model_dir).expanduser() if model_dir else default_model_dir()
        )
        self.gpu = (
            gpu
            if gpu is not None
            else (int(_env("H3IMAGE_NCNN_GPU")) if _env("H3IMAGE_NCNN_GPU") else None)
        )
        self.timeout = float(_env("H3IMAGE_NCNN_TIMEOUT") or 900)
        self.steps = _env_int("H3IMAGE_NCNN_STEPS", 6)
        self.rough_mode = _env_int("H3IMAGE_NCNN_ROUGH_MODE", 0)
        self.megapixels = float(_env("H3IMAGE_NCNN_MEGAPIXELS") or 1.0)

    def _models_ready(self) -> Dict[str, Any]:
        md = self.model_dir
        if md is None or not md.is_dir():
            return {"ready": False, "missing": ["model_dir"]}
        need = (
            "text_encoder/text_encoder.ncnn.param",
            "transformer/transformer-core.ncnn.param",
            "vae/decoder.ncnn.param",
        )
        missing = [n for n in need if not (md / n).is_file()]
        return {"ready": not missing, "missing": missing, "model_dir": str(md)}

    async def health(self) -> Dict[str, Any]:
        models = self._models_ready()
        help_ok = False
        try:
            proc = await asyncio.create_subprocess_exec(
                str(self.binary),
                "-h",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=15)
            text = ((out or b"") + (err or b"")).decode("utf-8", "replace")
            help_ok = "h3image" in text.lower() or "-p prompt" in text
        except Exception as exc:
            return {
                "status": "down",
                "ready": False,
                "binary": str(self.binary),
                "error": str(exc),
                **models,
            }
        ready = help_ok and models["ready"]
        return {
            "status": "up" if ready else ("partial" if help_ok else "down"),
            "ready": ready,
            "binary": str(self.binary),
            "note": "Vulkan MiniMax-H3-Image (ncnn). HF nihui-szyl/h3-image-ncnn",
            **models,
        }

    async def generate_image(
        self,
        prompt: str,
        *,
        dest: Optional[Path] = None,
        width: int = 1024,
        height: int = 576,
        seed: Optional[int] = None,
        reference_image_paths: Optional[Sequence[str]] = None,
    ) -> str:
        refs = [
            str(p)
            for p in (reference_image_paths or [])
            if p and Path(p).is_file()
        ][:10]
        w, h = _canvas(width, height, self.megapixels)
        if seed is None:
            seed = int(time.time()) % (2**31)
        out_dir = OUTPUT_DIR / "h3image_ncnn"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = Path(dest) if dest else out_dir / f"still_{seed % 10000}.png"
        out.parent.mkdir(parents=True, exist_ok=True)

        text = (prompt or "").strip()
        if refs and "<picture 1>" not in text.lower():
            text = (
                "<Picture 1> is the lead performer's identity reference — same face "
                f"and features. Create a new image: {text}"
            )

        cmd: List[str] = [
            str(self.binary),
            "-p",
            text,
            "-o",
            str(out),
            "-s",
            f"{w},{h}",
            "-r",
            str(seed),
            "-l",
            str(self.steps),
            "-w",
            "1",
        ]
        if self.model_dir:
            cmd.extend(["-m", str(self.model_dir)])
        if self.gpu is not None:
            cmd.extend(["-g", str(self.gpu)])
        if self.rough_mode:
            cmd.extend(["--rough-mode", str(self.rough_mode)])
        for ref in refs:
            cmd.extend(["-i", ref])

        env = os.environ.copy()
        tmp = _env("H3_WEIGHT_TMPDIR") or _env("H3IMAGE_NCNN_WEIGHT_TMPDIR")
        if tmp:
            env["H3_WEIGHT_TMPDIR"] = tmp

        LOG.info("h3image-ncnn-vulkan %sx%s refs=%d", w, h, len(refs))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=str(self.binary.parent),
        )
        try:
            _out, err = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise H3ImageNcnnError("h3image-ncnn-vulkan timed out", code="timeout") from exc
        if proc.returncode != 0 or not out.is_file():
            raise H3ImageNcnnError(
                f"h3image-ncnn failed: {(err or b'').decode('utf-8', 'replace')[-800:]}",
                code="runtime",
            )
        return str(out)


async def health_probe() -> Dict[str, Any]:
    if not configured():
        return {
            "status": "unconfigured",
            "ready": False,
            "note": (
                "Optional. Set H3IMAGE_NCNN_BINARY for Vulkan H3-Image stills "
                "without Comfy (nihui/h3image-ncnn-vulkan)."
            ),
        }
    try:
        return await H3ImageNcnnVulkanClient().health()
    except Exception as exc:
        return {"status": "down", "ready": False, "error": str(exc)}
