"""Local MiniMax-H3 via nihui/h3-ncnn-vulkan (any Vulkan GPU).

Standalone C++/ncnn binary — no CUDA, PyTorch, Comfy, or Python runtime for
inference. Streams weights from disk so mid-VRAM GPUs (e.g. Arc Pro B70) can
run Ref2VA / FL2VA / T2VA. SceneMux still owns audio slicing and final mux.

Docs: https://github.com/nihui/h3-ncnn-vulkan
Models: https://huggingface.co/nihui-szyl/h3-ncnn
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

LOG = logging.getLogger("scenemux.h3_ncnn")

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/tmp/vidmuse/outputs"))

# Workflows the binary understands (-t).
WORKFLOWS = ("t2va", "fl2va", "ref2va")

# Model fingerprints used for readiness checks (relative to the model dir).
_CORE_MARKERS = (
    "text_encoder/text_encoder.ncnn.param",
    "vae/decoder.ncnn.param",
    "audio_vae/decoder.ncnn.param",
)
_FL2VA_MARKERS = (
    "transformer/fl2va/transformer-core.ncnn.param",
)
_REF2VA_MARKERS = (
    "transformer/ref2va/transformer-core.ncnn.param",
    "vision/vision_encoder.ncnn.param",
)
_FL2VA_VISION = (
    "vision/vision_encoder.ncnn.param",
    "vae/encoder_spatial.ncnn.param",
)


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


def default_binary() -> Optional[Path]:
    """Resolve the h3-ncnn-vulkan executable from env or PATH."""
    override = _env("H3_NCNN_BINARY") or _env("H3_NCNN_VULKAN")
    if override:
        p = Path(override).expanduser()
        return p if p.is_file() else None
    which = shutil.which("h3-ncnn-vulkan") or shutil.which("h3-ncnn-vulkan.exe")
    return Path(which) if which else None


def default_model_dir() -> Optional[Path]:
    """Resolve the ncnn ``models/h3`` directory."""
    override = _env("H3_NCNN_MODEL_DIR") or _env("H3_NCNN_MODELS")
    if override:
        p = Path(override).expanduser()
        return p if p.is_dir() else None
    binary = default_binary()
    if binary:
        sibling = binary.parent / "models" / "h3"
        if sibling.is_dir():
            return sibling
        # Release ZIPs put the binary next to models/; cwd-relative fallback.
        cwd = Path.cwd() / "models" / "h3"
        if cwd.is_dir():
            return cwd
    return None


def remote_url() -> str:
    """Optional LAN gateway on the Vulkan box (``H3_NCNN_REMOTE_URL``)."""
    return _env("H3_NCNN_REMOTE_URL").rstrip("/")


def configured() -> bool:
    """True when a local binary or a remote gateway URL is configured."""
    return bool(remote_url()) or default_binary() is not None


def _h3_align_frames(num_frames: int) -> int:
    """Snap to the H3 17k+5 frame grid (matches Comfy MiniMax H3)."""
    n = max(5, int(num_frames))
    return n + (5 - (n % 17)) % 17


def _snap32(n: int, lo: int = 32, hi: int = 4096) -> int:
    n = max(lo, min(hi, int(n)))
    return max(lo, (n // 32) * 32)


def _has_marker(model_dir: Path, relative: str) -> bool:
    return (model_dir / relative).is_file()


def probe_models(model_dir: Optional[Path]) -> Dict[str, Any]:
    """Report which workflows the installed model pack can run."""
    if model_dir is None or not model_dir.is_dir():
        return {
            "ready": False,
            "t2va": False,
            "fl2va": False,
            "ref2va": False,
            "missing": ["model_dir"],
            "model_dir": None,
        }
    missing_core = [m for m in _CORE_MARKERS if not _has_marker(model_dir, m)]
    t2va = not missing_core and all(
        _has_marker(model_dir, m) for m in _FL2VA_MARKERS
    )
    fl2va = t2va and all(_has_marker(model_dir, m) for m in _FL2VA_VISION)
    ref2va = (
        not missing_core
        and all(_has_marker(model_dir, m) for m in _REF2VA_MARKERS)
        and _has_marker(model_dir, "audio_vae/encoder.ncnn.param")
    )
    missing: List[str] = list(missing_core)
    if not t2va and not missing_core:
        missing.extend(m for m in _FL2VA_MARKERS if not _has_marker(model_dir, m))
    if t2va and not fl2va:
        missing.extend(m for m in _FL2VA_VISION if not _has_marker(model_dir, m))
    if not ref2va:
        for m in (*_REF2VA_MARKERS, "audio_vae/encoder.ncnn.param"):
            if not _has_marker(model_dir, m) and m not in missing:
                missing.append(m)
    return {
        "ready": t2va or fl2va or ref2va,
        "t2va": t2va,
        "fl2va": fl2va,
        "ref2va": ref2va,
        "missing": missing,
        "model_dir": str(model_dir),
    }


class H3NcnnError(RuntimeError):
    def __init__(self, message: str, *, code: str = "h3_ncnn"):
        super().__init__(message)
        self.code = code


class H3NcnnVulkanClient:
    """Async wrapper around the ``h3-ncnn-vulkan`` CLI or a LAN gateway."""

    def __init__(
        self,
        binary: Optional[str | Path] = None,
        model_dir: Optional[str | Path] = None,
        gpu: Optional[int] = None,
        remote: Optional[str] = None,
    ):
        self.remote = (remote or remote_url()).rstrip("/")
        bin_path = Path(binary).expanduser() if binary else default_binary()
        if not self.remote and bin_path is None:
            raise H3NcnnError(
                "h3-ncnn-vulkan not configured — set H3_NCNN_REMOTE_URL "
                "(LAN gateway on the Vulkan box) or H3_NCNN_BINARY. "
                "Releases: https://github.com/nihui/h3-ncnn-vulkan/releases",
                code="config",
            )
        if not self.remote and bin_path is not None and not bin_path.is_file():
            raise H3NcnnError(f"H3_NCNN_BINARY is not a file: {bin_path}", code="config")
        self.binary = bin_path
        md = Path(model_dir).expanduser() if model_dir else default_model_dir()
        self.model_dir = md
        self.gpu = (
            gpu
            if gpu is not None
            else (
                int(_env("H3_NCNN_GPU"))
                if _env("H3_NCNN_GPU")
                else None
            )
        )
        self.timeout = _env_float("H3_NCNN_TIMEOUT", 3600.0)
        self.steps = _env_int("H3_NCNN_STEPS", 17)  # 16 DiT forwards; 50 is quality
        self.rough_mode = _env_int("H3_NCNN_ROUGH_MODE", 0)
        self.ram_budget = _env_int("H3_NCNN_RAM_BUDGET", 0)
        self.vram_budget = _env_int("H3_NCNN_VRAM_BUDGET", 0)
        self.width = _snap32(_env_int("H3_NCNN_WIDTH", 832))
        self.height = _snap32(_env_int("H3_NCNN_HEIGHT", 480))

    async def health(self) -> Dict[str, Any]:
        if self.remote:
            return await self._remote_health()
        models = probe_models(self.model_dir)
        help_ok = False
        help_err: Optional[str] = None
        try:
            proc = await asyncio.create_subprocess_exec(
                str(self.binary),
                "-h",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=15)
            except asyncio.TimeoutError:
                proc.kill()
                help_err = "help timed out"
            else:
                text = ((out or b"") + (err or b"")).decode("utf-8", "replace")
                help_ok = "h3-ncnn-vulkan" in text or "-t TYPE" in text or proc.returncode in (
                    0,
                    1,
                )
                if not help_ok:
                    help_err = text[:240] or f"exit {proc.returncode}"
        except Exception as exc:
            help_err = str(exc)

        ready = bool(help_ok and models.get("ready"))
        note = (
            "Vulkan MiniMax-H3 (ncnn). Ref2VA needs the ref2va transformer + "
            "vision + audio encoder; FL2VA needs fl2va + vision. "
            "Download from huggingface.co/nihui-szyl/h3-ncnn"
        )
        return {
            "status": "up" if ready else ("partial" if help_ok else "down"),
            "ready": ready,
            "binary": str(self.binary) if self.binary else None,
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "remote": None,
            "gpu": self.gpu,
            "workflows": {
                "t2va": models.get("t2va"),
                "fl2va": models.get("fl2va"),
                "ref2va": models.get("ref2va"),
            },
            "missing": models.get("missing") or [],
            "defaults": {
                "width": self.width,
                "height": self.height,
                "steps": self.steps,
                "rough_mode": self.rough_mode,
            },
            "note": note,
            "error": help_err,
        }

    async def _remote_health(self) -> Dict[str, Any]:
        import aiohttp

        url = f"{self.remote}/health"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    data = await resp.json(content_type=None)
                    if resp.status != 200:
                        return {
                            "status": "down",
                            "ready": False,
                            "remote": self.remote,
                            "error": f"HTTP {resp.status}: {data}",
                        }
                    data["remote"] = self.remote
                    data.setdefault(
                        "note",
                        "LAN gateway → h3-ncnn-vulkan on the Vulkan GPU host",
                    )
                    return data
        except Exception as exc:
            return {
                "status": "down",
                "ready": False,
                "remote": self.remote,
                "error": str(exc),
                "note": (
                    "Start scripts/h3_ncnn_gateway.py on the B70 host "
                    f"(expected {self.remote})"
                ),
            }

    def _base_cmd(
        self,
        *,
        workflow: str,
        prompt: str,
        output: Path,
        width: int,
        height: int,
        frames: int,
        seed: int,
        steps: Optional[int] = None,
        images: Optional[Sequence[str]] = None,
        reference_audio: Optional[str] = None,
        last_image: Optional[str] = None,
        loras: Optional[Sequence[str]] = None,
        rough_mode: Optional[int] = None,
    ) -> List[str]:
        if workflow not in WORKFLOWS:
            raise H3NcnnError(f"Unknown workflow {workflow!r}", code="args")
        cmd: List[str] = [
            str(self.binary),
            "-t",
            workflow,
            "-p",
            prompt,
            "-o",
            str(output),
            "-s",
            f"{_snap32(width)},{_snap32(height)}",
            "-f",
            str(int(frames)),
            "-l",
            str(int(steps if steps is not None else self.steps)),
            "-r",
            str(int(seed)),
        ]
        if self.model_dir:
            cmd.extend(["-m", str(self.model_dir)])
        if self.gpu is not None:
            cmd.extend(["-g", str(self.gpu)])
        rm = self.rough_mode if rough_mode is None else rough_mode
        if rm:
            cmd.extend(["--rough-mode", str(int(rm))])
        if self.ram_budget:
            cmd.extend(["--ram-budget", str(self.ram_budget)])
        if self.vram_budget:
            cmd.extend(["--vram-budget", str(self.vram_budget)])
        for img in images or []:
            if img:
                cmd.extend(["-i", str(img)])
        if last_image:
            cmd.extend(["--last-image", str(last_image)])
        if reference_audio:
            cmd.extend(["--reference-audio", str(reference_audio)])
        for lora in loras or []:
            if lora:
                cmd.extend(["--lora", str(lora)])
        return cmd

    async def _run(self, cmd: List[str], *, timeout: Optional[float] = None) -> None:
        # Weight streaming temp dir — tens of GiB on a fast SSD helps a lot.
        env = os.environ.copy()
        tmp = _env("H3_WEIGHT_TMPDIR") or _env("H3_NCNN_WEIGHT_TMPDIR")
        if tmp:
            env["H3_WEIGHT_TMPDIR"] = tmp
        LOG.info("h3-ncnn-vulkan: %s", " ".join(cmd[:12]) + (" …" if len(cmd) > 12 else ""))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=str(self.binary.parent),
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(), timeout=timeout or self.timeout
            )
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise H3NcnnError(
                f"h3-ncnn-vulkan timed out after {timeout or self.timeout:.0f}s",
                code="timeout",
            ) from exc
        if proc.returncode != 0:
            text = ((err or b"") + (out or b"")).decode("utf-8", "replace")[-1200:]
            raise H3NcnnError(
                f"h3-ncnn-vulkan failed (exit {proc.returncode}): {text}",
                code="runtime",
            )

    @staticmethod
    def _tag_ref2va_prompt(prompt: str, *, has_image: bool, has_audio: bool) -> str:
        text = (prompt or "").strip()
        lower = text.lower()
        parts: List[str] = []
        if has_image and "<picture 1>" not in lower:
            parts.append(
                "<Picture 1> is the lead performer's identity. Keep the same face, "
                "hair, skin tone and wardrobe."
            )
        if has_audio and "<audio 1>" not in lower:
            parts.append(
                "Match lip sync and performance energy precisely to <Audio 1>."
            )
        if parts:
            return f"{' '.join(parts)} {text}".strip()
        return text

    @staticmethod
    def _to_mp4(src: Path, dest: Path) -> Path:
        """Remux/transcode WebM/MKV → H.264 MP4 for the SceneMux assembler."""
        if dest.suffix.lower() != ".mp4":
            dest = dest.with_suffix(".mp4")
        if src.suffix.lower() == ".mp4" and src.resolve() == dest.resolve():
            return dest
        import subprocess

        dest.parent.mkdir(parents=True, exist_ok=True)
        # Prefer stream copy when codecs are compatible; fall back to re-encode.
        for cmd in (
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(dest),
            ],
        ):
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
                return dest
        raise H3NcnnError(
            f"ffmpeg failed converting {src.name} → mp4: "
            f"{(result.stderr or '')[-400:]}",
            code="ffmpeg",
        )

    async def _remote_generate(
        self,
        prompt: str,
        *,
        dest: Path,
        image_path: Optional[str],
        audio_path: Optional[str],
        num_frames: int,
        width: int,
        height: int,
        seed: int,
        steps: Optional[int],
        workflow: Optional[str],
        rough_mode: Optional[int],
    ) -> Path:
        """POST multipart job to ``scripts/h3_ncnn_gateway.py`` on the GPU box."""
        import aiohttp

        form = aiohttp.FormData()
        form.add_field("prompt", prompt)
        form.add_field("frames", str(num_frames))
        form.add_field("width", str(width))
        form.add_field("height", str(height))
        form.add_field("seed", str(seed))
        form.add_field("steps", str(steps if steps is not None else self.steps))
        form.add_field(
            "rough_mode",
            str(rough_mode if rough_mode is not None else self.rough_mode),
        )
        if workflow:
            form.add_field("workflow", workflow)
        if self.gpu is not None:
            form.add_field("gpu", str(self.gpu))
        if image_path and Path(image_path).is_file():
            form.add_field(
                "image",
                Path(image_path).read_bytes(),
                filename=Path(image_path).name,
                content_type="application/octet-stream",
            )
        if audio_path and Path(audio_path).is_file():
            form.add_field(
                "audio",
                Path(audio_path).read_bytes(),
                filename=Path(audio_path).name,
                content_type="application/octet-stream",
            )

        url = f"{self.remote}/v1/generate"
        LOG.info("h3-ncnn remote POST %s (%dx%d f=%d)", url, width, height, num_frames)
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, data=form) as resp:
                body = await resp.read()
                if resp.status != 200:
                    try:
                        err = json.loads(body.decode("utf-8", "replace"))
                        msg = err.get("error") or str(err)
                    except Exception:
                        msg = body[:800].decode("utf-8", "replace")
                    raise H3NcnnError(
                        f"gateway HTTP {resp.status}: {msg}", code="remote"
                    )
                ctype = (resp.headers.get("Content-Type") or "").lower()
                suffix = ".webm" if "webm" in ctype else ".mp4"
                raw = dest.with_suffix(suffix)
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_bytes(body)
                if raw.stat().st_size == 0:
                    raise H3NcnnError("gateway returned empty video", code="empty")
                return raw

    async def generate_video(
        self,
        prompt: str,
        *,
        dest: Optional[Path] = None,
        image_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        last_image_path: Optional[str] = None,
        num_frames: int = 124,
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        workflow: Optional[str] = None,
        remux_audio: Optional[str] = None,
        rough_mode: Optional[int] = None,
        loras: Optional[Sequence[str]] = None,
    ) -> str:
        """Run one clip and return a local MP4 path.

        Workflow selection (when ``workflow`` is omitted):
        - image + audio → ``ref2va`` (true phoneme Ref2VA when models present)
        - image only    → ``fl2va``
        - else          → ``t2va``
        Falls back to FL2VA/T2VA when Ref2VA weights are missing.

        When ``H3_NCNN_REMOTE_URL`` is set, the job is posted to the LAN gateway
        on the Vulkan host (``scripts/h3_ncnn_gateway.py``).
        """
        frames = _h3_align_frames(num_frames)
        frames = min(max(22, frames), _env_int("H3_NCNN_MAX_FRAMES", 345))
        frames = _h3_align_frames(frames)
        w = _snap32(width or self.width)
        h = _snap32(height or self.height)
        if seed is None:
            seed = int(time.time()) % (2**31)

        out_dir = OUTPUT_DIR / "h3_ncnn"
        out_dir.mkdir(parents=True, exist_ok=True)
        final = Path(dest) if dest else out_dir / f"clip_{seed % 10000}.mp4"
        final.parent.mkdir(parents=True, exist_ok=True)

        if self.remote:
            raw = await self._remote_generate(
                prompt,
                dest=final,
                image_path=image_path,
                audio_path=audio_path,
                num_frames=frames,
                width=w,
                height=h,
                seed=seed,
                steps=steps,
                workflow=workflow,
                rough_mode=rough_mode,
            )
            mp4 = self._to_mp4(raw, final)
            mux_src = remux_audio or audio_path
            if mux_src and Path(mux_src).is_file():
                muxed = mp4.with_name(mp4.stem + "_mux.mp4")
                try:
                    self._mux_audio(mp4, Path(mux_src), muxed)
                    return str(muxed)
                except Exception as exc:
                    LOG.warning(
                        "h3-ncnn remote remux failed (%s); keeping model audio", exc
                    )
            return str(mp4)

        models = probe_models(self.model_dir)
        has_image = bool(image_path and Path(image_path).is_file())
        has_audio = bool(audio_path and Path(audio_path).is_file())
        if not has_image and image_path:
            LOG.warning("h3-ncnn: image missing (%s)", image_path)
        if not has_audio and audio_path:
            LOG.warning("h3-ncnn: audio missing (%s)", audio_path)

        chosen = (workflow or "").strip().lower()
        if chosen not in WORKFLOWS:
            if has_image and has_audio and models.get("ref2va"):
                chosen = "ref2va"
            elif has_image and models.get("fl2va"):
                chosen = "fl2va"
            elif has_image and has_audio and models.get("fl2va"):
                # Ref2VA pack missing — FL2VA + optional reference audio
                chosen = "fl2va"
            elif models.get("t2va"):
                chosen = "t2va"
            else:
                raise H3NcnnError(
                    "No usable H3 ncnn workflow — download models from "
                    "huggingface.co/nihui-szyl/h3-ncnn "
                    f"(missing: {', '.join(models.get('missing') or [])})",
                    code="models",
                )
            if has_image and has_audio and chosen != "ref2va":
                LOG.warning(
                    "h3-ncnn: Ref2VA weights missing — using %s "
                    "(lip sync will be softer)",
                    chosen,
                )

        raw = out_dir / f"clip_{int(time.time())}_{seed % 10000}.webm"

        tagged = prompt
        images: List[str] = []
        ref_audio: Optional[str] = None
        last_image: Optional[str] = None

        if chosen == "ref2va":
            if has_image:
                images.append(str(image_path))
            if has_audio:
                ref_audio = str(audio_path)
            tagged = self._tag_ref2va_prompt(
                prompt, has_image=has_image, has_audio=has_audio
            )
        elif chosen == "fl2va":
            if has_image:
                images.append(str(image_path))
            if last_image_path and Path(last_image_path).is_file():
                last_image = str(last_image_path)
            elif has_image and _env("H3_NCNN_FL2VA_DUP_LAST", "1") not in (
                "0",
                "false",
                "no",
            ):
                # Single still → first=last (identity hold) when no end frame
                images.append(str(image_path))
            if has_audio:
                ref_audio = str(audio_path)
                tagged = self._tag_ref2va_prompt(
                    prompt, has_image=False, has_audio=True
                )

        lora_list = list(loras or [])
        env_lora = _env("H3_NCNN_LORA")
        if env_lora and env_lora not in lora_list:
            lora_list.append(env_lora)

        cmd = self._base_cmd(
            workflow=chosen,
            prompt=tagged,
            output=raw,
            width=w,
            height=h,
            frames=frames,
            seed=seed,
            steps=steps,
            images=images,
            reference_audio=ref_audio,
            last_image=last_image,
            loras=lora_list,
            rough_mode=rough_mode,
        )
        await self._run(cmd)
        if not raw.is_file() or raw.stat().st_size == 0:
            raise H3NcnnError(f"No output written to {raw}", code="empty")

        mp4 = self._to_mp4(raw, final)
        # Prefer SceneMux-aligned song slice over model-native stereo
        mux_src = remux_audio or (audio_path if has_audio else None)
        if mux_src and Path(mux_src).is_file():
            muxed = mp4.with_name(mp4.stem + "_mux.mp4")
            try:
                self._mux_audio(mp4, Path(mux_src), muxed)
                return str(muxed)
            except Exception as exc:
                LOG.warning("h3-ncnn audio remux failed (%s); keeping model audio", exc)
        return str(mp4)

    @staticmethod
    def _mux_audio(video: Path, audio: Path, dest: Path) -> None:
        import subprocess

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video),
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(dest),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not dest.is_file():
            raise RuntimeError((result.stderr or "mux failed")[:400])


async def health_probe() -> Dict[str, Any]:
    """Health payload for ``/api/health`` (never raises)."""
    if not configured():
        return {
            "status": "unconfigured",
            "ready": False,
            "note": (
                "Set H3_NCNN_REMOTE_URL=http://<b70-host>:8199 (run "
                "scripts/h3_ncnn_gateway.py there) or H3_NCNN_BINARY + "
                "H3_NCNN_MODEL_DIR locally. Models: nihui-szyl/h3-ncnn."
            ),
        }
    try:
        return await H3NcnnVulkanClient().health()
    except Exception as exc:
        return {"status": "down", "ready": False, "error": str(exc)}
