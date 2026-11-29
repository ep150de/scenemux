#!/usr/bin/env python3
"""LAN gateway for nihui/h3-ncnn-vulkan — run this on the Vulkan GPU box.

SceneMux (often on another machine) posts jobs here; this process runs the
local ``h3-ncnn-vulkan`` binary and returns the WebM/MP4.

Stdlib only — works with the Windows embedded Python next to ComfyUI.

Usage (on the B70 Windows host)::

    set H3_NCNN_BINARY=C:\\h3-ncnn-vulkan\\h3-ncnn-vulkan.exe
    set H3_NCNN_MODEL_DIR=C:\\h3-ncnn-vulkan\\models\\h3
    python scripts\\h3_ncnn_gateway.py --listen 0.0.0.0 --port 8199

Then on the SceneMux API host::

    H3_NCNN_REMOTE_URL=http://192.168.4.23:8199
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def resolve_binary() -> Optional[Path]:
    override = _env("H3_NCNN_BINARY") or _env("H3_NCNN_VULKAN")
    if override:
        p = Path(override)
        return p if p.is_file() else None
    which = shutil.which("h3-ncnn-vulkan") or shutil.which("h3-ncnn-vulkan.exe")
    if which:
        return Path(which)
    # Common drop folder next to this script / cwd
    for cand in (
        Path.cwd() / "h3-ncnn-vulkan.exe",
        Path.cwd() / "h3-ncnn-vulkan",
        Path.cwd().parent / "h3-ncnn-vulkan" / "h3-ncnn-vulkan.exe",
    ):
        if cand.is_file():
            return cand
    return None


def resolve_model_dir(binary: Optional[Path]) -> Optional[Path]:
    override = _env("H3_NCNN_MODEL_DIR") or _env("H3_NCNN_MODELS")
    if override:
        p = Path(override)
        return p if p.is_dir() else None
    if binary:
        sibling = binary.parent / "models" / "h3"
        if sibling.is_dir():
            return sibling
    cwd = Path.cwd() / "models" / "h3"
    return cwd if cwd.is_dir() else None


def probe(binary: Optional[Path], model_dir: Optional[Path]) -> Dict[str, Any]:
    markers = {
        "t2va": (
            "text_encoder/text_encoder.ncnn.param",
            "vae/decoder.ncnn.param",
            "transformer/fl2va/transformer-core.ncnn.param",
        ),
        "fl2va": (
            "vision/vision_encoder.ncnn.param",
            "vae/encoder_spatial.ncnn.param",
        ),
        "ref2va": (
            "transformer/ref2va/transformer-core.ncnn.param",
            "vision/vision_encoder.ncnn.param",
            "audio_vae/encoder.ncnn.param",
        ),
    }
    workflows: Dict[str, bool] = {}
    missing: List[str] = []
    if model_dir and model_dir.is_dir():
        for name, rels in markers.items():
            ok = all((model_dir / r).is_file() for r in rels)
            workflows[name] = ok
            if not ok:
                missing.extend(
                    r for r in rels if not (model_dir / r).is_file() and r not in missing
                )
    else:
        workflows = {k: False for k in markers}
        missing = ["model_dir"]
    help_ok = False
    if binary and binary.is_file():
        try:
            proc = subprocess.run(
                [str(binary), "-h"],
                capture_output=True,
                text=True,
                timeout=15,
                cwd=str(binary.parent),
            )
            text = (proc.stdout or "") + (proc.stderr or "")
            help_ok = "h3-ncnn-vulkan" in text or "-t TYPE" in text
        except Exception as exc:
            return {
                "status": "down",
                "ready": False,
                "binary": str(binary),
                "model_dir": str(model_dir) if model_dir else None,
                "error": str(exc),
                "workflows": workflows,
                "missing": missing,
            }
    ready = bool(help_ok and any(workflows.values()))
    return {
        "status": "up" if ready else ("partial" if help_ok else "down"),
        "ready": ready,
        "binary": str(binary) if binary else None,
        "model_dir": str(model_dir) if model_dir else None,
        "workflows": workflows,
        "missing": missing,
        "gpu": _env("H3_NCNN_GPU") or None,
        "note": "SceneMux H3 ncnn Vulkan gateway",
    }


# Serialize GPU work — one clip at a time on the B70
_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}


def _parse_multipart(
    body: bytes, content_type: str
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    """Minimal multipart/form-data parser (no ``cgi`` — gone in Python 3.13)."""
    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes]] = {}
    m = re.search(r"boundary=([^;]+)", content_type, re.I)
    if not m:
        raise RuntimeError("multipart missing boundary")
    boundary = m.group(1).strip().strip('"').encode("ascii", "ignore")
    marker = b"--" + boundary
    for part in body.split(marker):
        if not part or part in (b"--", b"--\r\n", b"\r\n"):
            continue
        if part.startswith(b"--"):
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        header_blob, _, payload = part.partition(b"\r\n\r\n")
        if not _:
            continue
        headers = header_blob.decode("utf-8", "replace")
        name_m = re.search(r'name="([^"]+)"', headers)
        if not name_m:
            continue
        name = name_m.group(1)
        fname_m = re.search(r'filename="([^"]*)"', headers)
        if fname_m is not None:
            files[name] = (fname_m.group(1) or name, payload)
        else:
            fields[name] = payload.decode("utf-8", "replace")
    return fields, files


def _snap32(n: int) -> int:
    return max(32, (int(n) // 32) * 32)


def _align_frames(n: int) -> int:
    n = max(22, int(n))
    return n + (5 - (n % 17)) % 17


def run_generate(fields: Dict[str, Any], files: Dict[str, Path], work: Path) -> Path:
    binary = resolve_binary()
    model_dir = resolve_model_dir(binary)
    if not binary:
        raise RuntimeError("H3_NCNN_BINARY not found on gateway host")
    prompt = str(fields.get("prompt") or "").strip() or "cinematic music video"
    workflow = str(fields.get("workflow") or "auto").strip().lower()
    width = _snap32(int(fields.get("width") or _env("H3_NCNN_WIDTH") or 832))
    height = _snap32(int(fields.get("height") or _env("H3_NCNN_HEIGHT") or 480))
    frames = _align_frames(int(fields.get("frames") or 56))
    frames = min(frames, int(_env("H3_NCNN_MAX_FRAMES") or 345))
    frames = _align_frames(frames)
    steps = int(fields.get("steps") or _env("H3_NCNN_STEPS") or 17)
    seed = int(fields.get("seed") or int(time.time()) % (2**31))
    rough = int(fields.get("rough_mode") or _env("H3_NCNN_ROUGH_MODE") or 0)
    gpu = _env("H3_NCNN_GPU")
    if fields.get("gpu") not in (None, ""):
        gpu = str(fields.get("gpu"))

    image = files.get("image")
    audio = files.get("audio")
    status = probe(binary, model_dir)
    wf = workflow
    if wf == "auto" or wf not in ("t2va", "fl2va", "ref2va"):
        if image and audio and status["workflows"].get("ref2va"):
            wf = "ref2va"
        elif image and status["workflows"].get("fl2va"):
            wf = "fl2va"
        elif status["workflows"].get("t2va"):
            wf = "t2va"
        else:
            raise RuntimeError(
                "No usable workflow — missing models: "
                + ", ".join(status.get("missing") or [])
            )

    tagged = prompt
    lower = prompt.lower()
    if wf == "ref2va":
        if image and "<picture 1>" not in lower:
            tagged = (
                "<Picture 1> is the lead performer's identity. Keep the same face. "
                + tagged
            )
        if audio and "<audio 1>" not in lower:
            tagged = tagged + " Match lip sync to <Audio 1>."

    out = work / f"out_{seed}.webm"
    cmd: List[str] = [
        str(binary),
        "-t",
        wf,
        "-p",
        tagged,
        "-o",
        str(out),
        "-s",
        f"{width},{height}",
        "-f",
        str(frames),
        "-l",
        str(steps),
        "-r",
        str(seed),
    ]
    if model_dir:
        cmd.extend(["-m", str(model_dir)])
    if gpu not in (None, ""):
        cmd.extend(["-g", str(gpu)])
    if rough:
        cmd.extend(["--rough-mode", str(rough)])
    if image:
        cmd.extend(["-i", str(image)])
        if wf == "fl2va" and _env("H3_NCNN_FL2VA_DUP_LAST", "1") not in (
            "0",
            "false",
            "no",
        ):
            cmd.extend(["-i", str(image)])
    if audio and wf in ("ref2va", "fl2va"):
        cmd.extend(["--reference-audio", str(audio)])

    env = os.environ.copy()
    tmp = _env("H3_WEIGHT_TMPDIR")
    if tmp:
        env["H3_WEIGHT_TMPDIR"] = tmp

    timeout = float(_env("H3_NCNN_TIMEOUT") or 3600)
    print(f"[gateway] {' '.join(cmd[:10])} …", flush=True)
    with _LOCK:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(binary.parent),
            env=env,
        )
    if proc.returncode != 0 or not out.is_file():
        err = (proc.stderr or proc.stdout or "")[-1500:]
        raise RuntimeError(f"h3-ncnn-vulkan exit {proc.returncode}: {err}")
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "SceneMuxH3NcnnGateway/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _json(self, code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, code: int, data: bytes, content_type: str, name: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path in ("/", "/health", "/v1/health"):
            binary = resolve_binary()
            model_dir = resolve_model_dir(binary)
            self._json(200, probe(binary, model_dir))
            return
        if path.startswith("/v1/jobs/"):
            job_id = path.split("/")[-1]
            job = _JOBS.get(job_id)
            if not job:
                self._json(404, {"error": "unknown job"})
                return
            self._json(200, {k: v for k, v in job.items() if k != "path"})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path not in ("/v1/generate", "/generate"):
            self._json(404, {"error": "not found"})
            return

        ctype = self.headers.get("Content-Type", "")
        length = int(self.headers.get("Content-Length") or 0)
        work = Path(tempfile.mkdtemp(prefix="h3_ncnn_gw_"))
        files: Dict[str, Path] = {}
        fields: Dict[str, Any] = {}
        try:
            raw = self.rfile.read(length) if length else b""
            if "multipart/form-data" in ctype:
                parsed_fields, parsed_files = _parse_multipart(raw, ctype)
                fields.update(parsed_fields)
                for key, (fname, data) in parsed_files.items():
                    suffix = Path(fname).suffix or ".bin"
                    dest = work / f"{key}{suffix}"
                    dest.write_bytes(data)
                    files[key] = dest
            else:
                fields = json.loads(raw.decode("utf-8") or "{}")
                # JSON mode expects local gateway paths (advanced)
                for key in ("image", "audio"):
                    p = fields.pop(f"{key}_path", None)
                    if p and Path(p).is_file():
                        files[key] = Path(p)

            async_mode = str(fields.get("async") or "").lower() in (
                "1",
                "true",
                "yes",
            )
            if async_mode:
                job_id = uuid.uuid4().hex
                _JOBS[job_id] = {"id": job_id, "status": "queued"}

                def _worker() -> None:
                    try:
                        out = run_generate(fields, files, work)
                        _JOBS[job_id] = {
                            "id": job_id,
                            "status": "done",
                            "path": str(out),
                            "bytes": out.stat().st_size,
                        }
                    except Exception as exc:
                        _JOBS[job_id] = {
                            "id": job_id,
                            "status": "failed",
                            "error": str(exc),
                        }

                threading.Thread(target=_worker, daemon=True).start()
                self._json(202, {"job_id": job_id, "status": "queued"})
                return

            out = run_generate(fields, files, work)
            data = out.read_bytes()
            name = out.name
            ctype_out = "video/webm" if out.suffix == ".webm" else "video/mp4"
            self._bytes(200, data, ctype_out, name)
        except Exception as exc:
            self._json(500, {"error": str(exc)})
        finally:
            # Keep work dir briefly for debugging failed runs
            if not files and work.exists():
                shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="SceneMux H3 ncnn Vulkan gateway")
    parser.add_argument("--listen", default=_env("H3_NCNN_GATEWAY_HOST") or "0.0.0.0")
    parser.add_argument(
        "--port",
        type=int,
        default=int(_env("H3_NCNN_GATEWAY_PORT") or 8199),
    )
    args = parser.parse_args()
    binary = resolve_binary()
    model_dir = resolve_model_dir(binary)
    info = probe(binary, model_dir)
    print(json.dumps(info, indent=2), flush=True)
    if not binary:
        print(
            "WARNING: set H3_NCNN_BINARY to h3-ncnn-vulkan.exe before generating",
            flush=True,
        )
    httpd = ThreadingHTTPServer((args.listen, args.port), Handler)
    print(
        f"Listening on http://{args.listen}:{args.port}  (POST /v1/generate)",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
