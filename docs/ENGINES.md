# SceneMux video engines

SceneMux always owns **audio slicing** and **final stitch + master MP3 mux**. Engines only produce per-scene picture (and sometimes temporary audio that we replace).

## Engine matrix

| `video_model` | Comfy path | Lip sync | Best for |
|---------------|------------|----------|----------|
| `minimax-h3` | MiniMax H3 **Ref2VA** | Phoneme / true Ref2VA | PERF scenes, quality finals |
| `fasth3` | FastVideo FastH3 8-step | **No Ref2VA** — I2V/T2V only | Drafts, iteration |
| `ltx23` | LTX-2.3 IA2V | Audio-conditioned mouth motion (not phoneme Ref2VA) | Faster local drafts |
| `hybrid_fast` | PERF → H3 Ref2VA; else FastH3 | Mixed | Playground / Arc when VRAM is tight |
| `hybrid_ltx` | PERF → H3 Ref2VA; else LTX | Mixed | Local speed with lip-sync on vocals |

Do **not** claim FastH3 or LTX equals Ref2VA lip-sync quality.

## Simple presets (UI)

| Preset | Host | Engine |
|--------|------|--------|
| Cloud | Comfy Cloud | H3 Ref2VA |
| Playground | Local Comfy (`:8188`) | LTX-2.3 |
| Hybrid Fast | Local Comfy | hybrid_fast |
| Fast Draft | Local Comfy | FastH3 |
| Custom | Advanced lanes | Your choice |

Advanced mode exposes Director / Stills / Video host / Video engine, Comfy URL, Home Agent, Hermes, and engine health chips from `/api/health` → `services.comfyui.video_models` (and `image_models` for the stills model).

## MiniMax-H3 ncnn Vulkan (local, any GPU)

SceneMux can drive [nihui/h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) as a **video host** (`pipeline_video=ncnn_vulkan`, UI preset **Vulkan H3**). This is a portable C++/ncnn binary with Vulkan acceleration — **no CUDA, PyTorch, Python, or ComfyUI** for inference. Weights stream from disk, so mid-VRAM cards (including Intel Arc Pro B70) can run FL2VA / Ref2VA / T2VA.

Companion stills: [nihui/h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan) via `pipeline_stills=ncnn_vulkan` or stills model `h3image_ncnn`.

### Install

**Typical SceneMux layout:** API on one machine, Vulkan GPU on another (e.g. Arc Pro B70 at `192.168.4.23`). Run the binary **on the GPU box** and point SceneMux at the LAN gateway.

On the **Windows B70 host**:

```powershell
# from a SceneMux checkout, or download the script alone
powershell -ExecutionPolicy Bypass -File scripts\setup_h3_ncnn_windows.ps1
# then hf download nihui-szyl/h3-ncnn … into models\h3 (see script output)
$env:H3_NCNN_BINARY = "$env:USERPROFILE\h3-ncnn-vulkan\h3-ncnn-vulkan.exe"
$env:H3_NCNN_MODEL_DIR = "$env:USERPROFILE\h3-ncnn-vulkan\models\h3"
$env:H3_WEIGHT_TMPDIR = "$env:TEMP\h3-weight-stream"
python h3_ncnn_gateway.py --listen 0.0.0.0 --port 8199
```

Allow **TCP 8199** through Windows Firewall. Comfy can keep using 8188 — the two do not share a queue.

On the **SceneMux API host** (Linux/ChromeOS/etc.):

```bash
export H3_NCNN_REMOTE_URL=http://192.168.4.23:8199
# optional size/quality knobs still apply on the client and are forwarded
export H3_NCNN_WIDTH=832 H3_NCNN_HEIGHT=480 H3_NCNN_STEPS=17
```

Or install the binary next to the API (same machine as the GPU) and set `H3_NCNN_BINARY` + `H3_NCNN_MODEL_DIR` instead of `H3_NCNN_REMOTE_URL`.

1. Download the latest release ZIP for your OS from [h3-ncnn-vulkan/releases](https://github.com/nihui/h3-ncnn-vulkan/releases) (and optionally [h3image-ncnn-vulkan/releases](https://github.com/nihui/h3image-ncnn-vulkan/releases)).
2. Fetch models from Hugging Face (`nihui-szyl/h3-ncnn`, ~128 GB for T2VA; add Ref2VA/FL2VA packs as needed — full tree ~206 GB). Image stills: `nihui-szyl/h3-image-ncnn` (~94 GB).
3. Point SceneMux at the binary and model dir:

```bash
# Video
export H3_NCNN_BINARY=/path/to/h3-ncnn-vulkan
export H3_NCNN_MODEL_DIR=/path/to/models/h3
# Optional stills
export H3IMAGE_NCNN_BINARY=/path/to/h3image-ncnn-vulkan
export H3IMAGE_NCNN_MODEL_DIR=/path/to/models/h3image
# Fast SSD for weight streaming (tens of GiB free)
export H3_WEIGHT_TMPDIR=/fast/ssd/h3-tmp
```

### SceneMux defaults

| Setting | Default | Notes |
| --- | --- | --- |
| Canvas | 832×480 | Multiples of 32; raise with `H3_NCNN_WIDTH` / `_HEIGHT` |
| Steps (`-l`) | 17 | 16 DiT forwards; set `H3_NCNN_STEPS=50` for quality |
| Rough mode | 0 | `H3_NCNN_ROUGH_MODE=1..3` for faster drafts |
| Frames | H3 17k+5 grid | Capped at 345 / segment |
| Workflow | Ref2VA for PERF | Falls back to FL2VA / T2VA if Ref2VA weights are missing |
| Audio | Song slice remuxed | Model stereo is replaced with the SceneMux-aligned WAV |

Health: `/api/health` → `services.h3_ncnn` / `services.h3image_ncnn` (`ready`, `workflows.ref2va`, `missing`).

Your ComfyUI instance remains available for Cloud / Playground paths; Vulkan ncnn is an alternate local host for the same MiniMax-H3 family.

## FastH3 limits

- ComfyUI **≥ 0.36**
- Checkpoint: `fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors`
- Shared H3 text encoder + video/audio VAEs
- **T2V and first/last-frame I2V only** — Ref2VA was not distilled
- Keep scheduler at **8 steps**
- SceneMux muxes your song slice over the clip (not model-native audio)

Env overrides: `COMFY_FASTH3_UNET`, `COMFY_FASTH3_VIDEO_VAE`, `COMFY_FASTH3_STEPS` (default 8).

## MiniMax-H3-Image (storyboard stills)

Optional Comfy **stills model** for the Stills lane (`Advanced → Stills model`, API field `still_model`: `auto` | `h3image` | `zimage`, env default `COMFY_STILLS_MODEL`). One 33B checkpoint does text-to-image **and** multi-reference composition, so the identity sheet / performer refs stay locked across scenes (`<Picture 1>` = identity ref).

- ComfyUI **≥ 0.45** (core node `MiniMaxH3ImageConditioning`; templates `image_minimax_h3_image_t2i` / `_edit`)
- Distilled: **6 steps, euler/simple, cfg 1 — no negative prompt** (avoidances are written positively; the director LLM expands each still prompt into a detailed English caption, disable with `COMFY_H3IMG_EXPAND=0`)
- Native ~16 MP, but the model degrades at low res. SceneMux renders at **~4 MP** (`COMFY_H3IMG_MEGAPIXELS`, 2688×1568 for 16:9) and saves a ≤2048 px copy for the pipeline (`COMFY_H3IMG_OUTPUT_MAX_EDGE`; full-res stays in `outputs/comfy_cache`)
- `auto` picks H3-Image only on a **local** Comfy host that has the files, the node, and ≥ **24 GB** VRAM (`COMFY_H3IMG_AUTO_MIN_VRAM_GB`); otherwise Z-Image. Forcing `h3image` falls back to Z-Image if the host lacks it (`COMFY_H3IMG_STRICT=1` to fail instead)
- Comfy Cloud: not auto-selected (node availability depends on Cloud's ComfyUI release)

| File | Folder | Size |
| --- | --- | --- |
| `minimax_h3_image_pruned_int8_convrot.safetensors` | `models/diffusion_models/` | 21 GB (bf16: 40 GB, w4a8: 12.5 GB) |
| `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | `models/text_encoders/` | 27 GB (nvfp4_awq: 15.7 GB, Blackwell) |
| `minimax_h3_image_vae_fp16.safetensors` | `models/vae/` | 1.2 GB |

Sources: [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image), [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (text encoder; the same Qwen3-VL family as the H3 video encoder, so an existing one is reused). Hardware: int8 DiT + int8 text encoder ≈ 48 GB of weights — Comfy offloads between stages, so a 24 GB GPU works slowly, 48 GB+ (RTX 6000 Ada/Blackwell, H100/H200) is comfortable, and 16 MP output wants 48–96 GB. Official bf16 (66 GB DiT) is for multi-GPU / SGLang serving and is not wired here.

Env overrides: `COMFY_H3IMG_UNET`, `_CLIP`, `_VAE`, `_WEIGHT_DTYPE`, `_STEPS`, `_SAMPLER`, `_SCHEDULER`, `_MAX_REFS` (default 3, max 16), `_TIMEOUT` (default 900 s — first run loads ~48 GB).

Reference UI graphs from Comfy-Org/workflow_templates are kept in `server/comfyui_workflows/minimax_h3_image_{t2i,edit}_workflow.json` for manual testing in the Comfy UI. Health: `/api/health` → `services.comfyui.image_models.h3image` (`ready`, `missing`, `vram_gb`). **License:** MiniMax-H3-Image Community License — check commercial-use terms on the model card before shipping output.

## LTX-2.3 IA2V

- Aligns with Comfy `video_ltx2_3_ia2v`
- Needs a still (storyboard / identity); scenes without a still fall back to FastH3
- User audio is always muxed in CreateVideo

## Intel Lunar Lake / AI Playground (Arc 140V)

Recommended test matrix:

1. **Playground** — HA director + local Comfy URL for LTX or FastH3 drafts  
2. **Hybrid Fast** — PERF on base H3 if weights fit; else FastH3 draft only  
3. Keep **Cloud** H3 for quality lip sync when local VRAM/time is tight  
4. Firewall: Home Agent local-web (default `:8765`) + Comfy `:8188` — see [HOME_AGENT.md](HOME_AGENT.md)

Prefer fp8 / FastH3 int8 / distilled LTX weights on Arc. Documented in health `video_models` probes.

## FAL drafts (optional)

[FAL](https://fal.ai) is a third-party cloud that runs image/video models over an API. SceneMux can use it for **short draft stills or clips** so you can try ideas without local GPU weight installs. It is **not** required for normal Cloud or Playground presets, and it does **not** replace Comfy Cloud / Playground as the production path. SceneMux still slices your song and muxes the final MP4.

**Credits:** FAL uses prepaid / trial account balance — not a reliable “N free gens per day” entitlement. When credits run out, requests fail (often as 403/402). Check [fal.ai/dashboard](https://fal.ai/dashboard).

**Host vs engine:** Video host = FAL is **draft-only for every scene**. Hybrid Fast / H3 Ref2VA need Comfy Cloud, Playground Comfy, or Home Agent. The studio coerces Hybrid/H3 → Fast Draft labeling when FAL is selected so Preview does not pretend to run Ref2VA.

### Get a key (first time)

1. Sign up / sign in at [fal.ai](https://fal.ai)
2. Open [API keys](https://fal.ai/dashboard/keys) and create a key
3. Copy it into your project `.env` (never commit the key):

```bash
FAL_KEY=your_key_here
# optional:
# FAL_MAX_CONCURRENT=1
# FAL_VIDEO_MODEL=fal-ai/minimax/video-01-live
# FAL_IMAGE_MODEL=fal-ai/flux/schnell
```

4. Restart the SceneMux API so `/api/health` → `services.fal.ready` is true
5. In studio **Advanced**, set Video host and/or Stills to **FAL (draft)**

The UI warns when the key is missing or credits are exhausted. Concurrent jobs are capped (`FAL_MAX_CONCURRENT`, default 1).

## WanGP

[WanGP](https://github.com/deepbeepmeep/WanGP) is a useful Gradio suite for ideas (queues, per-model profiles, galleries). SceneMux does **not** vendor or replace itself with WanGP; we adopt product patterns only (queue clarity, engine presets, media-bin reuse).

## Related

- [PIPELINE.md](PIPELINE.md) — director / stills / video lanes  
- [HOME_AGENT.md](HOME_AGENT.md) — LAN Playground agent  
