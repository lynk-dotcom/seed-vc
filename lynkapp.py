import os
import sys
import json
import base64
import asyncio
import tempfile
import pathlib
import argparse

import torch
import yaml
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig

from lynkio import Lynk, render_template, json_response

# ──────────────────────────────────────────────────────────────
# Device / dtype
# ──────────────────────────────────────────────────────────────
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
dtype = torch.float16

# Global model wrappers
vc_wrapper_v1 = None
vc_wrapper_v2 = None


# ──────────────────────────────────────────────────────────────
# V2 model loader (unchanged logic from your Gradio app)
# ──────────────────────────────────────────────────────────────
def load_v2_models(args):
    cfg = DictConfig(yaml.safe_load(open("configs/v2/vc_wrapper.yaml", "r")))
    vc_wrapper = instantiate(cfg)
    vc_wrapper.load_checkpoints()
    vc_wrapper.to(device)
    vc_wrapper.eval()
    vc_wrapper.setup_ar_caches(
        max_batch_size=1, max_seq_len=4096, dtype=dtype, device=device
    )

    if args.compile:
        print("Compiling model with torch.compile...")
        torch._inductor.config.coordinate_descent_tuning = True
        torch._inductor.config.triton.unique_kernel_names = True
        if hasattr(torch._inductor.config, "fx_graph_cache"):
            torch._inductor.config.fx_graph_cache = True
        vc_wrapper.compile_ar()

    return vc_wrapper


# ──────────────────────────────────────────────────────────────
# Lazy V1 loader (SeedVCWrapper self-loads its checkpoints)
# ──────────────────────────────────────────────────────────────
def _get_v1_wrapper():
    global vc_wrapper_v1
    if vc_wrapper_v1 is None:
        from seed_vc_wrapper import SeedVCWrapper
        vc_wrapper_v1 = SeedVCWrapper()
    return vc_wrapper_v1


# ──────────────────────────────────────────────────────────────
# lynkio application
# ──────────────────────────────────────────────────────────────
app = Lynk(
    host="0.0.0.0",
    port=int(os.environ.get("PORT", 8080)),
    debug=True,
    serve_client=True,          # exposes /lynkio/client.js automatically
)

app.enable_cors(allowed_origins=["*"], allow_credentials=True)
app.static("/static", "static")        # JS / CSS if you add any
app.static("/examples", "examples")    # Seed-VC sample audio files


@app.get("/")
async def index(req):
    return render_template("index.html", template_dir="templates")


# ──────────────────────────────────────────────────────────────
# Helper: wrap a synchronous generator so it can be iterated
# asynchronously inside a WebSocket handler.
# ──────────────────────────────────────────────────────────────
async def _async_stream(sync_gen):
    loop = asyncio.get_event_loop()
    it = iter(sync_gen)
    while True:
        try:
            chunk = await loop.run_in_executor(None, next, it)
            yield chunk
        except StopIteration:
            break


def _encode_chunk(chunk):
    """Return a base64 string for either a numpy array or raw bytes."""
    if isinstance(chunk, np.ndarray):
        return base64.b64encode(chunk.astype(np.int16).tobytes()).decode()
    return base64.b64encode(chunk).decode()


# ──────────────────────────────────────────────────────────────
# WebSocket: V2 streaming conversion
# ──────────────────────────────────────────────────────────────
@app.on("convert_v2")
async def handle_convert_v2(client, data):
    global vc_wrapper_v2
    if vc_wrapper_v2 is None:
        await client.send(json.dumps(
            {"event": "error", "message": "V2 model is not loaded"}
        ))
        return

    source_b64 = data.get("source_audio")
    target_b64 = data.get("target_audio")
    params = data.get("params", {})

    tmpdir = pathlib.Path(tempfile.mkdtemp())
    source_path = tmpdir / "source.wav"
    target_path = tmpdir / "target.wav"
    source_path.write_bytes(base64.b64decode(source_b64))
    target_path.write_bytes(base64.b64decode(target_b64))

    try:
        sync_gen = vc_wrapper_v2.convert_voice_with_streaming(
            source_audio_path=str(source_path),
            target_audio_path=str(target_path),
            diffusion_steps=params.get("diffusion_steps", 30),
            length_adjust=params.get("length_adjust", 1.0),
            intelligebility_cfg_rate=params.get("intelligibility_cfg_rate", 0.0),
            similarity_cfg_rate=params.get("similarity_cfg_rate", 0.7),
            top_p=params.get("top_p", 0.9),
            temperature=params.get("temperature", 1.0),
            repetition_penalty=params.get("repetition_penalty", 1.0),
            convert_style=params.get("convert_style", False),
            anonymization_only=params.get("anonymization_only", False),
            device=device,
            dtype=dtype,
            stream_output=True,
        )

        async for chunk in _async_stream(sync_gen):
            await client.send(json.dumps({
                "event": "audio_chunk",
                "data": _encode_chunk(chunk),
            }))

        await client.send(json.dumps({"event": "done"}))

    except Exception as e:
        await client.send(json.dumps({"event": "error", "message": str(e)}))


# ──────────────────────────────────────────────────────────────
# WebSocket: V1 streaming conversion
# ──────────────────────────────────────────────────────────────
@app.on("convert_v1")
async def handle_convert_v1(client, data):
    try:
        wrapper = _get_v1_wrapper()
    except Exception as e:
        await client.send(json.dumps(
            {"event": "error", "message": f"V1 model load failed: {e}"}
        ))
        return

    source_b64 = data.get("source_audio")
    target_b64 = data.get("target_audio")
    params = data.get("params", {})

    tmpdir = pathlib.Path(tempfile.mkdtemp())
    source_path = tmpdir / "source.wav"
    target_path = tmpdir / "target.wav"
    source_path.write_bytes(base64.b64decode(source_b64))
    target_path.write_bytes(base64.b64decode(target_b64))

    try:
        sync_gen = wrapper.convert_voice(
            source=str(source_path),
            target=str(target_path),
            diffusion_steps=params.get("diffusion_steps", 10),
            length_adjust=params.get("length_adjust", 1.0),
            inference_cfg_rate=params.get("inference_cfg_rate", 0.7),
            f0_condition=params.get("f0_condition", False),
            auto_f0_adjust=params.get("auto_f0_adjust", True),
            pitch_shift=params.get("pitch_shift", 0),
            stream_output=True,
        )

        async for chunk in _async_stream(sync_gen):
            await client.send(json.dumps({
                "event": "audio_chunk",
                "data": _encode_chunk(chunk),
            }))

        await client.send(json.dumps({"event": "done"}))

    except Exception as e:
        await client.send(json.dumps({"event": "error", "message": str(e)}))


# ──────────────────────────────────────────────────────────────
# Entry point — argparse handles ONLY Seed-VC flags.
# lynkio's own CLI is never invoked because we call app.run().
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Seed-VC on lynkio — accepts --enable-v1, --enable-v2, --compile"
    )
    parser.add_argument(
        "--compile", action="store_true",
        help="Compile the model using torch.compile"
    )
    parser.add_argument(
        "--enable-v1", action="store_true",
        help="Enable V1 (Voice & Singing Voice Conversion)"
    )
    parser.add_argument(
        "--enable-v2", action="store_true",
        help="Enable V2 (Voice & Style Conversion)"
    )
    args = parser.parse_args()

    if args.enable_v2:
        print("Loading V2 models...")
        vc_wrapper_v2 = load_v2_models(args)

    if args.enable_v1:
        print("V1 wrapper will be lazy-loaded on first request.")

    if not args.enable_v1 and not args.enable_v2:
        print("Warning: neither --enable-v1 nor --enable-v2 was passed; "
              "the server will start but both handlers will fail.")

    # app.run() reads host/port from the Lynk() constructor above.
    # Do NOT pass --host/--port here; those belong to lynkio's own CLI.
    app.run()
