import os, asyncio, json, base64, tempfile, pathlib, argparse
import torch, yaml, numpy as np
from lynkio import Lynk, render_template, json_response
from hydra.utils import instantiate
from omegaconf import DictConfig

# --- Device setup (unchanged) ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16
vc_wrapper_v1 = None
vc_wrapper_v2 = None

def load_v2_models(args):
    cfg = DictConfig(yaml.safe_load(open("configs/v2/vc_wrapper.yaml", "r")))
    vc_wrapper = instantiate(cfg)
    vc_wrapper.load_checkpoints()
    vc_wrapper.to(device)
    vc_wrapper.eval()
    vc_wrapper.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=dtype, device=device)
    if args.compile:
        torch._inductor.config.coordinate_descent_tuning = True
        torch._inductor.config.triton.unique_kernel_names = True
        if hasattr(torch._inductor.config, "fx_graph_cache"):
            torch._inductor.config.fx_graph_cache = True
        vc_wrapper.compile_ar()
    return vc_wrapper

# --- lynkio app ---
app = Lynk(
    host="0.0.0.0",
    port=int(os.environ.get("PORT", 8080)),
    debug=True,
    serve_client=True,   # serves /lynkio/client.js automatically
)

app.enable_cors(allowed_origins=["*"], allow_credentials=True)
app.static("/static", "static")          # JS, CSS
app.static("/examples", "examples")      # Seed-VC sample audio files

@app.get("/")
async def index(req):
    return render_template("index.html", template_dir="templates")

# --- WebSocket: V2 streaming conversion ---
@app.on("convert_v2")
async def handle_convert_v2(client, data):
    global vc_wrapper_v2
    if vc_wrapper_v2 is None:
        await client.send(json.dumps({"event": "error", "message": "V2 model not loaded"}))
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
        async for audio_chunk in _async_stream(
            vc_wrapper_v2.convert_voice_with_streaming(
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
                device=device, dtype=dtype, stream_output=True,
            )
        ):
            if isinstance(audio_chunk, np.ndarray):
                b64 = base64.b64encode(audio_chunk.astype(np.int16).tobytes()).decode()
            else:
                b64 = base64.b64encode(audio_chunk).decode()
            await client.send(json.dumps({"event": "audio_chunk", "data": b64}))

        await client.send(json.dumps({"event": "done"}))
    except Exception as e:
        await client.send(json.dumps({"event": "error", "message": str(e)}))

async def _async_stream(sync_gen):
    """Wrap a sync generator for async iteration."""
    loop = asyncio.get_event_loop()
    it = iter(sync_gen)
    while True:
        try:
            chunk = await loop.run_in_executor(None, next, it)
            yield chunk
        except StopIteration:
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--enable-v2", action="store_true")
    args = parser.parse_args()
    if args.enable_v2:
        print("Loading V2 models...")
        vc_wrapper_v2 = load_v2_models(args)
    app.run()
