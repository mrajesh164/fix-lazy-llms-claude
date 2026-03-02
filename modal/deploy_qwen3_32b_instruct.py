"""Modal deployment for Qwen3-32B.

Serves an OpenAI-compatible chat endpoint using vLLM:
  model: Qwen/Qwen3-32B

After deploy, set:
  OPENAI_BASE_URL=<modal-url>/v1
  OPENAI_API_KEY=dummy-key
and run existing experiment scripts unchanged.
"""

from __future__ import annotations

import modal


APP_NAME = "qwen3-32b-instruct-server"
MODEL_ID = "Qwen/Qwen3-32B"
SERVED_MODEL_NAME = "qwen3-32b"

app = modal.App(APP_NAME)
huggingface_cache = modal.Volume.from_name("hf-cache-qwen3-32b", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.8.5",
        "transformers>=4.51.0",
        "huggingface_hub>=0.25.0",
    )
)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=60 * 60 * 24,
    scaledown_window=10 * 60,
    volumes={"/root/.cache/huggingface": huggingface_cache},
)
@modal.web_server(port=8000, startup_timeout=60 * 60)
def serve() -> None:
    import subprocess

    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--model",
        MODEL_ID,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--generation-config",
        "vllm",
        "--dtype",
        "float16",
        "--max-model-len",
        "12288",
    ]
    subprocess.Popen(cmd)
