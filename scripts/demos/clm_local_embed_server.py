"""Minimal Qwen3-8B last-token embedding server for CLM (OpenAI /v1/embeddings shape).

Uses Hugging Face ``Qwen/Qwen3-8B`` (downloads on first run). Not for production;
matches what CLM-v0.1-8B expects instead of LM Studio's 768-d LLM-as-embedder hack.

Run (Terminal A):
  uv run --with transformers python scripts/demos/clm_local_embed_server.py --port 8094

Then (Terminal B):
  export CLM_EMB_URL=http://127.0.0.1:8094/v1/embeddings
  export CLM_EMB_MODEL=qwen3-8b
  uv run --with contrastive-lm python scripts/demos/clm_hello_world.py
"""

from __future__ import annotations

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from paretoscan.proxy_benchmark_datasets import load_repo_dotenv

MODEL_ID = "Qwen/Qwen3-8B"
SERVED_NAME = "qwen3-8b"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    return vec / (np.linalg.norm(vec) + 1e-12)


class State:
    tokenizer: AutoTokenizer
    model: AutoModel
    device: str


def load_state(device: str | None) -> State:
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    dtype = torch.float16 if device in {"mps", "cuda"} else torch.float32
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=dtype, trust_remote_code=True)
    model.to(device)
    model.eval()
    st = State()
    st.tokenizer = tokenizer
    st.model = model
    st.device = device
    return st


def embed_texts(
    st: State, texts: list[str], max_tokens: int = 2048
) -> tuple[list[np.ndarray], int]:
    vecs: list[np.ndarray] = []
    total_tokens = 0
    for text in texts:
        enc = st.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_tokens,
        )
        enc = {k: v.to(st.device) for k, v in enc.items()}
        total_tokens += int(enc["input_ids"].shape[-1])
        with torch.no_grad():
            out = st.model(**enc)
            hidden = out.last_hidden_state[0, -1, :].float().cpu().numpy()
        vecs.append(l2_normalize(hidden.astype(np.float32)))
    return vecs, total_tokens


class Handler(BaseHTTPRequestHandler):
    state: State

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        print(f"[embed] {args[0]}", flush=True)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/v1/embeddings":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        raw = body.get("input")
        texts = raw if isinstance(raw, list) else [raw]
        vecs, tokens = embed_texts(self.state, [str(t) for t in texts])
        data = []
        for index, vec in enumerate(vecs):
            payload = base64.b64encode(vec.tobytes()).decode("ascii")
            data.append({"object": "embedding", "index": index, "embedding": payload})
        out = {
            "object": "list",
            "data": data,
            "model": body.get("model") or SERVED_NAME,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }
        raw_out = json.dumps(out).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw_out)))
        self.end_headers()
        self.wfile.write(raw_out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    load_repo_dotenv()
    print(f"Loading {MODEL_ID} (first run downloads weights)...", flush=True)
    state = load_state(args.device)
    Handler.state = state
    probe, _ = embed_texts(state, ["probe"])
    print(
        f"Ready on :{args.port}  embedding_dim={probe[0].shape[0]}  device={state.device}",
        flush=True,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(
        f"Serving OpenAI-compatible embeddings at http://127.0.0.1:{args.port}/v1/embeddings",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
