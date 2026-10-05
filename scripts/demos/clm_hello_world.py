"""Smoke-test local CLM stack (Option 2: HF Qwen3-8B encoder + clm-serve).

Terminal A:
  uv run --with transformers python scripts/demos/clm_local_embed_server.py --port 8094

Terminal B (this script):
  export CLM_EMB_URL=http://127.0.0.1:8094/v1/embeddings
  export CLM_EMB_MODEL=qwen3-8b
  uv run --with contrastive-lm python scripts/demos/clm_hello_world.py

One-time: uv run --with contrastive-lm clm-download
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request

from paretoscan.experiment_runs import REPO_ROOT

CLM_PORT = int(os.environ.get("CLM_PORT", "8700"))
QWEN_MODEL = os.environ.get("CLM_EMB_MODEL", "qwen3-8b")
EMB_URL = os.environ.get("CLM_EMB_URL", "http://127.0.0.1:8094/v1/embeddings")
EXPECTED_ENCODER_DIM = 4096


def _post_json(url: str, body: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _embedding_dim(entry: dict) -> int:
    emb = entry.get("embedding")
    if isinstance(emb, list):
        return len(emb)
    if isinstance(emb, str):
        raw = base64.b64decode(emb)
        return len(raw) // 4
    return 0


def step_qwen_embeddings() -> bool:
    print(f"1) Local Qwen3-8B embeddings ({EMB_URL})...", flush=True)
    try:
        out = _post_json(
            EMB_URL,
            {"model": QWEN_MODEL, "input": ["Customer: this product is amazing!"]},
            timeout=300.0,
        )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        print(f"   FAIL: {exc.code} {body}", flush=True)
        _print_embedding_fix()
        return False
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"   FAIL: {exc}", flush=True)
        _print_embedding_fix()
        return False
    dim = _embedding_dim((out.get("data") or [{}])[0])
    if dim != EXPECTED_ENCODER_DIM:
        print(
            f"   FAIL: embedding dim={dim}, need {EXPECTED_ENCODER_DIM} for CLM "
            "(LM Studio MLX chat embeddings are not Qwen3-8B pooled hiddens).",
            flush=True,
        )
        _print_embedding_fix()
        return False
    print(f"   OK: got Qwen-sized embedding (dim={dim})", flush=True)
    return True


def _print_embedding_fix() -> None:
    print(
        "\n   Start the local encoder (Option 2):\n"
        "     uv run --with transformers python "
        "scripts/demos/clm_local_embed_server.py --port 8094\n"
        "   Set CLM_EMB_URL if you use a different port "
        "(8090–8093 may be Docker on this machine).\n",
        flush=True,
    )


def step_clm_system_one() -> bool:
    print("2) CLM system_one (local clm-serve)...", flush=True)
    env = os.environ.copy()
    env.setdefault("CLM_EMB_URL", EMB_URL)
    env.setdefault("CLM_EMB_MODEL", QWEN_MODEL)
    proc = subprocess.Popen(
        [
            "uv",
            "run",
            "--with",
            "contrastive-lm",
            "clm-serve",
            "--port",
            str(CLM_PORT),
            "--emb-url",
            env["CLM_EMB_URL"],
            "--emb-model",
            env["CLM_EMB_MODEL"],
            "--no-ui",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{CLM_PORT}"
    deadline = time.time() + 90
    healthy = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2) as resp:
                if resp.status == 200:
                    healthy = True
                    break
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.5)
    if not healthy:
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        print(
            f"   FAIL: clm-serve did not become healthy on {base}/health\n{err[:500]}", flush=True
        )
        return False
    try:
        from clm import Choice, CLMClient

        client = CLMClient(base_url=base)
        response = client.system_one(
            state="Best headphones ever, battery lasts all day.",
            questions={
                "sentiment": Choice(
                    instructions="Is the customer review good or bad?",
                    criteria={"good": "Positive review", "bad": "Negative review"},
                ),
            },
        )
        choice = response.answers["sentiment"].choice
        print(f"   OK: CLM choice={choice!r}", flush=True)
        return True
    except Exception as exc:
        print(f"   FAIL: {exc}", flush=True)
        return False
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    ok_emb = step_qwen_embeddings()
    ok_clm = step_clm_system_one() if ok_emb else False
    print("\nSummary:", flush=True)
    print(f"  Qwen embeddings (4096-d): {'PASS' if ok_emb else 'FAIL'}", flush=True)
    print(
        f"  CLM system_one:           {'PASS' if ok_clm else 'SKIP' if not ok_emb else 'FAIL'}",
        flush=True,
    )
    if ok_emb and ok_clm:
        raise SystemExit(0)
    raise SystemExit(1 if not ok_emb else 2)


if __name__ == "__main__":
    main()
