#!/usr/bin/env python3
"""
warmup.py – Pre-loads Ollama models and all client libraries used across
agents/, tools/, and extra/ so that all lab operations feel fast.

Run from the repo root:
    python scripts/warmup.py

What it does
------------
1.  Checks that the Ollama server is reachable; starts it automatically if not.
2.  Pulls any missing models.
3.  Warms up /api/generate (used by RAG scripts via requests).
4.  Warms up /api/chat (used by mcp_client_agent, etc.).
5.  Warms up langchain-ollama ChatOllama (agents/agent1, agent4).
6.  Warms up langchain-openai ChatOpenAI against Ollama (agents/agent5).
7.  Warms up smolagents LiteLLMModel (mem_agent, curr_conv_agent, secure/vuln agents).
8.  Warms up litellm direct completion (agents/agent7).
9.  Warms up ollama.AsyncClient chat (goal, learning, reflex, model-reflex, utility).
10. Warms up OpenAI-compatible /v1 endpoint (rag_agent, agent_with_rag).
11. Warms up autogen AssistantAgent (reflect_agent, reflect_agent_verbose).
12. Warms up ChromaDB default embedding model (all-MiniLM-L6-v2 via onnxruntime).
13. Warms up sentence-transformers all-mpnet-base-v2 (extra/agent_with_rag).
14. Reports total elapsed time so you know when it's safe to start labs.
"""
from __future__ import annotations

import asyncio
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ── Resolve imports from the repo root ──────────────────────────────────────
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import requests

# ── Config ──────────────────────────────────────────────────────────────────
HOST    = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
TIMEOUT = int(os.getenv("OLLAMA_WARMUP_TIMEOUT", "300"))   # seconds
AUTO_PULL = os.getenv("OLLAMA_WARMUP_AUTO_PULL", "1").lower() not in {"0", "false", "no"}

# Primary models to fully warm across all stacks.
MODELS = [
    os.getenv("OLLAMA_MODEL", "llama3.2:3b"),   # RAG + enterprise agent labs + most agents
    "llama3.2:1b",                               # Smaller model used in labs
]
MODELS = list(dict.fromkeys(MODELS))

# Additional aliases used by completed lab files under extra/ and agents/.
MODEL_ALIASES = [
    "llama3.2",
    "llama3.2:latest",
]

# Pull all variants that appear in this repo so first-run labs do not stall.
PULL_MODELS = list(dict.fromkeys(MODELS + MODEL_ALIASES))

WARMUP_PROMPT = "Reply with the single word: ready"
WARMUP_SYSTEM = "You are a helpful assistant."
_SIGINT_COUNT = 0


# ── Helpers ─────────────────────────────────────────────────────────────────

def _is_server_up() -> bool:
    """Return True if the Ollama API is reachable."""
    try:
        r = requests.get(f"{HOST}/api/tags", timeout=5)
        r.raise_for_status()
        return True
    except Exception:
        return False


def _handle_sigint(signum, frame) -> None:
    """Ignore the first SIGINT and require a second Ctrl+C to abort warmup.

    Some terminal/task runners can deliver a spurious single SIGINT. Requiring
    two interrupts makes warmup resilient while still allowing manual cancel.
    """
    del signum, frame
    global _SIGINT_COUNT
    _SIGINT_COUNT += 1
    if _SIGINT_COUNT == 1:
        print("\n⚠ Received interrupt signal; press Ctrl+C again to stop warmup.", flush=True)
        return
    raise KeyboardInterrupt


def _strip_provider_prefix(model: str) -> str:
    """Normalize model names by removing provider prefixes if present."""
    for prefix in ("ollama_chat/", "ollama/"):
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


def _model_aliases(model: str) -> list[str]:
    """Return common aliases used by this repo for the same underlying model."""
    normalized = _strip_provider_prefix(model)
    aliases = [normalized]

    if ":" in normalized:
        base, _tag = normalized.split(":", 1)
        aliases.append(base)
        aliases.append(f"{base}:latest")
    else:
        aliases.append(f"{normalized}:latest")

    return list(dict.fromkeys(aliases))


def _start_ollama_server() -> None:
    """Attempt to start the Ollama server in the background."""
    # If ollama binary isn't installed, try the installer script first
    if not shutil.which("ollama"):
        installer = ROOT / "scripts" / "startOllama.sh"
        if installer.exists():
            print("  Ollama not found on PATH. Running installer …")
            try:
                subprocess.run(["bash", str(installer)], check=True)
                if _is_server_up():
                    return  # startOllama.sh leaves the server running
            except subprocess.CalledProcessError:
                pass  # Fall through to the error below

        if not shutil.which("ollama"):
            sys.exit(
                "\n✗ Ollama is not installed and could not be installed automatically.\n"
                "  Install manually: curl -fsSL https://ollama.com/install.sh | sh\n"
            )

    # Binary exists but server isn't up — start it
    print("  Starting Ollama server …")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=open("/tmp/ollama-serve.log", "a"),
        stderr=subprocess.STDOUT,
    )

    # Wait up to 20 seconds for the server to become reachable
    for _ in range(100):
        if _is_server_up():
            return
        time.sleep(0.2)

    sys.exit(
        "\n✗ Ollama server failed to start within 20 s.\n"
        "  Check /tmp/ollama-serve.log for details.\n"
    )


def _ensure_server() -> set[str]:
    """Make sure Ollama is running (start it if needed) and return model tags."""
    if not _is_server_up():
        _start_ollama_server()

    r = requests.get(f"{HOST}/api/tags", timeout=10)
    r.raise_for_status()
    return {m.get("name", "") for m in r.json().get("models", [])}


def _pull_model(model: str, tags: set[str]) -> None:
    """Pull a model if it is not already available locally."""
    if any(model in t for t in tags):
        return

    if not AUTO_PULL:
        print(f"  ⚠  Model '{model}' not found locally and auto-pull is disabled. Skipping.")
        return

    print(f"  ⚠  Model '{model}' not found locally – pulling now …")

    # Prefer CLI for visible progress
    if shutil.which("ollama"):
        try:
            subprocess.run(["ollama", "pull", model], check=True)
            print(f"  ✓  Pull complete: {model}")
            return
        except subprocess.CalledProcessError:
            print(f"  ⚠  CLI pull failed for '{model}', trying API …")

    # Fallback to API
    try:
        with requests.post(
            f"{HOST}/api/pull",
            json={"name": model, "stream": False},
            timeout=(10, 3600),
        ) as pull:
            pull.raise_for_status()
        print(f"  ✓  Pull complete: {model}")
    except Exception as exc:
        print(f"  ✗  Failed to pull '{model}': {exc}")


def _warmup_generate(model: str) -> float:
    """Warm up /api/generate for a model (used by RAG scripts via requests)."""
    t0 = time.perf_counter()
    payload = {
        "model":  model,
        "prompt": WARMUP_PROMPT,
        "options": {"temperature": 0.0, "num_predict": 5},
        "stream": False,
    }
    r = requests.post(f"{HOST}/api/generate", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return time.perf_counter() - t0


def _warmup_chat(model: str) -> float:
    """Warm up /api/chat for a model (used by mcp_client_agent, etc.)."""
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {"role": "system",  "content": WARMUP_SYSTEM},
            {"role": "user",    "content": WARMUP_PROMPT},
        ],
        "options": {"temperature": 0.0, "num_predict": 5},
        "stream": False,
    }
    r = requests.post(f"{HOST}/api/chat", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return time.perf_counter() - t0


def _warmup_langchain(model: str) -> float:
    """Warm up langchain-ollama ChatOllama (used by supervisor_budget_agent, agent.py)."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        print("  ⚠  langchain-ollama not installed – skipping ChatOllama warmup.")
        return 0.0
    t0 = time.perf_counter()
    llm = ChatOllama(model=model, temperature=0.0)
    llm.invoke([{"role": "user", "content": WARMUP_PROMPT}])
    return time.perf_counter() - t0


def _warmup_litellm(model: str) -> float:
    """Warm up smolagents LiteLLMModel (used by enterprise agent scripts)."""
    try:
        from smolagents import LiteLLMModel
        from smolagents.models import ChatMessage
    except ImportError:
        print("  ⚠  smolagents not installed – skipping LiteLLMModel warmup.")
        return 0.0
    t0 = time.perf_counter()
    errors: list[str] = []
    msg = ChatMessage(role="user", content=[{"type": "text", "text": WARMUP_PROMPT}])
    for alias in _model_aliases(model):
        for provider_prefix in ("ollama", "ollama_chat"):
            model_id = f"{provider_prefix}/{alias}"
            try:
                llm = LiteLLMModel(
                    model_id=model_id,
                    api_base="http://localhost:11434",
                )
                llm([msg])
                return time.perf_counter() - t0
            except Exception as exc:
                errors.append(f"{model_id}: {exc}")

    if errors:
        print(f"  ⚠  LiteLLMModel warmup failed: {errors[0]}")
    return time.perf_counter() - t0


def _warmup_chromadb_embeddings() -> float:
    """Warm up ChromaDB's default embedding model (all-MiniLM-L6-v2 via onnxruntime).

    The first call to collection.add() or collection.query() downloads and loads
    the embedding model. Doing it here avoids a cold-start delay in the labs.
    """
    try:
        import chromadb
    except ImportError:
        print("  ⚠  chromadb not installed – skipping embedding warmup.")
        return 0.0
    t0 = time.perf_counter()
    try:
        # Use an ephemeral (in-memory) client so we don't leave files behind
        client = chromadb.Client()
        coll = client.get_or_create_collection("warmup-temp")
        coll.add(
            ids=["warmup_1"],
            documents=["This is a warmup document to pre-load the embedding model."],
        )
        # Also prime the query path
        coll.query(query_texts=["warmup"], n_results=1)
        # Clean up
        client.delete_collection("warmup-temp")
    except Exception as exc:
        print(f"  ⚠  ChromaDB embedding warmup failed: {exc}")
    return time.perf_counter() - t0


def _warmup_ollama_async_client(model: str) -> float:
    """Warm up ollama.AsyncClient chat (used by goal, learning, reflex, etc.)."""
    try:
        import ollama as ollama_pkg
    except ImportError:
        print("  ⚠  ollama package not installed – skipping AsyncClient warmup.")
        return 0.0
    t0 = time.perf_counter()
    try:
        async def _run():
            client = ollama_pkg.AsyncClient()
            await client.chat(
                model=model,
                messages=[{"role": "user", "content": WARMUP_PROMPT}],
                options={"temperature": 0.0, "num_predict": 5},
            )
        asyncio.run(_run())
    except Exception as exc:
        print(f"  ⚠  AsyncClient warmup failed: {exc}")
    return time.perf_counter() - t0


def _warmup_openai_compatible(model: str) -> float:
    """Warm up OpenAI-compatible /v1 endpoint (used by rag_agent, agent_with_rag)."""
    try:
        from openai import OpenAI
    except ImportError:
        print("  ⚠  openai package not installed – skipping /v1 warmup.")
        return 0.0
    t0 = time.perf_counter()
    normalized = _strip_provider_prefix(model)
    model_candidates = [normalized]
    if ":" in normalized:
        model_candidates.append(normalized.split(":", 1)[0])
    model_candidates = list(dict.fromkeys(model_candidates))

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    errors: list[str] = []
    for candidate in model_candidates:
        try:
            client.chat.completions.create(
                model=candidate,
                messages=[
                    {"role": "system", "content": WARMUP_SYSTEM},
                    {"role": "user", "content": WARMUP_PROMPT},
                ],
                temperature=0.0,
                max_tokens=5,
            )
            return time.perf_counter() - t0
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")

    if errors:
        print(f"  ⚠  OpenAI-compatible warmup failed: {errors[0]}")
    return time.perf_counter() - t0


def _warmup_chatopenai_ollama(model: str) -> float:
    """Warm up ChatOpenAI pointing to Ollama (used by agents/agent5)."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        print("  ⚠  langchain-openai not installed – skipping ChatOpenAI warmup.")
        return 0.0
    t0 = time.perf_counter()
    normalized = _strip_provider_prefix(model)
    model_candidates = [f"ollama/{normalized}", normalized]
    if ":" in normalized:
        base = normalized.split(":", 1)[0]
        model_candidates.extend([f"ollama/{base}", base])
    model_candidates = list(dict.fromkeys(model_candidates))

    base_urls = [
        "http://localhost:11434",
        "http://localhost:11434/v1",
    ]

    errors: list[str] = []
    for candidate_model in model_candidates:
        for candidate_base_url in base_urls:
            try:
                llm = ChatOpenAI(
                    model=candidate_model,
                    base_url=candidate_base_url,
                    api_key="ollama",
                    temperature=0.0,
                    max_tokens=5,
                )
                llm.invoke([{"role": "user", "content": WARMUP_PROMPT}])
                return time.perf_counter() - t0
            except Exception as exc:
                errors.append(f"{candidate_model} @ {candidate_base_url}: {exc}")

    if errors:
        print(f"  ⚠  ChatOpenAI warmup failed: {errors[0]}")
    return time.perf_counter() - t0


def _warmup_litellm_direct(model: str) -> float:
    """Warm up litellm.completion directly (used by agents/agent7)."""
    try:
        import litellm
    except ImportError:
        print("  ⚠  litellm not installed – skipping direct litellm warmup.")
        return 0.0
    t0 = time.perf_counter()
    try:
        litellm.completion(
            model=f"ollama/{model}",
            messages=[{"role": "user", "content": WARMUP_PROMPT}],
            api_base="http://localhost:11434",
            temperature=0.0,
            max_tokens=5,
        )
    except Exception as exc:
        print(f"  ⚠  litellm direct warmup failed: {exc}")
    return time.perf_counter() - t0


def _warmup_autogen(model: str) -> float:
    """Warm up autogen AssistantAgent (used by reflect_agent, reflect_agent_verbose)."""
    try:
        from autogen import AssistantAgent
    except ImportError:
        print("  ⚠  autogen not installed – skipping AssistantAgent warmup.")
        return 0.0
    t0 = time.perf_counter()
    try:
        llm_config = {
            "config_list": [{
                "model": model,
                "base_url": "http://localhost:11434/v1",
                "api_key": "ollama",
                "api_type": "ollama",
            }],
            "temperature": 0.0,
            "max_tokens": 5,
        }
        agent = AssistantAgent(
            name="warmup_agent",
            llm_config=llm_config,
            system_message=WARMUP_SYSTEM,
        )
        agent.generate_reply(
            messages=[{"role": "user", "content": WARMUP_PROMPT}],
        )
    except Exception as exc:
        print(f"  ⚠  autogen warmup failed: {exc}")
    return time.perf_counter() - t0


def _warmup_sentence_transformers() -> float:
    """Warm up sentence-transformers all-mpnet-base-v2 (used by extra/agent_with_rag)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("  ⚠  sentence-transformers not installed – skipping warmup.")
        return 0.0
    t0 = time.perf_counter()
    try:
        model = SentenceTransformer("all-mpnet-base-v2")
        model.encode(["This is a warmup sentence to pre-load the model."])
    except Exception as exc:
        print(f"  ⚠  sentence-transformers warmup failed: {exc}")
    return time.perf_counter() - t0


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    model_list = ", ".join(MODELS)
    print(f"\n🔥  Warming up Ollama models [{model_list}] at {HOST} …\n")
    t_total = time.perf_counter()

    # ── Step 1: Server & model availability ─────────────────────────────
    step = 0
    # server + (9 per model) + chromadb + sentence-transformers
    total_steps = 1 + (9 * len(MODELS)) + 2

    step += 1
    print(f"  [{step}/{total_steps}] Ensuring Ollama is running & pulling models …", flush=True)
    tags = _ensure_server()
    for model in PULL_MODELS:
        _pull_model(model, tags)
    print(f"  [{step}/{total_steps}] ok")

    # ── Step 2: Warm up each model across all interaction patterns ──────
    for model in MODELS:
        # /api/generate
        step += 1
        print(f"  [{step}/{total_steps}] Priming /api/generate     ({model}) …", end=" ", flush=True)
        dt = _warmup_generate(model)
        print(f"done  ({dt:.1f}s)")

        # /api/chat
        step += 1
        print(f"  [{step}/{total_steps}] Priming /api/chat         ({model}) …", end=" ", flush=True)
        dt = _warmup_chat(model)
        print(f"done  ({dt:.1f}s)")

        # ChatOllama (langchain-ollama)
        step += 1
        print(f"  [{step}/{total_steps}] Priming ChatOllama        ({model}) …", end=" ", flush=True)
        dt = _warmup_langchain(model)
        print(f"done  ({dt:.1f}s)")

        # ChatOpenAI → Ollama (langchain-openai)
        step += 1
        print(f"  [{step}/{total_steps}] Priming ChatOpenAI/Ollama ({model}) …", end=" ", flush=True)
        dt = _warmup_chatopenai_ollama(model)
        print(f"done  ({dt:.1f}s)")

        # LiteLLMModel (smolagents)
        step += 1
        print(f"  [{step}/{total_steps}] Priming LiteLLMModel      ({model}) …", end=" ", flush=True)
        dt = _warmup_litellm(model)
        print(f"done  ({dt:.1f}s)")

        # litellm direct
        step += 1
        print(f"  [{step}/{total_steps}] Priming litellm.completion ({model}) …", end=" ", flush=True)
        dt = _warmup_litellm_direct(model)
        print(f"done  ({dt:.1f}s)")

        # ollama AsyncClient
        step += 1
        print(f"  [{step}/{total_steps}] Priming ollama.AsyncClient ({model}) …", end=" ", flush=True)
        dt = _warmup_ollama_async_client(model)
        print(f"done  ({dt:.1f}s)")

        # OpenAI-compatible /v1
        step += 1
        print(f"  [{step}/{total_steps}] Priming OpenAI /v1         ({model}) …", end=" ", flush=True)
        dt = _warmup_openai_compatible(model)
        print(f"done  ({dt:.1f}s)")

        # autogen AssistantAgent
        step += 1
        print(f"  [{step}/{total_steps}] Priming autogen            ({model}) …", end=" ", flush=True)
        dt = _warmup_autogen(model)
        print(f"done  ({dt:.1f}s)")

    # ── Step 3: Embedding models ────────────────────────────────────────
    step += 1
    print(f"  [{step}/{total_steps}] Priming ChromaDB embeddings (all-MiniLM-L6-v2) …", end=" ", flush=True)
    dt = _warmup_chromadb_embeddings()
    print(f"done  ({dt:.1f}s)")

    step += 1
    print(f"  [{step}/{total_steps}] Priming sentence-transformers (all-mpnet-base-v2) …", end=" ", flush=True)
    dt = _warmup_sentence_transformers()
    print(f"done  ({dt:.1f}s)")

    elapsed = time.perf_counter() - t_total
    print(f"\n✅  Warmup complete in {elapsed:.1f}s. Models [{model_list}] are hot!\n")

    stamp_file = os.getenv("OLLAMA_WARMUP_STAMP_FILE")
    if stamp_file:
        Path(stamp_file).touch()
        print(f"Updated warmup stamp: {stamp_file}")


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGINT, _handle_sigint)
        main()
    except KeyboardInterrupt:
        sys.exit("\n⚠ Warmup interrupted. Re-run scripts/post_attach_ollama.sh when ready.\n")
