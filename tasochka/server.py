"""FastAPI server, Ollama-compatible, plus the website from web/.

Endpoints implemented:
    POST /api/chat   — streaming NDJSON, used by web/chat.html
    GET  /api/tags   — minimal model list so clients can probe
    GET  /api/health — {"status": "ok", "model": ...}
    GET  /*          — static site: web/index.html, login.html, register.html, chat.html

Run:
    python -m tasochka.server --checkpoint ./checkpoints/mac-smoke --port 11434
    → open http://127.0.0.1:11434
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .generate import CHAT_STOPS, generate_stream, load

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_NEW_TOKENS_LIMIT = 1536

# The model sometimes starts writing the *user's* next turn ("...</user>\n<assistant>")
# instead of ending its own; stop on any template tag, not just </assistant> / <user>.
SERVER_STOPS = list(dict.fromkeys(CHAT_STOPS + ["</user>", "<assistant>"]))

# Template tags inside message text would forge extra turns in the prompt
# (e.g. an old reply that leaked "</user>\n<assistant>"), so strip them.
_TAG_RE = re.compile(r"</?\s*(?:user|assistant)\s*>", re.IGNORECASE)


def _clean(text: str) -> str:
    return _TAG_RE.sub("", text).strip()


class Message(BaseModel):
    role: str
    content: str


class ChatOptions(BaseModel):
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    num_predict: Optional[int] = None  # Ollama name for max new tokens
    max_tokens: Optional[int] = None   # alias


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Message]
    stream: Optional[bool] = True
    options: Optional[ChatOptions] = None


def build_prompt(messages: List[Message], tokenizer=None, budget: Optional[int] = None) -> str:
    """Render history in the chat template the model was trained on
    (same as generate.build_chat_prompt):

        <user>\n...\n</user>\n<assistant>\n...\n</assistant>\n<user>...

    A system message, if present, is prepended to the first user turn.
    Oldest turns are dropped while the prompt exceeds `budget` tokens.
    """
    system = "\n".join(_clean(m.content) for m in messages if m.role == "system" and _clean(m.content))
    turns = [(m.role, _clean(m.content)) for m in messages
             if m.role in ("user", "assistant") and _clean(m.content)]

    def render(ts) -> str:
        out: List[str] = []
        first_user = True
        for role, text in ts:
            if role == "user":
                if first_user and system:
                    text = f"{system}\n\n{text}"
                first_user = False
                out.append(f"<user>\n{text}\n</user>\n")
            else:
                out.append(f"<assistant>\n{text}\n</assistant>\n")
        out.append("<assistant>\n")
        return "".join(out)

    prompt = render(turns)
    if tokenizer is not None and budget:
        while len(turns) > 1 and len(tokenizer.encode(prompt)) > budget:
            turns = turns[1:]
            while turns and turns[0][0] != "user":
                turns = turns[1:]
            prompt = render(turns)
    return prompt


def create_app(checkpoint_dir: Path, model_name: str = "tasochka-ai") -> FastAPI:
    model, tokenizer, cfg = load(checkpoint_dir)

    app = FastAPI(title="Tasochka AI")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/tags")
    def tags() -> Dict[str, Any]:
        return {
            "models": [
                {"name": model_name, "model": model_name, "size": 0, "details": {}}
            ]
        }

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "model": model_name}

    @app.post("/api/chat")
    async def chat(req: ChatRequest):
        opts = req.options or ChatOptions()
        max_new = opts.num_predict or opts.max_tokens or 512
        max_new = max(1, min(int(max_new), MAX_NEW_TOKENS_LIMIT))
        gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new, "stop_strings": SERVER_STOPS}
        if opts.temperature is not None:
            gen_kwargs["temperature"] = opts.temperature
        if opts.top_k is not None:
            gen_kwargs["top_k"] = opts.top_k
        if opts.top_p is not None:
            gen_kwargs["top_p"] = opts.top_p
        budget = max(32, cfg.context_length - min(max_new, cfg.context_length // 2))
        prompt = build_prompt(req.messages, tokenizer, budget)
        created = time.time()

        async def stream():
            try:
                for piece in generate_stream(model, tokenizer, cfg, prompt, **gen_kwargs):
                    if piece:
                        yield ndjson_chunk(model_name, piece)
                    # let the event loop flush the chunk to the client
                    await asyncio.sleep(0)
                yield ndjson_final(model_name, created)
            except Exception as exc:  # last-resort guard
                yield json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    # The website. Mounted last so /api/* routes win.
    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

    return app


def ndjson_chunk(model_name: str, content: str) -> str:
    return json.dumps({
        "model": model_name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "message": {"role": "assistant", "content": content},
        "done": False,
    }, ensure_ascii=False) + "\n"


def ndjson_final(model_name: str, created: float) -> str:
    return json.dumps({
        "model": model_name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "total_duration": int((time.time() - created) * 1e9),
    }, ensure_ascii=False) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                       default=Path(__file__).resolve().parent.parent / "checkpoints" / "tasochka")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--model-name", default="tasochka-ai")
    return parser.parse_args()


def main() -> None:
    import uvicorn
    args = parse_args()
    app = create_app(args.checkpoint, args.model_name)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
