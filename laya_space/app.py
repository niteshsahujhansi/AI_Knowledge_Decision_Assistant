"""Gradio + FastAPI wrapper around Convai Innovations' Laya System 1 engine for HF ZeroGPU Spaces."""

from __future__ import annotations

try:
    import spaces  # Must be imported before torch/laya on Hugging Face ZeroGPU
except ImportError:
    class _FallbackSpaces:
        @staticmethod
        def GPU(*args, **kwargs):
            def decorator(fn):
                return fn
            if args and callable(args[0]):
                return args[0]
            return decorator

    spaces = _FallbackSpaces()  # type: ignore

import asyncio
import hmac
import json
import logging
import os
import threading
import time
from typing import Any, Dict

import gradio as gr
import uvicorn
from fastapi import FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field


MODEL_NAME = os.getenv("LAYA_MODEL_NAME", "convaiinnovations/laya-typed-decisions")
API_KEY = os.getenv("LAYA_API_KEY", "").strip()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("laya.space")

api = FastAPI(
    title="Laya System 1 Decision API",
    version="1.0.0",
    description="Non-autoregressive System 1 decision service powered by Laya on ZeroGPU.",
)

_agent = None
_agent_lock = threading.Lock()
_cpu_agent = None
_cpu_agent_lock = threading.Lock()


def get_agent():
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                from laya import Agent  # type: ignore

                t0 = time.perf_counter()
                logger.info("Loading Laya model %s ...", MODEL_NAME)
                _agent = Agent(MODEL_NAME)
                logger.info("Loaded Laya model %s in %.2fs", MODEL_NAME, time.perf_counter() - t0)
    return _agent


def get_cpu_agent():
    global _cpu_agent
    if _cpu_agent is None:
        with _cpu_agent_lock:
            if _cpu_agent is None:
                from laya import Agent  # type: ignore

                t0 = time.perf_counter()
                logger.info("Loading CPU Laya model %s (ZeroGPU quota fallback)...", MODEL_NAME)
                _cpu_agent = Agent(MODEL_NAME)
                logger.info("Loaded CPU Laya model %s in %.2fs", MODEL_NAME, time.perf_counter() - t0)
    return _cpu_agent


@spaces.GPU(duration=30)
def predict_with_laya(state_text: str, questions: Dict[str, Any]) -> Dict[str, Any]:
    agent = get_agent()
    return agent.predict(state_text, questions)


def predict_with_laya_safe(state_text: str, questions: Dict[str, Any]) -> Dict[str, Any]:
    """Run Laya inference on ZeroGPU, seamlessly falling back to Space CPU if ZeroGPU quota runs out."""
    try:
        return predict_with_laya(state_text, questions)
    except Exception as exc:
        logger.warning("ZeroGPU Laya call failed (%s); running CPU Laya inside Space.", exc)
        return get_cpu_agent().predict(state_text, questions)


class DecideRequest(BaseModel):
    state: str = Field(..., min_length=1, max_length=32000)
    questions: Dict[str, Any] = Field(..., min_length=1)


def _check_auth(authorization: str | None) -> None:
    if not API_KEY:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token.")
    provided = authorization[7:].strip()
    if not hmac.compare_digest(provided, API_KEY):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid LAYA_API_KEY.")


@api.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "loaded": _agent is not None,
        "auth_required": bool(API_KEY),
    }


@api.post("/v1/decide")
async def decide(
    payload: DecideRequest,
    authorization: str | None = Header(default=None),
) -> Dict[str, Any]:
    """Evaluate a batch of structured Laya System 1 tasks in a single non-autoregressive pass."""
    _check_auth(authorization)
    t0 = time.perf_counter()
    try:
        result = await asyncio.to_thread(predict_with_laya_safe, payload.state, payload.questions)
    except Exception as exc:
        logger.exception("Laya inference error questions=%s state_chars=%s", len(payload.questions), len(payload.state))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Laya inference error (e.g., ZeroGPU quota or runtime error): {exc}",
        )
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    logger.info("Decide completed questions=%s state_chars=%s latency_ms=%s", len(payload.questions), len(payload.state), latency_ms)
    answers = result.get("answers", result) if isinstance(result, dict) else result
    return {
        "model": MODEL_NAME,
        "answers": answers,
    }


def run_ui_demo(state_text: str, questions_json: str) -> str:
    questions = json.loads(questions_json)
    result = predict_with_laya_safe(state_text, questions)
    return json.dumps(result, indent=2)


with gr.Blocks(title="Laya System 1 Decision API") as demo:
    gr.Markdown(
        f"## Laya System 1 Decision Engine (`{MODEL_NAME}`)\n"
        "REST API available at `POST /v1/decide` and `GET /health`."
    )
    state_box = gr.Textbox(
        label="State / Evidence",
        lines=4,
        value="User facts: gpa=3.8, academic_year=2. Merit scholarship requires GPA >= 3.75 and Year >= 2.",
    )
    q_box = gr.Code(
        label="Structured Questions JSON",
        language="json",
        value=json.dumps(
            {
                "gpa_check": {
                    "type": "choice",
                    "instructions": "Does the user meet the minimum GPA requirement?",
                    "criteria": {"true": "yes, condition is met", "false": "no, condition is not met"},
                }
            },
            indent=2,
        ),
    )
    out_box = gr.Code(label="Decision Output", language="json")
    btn = gr.Button("Run System 1 Decision", variant="primary")
    btn.click(fn=run_ui_demo, inputs=[state_box, q_box], outputs=out_box, api_name="decide")

app = gr.mount_gradio_app(api, demo, path="/", ssr_mode=False)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
