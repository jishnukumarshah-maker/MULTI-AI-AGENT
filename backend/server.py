import os
import json
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langgraph.types import Command

from graph import create_compiled_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    graph, pool = await create_compiled_graph()
    app.state.graph = graph
    app.state.pool = pool
    yield
    if pool is not None:
        await pool.close()


app = FastAPI(title="Multi-Agent LangGraph API", lifespan=lifespan)

allowed_origins = os.getenv("FRONTEND_URL", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[allowed_origins] if allowed_origins != "*" else ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    topic: str


class ResumeRequest(BaseModel):
    thread_id: str
    decision: str


def format_sse(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


async def compute_metrics(graph, config: dict, elapsed_sec: float) -> dict:
    snapshot = await graph.aget_state(config)
    state = snapshot.values
    history = [item async for item in graph.aget_state_history(config)]
    latencies = state.get("worker_latencies", [])
    seq_time = sum(latencies)
    par_time = max(latencies) if latencies else 0.0
    speedup = round(seq_time / par_time, 2) if par_time > 0 else 1.0

    return {
        "compute_latency_sec": round(elapsed_sec, 2),
        "parallel_speedup": f"{speedup}x",
        "total_tokens": state.get("total_tokens", 0),
        "revisions": state.get("revisions", 0),
        "initial_score": state.get("initial_score", 0),
        "final_score": state.get("final_score", 0),
        "faithfulness_score": state.get("faithfulness_score", 0.0),
        "eval_passed": state.get("eval_passed", False),
        "pii_redacted": state.get("pii_redacted", False),
        "checkpoints": len(history),
    }


async def stream_graph_execution(graph, graph_input, config: dict):
    t0 = time.perf_counter()

    async for chunk in graph.astream(graph_input, config=config, stream_mode="updates"):
        for node_name, node_output in chunk.items():
            if node_name == "__interrupt__":
                continue
            yield format_sse(
                "node_update",
                {
                    "node": node_name,
                    "summary": f"Completed step: {node_name}",
                    "sub_questions": node_output.get("sub_questions"),
                    "score": node_output.get("final_score"),
                    "faithfulness": node_output.get("faithfulness_score"),
                },
            )

    elapsed = time.perf_counter() - t0
    snapshot = await graph.aget_state(config)
    state = snapshot.values
    metrics = await compute_metrics(graph, config, elapsed)

    if state.get("guardrail_passed") is False:
        yield format_sse(
            "guardrail_blocked",
            {
                "reason": state.get("guardrail_reason", "Blocked by safety policy"),
                "metrics": metrics,
            },
        )
    elif snapshot.next and "human_gate" in snapshot.next:
        yield format_sse(
            "interrupt",
            {
                "thread_id": config["configurable"]["thread_id"],
                "draft": state.get("draft", ""),
                "metrics": metrics,
            },
        )
    else:
        yield format_sse(
            "complete",
            {
                "thread_id": config["configurable"]["thread_id"],
                "draft": state.get("draft", ""),
                "approved": state.get("approved", False),
                "metrics": metrics,
            },
        )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/run")
async def start_run(req: RunRequest, request: Request):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_input = {
        "topic": req.topic,
        "research_notes": [],
        "total_tokens": 0,
        "worker_latencies": [],
    }
    return StreamingResponse(
        stream_graph_execution(request.app.state.graph, initial_input, config),
        media_type="text/event-stream",
    )


@app.post("/api/resume")
async def resume_run(req: ResumeRequest, request: Request):
    config = {"configurable": {"thread_id": req.thread_id}}
    return StreamingResponse(
        stream_graph_execution(request.app.state.graph, Command(resume=req.decision), config),
        media_type="text/event-stream",
    )
