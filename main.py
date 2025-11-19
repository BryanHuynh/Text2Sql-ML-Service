import datetime
import hashlib
import hmac
import json
import os
from pathlib import Path
import time
from typing import Dict
from fastapi import FastAPI, HTTPException, Header, Request
from pydantic import BaseModel, Field, HttpUrl
from dotenv import load_dotenv


BASE = Path(__file__).resolve().parent

QUEUE = BASE / "queue" / "requests"
PROCESSING = BASE / "queue" / "processing"
ARCHIVE = BASE / "queue" / "archive"

QUEUE_SUFFIX = "req"
PROCESSING_SUFFIX = "proc"
ARCHIVE_SUFFIX = "done"


QUEUE.mkdir(parents=True, exist_ok=True)
PROCESSING.mkdir(parents=True, exist_ok=True)
ARCHIVE.mkdir(parents=True, exist_ok=True)

load_dotenv()

app = FastAPI()


class Queue_Request(BaseModel):
    id: str
    question: str
    db_id: str
    db_schema: Dict = Field(..., alias="schema")
    callback_url: HttpUrl | None = None


def verifySignature(payload: str, received_signature: str):
    secret = os.environ.get("ML_SERVICE_SECRET_KEY")
    expected_signature = hmac.new(
        key=secret.encode("utf-8"),
        msg=payload.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).hexdigest()

    return hmac.compare_digest(expected_signature, received_signature)

def generate_signature(payload: str) -> str:
    secret = os.environ.get("ML_SERVICE_SECRET_KEY")
    return hmac.new(
        key=secret.encode('utf-8'),
        msg=payload.encode('utf-8'),
        digestmod=hashlib.sha256
    ).hexdigest()

def job_path(job_id: str, path: str, suffix: str):
    f = path / f"{job_id}.{suffix}"
    return f

def is_job_in_queue(job_id: str, directory: str, suffix: str):
    content = os.listdir(directory)
    if f"{job_id}.{suffix}" in content:
        return True
    else:
        return False


def write_job(job_id: str, payload: Dict):
    if is_job_in_queue(job_id, ARCHIVE, ARCHIVE_SUFFIX):
        return {"ok": True, "status": "complete", "msg": f"job {job_id} Done"}
    elif is_job_in_queue(job_id, PROCESSING, PROCESSING_SUFFIX):
        return {
            "ok": True,
            "status": "processing",
            "msg": f"job {job_id} is processing",
        }
    elif is_job_in_queue(job_id, QUEUE, QUEUE_SUFFIX):
        return {"ok": True, "status": "queued", "msg": f"job {job_id} is queued"}
    else:
        f = job_path(job_id, QUEUE, QUEUE_SUFFIX)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")
        tmp.replace(f)
        return {"ok": True, "status": "queued", "msg": f"job {job_id} is queued"}


@app.post("/queue")
async def create_request(
    req: Request,
    x_webhook_signature: str | None = Header(default=None, alias="X-Webhook-Signature"),
):
    payload = await req.body()
    body_str = payload.decode("utf-8")
    if not verifySignature(body_str, x_webhook_signature):
        raise HTTPException(status_code=401, detail="Unauthorized access")

    data = await req.json()
    queue_req = Queue_Request(**data)

    return write_job(
        queue_req.id,
        {
            "input": {
                "question": queue_req.question,
                "schema": queue_req.db_schema,
                "db_id": queue_req.db_id,
            },
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "callback_url": (
                queue_req(req.callback_url) if queue_req.callback_url else None
            ),
        },
    )


@app.get("/ping")
async def ping():
    return {"ok": True, "ack_time": datetime.datetime.now()}
