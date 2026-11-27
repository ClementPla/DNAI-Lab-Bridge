"""The cloud GPU worker, on Modal.

    modal deploy -m dnai_lab_bridge.worker

POST /jobs starts a run and returns its id; GET /jobs/{id} answers 202 until the
result is ready. Polling keeps a long run independent of one open HTTP request.
"""

import hmac
import os
from typing import Literal

import modal

# The DNAi version the lab has validated. Change it deliberately.
DNAI_COMMIT = "0eb4b5b4c14942c33ce0f497764335df5ccf5330"

app = modal.App("dnai-lab-bridge")

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(f"dnafiber @ git+https://github.com/ClementPla/DNAi.git@{DNAI_COMMIT}")
    .env({"HF_HOME": "/cache/huggingface"})
    .add_local_python_source("dnai_lab_bridge")
)
api_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]")
    .add_local_python_source("dnai_lab_bridge")
)
weights = modal.Volume.from_name("dnai-lab-bridge-weights", create_if_missing=True)


@app.function(
    image=gpu_image,
    gpu="T4",  # the cheapest; 16 GB fits a full-size ensemble run
    volumes={"/cache": weights},
    scaledown_window=60,  # idle time is billed
    timeout=30 * 60,
)
def segment(body: bytes, settings: dict) -> bytes:
    from dnai_lab_bridge import dnai

    image = dnai.from_bytes(body)
    if image.ndim != 3 or image.shape[2] != 2:
        raise ValueError(f"Expected an H x W x 2 image, got {image.shape}")
    return dnai.to_bytes(dnai.segment(image, **settings))


@app.function(image=api_image, secrets=[modal.Secret.from_name("dnai-lab-bridge")])
@modal.asgi_app()
def api():
    from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

    api_key = os.environ["DNAI_BRIDGE_API_KEY"].encode()

    def authorize(credentials: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False))):
        token = credentials.credentials.encode() if credentials else b""
        if not hmac.compare_digest(token, api_key):
            raise HTTPException(401, "Invalid API key")

    web = FastAPI(dependencies=[Depends(authorize)], docs_url=None, redoc_url=None, openapi_url=None)

    @web.post("/jobs")
    async def submit(
        request: Request,
        pixel_size: float = Query(gt=0, lt=10),
        model: Literal["single", "ensemble"] = "single",
        tta: bool = True,
        valid_only: bool = True,
        error_threshold: float | None = Query(None, gt=0, le=1),
    ):
        settings = dict(
            pixel_size=pixel_size, model=model, tta=tta,
            valid_only=valid_only, error_threshold=error_threshold,
        )
        call = await segment.spawn.aio(await request.body(), settings)
        return {"job_id": call.object_id}

    @web.get("/jobs/{job_id}")
    async def result(job_id: str):
        try:
            body = await modal.FunctionCall.from_id(job_id).get.aio(timeout=0)
        except TimeoutError:  # Modal's way of saying "not finished yet"
            return Response(status_code=202)
        except Exception as e:
            raise HTTPException(500, f"{type(e).__name__}: {e}") from e
        return Response(body, media_type="application/octet-stream")

    return web
