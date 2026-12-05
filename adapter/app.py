"""
gramsrv / telesrv ASR backend — faster-whisper implementation.

Wire protocol (fixed by telesrv internal/app/transcription/service.go):
    POST /inference
    Content-Type : multipart/form-data, form field "file" (audio, <= 25 MB)
    Response 200 : {"text": "..."}                      (<= 1 MB)
    Non-200      : telesrv treats any other status as a failed job.

Environment:
    MODEL_SIZE    tiny|base|small|medium|large-v3|large-v3-turbo   (default small)
    DEVICE        cpu|cuda                                          (default cpu)
    COMPUTE_TYPE  int8|int8_float16|float16|float32                 (default int8)
    CONCURRENCY   max parallel transcriptions                       (default 1)
    MAX_BYTES     upload size limit in bytes                        (default 26214400 = 25 MiB)
    ASR_MOCK      1 = skip the model entirely, return a fixed text  (default 0)
                    (useful to verify the gramsrv wiring end to end
                     before downloading model weights)
    EAGER_LOAD    1 = download/load the model at startup instead of
                    on first request (default 1)
"""

import io
import logging
import os
import tempfile
import asyncio

from fastapi import FastAPI, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse

LOG = logging.getLogger("asr")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MODEL_SIZE = os.environ.get("MODEL_SIZE", "small")
DEVICE = os.environ.get("DEVICE", "cpu")
COMPUTE_TYPE = os.environ.get("COMPUTE_TYPE", "int8")
CONCURRENCY = max(1, int(os.environ.get("CONCURRENCY", "1")))
MAX_BYTES = int(os.environ.get("MAX_BYTES", str(25 * 1024 * 1024)))
ASR_MOCK = os.environ.get("ASR_MOCK", "0") == "1"
EAGER_LOAD = os.environ.get("EAGER_LOAD", "1") == "1"
RESPONSE_LIMIT = 1 << 20  # telesrv reads at most 1 MiB of the response body

app = FastAPI(title="gramsrv ASR", docs_url=None, redoc_url=None)

_model = None
_model_lock = asyncio.Lock()
_slot = asyncio.Semaphore(CONCURRENCY)


def _load_model():
    """Load faster-whisper once; called lazily under _model_lock."""
    global _model
    if _model is not None:
        return _model
    from faster_whisper import WhisperModel

    LOG.info("loading faster-whisper model=%s device=%s compute_type=%s ...", MODEL_SIZE, DEVICE, COMPUTE_TYPE)
    _model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    LOG.info("model ready")
    return _model


@app.on_event("startup")
async def _startup():
    if ASR_MOCK:
        LOG.warning("ASR_MOCK=1 — every request returns a fixed text, do not use in production")
        return
    if EAGER_LOAD:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _load_model)


@app.get("/health")
async def health():
    return {"ok": True, "model": "mock" if ASR_MOCK else MODEL_SIZE, "device": DEVICE}


@app.post("/inference")
async def inference(
    request: Request,
    file: bytes = File(...),
    language: str = Form(default=None),
    initial_prompt: str = Form(default=None),
):
    del request  # body size is enforced below via MAX_BYTES on the in-memory read
    if len(file) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"audio exceeds {MAX_BYTES} bytes")
    if len(file) == 0:
        raise HTTPException(status_code=400, detail="empty upload")

    text = await _transcribe(file, language, initial_prompt)
    payload = {"text": text[:RESPONSE_LIMIT]}
    return JSONResponse(content=payload)


async def _transcribe(audio: bytes, language: str | None, initial_prompt: str | None) -> str:
    if ASR_MOCK:
        return "[mock] transcription ok, %d bytes received" % len(audio)

    tmp_path = None
    try:
        # faster-whisper decodes via PyAV; a real temp file keeps every
        # container/ogg/opus/mp4 variant on the well-tested path.
        with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
            tmp.write(audio)
            tmp_path = tmp.name

        loop = asyncio.get_running_loop()
        async with _slot:  # bound concurrent GPU/CPU inference
            model = await loop.run_in_executor(None, _load_model)
            kwargs = {"vad_filter": True}
            if language:
                kwargs["language"] = language
            if initial_prompt:
                kwargs["initial_prompt"] = initial_prompt
            segments, _info = await loop.run_in_executor(
                None, lambda: model.transcribe(tmp_path, **kwargs)
            )
            pieces = []
            total = 0
            for seg in segments:
                pieces.append(seg.text.strip())
                total += len(seg.text) + 1
                if total > RESPONSE_LIMIT:
                    break
            return " ".join(p for p in pieces if p)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 — map every backend failure to 500
        LOG.exception("transcription failed")
        raise HTTPException(status_code=500, detail=f"transcription failed: {exc}") from exc
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
