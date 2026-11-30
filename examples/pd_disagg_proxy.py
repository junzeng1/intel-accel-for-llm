#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightweight Prefill/Decode (P/D) disaggregation HTTP router for vLLM V1.

Routes incoming `/v1/completions` and `/v1/chat/completions` requests in two stages:
1. Sends a non-streaming `max_tokens=1` prefill request with `do_remote_decode=True`
   to a Prefill instance (running `MultiConnector[NixlConnector, KVShrinkConnector]`).
2. Extracts `kv_transfer_params` (containing NIXL handshake coordinates and GPU
   `remote_block_ids`) from the Prefill response and forwards the original request
   to a Decode instance (running `NixlConnector`) to pull KV blocks and stream tokens.
"""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from dataclasses import dataclass
import itertools
import logging
import os
import time
from urllib.parse import urlparse
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
import uvicorn

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("iaxl.pd_proxy")


@dataclass
class EndpointClient:
    base_url: str
    host: str
    client: httpx.AsyncClient


def _normalize_endpoint(raw: str) -> tuple[str, str]:
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlparse(raw)
    if not parsed.hostname or not parsed.port:
        raise ValueError(f"Invalid endpoint {raw!r}, expected [http://]host:port")
    return f"{parsed.scheme}://{parsed.hostname}:{parsed.port}", parsed.hostname


def _auth_headers(request_id: str) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "X-Request-Id": request_id,
    }
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def create_app(prefill_addrs: list[str], decode_addrs: list[str]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        timeout = httpx.Timeout(timeout=3600.0, connect=30.0)
        limits = httpx.Limits(max_connections=1024, max_keepalive_connections=256)
        app.state.prefill_clients = []
        app.state.decode_clients = []
        for raw in prefill_addrs:
            base_url, host = _normalize_endpoint(raw)
            app.state.prefill_clients.append(
                EndpointClient(
                    base_url=base_url,
                    host=host,
                    client=httpx.AsyncClient(
                        base_url=base_url, timeout=timeout, limits=limits, trust_env=False
                    ),
                )
            )
        for raw in decode_addrs:
            base_url, host = _normalize_endpoint(raw)
            app.state.decode_clients.append(
                EndpointClient(
                    base_url=base_url,
                    host=host,
                    client=httpx.AsyncClient(
                        base_url=base_url, timeout=timeout, limits=limits, trust_env=False
                    ),
                )
            )
        app.state.prefill_cycle = itertools.cycle(app.state.prefill_clients)
        app.state.decode_cycle = itertools.cycle(app.state.decode_clients)
        logger.info(
            "P/D proxy ready: prefill=%s, decode=%s",
            [c.base_url for c in app.state.prefill_clients],
            [c.base_url for c in app.state.decode_clients],
        )
        try:
            yield
        finally:
            for c in app.state.prefill_clients + app.state.decode_clients:
                await c.client.aclose()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models():
        ep: EndpointClient = app.state.prefill_clients[0]
        resp = await ep.client.get("/v1/models")
        return JSONResponse(status_code=resp.status_code, content=resp.json())

    async def _route_pd(request: Request, api_path: str):
        req_data = await request.json()
        req_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]
        want_stream = bool(req_data.get("stream", False))

        # Stage 1: Prefill (max_tokens=1, non-streaming, request remote decode)
        prefill_ep: EndpointClient = next(app.state.prefill_cycle)
        prefill_payload = dict(req_data)
        prefill_payload["stream"] = False
        prefill_payload["max_tokens"] = 1
        if "max_completion_tokens" in prefill_payload:
            prefill_payload["max_completion_tokens"] = 1
        prefill_payload.pop("min_tokens", None)
        prefill_payload.pop("stream_options", None)
        prefill_payload["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        }

        t0 = time.perf_counter()
        p_resp = await prefill_ep.client.post(
            api_path, json=prefill_payload, headers=_auth_headers(req_id)
        )
        if p_resp.status_code >= 400:
            raise HTTPException(status_code=p_resp.status_code, detail=p_resp.text)
        p_json = p_resp.json()
        p_ms = (time.perf_counter() - t0) * 1000.0

        p_kv_params = p_json.get("kv_transfer_params")
        if not p_kv_params:
            raise HTTPException(
                status_code=502,
                detail=f"Prefill instance {prefill_ep.base_url} returned no kv_transfer_params",
            )
        if p_kv_params.get("remote_host") in (None, "", "0.0.0.0"):
            p_kv_params["remote_host"] = prefill_ep.host

        # Stage 2: Decode (pull KV from prefill GPU via NIXL and generate tokens)
        decode_ep: EndpointClient = next(app.state.decode_cycle)
        decode_payload = dict(req_data)
        decode_payload["kv_transfer_params"] = p_kv_params
        headers = _auth_headers(req_id)

        logger.info(
            "[%s] prefill=%s (%.1fms) -> decode=%s blocks=%d",
            req_id,
            prefill_ep.base_url,
            p_ms,
            decode_ep.base_url,
            len((p_kv_params.get("remote_block_ids") or [[]])[0]),
        )

        if want_stream:

            async def _sse_gen():
                async with decode_ep.client.stream(
                    "POST", api_path, json=decode_payload, headers=headers
                ) as d_resp:
                    if d_resp.status_code >= 400:
                        err = await d_resp.aread()
                        raise HTTPException(
                            status_code=d_resp.status_code,
                            detail=err.decode(errors="replace"),
                        )
                    async for chunk in d_resp.aiter_raw():
                        yield chunk

            return StreamingResponse(_sse_gen(), media_type="text/event-stream")

        d_resp = await decode_ep.client.post(api_path, json=decode_payload, headers=headers)
        if d_resp.status_code >= 400:
            raise HTTPException(status_code=d_resp.status_code, detail=d_resp.text)
        return JSONResponse(status_code=d_resp.status_code, content=d_resp.json())

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await _route_pd(request, "/v1/completions")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await _route_pd(request, "/v1/chat/completions")

    return app


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0", help="Proxy listen host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=9000, help="Proxy listen port (default: 9000)")
    ap.add_argument(
        "--prefill",
        "-p",
        nargs="+",
        required=True,
        help="Prefill vLLM endpoint(s), e.g. 10.10.10.11:8100 10.10.10.13:8100",
    )
    ap.add_argument(
        "--decode",
        "-d",
        nargs="+",
        required=True,
        help="Decode vLLM endpoint(s), e.g. 10.10.10.12:8200",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args.prefill, args.decode)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
