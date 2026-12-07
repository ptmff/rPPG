"""Run the rPPG measurement interface on the local computer."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import logging
from pathlib import Path
import struct
from time import monotonic

from aiohttp import WSMsgType, web
import cv2
import numpy as np

from rppg.methods.pos import POS
from rppg.session import MeasurementSession, WINDOW_SECONDS

FRONTEND = Path(__file__).with_name("web")
EXAMPLE_NAME = "sample_video_2.mp4"
EXAMPLE_URL = ("https://raw.githubusercontent.com/Rouast-Labs/vitallens-python/"
               "a19d08e7188f96bb33418f06dc95ebe9ea47afd5/examples/" + EXAMPLE_NAME)
DEFAULT_WEIGHTS = Path(__file__).with_name("weights") / "PURE_cross_RhythmMamba.pth"
HEADER = struct.Struct("<dHH")  # media time, width, height, then packed RGBA bytes
MAX_SIDE = 320
MAX_MESSAGE = HEADER.size + MAX_SIDE * MAX_SIDE * 4
MAX_SESSIONS = 3
FRAME_TIMEOUT = 4.0
METHOD = web.AppKey("method")
DEFAULT_METHOD = web.AppKey("default_method", str)
NEURAL_MODEL = web.AppKey("neural_model")
NEURAL_EXECUTOR = web.AppKey("neural_executor", ThreadPoolExecutor)
SESSIONS = web.AppKey("sessions", set)
LOGGER = logging.getLogger(__name__)


class NeuralModel:
    def __init__(self, weights):
        self.weights = weights
        self.model = None
        self.lock = asyncio.Lock()

    def _load(self):
        import torch
        from rppg.methods.rhythmmamba import RhythmMambaMethod

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(3, torch.get_num_threads()))
        return RhythmMambaMethod(self.weights, device=device)

    async def get(self):
        async with self.lock:
            if self.model is None:
                self.model = await asyncio.to_thread(self._load)
            return self.model


def decode_frame(payload):
    if len(payload) < HEADER.size:
        raise ValueError("Incomplete frame header")
    timestamp, width, height = HEADER.unpack_from(payload)
    if not (64 <= width <= MAX_SIDE and 64 <= height <= MAX_SIDE):
        raise ValueError("Invalid frame dimensions")
    if len(payload) != HEADER.size + width * height * 4:
        raise ValueError("Invalid frame length")
    rgba = np.frombuffer(payload, dtype=np.uint8, offset=HEADER.size).reshape(height, width, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR), timestamp


@web.middleware
async def local_requests(request, handler):
    # Limit the local service to loopback host names, including browser WebSocket requests.
    hostname = request.host.partition(":")[0]
    if hostname not in {"127.0.0.1", "localhost"}:
        raise web.HTTPForbidden()
    return await handler(request)


async def frontend(request):
    name = request.match_info.get("asset", "index.html")
    return web.FileResponse(FRONTEND / name, headers={
        "Cache-Control": "no-store",
        "Permissions-Policy": "camera=(self), microphone=()",
        "Content-Security-Policy": f"default-src 'self'; connect-src 'self' {EXAMPLE_URL}; media-src 'self' blob:; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff",
    })


async def example(request):
    local = FRONTEND / EXAMPLE_NAME
    if local.is_file():
        return web.FileResponse(local)
    raise web.HTTPFound(EXAMPLE_URL)


async def measure(request):
    if request.headers.get("Origin") != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden()
    choice = request.query.get("method") or request.app[DEFAULT_METHOD]
    if choice not in {"pos", "rm"}:
        raise web.HTTPBadRequest()
    active = request.app[SESSIONS]
    if len(active) >= MAX_SESSIONS:
        raise web.HTTPServiceUnavailable()
    socket = web.WebSocketResponse(max_msg_size=MAX_MESSAGE + 1, compress=False)
    active.add(socket)
    session = None
    try:
        await socket.prepare(request)
        if choice == "rm":
            await socket.send_json({"state": "loading"})
            model = await request.app[NEURAL_MODEL].get()
            session = MeasurementSession(model, executor=request.app[NEURAL_EXECUTOR])
        else:
            session = MeasurementSession(request.app[METHOD])
        await socket.send_json({"state": "connected", "window": WINDOW_SECONDS, "method": choice})
        last_received = monotonic()
        frame_budget = 4.0
        while not socket.closed:
            message = await socket.receive(timeout=FRAME_TIMEOUT)
            if message.type in {WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR}:
                break
            if message.type != WSMsgType.BINARY:
                await socket.close(code=1003, message=b"Binary frames required")
                break
            received = monotonic()
            frame_budget = min(4.0, frame_budget + (received - last_received) * 36.0)
            last_received = received
            if frame_budget < 1.0:
                await socket.close(code=1008, message=b"Frame rate limit")
                break
            frame_budget -= 1.0
            try:
                frame, timestamp = decode_frame(message.data)
                result = await asyncio.to_thread(session.add_frame, frame, timestamp)
            except ValueError:
                await socket.close(code=1008, message=b"Invalid frame")
                break
            await socket.send_json({**asdict(result), "face": session.face_box(frame)})
    except TimeoutError:
        await socket.close(code=1000, message=b"No frames", drain=False)
    except ConnectionError:
        pass
    except Exception:
        LOGGER.exception("Measurement session failed")
        await socket.close(code=1011, message=b"Measurement failed", drain=False)
    finally:
        if session is not None:
            session.cancel_pending()
        active.discard(socket)
    return socket


async def close_sessions(app):
    await asyncio.gather(*(socket.close(code=1001) for socket in list(app[SESSIONS])))


async def close_executor(app):
    await asyncio.to_thread(app[NEURAL_EXECUTOR].shutdown, cancel_futures=True)


def create_app(method, neural_model=None, default_method="pos"):
    app = web.Application(middlewares=[local_requests])
    app[METHOD] = method
    app[NEURAL_MODEL] = neural_model or NeuralModel(DEFAULT_WEIGHTS)
    app[NEURAL_EXECUTOR] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rhythmmamba")
    app[DEFAULT_METHOD] = default_method
    app[SESSIONS] = set()
    app.router.add_get("/", frontend)
    app.router.add_get(r"/{asset:app\.js|styles\.css}", frontend)
    app.router.add_get("/example.mp4", example)
    app.router.add_get("/measure", measure)
    app.on_shutdown.append(close_sessions)
    app.on_cleanup.append(close_executor)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--method", choices=("pos", "rm"), default="pos")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    app = create_app(POS(), NeuralModel(args.weights), args.method)
    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
