"""Raw Depth Frame Access — FastAPI service.

Serves raw depth frames from RealSense cameras (or mock data when
pyrealsense2 is unavailable) as base64-encoded numpy arrays.
"""

import base64
import io
import time
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

# ---------------------------------------------------------------------------
# Camera backend: real or mock
# ---------------------------------------------------------------------------

try:
    import pyrealsense2 as rs  # type: ignore

    HAVE_REALSENSE = True
except ImportError:
    HAVE_REALSENSE = False

# Global camera manager
_pipelines: dict[str, "rs.pipeline"] = {}


def _get_real_depth(camera_id: str) -> np.ndarray:
    """Grab a depth frame from a RealSense device."""
    if camera_id not in _pipelines:
        ctx = rs.context()
        devices = ctx.query_devices()
        target = None
        for d in devices:
            if d.get_info(rs.camera_info.serial_number) == camera_id:
                target = d
                break
        if target is None:
            raise HTTPException(status_code=404, detail=f"Camera {camera_id} not found")
        cfg = rs.config()
        cfg.enable_device(camera_id)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        pipe = rs.pipeline()
        pipe.start(cfg)
        _pipelines[camera_id] = pipe

    pipe = _pipelines[camera_id]
    frames = pipe.wait_for_frames(timeout_ms=5000)
    depth_frame = frames.get_depth_frame()
    if not depth_frame:
        raise HTTPException(status_code=500, detail="No depth frame received")
    return np.asarray(depth_frame.get_data(), dtype=np.uint16)


def _get_mock_depth(camera_id: str) -> np.ndarray:
    """Return a synthetic depth frame for testing."""
    rng = np.random.default_rng(hash(camera_id) % (2**31))
    # 480x640 gradient + noise, uint16 millimetres
    base = np.tile(np.linspace(500, 4000, 640, dtype=np.float32), (480, 1))
    noise = rng.normal(0, 50, (480, 640)).astype(np.float32)
    return (base + noise).clip(0, 65535).astype(np.uint16)


def get_depth_frame(camera_id: str) -> np.ndarray:
    if HAVE_REALSENSE:
        return _get_real_depth(camera_id)
    return _get_mock_depth(camera_id)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # cleanup pipelines
    for pipe in _pipelines.values():
        try:
            pipe.stop()
        except Exception:
            pass
    _pipelines.clear()


app = FastAPI(title="Raw Depth Frame Access", version="1.0.0", lifespan=lifespan)
_start = time.time()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "raw-depth-sdk",
        "realsense_available": HAVE_REALSENSE,
        "uptime_s": round(time.time() - _start, 1),
    }


@app.get("/cameras/{camera_id}/depth")
def depth(
    camera_id: str,
    fmt: str = Query("uint16", pattern="^(uint16|float32)$"),
):
    """Return a raw depth frame as a base64-encoded numpy array.

    Query params:
        fmt: "uint16" (millimetres) or "float32" (metres)
    """
    frame = get_depth_frame(camera_id)  # always uint16 mm

    if fmt == "float32":
        frame = frame.astype(np.float32) / 1000.0

    # Serialise via numpy .npy format into memory, then base64
    buf = io.BytesIO()
    np.save(buf, frame)
    encoded = base64.b64encode(buf.getvalue()).decode()

    return JSONResponse(
        {
            "camera_id": camera_id,
            "shape": list(frame.shape),
            "dtype": str(frame.dtype),
            "data": encoded,
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8005)
