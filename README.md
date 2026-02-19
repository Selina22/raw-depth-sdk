# Raw Depth Frame Access

Lightweight FastAPI service providing raw depth frames from RealSense cameras (or mock data). Returns depth as base64-encoded numpy arrays.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/cameras/{camera_id}/depth?fmt=uint16\|float32` | GET | Raw depth frame |

## Client SDK

```python
from client import Client
c = Client("http://localhost:8005")
depth = c.get_depth_frame("cam0")  # (480, 640) uint16 mm
```

## Deploy

Port **8005**. Runs as `tidybot-raw-depth-sdk.service`.
