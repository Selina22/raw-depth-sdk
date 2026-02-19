"""Raw Depth Frame Access Client SDK

No external dependencies — uses only urllib, json, base64 from the stdlib.
Numpy is required only for deserialising the returned depth array.
"""

import base64
import io
import json
import urllib.request
import urllib.error
from typing import Optional


class Client:
    """Client for the Raw Depth Frame Access service.

    Example:
        >>> client = Client("http://localhost:8005")
        >>> client.health()
        True
        >>> frame = client.get_depth_frame("camera0")
        >>> frame.shape
        (480, 640)
        >>> frame.dtype
        dtype('uint16')
    """

    def __init__(self, host: str = "http://localhost:8005"):
        self.host = host.rstrip("/")

    def health(self) -> bool:
        """Check if the service is reachable.

        Returns:
            True if the service responds on /health, False otherwise.
        """
        try:
            req = urllib.request.Request(f"{self.host}/health")
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def get_depth_frame(
        self,
        camera_id: str,
        fmt: str = "uint16",
    ):
        """Fetch a raw depth frame from a camera.

        Args:
            camera_id: Identifier of the camera (e.g. serial number or alias).
            fmt: ``"uint16"`` for millimetres or ``"float32"`` for metres.

        Returns:
            numpy.ndarray of shape (H, W) with the requested dtype.

        Raises:
            urllib.error.HTTPError: on server-side errors.
            ImportError: if numpy is not installed.

        Example:
            >>> client = Client("http://server:8005")
            >>> depth = client.get_depth_frame("cam0", fmt="float32")
            >>> depth.dtype
            dtype('float32')
        """
        import numpy as np  # deferred so module loads without numpy

        url = f"{self.host}/cameras/{camera_id}/depth?fmt={fmt}"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read())

        raw = base64.b64decode(body["data"])
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        return arr
