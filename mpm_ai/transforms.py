"""Immich RGB path restricted to upright backend previews 2026-12-30. See NOTICE.md."""

from io import BytesIO

from PIL import Image

from .errors import Failure

MAX_PIXELS = 16_777_216
MAX_EDGE = 8192


def decode_pil(image_bytes: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(image_bytes), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_PIXELS or max(image.size) > MAX_EDGE:
                raise Failure(413, "image_too_large")
            if getattr(image, "is_animated", False):
                raise Failure(400, "invalid_image")
            image.load()
            rgb = image.convert("RGB")
            rgb.info.clear()
            return rgb
    except Image.DecompressionBombError:
        raise Failure(413, "image_too_large") from None
    except (OSError, ValueError, SyntaxError, OverflowError):
        raise Failure(400, "invalid_image") from None
