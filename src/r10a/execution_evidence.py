"""Typed local outcomes and immutable image identities, without model interpretation."""
import hashlib
from pathlib import Path

from PIL import Image


class ExecutionIssue(ValueError):
    def __init__(self, message, code='unresolved', *, details=None):
        super().__init__(message)
        self.code = code
        self.details = details


def pixels(image):
    rgb = image.convert('RGB')
    return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()


def asset(path):
    if not path:
        return None
    source = Path(path)
    with Image.open(source) as image:
        content = pixels(image)
    return {'image_path':str(source), 'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'pixels_sha256':content}


def check_asset(value):
    if not isinstance(value, dict):
        return False
    try:
        return asset(value['image_path']) == value
    except (OSError, ValueError, KeyError):
        return False
