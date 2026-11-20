"""Download the MediaPipe model files into models/. Run once after cloning: python download_models.py

Both files are Google's, under Apache-2.0. The URLs are pinned to the versions the code was tested with, and each
download is checked against its SHA-256 so a changed upstream file can't slip in unnoticed.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).parent / "models"
FILES = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "canonical_face_model.obj": (
        "https://raw.githubusercontent.com/google-ai-edge/mediapipe/v1.1.1/mediapipe/modules/face_geometry/data/canonical_face_model.obj",
        "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618",
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    MODELS.mkdir(exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = MODELS / name
        if path.exists() and sha256(path) == digest:
            print(f"ok       {name}")
            continue
        print(f"download {name}")
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if sha256(tmp) != digest:
            tmp.unlink()
            sys.exit(f"{name}: checksum mismatch, upstream file changed; not installed")
        tmp.replace(path)
    print(f"models are in {MODELS}")


if __name__ == "__main__":
    main()
