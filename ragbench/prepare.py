"""Download only the pinned benchmark inputs and weights. No secret or account needed."""

from pathlib import Path
from hashlib import sha256
from urllib.request import Request, urlopen
import json, sys


def download(item):
    path = Path(item["path"])
    check = lambda b: sha256(b).hexdigest() == item["sha256"]
    if path.exists():
        if check(path.read_bytes()):
            return
        raise RuntimeError(
            f"Different local file at {path}. Move it aside before downloading."
        )
    path.parent.mkdir(exist_ok=True)
    for rev in (item["rev"], "main"):
        url = (
            "https://huggingface.co/"
            + item["repo"]
            + "/resolve/"
            + rev
            + "/"
            + item["file"]
        )
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "AHP-RAGBench/1"}), timeout=150
            ) as response:
                data = response.read()
            if check(data):
                path.write_bytes(data)
                print(path, len(data))
                return
        except OSError as e:
            print(type(e).__name__, path)
    raise RuntimeError(f"No verified copy of {path}")


if __name__ == "__main__":
    for item in json.loads(Path("inputs.json").read_text()):
        if "--potion-only" in sys.argv and item["path"].startswith("model/"):
            continue
        download(item)
