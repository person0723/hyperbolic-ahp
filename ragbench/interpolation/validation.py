"""Prepare the validation split, reusing the encoders from the parent folder."""

from pathlib import Path
import os, sys, json

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from prepare import download
from encode import main as encode
from static_encode import main as static_encode

if __name__ == "__main__":
    folder = Path("validation")
    folder.mkdir(exist_ok=True)
    for item in json.loads((here / "validation.json").read_text()):
        download(item)
    for p in json.loads(Path("inputs.json").read_text()):
        if p["path"].startswith("raw/"):
            continue
        if "--potion-only" in sys.argv and p["path"].startswith("model/"):
            continue
        dest = folder / p["path"]
        dest.parent.mkdir(exist_ok=True)
        src = Path(p["path"])
        if not dest.exists():
            import shutil

            shutil.copyfile(src, dest)
        download(dict(p, path=str(dest)))
    os.chdir(folder)
    static_encode()
    if "--potion-only" not in sys.argv:
        encode()
