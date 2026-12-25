"""Download the reference PDFs and COCO128 to a separate data directory."""
import argparse
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path


def download(url, dest):
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".part")
    print(url, flush=True)
    with urllib.request.urlopen(url, timeout=180) as response, temp.open("wb") as f:
        shutil.copyfileobj(response, f)
    if dest.suffix == ".pdf":
        with temp.open("rb") as f:
            if not f.read(5) == b"%PDF-":
                raise ValueError(f"Unexpected response for {url}")
    temp.replace(dest)


def prepare(root):
    ids = Path(__file__).with_name("arxiv_ids.txt").read_text().split()
    for paper in ids:
        path = root / "papers" / f"{paper}.pdf"
        if not path.exists():
            download(f"https://arxiv.org/pdf/{paper}", path)
            time.sleep(3)
    archive = root / "coco128.zip"
    download("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip", archive)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith("coco128/"):
                continue
            dst = root / info.filename
            if not dst.resolve().is_relative_to((root / "coco128").resolve()):
                raise ValueError(info.filename)
            if not dst.exists():
                z.extract(info, root)
    print("PDFs:", len(list((root / "papers").glob("*.pdf"))))
    print("Images:", len(list((root / "coco128/images/train2017").glob("*.jpg"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    prepare(parser.parse_args().data)
