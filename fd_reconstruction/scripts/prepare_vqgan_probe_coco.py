"""Recreate the fixed COCO val2014 subset for the local VQGAN pilot."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from urllib.request import urlopen

from PIL import Image


ROOT = Path("cache/probe/coco2014")
OUTPUT = ROOT / "sample64_seed217"
ANNOTATIONS = "https://raw.githubusercontent.com/tylin/coco-caption/master/annotations/captions_val2014.json"
ANNOTATION_SHA = "ee4c7a657443714cc448e12e6193c4d4616de8ad2382a07b8f702ee5e3c46d2b"
IMAGE_LIST_SHA = "41ffd66b3f52a4e1ce22038c91e805261af9bdc07008681a2727754cc3153ab7"


def read_or_fetch(path, url):
    if path.is_file():
        return path.read_bytes()
    with urlopen(url, timeout=60) as response:
        return response.read()


def load_sample(item):
    name = item["file_name"]
    url = f"https://s3.amazonaws.com/images.cocodataset.org/val2014/{name}"
    path = OUTPUT / name
    data = read_or_fetch(path, url)
    with Image.open(BytesIO(data)) as image:
        if image.size != (item["width"], item["height"]):
            raise ValueError(f"Unexpected dimensions for {name}")
        image.load()
    return path, data, dict(file=name, id=item["id"], url=url, sha256=sha256(data).hexdigest())


def main():
    meta = ROOT / "captions_val2014.json"
    data = read_or_fetch(meta, ANNOTATIONS)
    if sha256(data).hexdigest() != ANNOTATION_SHA:
        raise ValueError("Unexpected COCO annotation file")
    images = sorted(json.loads(data)["images"], key=lambda entry: entry["id"])
    chosen = random.Random(217).sample(images, 64)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(load_sample, chosen))
    items = [row for _, _, row in records]
    if sha256("".join(i["sha256"] for i in items).encode()).hexdigest() != IMAGE_LIST_SHA:
        raise ValueError("Image bytes or order differ from the original pilot")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not meta.exists():
        meta.write_bytes(data)
    for path, content, _ in records:
        if not path.exists():
            path.write_bytes(content)
    manifest = OUTPUT / "samples.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != items:
            raise ValueError("Existing sample manifest differs from pilot")
    else:
        manifest.write_text(json.dumps(items, indent=2) + "\n")
    print(f"Verified {len(items)} images in {OUTPUT}")


if __name__ == "__main__":
    main()
