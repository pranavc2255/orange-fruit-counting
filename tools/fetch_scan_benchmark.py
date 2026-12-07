"""Fetch the eight orange evaluation scans or the ten field-counted apple trees."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import requests


DATAVERSE = "https://www.redape.dados.embrapa.br/api"
DOI = "doi:10.48432/OI7BFG"
CITRUS = ("V01", "V02", "V03", "V06", "V08", "V09", "V10", "V12")
APPLE_REPO = "Voxel51/AppleGrowthVision"
APPLE_REV = "7a37e5dcefe577762fda84c7f24363abb65daff4"
APPLE_URL = f"https://huggingface.co/datasets/{APPLE_REPO}/resolve/{APPLE_REV}"
APPLE_METADATA_SHA = "ec9bd5c2c78176257cedfd677de48f2a7ec833b1ca6a61bbe8db15dfcf99ef48"


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, expected, algorithm="sha256"):
    if path.exists() and digest(path, algorithm) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with temp.open("wb") as out:
            for block in response.iter_content(2**20):
                out.write(block)
    if digest(temp, algorithm) != expected:
        raise OSError(f"Checksum mismatch for {path}")
    temp.replace(path)


def apples(root):
    metadata = root / "samples.json"
    download(APPLE_URL + "/samples.json", metadata, APPLE_METADATA_SHA)
    rows = [s for s in json.loads(metadata.read_text())["samples"] if s.get("reference_apple_count") is not None]
    paths = [s["filepath"] for s in rows]
    api = f"https://huggingface.co/api/datasets/{APPLE_REPO}/paths-info/{APPLE_REV}"
    reply = requests.post(api, json={"paths": paths}, timeout=60)
    reply.raise_for_status()
    hashes = {x["path"]: x["lfs"]["oid"] for x in reply.json()}
    def image(s):
        name = f"row{s['row_index']}-tree{s['tree_index']}"
        path = root / "images" / name / Path(s["filepath"]).name
        download(APPLE_URL + "/" + s["filepath"], path, hashes[s["filepath"]])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(image, rows))


def oranges(root):
    root.mkdir(parents=True, exist_ok=True)
    reply = requests.get(f"{DATAVERSE}/datasets/:persistentId/versions/1.0", params={"persistentId": DOI}, timeout=60)
    reply.raise_for_status()
    files = {f["dataFile"]["filename"]: f["dataFile"] for f in reply.json()["data"]["files"]}
    for scene in CITRUS:
        item = files[scene + ".zip"]
        archive = root / item["filename"]
        download(f"{DATAVERSE}/access/datafile/{item['id']}", archive, item["checksum"]["value"],
                 item["checksum"]["type"].lower().replace("-", ""))
        with ZipFile(archive) as z:
            if not all((root / f).resolve().is_relative_to((root / scene).resolve()) for f in z.namelist()):
                raise ValueError(f"Invalid member path in {archive}")
            z.extractall(root)
        print(f"Verified {scene}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("moranget", "applegrowth"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (apples if args.dataset == "applegrowth" else oranges)(args.directory)
