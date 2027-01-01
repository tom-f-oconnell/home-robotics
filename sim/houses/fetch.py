"""Download whole furnished houses and single realistic objects for MuJoCo, from MolmoSpaces
(Allen Institute for AI, https://github.com/allenai/molmospaces, data at huggingface.co/datasets/allenai/molmospaces).

    python sim/houses/fetch.py            # 1000 houses, AI2-THOR's objects, and the objects in catalogue.py: 2 GB down, 5 GB on disk

Files go to $HOMEBOT_HOUSES (default ~/.cache/home-robotics/molmospaces) and are never committed: the houses and AI2-THOR's
objects are under Ai2's terms, the single Objaverse objects each under their maker's Creative Commons licence.
"""

from __future__ import annotations

import io
import os
import sys
import tarfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain downloads: one host fewer to allow
ROOT = Path(os.environ.get("HOMEBOT_HOUSES", Path.home() / ".cache/home-robotics/molmospaces"))
REPO = "allenai/molmospaces"
BULK = {"scenes/procthor-10k-val": "20251217", "objects/thor": "20251117"}
SINGLE = "mujoco/objects/objaverse/20260131"


def _unpack(blob: bytes, out: Path):
    import zstandard

    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as r, tarfile.open(fileobj=r, mode="r|") as t:
        t.extractall(out, filter="data")


def bulk():
    from huggingface_hub import hf_hub_download

    for what, version in BULK.items():
        out = ROOT / what
        if (out / ".done").exists():
            continue
        p = hf_hub_download(REPO, f"mujoco/{what}/{version}/shards/00000.tar", repo_type="dataset")
        with tarfile.open(p) as t:
            for f in t:
                if f.isfile():
                    _unpack(t.extractfile(f).read(), out)
        (out / ".done").touch()
        print(what, "done", flush=True)


def objects(uids):
    """Single objects, each cut out of a 2 GB file by its place in it."""
    import pyarrow.parquet as pq
    import requests
    from huggingface_hub import hf_hub_download

    out = ROOT / "objects/objaverse"
    todo = [u for u in uids if not (out / u / f"{u}.xml").exists()]
    if not todo:
        return
    rows = {r["path"].split("_")[-1].split(".")[0]: r for r in
            pq.read_table(hf_hub_download(REPO, f"{SINGLE}/pkgs-00000-of-00001.parquet", repo_type="dataset")).to_pylist()}
    for u in todo:
        r = rows[u]
        url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{SINGLE}/shards/{r['shard_id']:05d}.tar"
        g = requests.get(url, headers={"Range": f"bytes={r['offset']}-{r['offset'] + r['size'] - 1}"}, timeout=60)
        g.raise_for_status()
        if len(g.content) != r["size"]:
            raise OSError(f"{u}: got {len(g.content)} bytes, not {r['size']}")
        _unpack(g.content, out)
        print("object", u, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from catalogue import uids

    bulk()
    objects(uids())
