"""Find dishes in a colour image: an open-vocabulary detector (OWLv2) for boxes and names,
then SlimSAM for the outline inside each box. Both are pretrained on real photos and
published on Hugging Face (Apache 2.0). They run through onnxruntime, so there is no
PyTorch to install, and the same files run on a CPU, an NVIDIA GPU or a Jetson.

Nothing here knows about the simulator: input is an image, output is names and masks.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from compute import job, wire  # noqa: E402

OWL = "Xenova/owlv2-base-patch16-ensemble"
SAM = "Xenova/slimsam-77-uniform"
OWL_FILE = os.environ.get("HOMEBOT_OWL_FILE", "onnx/model.onnx")  # onnx/model_fp16.onnx for a GPU

# What to ask the detector for, per item type of sim/dish_unloading/items.py. Size decides
# between the types that share words (see locate.py).
PROMPTS = {
    "plate": ("a plate",),
    "bowl": ("a bowl",),
    "mug": ("a mug", "a coffee cup"),
    "glass": ("a drinking glass", "a glass cup"),
    "fork": ("a fork",),
    "table_knife": ("a table knife", "a butter knife"),
    "spoon": ("a spoon",),
    "chef_knife": ("a chef knife", "a kitchen knife"),
}


@dataclass
class Detection:
    label: str  # a key of PROMPTS
    score: float
    box: np.ndarray  # x0, y0, x1, y1 in pixels
    masks: list  # possible outlines, likeliest first (bool, image size)
    scores: dict  # best score of every label for this object


def _session(repo: str, file: str):
    # Plain downloads: the faster Xet protocol needs another host, which networks may block.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.enable_cpu_mem_arena = False  # else a CPU run keeps several GB
    so.intra_op_num_threads = int(os.environ.get("HOMEBOT_VISION_THREADS", 0))
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        ort.preload_dlls()  # CUDA and cuDNN from pip (onnxruntime-gpu[cuda,cudnn])
        cap = int(float(os.environ.get("HOMEBOT_VISION_GPU_GB", 5)) * 2**30)  # per model
        providers.insert(0, ("CUDAExecutionProvider", {"gpu_mem_limit": cap, "arena_extend_strategy": "kSameAsRequested"}))
    return ort.InferenceSession(hf_hub_download(repo, file), so, providers=providers)


@lru_cache
def _owl():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(hf_hub_download(OWL, "tokenizer.json"))
    tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers 1.0 split encoding off
    return _session(OWL, OWL_FILE), tok


@lru_cache
def _sam():
    return _session(SAM, "onnx/vision_encoder.onnx"), _session(SAM, "onnx/prompt_encoder_mask_decoder.onnx")


def _models():
    return (*_owl(), *_sam())


def forget_boxes():
    """Free the box detector's memory. boxes() loads it again."""
    _owl.cache_clear()


def _run(sess, feeds, release=False):
    """release: give GPU memory back afterwards (slower next time). The three models each keep
    what they needed at most otherwise, and the limit in _session is for each of them."""
    types = {i.name: i.type for i in sess.get_inputs()}
    feeds = {k: v.astype(np.float16) if types[k] == "tensor(float16)" else v for k, v in feeds.items() if k in types}
    opt = None
    if release and sess.get_providers()[0].startswith("CUDA"):
        import onnxruntime as ort

        opt = ort.RunOptions()
        opt.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
    t0 = time.perf_counter()
    out = sess.run(None, feeds, opt)
    wire.models[0] += time.perf_counter() - t0
    return dict(zip([o.name for o in sess.get_outputs()], out))


@job(lane="eyes")
def boxes(rgb: np.ndarray, prompts=PROMPTS):
    """Every OWLv2 box as (n, 4) pixels, and (n, labels) scores."""
    import cv2

    owl, tok = _owl()
    h, w = rgb.shape[:2]
    s = max(h, w)
    sq = np.full((s, s, 3), 0.5, np.float32)
    sq[:h, :w] = rgb.astype(np.float32) / 255
    x = cv2.resize(sq, (960, 960), interpolation=cv2.INTER_AREA if s > 960 else cv2.INTER_LINEAR)
    x = (x - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    texts = [t for ts in prompts.values() for t in ts]
    enc = [tok.encode(t).ids for t in texts]
    ids, att = np.zeros((len(texts), 16), np.int64), np.zeros((len(texts), 16), np.int64)
    for i, e in enumerate(enc):
        ids[i, :len(e)], att[i, :len(e)] = e, 1
    out = _run(owl, dict(input_ids=ids, attention_mask=att, pixel_values=x.transpose(2, 0, 1)[None].astype(np.float32)),
               release=True)
    p = 1 / (1 + np.exp(-out["logits"][0].astype(np.float64)))
    cols, k = [], 0
    for ts in prompts.values():
        cols.append(p[:, k:k + len(ts)].max(1))
        k += len(ts)
    c = out["pred_boxes"][0].astype(np.float64) * s
    b = np.c_[c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2]
    return np.clip(b, 0, [w, h, w, h]), np.stack(cols, 1)


@job(lane="eyes")
def masks_in_boxes(rgb: np.ndarray, bxs) -> list[list[np.ndarray]]:
    """SlimSAM's outlines of the object in each box, best first. It offers up to three per
    box (part, object, group); locate.py keeps the one a known dish fits. One picture, cut
    to the boxes, is encoded for all of them, which takes most of the time."""
    import cv2

    if not len(bxs):
        return []
    enc, dec = _sam()
    h, w = rgb.shape[:2]
    bxs = np.asarray(bxs, float)
    x0, y0 = np.maximum(bxs[:, :2].min(0) - 30, 0).astype(int)
    x1, y1 = np.minimum(bxs[:, 2:].max(0) + 30, [w, h]).astype(int)
    crop = rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    s = 1024 / max(ch, cw)
    im = cv2.resize(crop, (round(cw * s), round(ch * s)), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    im = (im - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    x = np.zeros((1, 3, 1024, 1024), np.float32)
    x[0, :, :im.shape[0], :im.shape[1]] = im.transpose(2, 0, 1)
    emb = _run(enc, dict(pixel_values=x), release=True)
    return [_decode(dec, emb, b, (x0, y0), s, (ch, cw), im.shape[:2], (h, w), release=i == len(bxs) - 1)
            for i, b in enumerate(bxs)]


@job(lane="eyes")
def segments(rgb: np.ndarray, region, step: int = 28) -> list[Detection]:
    """Everything SlimSAM can outline in `region` from a grid of points, without names. For
    when the detector finds nothing: slower to sort out, but it needs no idea what a thing is."""
    import cv2

    enc, dec = _sam()
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = np.clip(region, 0, [w, h, w, h]).astype(int)
    crop = rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    s = 1024 / max(ch, cw)
    im = cv2.resize(crop, (round(cw * s), round(ch * s)), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    im = (im - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    x = np.zeros((1, 3, 1024, 1024), np.float32)
    x[0, :, :im.shape[0], :im.shape[1]] = im.transpose(2, 0, 1)
    emb = _run(enc, dict(pixel_values=x), release=True)
    # a coarse grid everywhere, and a fine one where the picture differs from its surroundings
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    odd = cv2.absdiff(gray, cv2.medianBlur(gray, 41)) > 6
    coarse = [[u, v] for v in range(step // 2, ch, step) for u in range(step // 2, cw, step)]
    fine = [[u, v] for v in range(3, ch, step // 4) for u in range(3, cw, step // 4) if odd[v, u]]
    rng = np.random.default_rng(0)
    pick = lambda q, n: q if len(q) <= n else [q[i] for i in rng.choice(len(q), n, replace=False)]  # noqa: E731
    g = np.array(pick(coarse, 120) + pick(fine, 120), float)
    kept, small = [], []
    # 8 points at a time: 32 needed several blocks of 310 MB, too much for a 2 GB cap on a GPU
    parts = [g[i:i + 8] for i in range(0, len(g), 8)]
    for part in parts:
        r = _run(dec, dict(input_points=(part[None, :, None] * s).astype(np.float32),
                           input_labels=np.ones((1, len(part), 1), np.int64), **emb), release=part is parts[-1])
        on = r["pred_masks"][0][:, :, :int(np.ceil(im.shape[0] / 4)), :int(np.ceil(im.shape[1] / 4))]
        for q, low in zip(r["iou_scores"][0].ravel(), on.reshape(-1, *on.shape[2:])):
            m = low > 0
            a = m.sum()
            if q < 0.7 or not 25 < a < 0.2 * m.size:
                continue
            if any((m & k).sum() > 0.85 * (m | k).sum() for k in small):
                continue
            small.append(m)
            big = cv2.resize(cv2.resize(low.astype(np.float32), None, fx=4, fy=4)[:im.shape[0], :im.shape[1]], (cw, ch)) > 0
            full = np.zeros((h, w), bool)
            full[y0:y0 + ch, x0:x0 + cw] = big
            v, u = np.nonzero(full)
            if len(v) > 40:
                box = np.array([u.min(), v.min(), u.max(), v.max()], float)
                kept.append(Detection("?", 0.05, box, [full], {k: 0.1 for k in PROMPTS}))
    return kept


def _decode(dec, emb, b, corner, s, crop_size, enlarged, size, release=False):
    import cv2

    (x0, y0), (ch, cw), (h, w) = corner, crop_size, size
    # This export takes points only, so the box is given as its middle (on the object) and
    # points just outside its corners and sides (off it).
    c, e = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) / 2 + 6
    off = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)])
    pts = np.clip(np.r_[[c], c + off * e] - [x0, y0], 0, [cw - 1, ch - 1]) * s
    r = _run(dec, dict(input_points=pts[None, None].astype(np.float32),
                       input_labels=np.array([[[1] + [0] * 8]], np.int64), **emb), release=release)
    box = np.zeros((ch, cw), bool)
    g = 0.05 * max(b[2:] - b[:2]) + 2
    lo, hi = np.maximum(b[:2] - g - [x0, y0], 0).astype(int), (b[2:] + g - [x0, y0]).astype(int)
    box[lo[1]:hi[1], lo[0]:hi[0]] = True
    out = []
    for k, q in enumerate(r["iou_scores"][0, 0]):
        low = cv2.resize(r["pred_masks"][0, 0, k].astype(np.float32), (1024, 1024), interpolation=cv2.INTER_LINEAR)
        mk = cv2.resize(low[:enlarged[0], :enlarged[1]], (cw, ch), interpolation=cv2.INTER_LINEAR) > 0
        n, lab, st, _ = cv2.connectedComponentsWithStats((mk & box).astype(np.uint8))
        if n < 2:
            continue
        big = 1 + int(np.argmax(st[1:, 4]))
        # a mask that floods the counter around the object, or covers a scrap of it, is wrong
        fill = min(1.0, st[big, 2] * st[big, 3] / np.prod(b[2:] - b[:2]))
        full = np.zeros((h, w), bool)
        full[y0:y0 + ch, x0:x0 + cw] = lab == big
        out.append((float(q) * st[big, 4] / mk.sum() * fill, full))
    out.sort(key=lambda t: -t[0])
    return [mk for score, mk in out if score > 0.15]


def _iou(a, b):
    lt, rb = np.maximum(a[:2], b[:, :2]), np.minimum(a[2:], b[:, 2:])
    i = np.prod(np.clip(rb - lt, 0, None), 1)
    return i / (np.prod(a[2:] - a[:2]) + np.prod(b[:, 2:] - b[:, :2], 1) - i + 1e-9)


@job(lane="eyes")
def detect(rgb: np.ndarray, region=None, threshold: float = 0.10, nms: float = 0.5, tile: int | None = None,
           prompts=PROMPTS) -> list[Detection]:
    """Objects in the image, best first. `region` (x0, y0, x1, y1) limits the search, e.g. to
    the counter top. It is searched in overlapping tiles, enlarged: a fork is only a few
    pixels wide in the whole picture and the detector then misses it."""
    h, w = rgb.shape[:2]
    tile = tile or round(h * 2 / 3)
    x0, y0, x1, y1 = (0, 0, w, h) if region is None else np.clip(region, 0, [w, h, w, h]).astype(int)
    allb, allp = [], []
    for tx in _starts(x0, x1, tile):
        for ty in _starts(y0, y1, tile):
            tw, th = min(tile, x1 - tx), min(tile, y1 - ty)
            b, p = boxes(rgb[ty:ty + th, tx:tx + tw], prompts)
            # boxes cut off at a tile's edge are whole in the neighbouring tile
            cut = ((b[:, 0] < 3) & (tx > x0)) | ((b[:, 1] < 3) & (ty > y0)) | \
                  ((b[:, 2] > tw - 3) & (tx + tw < x1)) | ((b[:, 3] > th - 3) & (ty + th < y1))
            allb.append(b[~cut] + [tx, ty, tx, ty])
            allp.append(p[~cut])
    b, p = np.concatenate(allb), np.concatenate(allp)
    top = p.max(1)
    keep: list[int] = []
    for i in np.argsort(-top):
        if top[i] < threshold:
            break
        if not keep or _iou(b[i], b[keep]).max() < nms:
            keep.append(i)
    names = list(prompts)
    return [Detection(names[int(p[i].argmax())], float(top[i]), b[i], mk, dict(zip(names, p[i].round(3))))
            for i, mk in zip(keep, masks_in_boxes(rgb, b[keep]))]


def _starts(lo, hi, tile):
    if hi - lo <= tile:
        return [lo]
    n = int(np.ceil((hi - lo - tile) / (tile * 0.6))) + 1
    return [int(round(v)) for v in np.linspace(lo, hi - tile, n)]


def draw(rgb: np.ndarray, dets: list[Detection]) -> np.ndarray:
    import cv2

    im = rgb.copy()
    cols = [(230, 80, 60), (60, 160, 230), (240, 180, 40), (110, 200, 90), (190, 100, 220), (40, 200, 190)]
    for k, d in enumerate(dets):
        c = cols[k % len(cols)]
        on = d.masks[0] if d.masks else np.zeros(im.shape[:2], bool)
        im[on] = (0.55 * im[on] + 0.45 * np.array(c)).astype(np.uint8)
        x0, y0, x1, y1 = d.box.astype(int)
        cv2.rectangle(im, (x0, y0), (x1, y1), c, 2)
        cv2.putText(im, f"{d.label} {d.score:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    return im


if __name__ == "__main__":  # how fast it runs here, and on what
    import subprocess
    import time

    pic = (np.random.default_rng(0).random((720, 720, 3)) * 255).astype(np.uint8)
    boxes(pic), masks_in_boxes(pic, [[200, 200, 400, 400]])
    print("runs on", _models()[0].get_providers()[0])
    for name, f in (("find boxes in one tile", lambda: boxes(pic)),
                    ("outline 10 boxes", lambda: masks_in_boxes(pic, [[200, 200, 400, 400]] * 10))):
        t = time.time()
        for _ in range(5):
            f()
        print(f"{name}: {(time.time() - t) / 5:.3f} s")
    try:
        used = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout
        print("GPU memory:", [x for x in used.splitlines() if x.startswith(str(os.getpid()))])
    except FileNotFoundError:
        pass
