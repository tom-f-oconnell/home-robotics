"""Train the small network that finds a garment's six points from its outline.

    python sim/laundry_folding/train_points.py fetch             # the garments, 1.6 GB
    python sim/laundry_folding/train_points.py bake --n 400      # outlines, about 5 minutes on 4 cores
    python sim/laundry_folding/train_points.py train --minutes 40
    python sim/laundry_folding/train_points.py test              # on garments it never saw

Needs PyTorch (only here; the robot uses robot/vision/garment_points.onnx through onnxruntime).
It learns from FoldNet's garments alone (garment_shapes.py), so all of LeHome's are a test.
The outline is seen from straight above, at any angle, scaled to fill the picture, and spoiled
the way a camera spoils it: ragged edges, holes, an arm in the way, a part out of view.
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "robot" / "vision")]
import foldnet  # noqa: E402
import garment_shapes as S  # noqa: E402
from garment import SIDE, fit_picture  # noqa: E402

CACHE = foldnet.CACHE.parent / "garment_outlines"
OUT = HERE.parents[1] / "robot" / "vision" / "garment_points.onnx"
HELD_BACK = 40  # garments of each category, the last ones, never trained on
GROUPS = {"top_long": 0, "top_short": 0, "pant_long": 6, "pant_short": 6}  # first of the network's 12 outputs


def fetch(n):
    from concurrent.futures import ThreadPoolExecutor

    def one(a):
        for wait in (5, 15, 30, 60, 0):
            try:
                return [foldnet._fetch(f"{a[0]}/{a[1]}/{f}") for f in ("mesh_info.json", "mesh.obj")]
            except OSError as e:  # the server sometimes asks to slow down
                err = e
                time.sleep(wait)
        raise err

    with ThreadPoolExecutor(8) as ex:
        print(len(list(ex.map(one, [(c, i) for i in range(n) for c in foldnet.CATEGORIES]))), "garments")


def _bake(job):
    cat, i, variants = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng([foldnet.CATEGORIES.index(cat), i])
    s = S.foldnet_shape(cat, i)
    stages = S.STAGES["top" if s.kind.startswith("top") else s.kind]
    ims, pts, ok = [], [], []
    for n in range(variants):
        t = S.folded(S.vary(s, rng), stages[n % len(stages)], rng)
        m, p = t.mask()
        ims.append(np.packbits(m > 0)), pts.append(p), ok.append(t.ok)
    return ims, pts, ok, [GROUPS[s.kind]] * variants, [i] * variants


def bake(n, variants):
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(c, i, variants) for i in range(n) for c in foldnet.CATEGORIES]
    with Pool(4) as p:
        r = p.map(_bake, jobs, chunksize=4)
    ims, pts, ok, group, index = (sum((list(x[k]) for x in r), []) for k in range(5))
    np.savez(CACHE / "outlines.npz", ims=np.array(ims), pts=np.array(pts, np.float32), ok=np.array(ok),
             group=np.array(group), held=np.array(index) >= n - HELD_BACK)
    print(len(ims), "outlines")


def spoil(m, rng):
    """What a camera and an outline finder do to a clean outline."""
    h = m.shape[0]
    if rng.random() < 0.7:  # ragged or rounded edge
        px = int(rng.integers(3, 14))
        n = cv2.resize(rng.standard_normal((h // px + 2,) * 2).astype(np.float32), (h, h), interpolation=cv2.INTER_CUBIC)
        b = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.8, 3))
        m = ((b + rng.uniform(0, 45) * n) > 127 + rng.uniform(-60, 60)).astype(np.uint8) * 255
    if rng.random() < 0.25:  # something in front: an arm comes in from the side
        a, e = rng.uniform(0, h, 2), rng.uniform(0, 2 * np.pi)
        cv2.line(m, tuple(int(x) for x in a), tuple(int(x) for x in a + 2 * h * np.array([np.cos(e), np.sin(e)])), 0, int(rng.integers(4, 26)))
    for _ in range(rng.poisson(0.5)):  # specks and holes
        c = tuple(int(x) for x in rng.uniform(0, h, 2))
        cv2.circle(m, c, int(rng.integers(2, 9)), int(rng.integers(2)) * 255, -1)
    if rng.random() < 0.1:  # out of view beyond a line
        e = rng.uniform(0, 2 * np.pi)
        v, u = np.mgrid[:h, :h] - h / 2
        m[(u * np.cos(e) + v * np.sin(e)) > rng.uniform(0.25, 0.45) * h] = 0
    return m


def table_edges(m, p, rng):
    """A garment wider than the table: what lies beyond its long edges hangs down and isn't seen. Cuts the
    outline `m` along two lines about parallel to the garment, further out than its hem or waist is wide.
    Returns which points are still on the table."""
    a, b = 0.5 * (p[0] + p[1]), 0.5 * (p[4] + p[5])
    e = np.arctan2(*(b - a)[::-1]) + rng.normal(0, 0.06)
    n = np.array([-np.sin(e), np.cos(e)])
    d = (p - b) @ n
    half = max(np.ptp(d[4:]), np.ptp(d[:2])) / 2 * rng.uniform(1.0, 1.7)
    mid = 0.5 * (d[4] + d[5]) + rng.normal(0, 0.08) * half
    v, u = np.mgrid[: m.shape[0], : m.shape[1]]
    off = np.abs((u - b[0]) * n[0] + (v - b[1]) * n[1] - mid) > half
    m[off] = 0
    return np.abs(d - mid) < half + 4


def sample(D, i, rng, clean=False):
    m = np.unpackbits(D["ims"][i]).reshape(256, 256) * 255
    e, k = rng.uniform(0, 360), rng.uniform(0.62, 0.7) * rng.choice([0.7, 1, 1])
    A = cv2.getRotationMatrix2D((127.5, 127.5), e, k)
    m = cv2.warpAffine(m, A, (256, 256))
    p = D["pts"][i] @ A[:, :2].T + A[:, 2]
    ok = D["ok"][i].copy()
    if not clean and rng.random() < 0.35:
        t = m.copy()
        on = table_edges(t, p, rng)
        if (t > 0).sum() > 0.4 * (m > 0).sum():
            m, ok = t, ok & on
    if not clean:
        t = spoil(m.copy(), rng)
        if t.any():
            m = t
    m, B = fit_picture(m)
    return m, p @ B[:, :2].T + B[:, 2], ok


def net():
    import torch
    from torch import nn

    def block(a, b, stride=1, groups=1):
        return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                             nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class Net(nn.Module):
        """A small U-Net: 160 px outline in, 12 heat maps of 80 px out (6 points of tops, 6 of trousers)."""

        def __init__(self, c=(16, 24, 48, 80, 128, 160)):
            super().__init__()
            self.down = nn.ModuleList(block(a, b, 2) for a, b in zip((1,) + c, c))
            self.up = nn.ModuleList(block(c[i + 1] + c[i], c[i]) for i in range(len(c) - 1))
            self.head = nn.Conv2d(c[0], 12, 1)

        def forward(self, x):
            s = []
            for d in self.down:
                x = d(x)
                s.append(x)
            for i in reversed(range(len(self.up))):
                x = nn.functional.interpolate(x, size=s[i].shape[-2:], mode="nearest")
                x = self.up[i](torch.cat([x, s[i]], 1))
            return self.head(x)

    return Net()


def _batches(q, D, idx, seed, n):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    while True:
        j = rng.choice(idx, n)
        ims, pts, ok = zip(*(sample(D, i, rng) for i in j))
        q.put((np.array(ims), np.array(pts, np.float32), np.array(ok), D["group"][j]))


def loss_of(out, pts, ok, group):
    """Cross-entropy of each heat map (softmax over the picture) against a narrow blob at the point."""
    import torch

    b, _, h, w = out.shape
    pick = group[:, None] + torch.arange(6, device=out.device)
    out = out.gather(1, pick[:, :, None, None].expand(-1, -1, h, w))
    lp = out.flatten(2).log_softmax(-1).view(b, 6, h, w)
    q = (pts + 0.5) / 2 - 0.5
    g = torch.arange(h, dtype=torch.float32, device=out.device)
    t = torch.exp(-((g[None, None] - q[..., 1:]) ** 2) / 2)[..., None] * torch.exp(-((g[None, None] - q[..., :1]) ** 2) / 2)[:, :, None]
    ok = ok & (q > 0).all(-1) & (q < h - 1).all(-1)
    t = t / t.sum((-1, -2), keepdim=True).clamp(min=1e-6)
    return -((t * lp).sum((-1, -2)) * ok).sum() / ok.sum()


def train(minutes, batch=64, resume=False, device="cpu", workers=1):
    import torch
    import torch.multiprocessing as mp

    D = dict(np.load(CACHE / "outlines.npz"))
    idx = np.flatnonzero(~D["held"])
    ctx = mp.get_context("fork")
    q = ctx.Queue(4 * workers)
    ws = [ctx.Process(target=_batches, args=(q, D, idx, s + (100 if resume else 0), batch), daemon=True) for s in range(workers)]
    for w in ws:
        w.start()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = net().to(device)
    if resume:
        model.load_state_dict(torch.load(CACHE / "points.pt", map_location=device))
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M weights,", len(idx), "outlines", flush=True)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    t0, n, mean = time.time(), 0, 0.0
    while (part := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups:
            g["lr"] = 3e-3 * min(1, (n + 1) / 200) * (0.5 + 0.5 * np.cos(np.pi * part)) + 1e-5
        im, p, ok, grp = q.get()
        im, p, ok, grp = (torch.from_numpy(a).to(device) for a in (im, p, ok, grp))
        L = loss_of(model(im[:, None].float() / 255), p, ok, grp)
        opt.zero_grad()
        L.backward()
        opt.step()
        n += 1
        mean = 0.98 * mean + 0.02 * L.item() if n > 1 else L.item()
        if n % 200 == 0:
            print(f"{(time.time() - t0) / 60:.1f} min, {n} steps, loss {mean:.3f}", flush=True)
            torch.save(model.state_dict(), CACHE / "points.pt")
    for w in ws:
        w.terminate()
    model = model.cpu().eval()
    torch.save(model.state_dict(), CACHE / "points.pt")
    torch.onnx.export(model, torch.zeros(1, 1, SIDE, SIDE), str(OUT), input_names=["outline"], output_names=["maps"],
                      dynamic_axes={"outline": {0: "n"}, "maps": {0: "n"}}, opset_version=17, dynamo=False)
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


def test(n=600):
    """Held-back FoldNet garments, spoiled as in training. Errors as a share of the outline's longer side."""
    import garment

    D = dict(np.load(CACHE / "outlines.npz"))
    rng = np.random.default_rng(1)
    err = {0: [], 6: []}
    for i in rng.choice(np.flatnonzero(D["held"]), n):
        m = np.unpackbits(D["ims"][i]).reshape(256, 256) * 255
        A = cv2.getRotationMatrix2D((127.5, 127.5), rng.uniform(0, 360), 0.68)
        m = spoil(cv2.warpAffine(m, A, (256, 256)), rng)
        if not m.any():
            continue
        p, _ = garment.points_in(m, D["group"][i] == 6)
        e = np.linalg.norm(p - (D["pts"][i] @ A[:, :2].T + A[:, 2]), axis=1) / (0.68 * 244)
        err[int(D["group"][i])].append(np.where(D["ok"][i], e, np.nan))
    for g, name in ((0, "tops"), (6, "trousers")):
        e = np.array(err[g]) * 100
        print(f"{name:9s} {len(e)} outlines, % of the longer side, p0..p5: median {np.nanmedian(e, 0).round(1)}, "
              f"90th percentile {np.nanpercentile(e, 90, axis=0).round(1)}, over 5%: {np.nanmean(np.where(np.isnan(e), np.nan, e > 5), 0).round(3)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fetch", "bake", "train", "test"))
    ap.add_argument("--n", type=int, default=400, help="garments of each FoldNet category")
    ap.add_argument("--variants", type=int, default=24, help="outlines per garment")
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--device", default="cpu", help="cuda:0 to train on a GPU")
    ap.add_argument("--workers", type=int, default=1, help="processes that spoil outlines")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.what == "fetch":
        fetch(a.n)
    elif a.what == "bake":
        bake(a.n, a.variants)
    elif a.what == "train":
        train(a.minutes, a.batch, a.resume, a.device, a.workers)
    else:
        test()


if __name__ == "__main__":
    main()
