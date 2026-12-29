"""Fold a FoldNet garment with simulated cloth: fold_garment.py's episode, other garment.

    python sim/laundry_folding/fold_foldnet.py --category tshirt_sp --index 0 --robot tall_stock_gripper --device cuda:0
    python sim/laundry_folding/fold_foldnet.py --index 0 --tops ours       # with our short-top routine instead

Same recording, trace, scores and checks as fold_garment.py (which it calls), in --out.
--tops foldnet (the default) folds tops the way paper_fold.fold_top_foldnet does.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold_garment as fg  # noqa: E402
import foldnet  # noqa: E402
import garments as G  # noqa: E402
import paper_fold  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", choices=foldnet.CATEGORIES, default="tshirt_sp")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--lehome", default=None, help="a LeHome garment of --kind instead, as garments.load(rel=...) wants it")
    ap.add_argument("--kind", choices=list(G.GARMENTS), default="top_short", help="with --lehome")
    ap.add_argument("--fine", action="store_true", help="four times the triangles (3.5 mm apart)")
    ap.add_argument("--tops", choices=("foldnet", "ours"), default="foldnet")
    ap.add_argument("--robot", default="tall_stock_gripper")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--drop-clear", type=float, default=fg.DROP_CLEAR)
    ap.add_argument("--sleeve-inset", type=float, default=paper_fold.SLEEVE_INSET, help="m, for --tops foldnet")
    ap.add_argument("--sleeve-past", type=float, default=paper_fold.SLEEVE_PAST, help="m, for --tops foldnet")
    ap.add_argument("--sleeve-drag", type=float, default=paper_fold.SLEEVE_DRAG, help="m, for --tops foldnet")
    ap.add_argument("--out", type=Path, default=Path("fold_runs/foldnet"))
    a = ap.parse_args()
    fg.au.use_robot(a.robot)
    paper_fold.SLEEVE_DRAG = a.sleeve_drag
    paper_fold.SLEEVE_INSET, paper_fold.SLEEVE_PAST = a.sleeve_inset, a.sleeve_past
    g = G.load(a.kind, rel=a.lehome) if a.lehome else foldnet.load(a.category, a.index, fine=a.fine)
    G.load = lambda *args, **kw: g
    if a.tops == "foldnet" and g.kind.startswith("top"):
        fg.CENTRE[g.kind], fg.BASE_YAW[g.kind] = fg.CENTRE["top_long"], fg.BASE_YAW["top_long"]
        fg.Episode.fold = paper_fold.fold_top_foldnet
    row = fg.run(g.kind, a.seed, a.device, None, 10, a.out / f"{g.name}_{a.robot}_{a.tops}", stop_after=a.stop_after,
                 drop_clear=a.drop_clear)
    print({k: row[k] for k in ("asset", "success", "rule_pass", "details", "error")})


if __name__ == "__main__":
    main()
