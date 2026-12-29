# Laundry folding

Two routes, compared on the same tasks:

| Route | Robot | Cloth | GPU | Status |
| --- | --- | --- | --- | --- |
| `fold_newton.py` | AhaRobot | Newton VBD (self-contact) | any CUDA card, or CPU for small tests | towel fold works (958 MiB on a 3090); LeHome's 4 garment types + its pass/fail rules in `fold_garment.py` |
| `lehome/` | LeHome's two SO-101 arms | Isaac Sim PhysX particle cloth (on CPU) | RTX, 3090 first | setup + GPU-memory benchmark, not run yet |

## Newton route

```bash
python -m venv .venv-newton && . .venv-newton/bin/activate
pip install "newton[examples]" mujoco pillow
python sim/laundry_folding/fold_newton.py --garment towel --device cuda:0 --out towel.npz
MUJOCO_GL=egl python sim/laundry_folding/render_npz.py towel.npz --mp4 towel.mp4
```

The robot is driven kinematically along joint trajectories planned with MuJoCo IK
(`robot/aharobot/aharobot_utils.py`); the cloth is VBD, coupled the same way as Newton's own
`cloth_franka` example. On a 4-core cloud CPU a 40x26 cm towel (2 cm cells) runs at about
0.15 s per 1/60 s frame, i.e. a 13 s fold in ~2 minutes.

Measured on Tom's RTX 3090 (2026-12-28, `tools/gpu_mem_run.sh`, `--device cuda:0`): the
towel fold peaked at **958 MiB** of GPU memory for its own process, with another person's
job steady at 6.6 GB on the same card; 231 s wall time on that first run, most of it
compiling kernels. A second run reported 6.4 GB, but that is probably a job someone else
started during the run being counted as ours; the logger now counts only the benchmark's
own process tree. So the towel fits easily on a 3060 (12 GB) or a 2070 (8 GB).

`fold_newton.py` prints a **fold score**: the fraction of the towel's near 4 cm strip that
ends up lifted off the table within 6 cm of the far edge. It also prints two flatness
numbers, because the fold score can't see a bunched towel: the share of its flat table
area it still covers (a neat half-fold is 0.50), and the height that 95% of the cloth lies
under (two flat layers are about 2.4 cm).

Towel results on CPU (15 s of sim):

| Version | Fold score | Covers | 95% under |
| --- | --- | --- | --- |
| first version (the one in Tom's 3090 video) | 0.57 | | |
| straight-line moves, wrist free | 0.81 | 0.50 | 5.5 cm |
| straight-line moves, fingers held along the edge, open wide, lift straight up | 0.64 | 0.43 | 3.2 cm |
| same, but let go 3.5 cm up, just above the two layers (current) | 0.36 | 0.51 | 2.8 cm |

The current version is flattest, but its fold score is lower: the edge settles back off
the top layer as it drops. The fold score is strict about height (the strip has to be at
least 1.2 cm off the table).

The bunching in Tom's video came from two things. The IK only asked for "pointing down", so
the wrist turned freely between waypoints and twisted the cloth it held. Its fingers ended
up opening across the fold, and the far finger hooked the folded layer and pulled it up as
the hand left. Holding the fingers along the edge and lifting straight up after opening
fixed most of it. Fingers held across the edge were worse: on the way down they shoved
the towel 3 cm. Moves are now straight lines for the fingertips (IK on waypoints every 3
frames), since plain joint interpolation swings these SCARA-style arms along arcs. Other things that mattered: start the grippers above the table (the
home pose is below table height and drags the cloth), close to an ~8 mm fingertip gap
rather than zero (the cloth's 0.8 cm contact radius pushes it out of a full pinch), and
release a few cm short of the far edge.

The shirt option only drops Newton's `unisex_shirt` onto the table; the real garments are
in `fold_garment.py` below.

## LeHome's garments and pass/fail rules (`fold_garment.py`)

This is our own version of the comparison LeHome's benchmark gives. Garment meshes come
from LeHome's asset set ([lehome/asset_challenge](https://huggingface.co/datasets/lehome/asset_challenge),
Apache-2.0). They are downloaded on first use to `~/.cache/lehome_garments`, not stored in
this repo; set `HF_TOKEN` if Hugging Face rate-limits you. One of each type for now:
long top, short top, long trousers, short trousers (`garments.py`, `GARMENTS`).

Scoring (`garments.check`) is our own code following LeHome's rule
(`success_checker_chanllege.py`): six key-point vertices per garment, and pass means
every distance rule holds, e.g. for a top, sleeve ends close together, hem corners on the
shoulders, the folded shape still wide and tall enough. Thresholds are LeHome's, scaled
the same way. Each episode drops the garment at a random offset (±3 cm) and angle (±10°)
from its seed, lets it settle, then runs a scripted two-arm fold planned from where the
key points actually are at each step (known state, like a scripted expert; no camera).

```bash
# one episode on CPU with the garment simplified to ~1500 vertices
python sim/laundry_folding/fold_garment.py --garment top_short --seed 0 --device cpu --vertices 1500
# ten seeds on a GPU at LeHome's full resolution (10-15k vertices), memory logged
tools/gpu_mem_run.sh newton_top_short -- python sim/laundry_folding/fold_garment.py --garment top_short --seeds 0-9 --device cuda:0
MUJOCO_GL=egl python sim/laundry_folding/render_npz.py fold_runs/top_short_0.npz --mp4 top_short_0.mp4
```

**Reach limits garment layout.** At table height (0.75 m), AhaRobot's arms reach
forward only to about x = 0.55-0.6 m from the base, and less on the far side of the body.
For example, the right arm reaches (0.40, +0.20) but misses (0.45, +0.20) by 6 cm. The
table starts at x = 0.22 m. So tops are laid out collar-away, centred at x = 0.44.
LeHome's 38 cm long trousers don't fit front to back, so they lie sideways with the waist
on the left, and the right arm carries one cuff at a time. This bears on the hardware
choice: a real towel or adult shirt is 2 to 3 times the size of these doll-sized garments,
and folding one would need the robot to shift sideways between folds, or longer arms.

Results go to `fold_runs/fold_results.csv`: pass/fail, each rule's distance, the two
flatness numbers, worst IK error, and sim and wall time.

**Neatness (ours, beside LeHome's pass):** LeHome's rule only checks distances between six
points, so a crumpled bundle can pass, as Tom's first short-top pass looked. Each run
also reports `rect_fill`, the share of the smallest rectangle around the folded garment's
footprint that it fills, and `neat`, which is true when `rect_fill` ≥ 0.8 and 95% of the
cloth lies within 4 cm of the table. For reference, the neatly folded towel fills 0.86, and
a short top with only its hem folded fills 0.78. These thresholds are first guesses.

**Release:** after opening, the hand lifts in 2 cm steps. While it is within 4 cm of
the table, if more than 3 cloth vertices are still within 1.2 cm of a finger, it goes back
down and slides 1.5 cm each way along the finger-opening axis to shake the cloth off,
up to 3 times (`shake_offs` in the results). This is for the sleeves Tom's long-top video
showed being carried off on the open fingers. So far it is tested only on the simplified
CPU mesh, where it runs but doesn't make the short top pass.

**First full-resolution runs (Tom's RTX 3090, 2026-12-28, code from 7129722, seed 0,
LeHome's full meshes of 10-15k vertices):**

| Garment | Pass | Own GPU memory peak | Wall time | Notes |
| --- | --- | --- | --- | --- |
| short top | **yes** | 1054 MiB | 6.1 min | covers 0.30 of its flat area, 95% within 2.8 cm |
| long top | no | 1086 MiB | 5.8 min | sleeve ends still 44 cm apart: the sleeve folds didn't happen |
| long trousers | no | 1054 MiB | 1.6 min | old layout, out of reach (IK missed by 66 mm); fixed in f23a9ac |
| short trousers | no | 1054 MiB | 1.9 min | IK missed by 12 mm |

So every garment fits in about 1.1 GB of GPU memory: a 3060 or 2070 has plenty of room.
The short top passed at full resolution with the same code that failed on the CPU at
1500 vertices, so the simplified meshes used for CPU testing don't behave like the real
ones. Cloth stiffness doesn't carry over between mesh resolutions. Tune on full meshes.

**CPU runs at about 1000 vertices (seed 0, one at a time), for reference:**

- Short top: different versions each got parts right. The hem-onto-shoulders fold
  passed once, once the release point moved above the stack of layers. Each sleeve fold
  has failed at least once, with the cloth slipping out of the fingers or springing back.
- Long trousers: one cuff lands on the waistband (3.6 cm, rule ≤ 11 cm). The other slips
  out of the fingers partway through the 30 cm one-arm carry.
- Long top and short trousers: not run yet.

What fixed real failures so far: release just above the cloth already lying there (lower,
the fingertips sink into the layers and pull the fold open on the way up). Grab sleeves
3 cm in from the end. Lower bending stiffness (`--bend 1`) helped on the simplified
meshes only; the default is back to 5.0, which passed at full resolution. Try both 180°-apart finger orientations in IK, because the wrist
only turns ±90°.

## What driving the arms kinematically hides

In both scripts the arm joints follow their planned path exactly, whatever the cloth
does, and the fingers hold the cloth only through contact friction. So the sim doesn't
show:

- **Motor limits.** No torque or speed limit on any joint. Cloth is light (tens of grams
  here), so torque is unlikely to matter for folding. Speed and acceleration could: the
  real STS3215 servos are slower than some of these moves.
- **Grip force.** The fingers close to a fixed 8 mm gap rather than squeezing with a set
  force. Whether the real gripper's force holds a single thin layer, or pinches two
  layers when it should take one, isn't tested.
- **Position error.** The real arm sags and overshoots by millimetres. Grasps here aim
  1 to 2 cm from an edge, so a few millimetres of error can mean missing the cloth.
- **Cloth pulling back.** The cloth can't push the arm off its path.

Checking the first and third is cheap: replay the recorded joint paths
(`qpos` in the .npz) in MuJoCo with AhaRobot's real actuator limits and report peak
torque, speed and tracking error. Grip force needs a force-controlled finger in the cloth
sim, which is a bigger change.
