# Laundry folding

Two routes, compared on the same tasks:

| Route | Robot | Cloth | GPU | Status |
| --- | --- | --- | --- | --- |
| `fold_newton.py` | AhaRobot | Newton VBD (self-contact) | any CUDA card, or CPU for small tests | runs; scripted towel fold works (score 0.57 on CPU; 958 MiB on a 3090) |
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
ends up lifted off the table within 6 cm of the far edge. The scripted two-arm fold scores
0.57 on CPU (13 s of sim). Things that mattered: start the grippers above the table (the
home pose is below table height and drags the cloth), close to an ~8 mm fingertip gap
rather than zero (the cloth's 0.8 cm contact radius pushes it out of a full pinch), and
release a few cm short of the far edge.

The shirt option only drops Newton's `unisex_shirt` onto the table for now; it has no
folding choreography yet.
