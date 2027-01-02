# Laundry folding

> **All folding scores on this page from runs before 2026-12-31 are unconfirmed.** The simulated cloth passed through itself and stretched too
> much ([what was wrong](#clothes-in-adult-sizes-adult_foldpy-the-main-test-from-now-on)). They have to be run again; until then they show the arms' moves and not how
> real cloth would fold.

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

Measured on an RTX 3090 (2026-12-28, `tools/gpu_mem_run.sh`, `--device cuda:0`): the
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
| first version (the one in the first 3090 video) | 0.57 | | |
| straight-line moves, wrist free | 0.81 | 0.50 | 5.5 cm |
| straight-line moves, fingers held along the edge, open wide, lift straight up | 0.64 | 0.43 | 3.2 cm |
| same, but let go 3.5 cm up, just above the two layers | 0.36 | 0.51 | 2.8 cm |
| same, with the fingertips kept above the table when grabbing (current) | 0.62 | 0.48 | 3.0 cm |

The fold score is strict about height (the strip has to be at least 1.2 cm off the table),
and the edge settles back off the top layer as it drops.

**The fingers were going into the table.** Every row but the last was run with the grasp
point (TCP) 4 mm above the table. The fingers reach 1.5 cm beyond that point, so the
fingertips were 1.1 cm inside the table top at every grab. Nothing stopped them: the robot
is moved kinematically and collides only with the cloth. A real gripper has to stop at the
surface. The default now keeps the fingertips 1 mm above the table (`GRASP_HEIGHT`,
`--grasp-height 0.004` for the old behaviour), and the towel still folds (last row; its
rectangle score drops from 0.86 to 0.81). The garment runs below had the same flaw; see
"The fingers can't go into the table" there.

The bunching in that video came from two things. The IK only asked for "pointing down", so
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

## Clothes in adult sizes (`adult_fold.py`), the main test from now on

**State on 2027-01-02 (code of that day; the notes further down are the history).** No whole garment has passed on simulated cloth yet. Without cloth, on `tall_onepost`:
T-shirt Seen_8 and Seen_0 pass, long trousers Seen_8 and Seen_5 pass and Unseen_0 misses (79.4% filled, 80 needed), shorts pass 4 of 5 (Seen_0: 77.1% filled). The shorts are
44 cm long now instead of 52.

- **A run fails if** the finished pile is over 32 x 36 cm or fills less than 80% of its rectangle; cloth is inside the table; a joint jumps; fingers go into the table; or
  **two parts of the robot touch**. Until now a gripper's base ran up to 16 mm into the lift's carriage or the base whenever both hands reached for an edge close in front of the
  robot. The pile is now turned over 19 cm from the robot's middle instead of 17, planning wants 8 mm between the robot's parts, and a move that leaves less than 4 mm is refused.
- **The cloth stretched far too much** in every run before 2027-01-02: 6 cm on a 70 cm strip drawn 10 cm over the table, where cotton would give about 1 mm. It was set ten times softer than
  the softest measured cotton, and the solver didn't finish its work. Now 4 mm (`--stretch 10 --substeps 20`, the new defaults, twice the time). `drag_bench.py` checks it in 4 minutes;
  run it before long runs. T-shirt jersey may be softer than that; no measurement found.
- **One hem of the trousers crept by itself**, 1 to 2 mm in 0.6 s, because 39 pairs of its mesh points lie closer together than the 2 mm at which layers push each other apart.
  Points that are less than 2 mm apart in the flat garment now ignore each other.
- **Turning the ends over on cloth, so far:** the T-shirt becomes a neat strip of 26 x 78 cm, and its first end lies flat, 3 cm from its mark. The trousers' second turn bunches
  round each hand and leaves a corner sticking out; tucking that corner in (`corner_in`) worked once and brought the strip back to 26 cm.
- **What the simulator still does or knows for the robot:** where the cloth's edges and layers are and how thick they are (`--eyes` takes some of it from the camera, not tried with these
  folds on cloth; on recorded piles up to 10 cm thick it measures the length to about 1 cm); where the robot stands after each drive; that the garment starts flat; arms that reach each commanded joint angle exactly. Friction between layers (0.25) is a guess. Measured values found: kinetic, about 0.28 to 0.40 for [cotton single jersey](https://dergipark.org.tr/tr/download/article-file/218065)
  (read off a figure's axis; what it was rubbed on isn't clear) and 0.51 to 0.65 for [woven bandages on themselves](https://www.degruyterbrill.com/document/doi/10.2478/aut-2019-0050/pdf). So 0.25 is on the slippery side.
- **The T-shirt's second turn failed on cloth** (adult56b_top_tall, fold 8): the left hand closed on 136 points, lifted 48 and had 9 left at the drop. On such a light corner the hand also
  pushes the edge up to 5 cm ahead of itself. `--second-bite 0.02` opens again, goes 2 cm further in and closes once more; off by default. On cloth (adult60_bite_tall)
  both hands then held to the drop (left 174, 60 and 56 points), but the turned part sprang back about 6 cm after the hands opened and landed 9 to 10 cm short. Bending stiffness isn't the
  cause: a 2 cm slice of the pile sinks alike at 5.0 and 0.5. The pile is full of loose wrinkles, about 5 mm a layer where contact holds layers 2 mm apart. Going on from there without
  cloth, one more pull and turn give 28.2 x 33.2 cm, 78% filled (80 needed).
- **With the camera (`--eyes`), without cloth:** the T-shirt passes from flat (24.7 x 28.4 cm, 90% filled). The trousers pass from a strip already turned over twice
  on cloth (20.6 x 34.0 cm, 87% filled); from flat their lengths were right until the last turn, where this check had piled the layers 88 cm high (fixed since, not yet repeated from flat). From the table's short end the head looks twice, because one picture ends 1.2 m away.
- **Kept for scoring, not to be looked at on cloth before:** T-shirts Seen_5 and Unseen_0, long trousers Seen_2, Seen_7 and Unseen_1, all with `--seed 7`. The folds are tuned on Seen_8.

LeHome's garments are doll-sized. `garments.load(..., size="adult")` scales the same meshes to a men's L
(chest 56 cm flat, 72 cm long) and to trousers 32 x 34 (waist 43 cm flat, 113 cm long), with a finer mesh
(about 40,000 points). The doll sizes stay as a quick check.

    python sim/laundry_folding/adult_fold.py --robot tall_onepost --garment top_short --assets all --paper   # no cloth
    SCRIPT=adult_fold.py KINDS="top_short pant_long pant_short" ASSETS=Seen_8 sim/laundry_folding/run_garment_types.sh cuda:0

The hands reach only about 55 cm forward at table height, so the robot stands right against a table 76 cm (30 in) deep
that is free on both long sides, and drives between folds: round to the other side, or along it. T-shirts: sides in,
then thirds. Trousers and shorts: one leg onto the other (laid down half-way, finished from the other side), then
both ends to the middle for long ones, then in half. Finished sizes are about 28 x 29 cm to 32 x 34 cm.

State on 2026-12-30: without cloth, both robots (`tall_onepost`, `pitch_onepost`) manage all 21 garments (4 T-shirts,
5 shorts, 12 trousers, one starting position). That shows the arms can make the moves, not that cloth folds;
on simulated cloth no garment is folded
yet. The T-shirt (Seen_8, both robots, docs of 2026-12-30): carried low, its sides slipped out of the fingers; lifted
up and over, with silicone pads on the fingers, they stay in the hands and land 3 to 11 cm off, dragged back by sleeves
hanging over the edges of the 60 cm table used then. The garment's place after each drive is taken as known exactly.
Long-sleeved tops have no routine yet.

**Cloth stuck in the table (found and fixed 2026-12-31).** In the long trousers' runs, 38 to 159 cloth points had sunk through
the table top by the fold that turns the ends over, up to 23 cm deep, and stayed there. They tied the garment down while the hand
pulled, so every trouser result in adult sizes before this fix is void from fold 4 on. Each simulation step now puts such points back
on the face they came in by, and a run with cloth inside the table fails (`cloth_in_table` in fold_results.csv). `table_check.py`
finds the flaw in older recordings. The T-shirts in adult sizes don't have it: their cloth below the table top hangs over the edge.

**The cloth solver's settings were wrong in every run up to 2026-12-31.** Three things, now changed for all garments (`fold_newton.py`):

- *Layers ignored each other.* Contact was switched off between any cloth closer than 5 mm in the starting shape. That was meant for
  neighbours in one layer, but includes the front and back of a flat garment. Layers passed through each other and tangled.
- *Too few iterations* (5 per substep, now 20). A strip under 1.2 N (0.27 lbf) stretched by 75 mm; its own stiffness allows 15 mm by hand. Now 23 mm.
- *Contact too soft* (now 10 times stiffer), so squeezed layers pressed on each other too lightly to be held.

| | Before | Now | By hand |
| --- | --- | --- | --- |
| 4 flat layers held in the closed fingers (`pull_bench.py`, both designs; before: tall) | 0.1 N (0.022 lbf) | 20 N (4.5 lbf) or more | 20 N (4.5 lbf) |
| 8 layers (now: pitch; before: tall) | under 0.1 N (0.022 lbf) | 1 N (0.22 lbf), slipping at 3 | 20 N (4.5 lbf) |
| Edges through other cloth after a grab and release, 4 layers (`layer_bench.py`, tall) | 848 | 0 | 0 |
| The same on a whole garment while it settles: T-shirt in adult size, 0.4 s | 806 | 49 | 0 |
| Doll-size shorts, 0.5 s | 191 | 21 | 0 |

"Before" is the old settings, except for the grip rows, which already had the layers touching (with the old setting they didn't, so
earlier grip figures mean nothing), and the two garments, which differ only in the ignored contact. By hand: two fingers pressing with 40 N
(9 lbf, an estimate, `robot/aharobot/README.md`) at a cloth friction of 0.25 (a guess) hold inner layers up to 2 x 0.25 x 40 N (9 lbf). One try each. The end of
the adult trousers weighs about 0.35 N (0.079 lbf), so the grip should do without help. Halving the substeps to 5 halves the time: 4 crossing
edges, 8 layers hold 3 N (0.67 lbf, tall), but the cloth stretches more. **No folding score has been confirmed with the new settings yet.**

**A fourth fault: fingertips go through the cloth.** Newton keeps only the cloth's points out of the fingers, not
its faces. The tips come down through the cloth, close, and carry it threaded on them. In the first T-shirt folds with the settings above (2 on each design),
cloth was inside the fingers in all 8 grips from the moment they closed, and some of it was dragged up to 9 cm as the hand left (long trousers: 23 cm).
So those folds and the grip rows in the table above, whose fingers came down the same way, don't show a real grip. `fold_newton.FACES = True` keeps faces out as well, at little cost, because it is limited to the fingers.
With it, a pinch from straight above doesn't hold two layers without overstretching them (0 of 24 settings, [docs/runs/grab_1231](../../docs/runs/grab_1231/README.md)).
A hand tipped 30 degrees with one finger 2.5 cm in under the edge, upright again where it lets go, does at both frictions tried (0.5 and 0.25).

`adult_fold.py` uses that grab (`carry(under_edge=True)`), with faces kept out. The doll-size routine in `fold_garment.py` still pinches from above.

**Fingers stop when the cloth pushes back.** On a whole garment that grab carried the cloth to within 4 cm, then dragged it 12 to 25 cm away as the hands left (tall_onepost, trousers and
T-shirt, 373b75e). A settled edge is loose and up to 1 cm high, so the finger gathers a small wad instead of sliding under flat layers, and closing to a fixed 3.5 mm forced that wad into the
fingers. On a piece of that same trouser edge (`edge_bench.py`) the push on the fingers rises to 7 N (1.6 lbf) at 5 mm and falls to zero at 4.3 mm: the cloth went through. With faces
kept out, the hands now stop at `GRIP_FORCE` = 2 N (0.45 lbf, the real gripper can do about 40 N / 9 lbf, so this is cautious). On the coarse CPU test, stopping at 1.5 and 3 N (0.34 and 0.67 lbf) held 93 and 96% of the edge,
let it go cleanly, and left it 7 and 5 cm short of its place.

On the 3090 (adult14, bd7d8fb) nothing was forced into the fingers any more, but the cloth slipped out as the hands lifted: the fingers stayed where they first met 2 N (0.45 lbf) while the wad between
them got thinner. They now press on until told to open, as a real gripper does. 24 cases with frozen fingers (`edge_sweep`, same day): straight down with 5 N (1.1 lbf) was clean in 3 of 4, tipped with 2 N (0.45 lbf) in 1 of 4.

**A fifth fault: cloth that gets into a finger is trapped there.** Newton looked for contacts within 9 mm, so cloth 3 mm inside a finger met all the surface round it and was pushed
every way at once, with 200 to 700 N (45 to 157 lbf). With `FACE_GAP` at 0.2 cm the two edges where that happened close normally, at 2 to 3 N (0.45 to 0.67 lbf, coarse, CPU, closing only).

`run_edge_sweep.sh` on the 3090 (534bcf6, 32 cases, one run each): 24 clean (over half the edge held, nothing in the fingers, nothing coming up with the open hand). With fingers 4 times as hard (`SHAPE_PRESS`) 14 of 16,
otherwise 10 of 16. A tipped hand holds 85 to 100% of the edge when it holds at all, one straight down 68 to 94%. Tipped with 5 N (1.1 lbf) and hard fingers was clean on the trousers in 3 of 3 but lost the T-shirt's sleeve: the hand lifted while
bunched cloth still held the fingers 17 mm apart, and they closed too slowly to catch it. They now wait for the cloth to settle (`STEADY`) and close faster (`press_on`), which has not been run on the 3090 yet (`run_sleeve_check.sh`).
`run_sleeve_check.sh` (885019e): 5 N (1.1 lbf) holds in all three places, 2 N (0.45 lbf) in two of three. So 5 N (1.1 lbf) is the default.

First folds on whole garments, tall_onepost unless said, 5 N (1.1 lbf, hal, one run each):

- Long trousers, fold 1: 1.8 and 5.3 cm off, let go cleanly. Fold 2: the left hand's cloth slid out over a second, although it was well between the fingers and pressed with 4 to 5 N (0.9 to 1.1 lbf).
- Long trousers on pitch_onepost, fold 1: 1.1 and 4.5 cm off.
- T-shirt, fold 1 (the sleeve alone): 2.2 cm off. Fold 2 (the side): both hands held and let go, but the sleeve stayed behind on the table and pulled the shoulder back 9 cm.

With 10 N (2.2 lbf) and the friction corrected (a01ca5d): long trousers on tall_onepost, fold 1: 1.6 and 3.5 cm off, and nothing slipped between lift and drop. The T-shirt's cuff hung 1 cm over the table's edge, so its sleeve was still turned in
first, and taken there: pitch_onepost lost it, tall_onepost held it thinly (5.7 cm off). Now only the cloth beside the shoulder decides that. From the shirt as it lay in that run, both designs plan and move through all 4 folds without cloth.

Later results at 10 N (2.2 lbf, one run each): T-shirt, side with sleeve (e32ef0c): 2.2 and 2.4 cm off on tall_onepost, 1.9 and 2.8 on pitch_onepost. Long trousers, folds 1 and 2: 1.6 / 3.5 and 4.6 / 2.7 cm on tall_onepost, 0.5 / 5.1 and 3.9 / 4.7 on pitch_onepost.
Fold 3 of the trousers, which takes the upper leg's edge on to its place, failed on tall_onepost: the left hand went in 1 cm too high and closed on air, because the upper leg's own edge was counted as what lies under it. That is now measured beside the flap,
and the flap's edge is where the cloth steps up. `--ends-from CUT_NPZ 3` goes on from the start of that fold in a recording.

With that (959c2d4), fold 3 landed on both: 5.6 and 2.4 cm off on tall_onepost, 4.9 and 3.6 on pitch_onepost, though there the right hand held only a pinch of a thin lip in front of the bunched edge; it now takes the bunch. Fold 4 closed empty on tall_onepost (left hand),
planned 2 cm above the table: the height of a roll further out was taken for what lies under the flap. It now looks for the lowest cloth just in front of the flap. T-shirt folds 2 and 3: at most 3.4 and 2.6 cm off on tall_onepost, 5.0 and 5.7 on pitch_onepost.
`--ends-from CUT 4 --before FIRST_CUT` goes on from a recording that itself went on from another.

T-shirt, after its two sides: the robots kept tucking in what stuck out (up to 6 times, 35 minutes of computing each; each tuck landed). The cause was the second side: one hand's mark lay out of reach and was clipped, the other's wasn't, so the crease ran
3 cm askew. Now both hands stop short by the same distance if the strip may be that wide (a shirt folded in thirds under 29 cm long may have a strip up to 34 cm), and no tucks follow once it is that narrow. Not yet run on cloth.
Trousers, fold 4 (3929704, efffbfd): both hands had a good hold; 11.0 and 3.1 cm off on tall_onepost (5 cm of that came as the hand opened), 4.7 and 3.3 on pitch_onepost. The legs lie on each other in a strip about 20 cm wide, so the ends can be folded.
First end on pitch_onepost: 8.5 cm off, on a thin hold.

**Sixth fault: held cloth crept out of the fingers.** Newton's friction setting `friction_epsilon` is meant in m/s, and this simulation counts in cm, so it was 100 times too fine for the solver. With 1 N (0.22 lbf) hanging from cloth pressed with 5 N (1.1 lbf)
it slipped at 2.2 cm/s; with the setting right, 0.2 (`grip_bench.py`; by hand it should not move up to 10 N / 2.2 lbf). At 3 N (0.67 lbf) it still slips, 3 cm/s, so the simulated grip remains weaker than a real one. With 10 N (2.2 lbf) of grip that is 1.5 (four sheets: 1 to 2, against 60 with 5 N / 1.1 lbf), so the routine now grips with 10 N (2.2 lbf), a quarter of the estimate for the real gripper. One small piece of the trousers' edge was clean with it; `run_sleeve_check.sh` compares the two. Layers start sliding over each
other at the same slope as before. Corrected in `fold_newton.FRICTION_EPSILON`, for every simulation that uses `FoldSim`; no garment has been folded whole with it yet.

A T-shirt that lies on the table beside its shoulders is now folded side and sleeve together. On the pitch arms the hand once stopped 4 cm open (adult16), because one finger pushing a bunch of cloth counted as a grip; `FoldSim.squeeze` now wants both fingers to feel it. Wider shirts, which hang over the edge there, still get the sleeve turned in first, with the weakness seen above.

**Checked without cloth only** (`--paper`, Seen_8): both designs fold a whole T-shirt, long trousers and shorts. The pitch arms can tip a hand only straight away from the shoulder, so they turn the ends on their left and right over with the
hand straight down. T-shirts Seen_0 and Seen_5 pass on both too. Known miss: T-shirt Seen_3.

**Long trousers on simulated cloth so far** (Seen_8, 3090, Dec 31, layers at 0.25, one run per design, continued from recordings between fixes, so
not one unbroken run): folds 1 to 4 (the two outer and two inner leg folds) landed 0.5 to 6 cm from their marks, once 11 cm. The first end went over 7 cm
(tall_onepost) and 8.5 cm (pitch_onepost) off. The second end, with the waist, was lost by both: its layers don't stop at the same place. One layer sticks out 2 cm
on one and 3 to 5 cm on the other, so the hand got that and only the edge of the rest. Now each hand looks at the end right where it closes, and goes in to where the cloth has 70% of its full thickness (`end_step`).
Measured over the whole width, the edge was up to 4 cm out of place on a slanted end (adult25_topends_tall).
On tall_onepost (Jan 1) the waist end then landed 9.5 cm off, and all seven folds were made for the first time. But the last one, the pile in half, took the
4.6 cm thick end, half of its layers slid out as the hand rose, and it ended 22 cm off (41 x 50 cm). By the thinner end the hand kept its cloth and
landed 2 cm off, but it held only one leg: the other half of that end stayed behind, and the pile ended L-shaped (36.5 x 74 cm, adult25_half_tall). So after every
end the robot now looks for what stayed behind and turns that over too (`end_over`); not run on cloth yet.
The same happened to the pitch arms' first end (adult25_legends_pitch).
So no whole garment has been folded well on valid cloth yet. `--ends-from RECORDING FOLD` continues a recording; add `--ends-done 1` if one end is over already.

**The pitch arms lost the ends of both garments.** They can tip a hand only straight away from their shoulder, not to their left or right. An upright hand
rests its inner finger on the cloth, so the outer finger stays above the bottom layers, slides over them and takes the top ones only. Gripping a
ridge works better (`ridge`): the hand pushes the edge in along the table with its fingers shut, goes up, looks, opens 7 cm and grips the ridge. On pieces
of 16 x 10 cm (`run_ridge_bench.sh`, 15 cases, one each) a 6 cm push carried the trousers' hems and the T-shirt's hem over to within 0.3 to 4 cm; at the
waist only part came along; straight down failed in all six. Not run on a whole garment yet. Fingertips bent by 30 degrees would be another way
(`run_bent_bench.sh`).

**T-shirt on simulated cloth so far** (same conditions): both sides land 1 to 5 cm off on both designs. The strip they leave is 38 to 41 cm wide, so a narrow fold along it follows (`narrow`). The first crease ended up 4 to 7 cm too near its edge on
the pitch arms, which left the second side out of reach, so it now goes 2.5 cm further (`CREASE_BACK`).

**T-shirt, all folds over, still too large** (tall_onepost, Jan 1, joined from several runs, adult26_topends_tall): 40 x 48 cm, 80% filled, limit 32 x 36.
One hand in the middle of an end pulls it to a point: the middle came over on its line, the corners lagged 5 cm and the end spread from 37 to 45 cm wide.
Two hands at once don't work: on both designs the arms would touch or can't reach, from any of 7 places and with the hands 16 or 24 cm apart. So an end
wider than 24 cm now goes over one corner after the other, the far one first. Without cloth all four (T-shirt and long trousers Seen_8, both designs) pass.

**What `--eyes` still takes from the simulator.** Since Jan 1 the heights come from the head camera's depth: where the pile is how high, how thick an end is,
where the pushed-up ridge stands, and whether cloth came up with an opened hand. With the simulated OAK-D a pile is typically 1 to 3 mm off, and up to 2 cm beside
steep edges. Without cloth (HOMEBOT_HEAD=oakd, Seen_8, one run each, before the corners change) the T-shirt passed on both designs; the trousers made all folds but
ended 32.9 x 35.8 cm (tall_onepost) and 31.3 x 36.2 cm (pitch_onepost), just over the limit. Not run on simulated cloth. Still told: where the table is and which kind of garment it is.

**Layers now start to slide late.** On tilted cloth (`layer_friction.py`, one run per case, 0.5 s) they hold when they should, but at friction 0.5
and a slope of 0.7 the top one slid 0.65 cm where 20 cm is expected; it took a slope of 1.0 to slide freely (8.6 cm). So 0.5 acts more like 0.6 to 0.7. At 0.25 it
slid 3.6 cm at a slope of 0.45 (22 expected). Contact without the 10 times stiffening slides better but holds stacks worse. This flatters folds and
grips that need layers to stay together, so anything that works at 0.5 also has to be tried at 0.25 (`--friction 0.25 0.4 1.0 0.4`).

`--firm` (off by default) fixes cloth between the closed pads to the hand instead of simulating the grip. It was written before the
faults above were found, no result counts that used it, and it goes once a whole garment holds without it.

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
# the whole comparison in one go on a GPU: checks earlier recordings in fold_runs/, runs
# all four garments on seeds 0-2 with the current defaults, then for each garment that
# failed runs one seed again with something changed (the earlier way of letting go, the
# other release, no going back to unhook, one retry, the old grab height), and the
# long top once with the grab height and the height for letting go as they were in
# 80e6424, so that the arm motion is the main difference from that run. Packs the results
# tables, traces, logs, a one-page summary and four videos into
# fold_runs/batch_<date>.tar.gz (recordings stay behind). On a 3090 shared with another
# job: about 80 minutes if every garment passes, up to 2 h 40 min if every one fails.
sim/laundry_folding/run_garment_batch.sh cuda:0

# every garment LeHome released (33), one position each, on the taller-lift robot and then
# the pitch-arm one. Roughly 2 hours per design (estimate); ROBOTS=tall_onepost or
# ROBOTS=pitch_onepost runs one of them
sim/laundry_folding/run_garment_types.sh cuda:0
```

**Reach limits garment layout.** At table height (0.75 m), AhaRobot's arms reach
forward only to about x = 0.55-0.6 m from the base, and less on the far side of the body.
For example, the right arm reaches (0.40, +0.20) but misses (0.45, +0.20) by 6 cm. The
table starts at x = 0.22 m. So the long top is laid out collar-away, centred at x = 0.44.
The short top lies sideways, collar on the robot's left, centred at (0.40, -0.04), so each
long side lies across in front of the robot with one hand at each end.
LeHome's 38 cm long trousers don't fit front to back, so they lie sideways with the waist
on the left, and the right arm carries one cuff at a time. This bears on the hardware
choice: a real towel or adult shirt is 2 to 3 times the size of these doll-sized garments,
and folding one would need the robot to shift sideways between folds, or longer arms.

Measured reach at table height with the fingers pointing straight down (one arm, base
fixed): x up to 0.56 m on the arm's own side and at the centre line when the fingers open
left-right, 0.52 m when they open front-back, and only 0.44 m at 16 cm across the centre
line.

Results go to `fold_runs/fold_results.csv`, one row per episode:

| Column | Meaning |
| --- | --- |
| `success` | LeHome's rule holds **and** the arms never overlapped **and** the fingers stayed out of the table **and** no arm joint jumped (all below) |
| `rule_pass` | LeHome's rule alone |
| `details` | each rule's distance in cm |
| `arm_gap_mm` | smallest gap between the two arms during the run; negative = they overlapped |
| `table_gap_mm`, `grab_height_mm` | lowest the fingertips went relative to the table top (negative = inside it); the grab height used |
| `max_joint_speed` | fastest any turning arm joint moved in one frame, rad/s; over 10 is a jump |
| `footprint_ratio`, `pile_cm` | share of its flat table area the garment still covers; height 95% of the cloth lies under |
| `rect_fill`, `neat` | rectangle score and the provisional neat flag (below) |
| `level_share`, `level_share_flat` | wrinkle measure at the end, and when the garment lay flat before folding (below) |
| `release`, `drop_clear_mm` | how the hands let go, and how far above the cloth lying at the drop point the fingertips stop to do it (below) |
| `shake_offs`, `unhooks_allowed` | how often a hand went back to unhook cloth, and how often it may (`--unhooks`) |
| `fold_misses`, `retries` | folds after which the cloth a hand had held wasn't where it was put; hands sent back for it (`--retries`) |
| `worst_ik_mm`, `error`, times | furthest a hand ended a move from where it was sent (over 5 mm also gets a `reach miss` note in the trace), anything that went wrong, sim and wall time |

The file can be appended to across code versions: if its header doesn't match, it is
rewritten under one header with both sets of columns, so old and new rows can't end up
under a header that doesn't describe them. (A run on 80e6424 appended rows with three
more values than the header had.)

**Trace file.** Each episode also writes `fold_runs/<garment>_<seed>_trace.json`: the six
key points and both hands six times a second, and a note at each step of each fold (plan,
closed, lifted, at drop, each step of letting go, fold result, parked). It is small
(under 1 MB), so a failed run can be diagnosed from it without the video:

```bash
python sim/laundry_folding/show_trace.py fold_runs/top_long_0_trace.json
# a whole folder of runs on one page: each run's result, and per fold and hand how much
# cloth was grabbed, how much was still held at the drop, how much came up with the open
# hand, and how far from its target the cloth lay before and after the hand left
python sim/laundry_folding/summarise_batch.py fold_runs/batch_1229_0930
```

**The arms can't pass through each other.** Newton drives the robot kinematically and
only collides it with the cloth, so nothing stopped the two wrists from overlapping. They
did: in the tops' two-hand hem fold, with the hands 12 to 17 cm apart, the wrist housings
(20 cm wide along the finger-opening axis) overlapped by 1 to 3 cm. Every run now measures
the gap between the arms in MuJoCo (`arm_gap_mm`), and a run where they overlap by more
than 3 mm doesn't count. The planner (`_plan_hands`) turns each hand about the vertical,
up to 90 degrees from "fingers along the edge", and takes the least turn that keeps the
arms 15 mm apart along the whole path of the fold (the widest gap if none does). Checked
with the arm motions alone (no cloth), 6 starts per garment: the long top's hem fold comes
no closer than 14 to 24 mm (hands turned 0 and 60 degrees, or 30 and 30), the short top's
two-hand folds 17 to 44 mm, the long trousers 19 to 89 mm and the short trousers 127 to
172 mm. With the old motion the trousers' arms stayed 55 mm or more apart on the same
starts, so this flaw shouldn't touch the earlier trouser results (the next one does). A
hand turned 60 degrees no longer has its fingers along the edge it grabs. How well that
holds cloth is not known yet.

**The fingers can't go into the table.** Same cause, and it affected every garment run so
far, including the trousers that passed: each grab had the grasp point 4 to 8 mm above the
table and the fingertips 7 to 11 mm inside it. Each run now reports the lowest the
fingertips went (`table_gap_mm`, measured in MuJoCo from the finger meshes), grabs keep
them 1 mm above the table by default (`--grab-height`, `grab_height_mm`), and a run where
they go more than 1 mm into the table doesn't count. With the fingertips above the table
the towel still folds. At full resolution one fold has been run that way, on the CPU: the
long trousers' first (78 minutes). The hand closes on 232 cloth vertices, 127 are still at
the fingers when it reaches the drop point, and the cuff ends 4.0 cm from the waistband
corner (the rule allows 8.9), with the fingertips never lower than 0.9 mm above the table.
**No whole garment has been folded that way at full resolution yet**, so the earlier
garment passes are not confirmed until the next full-resolution run.

**The arms can't jump.** The third thing a kinematic robot does that a real one can't,
found on 2026-12-29 and the one that mattered most. The inverse kinematics was solved
afresh at the last point of every move, with the fingers either way round (a gripper
turned half a turn grabs the same), keeping whichever came out more accurate, and the
solver restarted from random poses whenever its first answer was more than 2 mm off. So an
arm could arrive at a point in a different posture from the one it left in. In the long
top's one-hand sleeve folds it did: the wrist turned half a turn in 3 frames (1/20 s),
with a joint at 40 to 70 rad/s and the fingertips at 3 to 4 m/s. An STS3215 servo turns
at about 5 rad/s with nothing on it (0.19 to 0.24 s per 60 degrees in Feetech's data
sheet). The pinch is empty one frame later and the sleeve drops where it is. It is in all
9 first attempts at those two folds recorded here before the fix (6 recordings, at 500,
1,500 and 4,000 vertices and at the full 14,746, where the hand held 115 cloth vertices
until the frame of the jump): 8 times part-way through the carry, and once just after the
drop, as the hand began to let go. It is what earlier notes in this file call the sleeve
"slipping out of the fingers mid-carry". There were also smaller jumps when a hand left
its parking pose or set off after a fold (50 to 160 degrees in 3 frames, nothing held).

Whether the 3090 runs had it can only be read from the recordings on that machine.
`check_recording.py` puts any recording, old ones included, through today's three checks
(arm jumps with their times, arm overlap, fingers in the table). The towel fold passes
all three with its default grasp height (its hand never changes direction; fastest joint
0.5 rad/s):

```bash
python sim/laundry_folding/check_recording.py fold_runs/*.npz
```

The motion is now planned so that it can't happen. Before each fold `_plan_hands` chooses,
for each hand, how far it is turned and which way round its fingers are, by following the
fold's whole path from above the grab to above the drop with the IK started from the pose
before (no restarts); a choice that can't be followed to within 4 mm is dropped. The arm
goes from parking to above the grab in joint space (`move_joints`, no joint faster than
2 rad/s on average), every later point is solved starting from the pose just before it,
and a hand that has to face a new way turns over the whole of a move. Each run reports the
fastest any turning joint moved in a frame (`max_joint_speed`), and a run where one
exceeds 10 rad/s doesn't count. With the arm motions alone, 6 starts per garment (24
runs): fastest joint 1.7 to 3.4 rad/s, every point reached within 2.1 mm, fingertips
above the table.

On cloth there is one before-and-after so far, the long top at 1,500 vertices (seed 0).
First sleeve, same grab both times (8 cloth vertices in the pinch): before, it was
dropped at the jump and ended 20 cm from where it was meant to go; after, it was laid 2 cm
from there and stayed. The second sleeve is lost on that mesh either way, because the
fingers close on only 3 vertices of it (the full mesh had over 100 in the pinch), so that
fold says nothing about the real garment. The run still fails overall.

At full resolution one sleeve fold of the long top has been run with the new motion, by
itself, on the CPU (the second fold, the left sleeve, 3 hours): no jump (fastest joint
1.4 rad/s), the hand closes on 118 cloth vertices and still has 50 at its fingers at the
drop, and the sleeve end is laid where it was sent and ends 1.4 cm from there once the
hand has gone. That run still let go the earlier way (`two_stage`, fingertips inside the
top layer). In the 3090 runs on 80e6424 the two sleeve ends finished 23 to 28 cm apart
in all three seeds (the rule allows 8.6), so at least one sleeve was out every time; the
table doesn't say which.

**Neatness (ours, beside LeHome's pass).** LeHome's rule only checks distances between six
points, so a crumpled bundle can pass, as the first short-top pass on the 3090 looked. Three numbers
are reported, none of them good enough alone:

- `rect_fill`: the share of the smallest rectangle around the folded garment's footprint
  that it fills. `neat` is true when `rect_fill` >= 0.8 and 95% of the cloth lies within
  4 cm of the table. **0.8 is not a reliable bar.** A round bundle fills 0.785 of its
  bounding rectangle whatever is inside it. In the 3090 runs the crumpled short tops
  scored 0.67 to 0.78 and the folded short trousers 0.77, 0.80 and 0.82, so the bar falls
  inside the scatter of one garment and splits results that look the same. It also marks
  down shapes that aren't rectangles when folded well. The neatly folded towel fills 0.86
  and the long trousers 0.85 to 0.90.
- `pile_cm`: 2.1 to 2.7 cm in every 3090 run, crumpled or not. It only catches cloth
  standing up.
- `level_share`: the share of the cloth's area lying within 30 degrees of level. A garment
  folded flat is level except along its fold lines; a crumpled one isn't. It doesn't
  depend on the folded outline. On the simplified CPU meshes a settled flat garment scores
  0.59 to 0.70 and the crumpled results 0.36 to 0.59, so read it against
  `level_share_flat`, the same garment before folding. Not yet seen on full meshes.

`neat` is kept as it was so runs stay comparable, but treat it as provisional. The plan is
to set thresholds per garment from the next full-resolution run, where the videos show
which results are neat.

**Letting go** (`--release`, `--drop-clear`). In the full-resolution long-top runs one
sleeve is laid on the body and then comes back out: after the hand opens, cloth is seen on
one fingertip, and the sleeve is pulled away as the hand goes to park (video stills, seed
0, 22 to 24.4 s). A full-resolution recording of the short top's first fold made here on
the CPU (2026-12-29, with the arm motion already fixed) shows the same kind of thing frame
by frame, and why.

*Where the hand stopped.* The height at which a hand lets go was set for the TCP: 1.2 cm
above the cloth already lying at the drop point. The fingertips reach 1.5 cm past the TCP,
so they stopped 3 mm inside the top layer of that cloth, and with the cloth they had
carried lying under and around them they were about 1 cm deep in a 2 cm stack. It is the
same oversight as the fingers in the table at the grab, at the other end of the fold.

*What that did.* Opening wide there (the release up to 80e6424) pushes both fingertips
3 cm sideways through the layers. Opening only to the 4 cm the hand came down with and
rising 3 cm before opening wide (`two_stage`, the default for a few hours on 2026-12-29)
doesn't free the cloth either: what was gathered between the finger pads stays wedged
between them. In the recording the sleeve end lies 0.7 cm above the table when the hand
arrives, 4 cm in from the fold line, where it was sent. The fingers loosen and it stays.
The hand rises 3 cm and the sleeve end rises with it to 3 cm, which stands the 4 cm flap
on its edge. When the fingers open wide it is left as a hump 2.6 to 3 cm high, tips
outward, and ends 3.9 cm back out, upright on the fold line. The check for cloth that came
up with the hand saw nothing, because nothing stayed on the fingers. The long trousers'
cuff is lifted 0.9 cm in the same way, but a trouser leg is big enough to stay where it
was put (4.0 cm from the waistband corner; the rule allows 8.9).

*Now.* The hand stops with its fingertips 1.2 cm above the cloth already lying at the drop
point (`--drop-clear`, in m). Cloth in this simulation stays 0.8 cm off the fingers and
0.2 cm off other cloth, so the cloth hanging under the fingertips needs about 1 cm. There
the hand opens wide in place, so the cloth drops the last centimetre with nothing
touching it:

| `--release` | What the hand does |
| --- | --- |
| `in_place` (default) | opens wide where it stopped, waits 0.2 s, lifts away |
| `two_stage` | opens only to 4 cm, rises 3 cm, opens wide there, lifts away |
| `high` | rises 3 cm with the cloth still pinched, opens wide there |

`--drop-clear -0.003` puts the fingertips back inside the top layer, as in every run
before this change. With `in_place` that is the release of 80e6424.

In every mode the result is checked by what the cloth did: if more than 2 cloth vertices
near the hand are more than 3.7 cm above the cloth the fold was laid on, the hand goes
back down, closes to 4 cm (which backs a finger out from under the cloth), rises and opens
again. It does that once by default (`--unhooks`; 0 switches it off), counted in
`shake_offs`. Until 2026-12-29 it could go back three times and from the second also
shook the hand 1.5 cm sideways at the stack. The shake is gone: it knocked cloth back
(1.8 cm on the full-resolution short top, about 10 cm on a coarse long top), and near the
edge of an arm's reach the hand couldn't follow it and strayed 2.6 cm.

**The new way of letting go at full resolution (CPU, 2026-12-29, seed 0).** Long
trousers' first fold: the cuff ends 3.3 cm from the waistband corner (4.0 cm the earlier
way) and isn't lifted at all as the hand leaves. Short trousers, the whole fold: passes
(waistband corners 3.6 cm apart, leg ends 1.0 cm; the rule allows 8.6), the first whole
garment to pass at full resolution with every fix; cloth came up with the left hand once
(71 vertices), the hand went back and freed it, and that side ended 4 cm from where it
was laid. So opening in place can still hook cloth. Long top's first sleeve fold: the
sleeve stays 1.2 cm from where it was laid. Short top: no better, see "Short top fold".
The 3090 run repeats, for every garment that fails, one seed with the way used up to
eb73eff (`old_release`: fingertips inside the top layer, `two_stage`). That older way is
not hopeless for big flaps: at full resolution on the CPU, with the new arm motion, it
left the long trousers' cuff 4.0 cm from the waistband corner and the long top's sleeve
end 1.4 cm from where it was laid. It is the short top's 4 cm flap that it stands on its
edge. Simplified meshes can't stand in. At 1,500 vertices the settled long top's
key points are 2 to 4 cm above the table (1 to 1.8 cm on the full mesh), and its hem, laid
on the shoulders, ended 5 to 9 cm from where the hands put it whichever way they let go.
At 500 vertices the long top's sleeve stands 10 cm high around the hand after it is laid
down, and the check for cloth that came up with the hand fires on cloth that is only
standing there.

The trace holds the cloth around each hand (in the hand's own frame) at the grab, at the
drop and at each step of letting go, so how the cloth sat in and on the fingers can be
read without the video: `show_trace.py <trace> --cloth` draws it.

**Did the fold stay?** Each fold ends with the hands back at their parking places, and
only then does the run compare where the cloth each hand had held is with where the hand
let go of it (`fold result` in the trace, which also gives the distance before the hand
left; more than 4 cm off counts in `fold_misses`). Waiting for the hand to go matters: in
the 3090 videos a sleeve was laid down and then left with the hand. With `--retries N` a
hand goes back for such cloth and carries it over again, up to N times in a run. Off by
default, and only run on coarse meshes so far, as a test that it works.

**Short top fold.** LeHome's rule wants the sleeve ends within 7.7 cm of each other while
the shoulders and the hem corners stay at least 5.4 cm apart. The sleeves are 3 cm stubs,
and the old fold grabbed 3 cm in from a sleeve end, which is on the body at the armpit: it
lifted the whole shirt and bunched it from the first fold (seen in the videos), and the later
folds worked on a ball. The fold is now the usual T-shirt fold in thirds: each long side
is folded in, sleeve included, about a line 5.6 cm from the centre line, with one hand at
the hem end of the strip and the other on the sleeve; then one hand lays the hem end on
the shoulders. At full resolution only the first of these has been run, twice, on the
CPU (about 2 hours a fold). Both times the two hands laid the strip and the sleeve where
they were sent (the sleeve end within 1 cm, with 280 and 510 cloth vertices in the two
pinches the second time), and the left shoulder was dragged 3 to 4 cm. Both times the
sleeve end then went about 4 cm back out as the hands let go: 4.4 cm with the old release
and the old grab height, 3.9 cm with the fingertips above the table, the new arm motion
and the `two_stage` release. The second recording shows how (see "Letting go" above): the
hand's fingertips are buried in the stack, the rising hand lifts the sleeve end with it,
and the flap is left standing on its edge. The flap is 4 cm wide at the sleeve and only
1 cm at the hem, so little weight holds it down, and the rule leaves each sleeve end about
2 cm of room. All three folds run end to end on an 800-vertex mesh, which says nothing
about how they fold.

Letting go cleanly doesn't fix it (full resolution, CPU, 2026-12-29): with the hand
opening in place above the stack the sleeve ends finish 16.0 cm apart after the first
side fold (15.1 before; a clean fold of one side gives about 11.4). Drawn layer by layer,
the recording shows that the sleeve is never turned over. Two things were wrong, and
only the first is dealt with:

- The hands went up by the strip's width plus 0.8 cm and across 1 cm higher still, and
  the drop is 2.5 cm higher than the grab, so over the fold line the sleeve hand was 7 cm
  above the table with a 4 cm strip in it. The whole side of the shirt came off the table
  and was carried across (the shoulder was dragged 4 cm along the side). Now each hand
  goes round the fold line on an arc no wider than the strip (`--side-path arc`, the
  default; `over` is the old path). Result: 15.4 cm, a little better.
- The fingers close along the sleeve's edge and gather it into a wad. The wad is set
  down where the sleeve end belongs (4.5 cm inside the fold line), layers the same way up
  as before, and when the fingers open it spreads out again with the sleeve end on the
  outside: 2 cm back at the moment of opening, before the hand has moved, and at the fold
  line 4 s later. Not solved. Things to try: fingers closing across the edge, so that
  the cloth is bent and not gathered; a cloth-to-finger distance nearer the mesh spacing
  (it is 0.8 cm, on a 3 mm mesh and a 4 cm flap).

Debugging options: `--folds 2` or `--folds 1,3` does only those folds, `--stop-after N`
ends the run after N folds (the recording, trace and scores are still written).
`--resume fold_runs/top_short_0.npz --at 4.8` starts from a recording: up to that time
the recorded cloth is put back frame by frame and nothing is simulated, the arm commands
are worked out again and have to match the recorded ones (the run stops if they don't),
then the simulation takes over. It is for trying a change to a later step without paying
for the run up to it. A long trousers fold resumed at the drop ended with the cuff
3.2 cm from the waistband corner; the original run gave 3.3.
`--release`, `--grab-height` and `--retries` are described above.

**First full-resolution runs (RTX 3090, 2026-12-28, code from 7129722, seed 0,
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

**Second full-resolution run (RTX 3090, 2026-12-29, code from 80e6424, seeds 0 to
2, about 1.1 GB of GPU memory each, 2.3 to 8.5 minutes per episode with another job on
the card):**

| Garment | Pass | What the rule measured (cm) | `rect_fill` | What happened |
| --- | --- | --- | --- | --- |
| long trousers | **3 of 3** | cuffs 4.6 to 7.9 and 2.4 to 4.4 from the waistband corners (rule 11.1, 8.9) | 0.85, 0.85, 0.90 | both cuffs carried onto the waistband |
| short trousers | 2 of 3 | seed 2: waistband corners 10.5 apart (rule 8.6) | 0.80, 0.77, 0.82 | folded in half each time; seed 1 passed with a 22 mm reach miss |
| long top | 0 of 3 | sleeve ends 27.8, 23.1, 24.1 apart (rule 8.6) | 0.59, 0.78, 0.67 | first sleeve stays in; the second is laid on the body and dragged back out as the hand leaves (see "Letting go") |
| short top | 0 of 3 | sleeve ends 13.8, 9.8, 12.2 apart (rule 7.7) | 0.78, 0.67, 0.76 | bunched from the first fold (see "Short top fold") |

In these runs the tops' hem fold had the two wrists overlapping (see "The arms can't pass
through each other"), so the tops' numbers would not count under the current check either
way. The trousers' folds keep the arms at least 55 mm apart.

**Third full-resolution run (RTX 3090, 2026-12-29, code from d270b40, seeds 0 to
2), the first with every fix (no arm jumps, arms apart, fingers out of the table, letting
go above the stack).** Every main run clears the three robot checks.

| Garment | Passed | Notes |
| --- | --- | --- |
| long top | 3/3 | was 0/3; sleeve ends 5.8 to 8.0 cm apart (rule 8.6), so not much to spare |
| long trousers | 3/3 | flat and rectangular |
| short trousers | 3/3 | folded in half, but one end of the waistband sticks out: not neat |
| short top | 0/3 | the last fold fails, see below |

The long top run again with only the old grab and letting-go heights (`old_all`) fails:
both hands drag the hem back out (2 cm from target before they left, 16 and 20 cm after).
The recordings of the run on 80e6424 all have the fingers in the table, all but one have
arm jumps, and all the tops' have the arms overlapping, so its passes don't count.

`neat` is true for the long top (fills 0.81 to 0.82 of its rectangle), which looks
rumpled in the video, with a dip where the hem was laid. So 0.8 is too low a bar: the long
trousers, which do look neat, fill 0.90 to 0.94. Something near 0.9 fits these runs.

*Short top.* With both long sides folded in, the sleeve ends are 4 to 7 cm apart, inside
the rule (7.7), so the wad described under "Short top fold" is ugly but not what fails.
The last fold is: one hand in the middle of the hem gathers it, and the corners trail
behind (one hem corner ends 12 to 18 cm from its shoulder). The hem is now carried with a
hand at each corner, as on the long top (`--hem-hands 2`, the default; 1 is the old way).
With it the short top passes 3 of 3 (`run_short_top_hem.sh`, RTX 3090, 2026-12-29, code
from 7fcd3bd, stock robot, full resolution, whole folds from the start):

| Seed | Hem corners to shoulders (rule 6.8) | Sleeve ends apart (rule 7.7) | `rect_fill` |
| --- | --- | --- | --- |
| 0 | 5.9, 2.9 | 6.9 | 0.79 |
| 1 | 6.5, 4.3 | 6.3 | 0.78 |
| 2 | 2.6, 4.3 | 6.4 | 0.82 |

The result is a compact rectangle, still rumpled, and some distances are close to the
limit. Resuming the three earlier failed runs just before the hem fold and doing only that
fold differently also meets LeHome's rule 3 of 3, so the hem fold was what failed. In one of
those (seed 1) the arms overlapped by 18 mm, so it doesn't count as a pass. Since then,
where the planned gap is under 5 mm, one hand carries the middle of the hem with its fingers
opening across the edge instead. That fallback hasn't run at full resolution yet.

**The grasp on its own (`grasp_bench.py`).** The cloth never pushes back on the arm in
this simulator, so a grasp can be studied with a floating gripper and no arm. The bench
folds the edge of a two-layer cloth patch and measures how much cloth is held, how much
the pinch gathers it, and how far from its target the edge lands. One run each, stock
fingers, 12 mm in from the edge, opened 40 mm:

| Fingers open | Gathered | Worst edge point off target, 5 mm mesh | 1 cm mesh |
| --- | --- | --- | --- |
| along the edge (what every fold but the fallback above does) | 0.61 | 8.0 cm | 7.3 cm |
| at 45 degrees | 0.26 | 5.6 cm | 3.4 cm |
| across the edge | 0.37 | 4.4 cm | 3.4 cm |

None of these six runs left cloth hanging on the hand (`up` is 0). Check that first: cloth
lifted off the table with the hand can still score well on the distances, which are
measured from above. Single runs are provisional, since small shifts of the hand can
change the outcome.

Leaning the hand 30 degrees or more loses the cloth when the fingers open across the edge.
Not yet swept finely: distance from the edge, opening, the taller design's flat pads.

**The single runs above don't hold up.** With the hand off by a few millimetres and degrees
each time (`grasp_sweep.py`, stock fingers), counting good folds:

| Fingers open | 5 mm mesh | 1 cm mesh |
| --- | --- | --- |
| along the edge | 7 of 8 | 1 of 3 |
| at 45 degrees | 2 of 3 | 3 of 3 |
| across the edge | 5 of 8 | 3 of 3 |

So the advantage of turning the hand came from the coarse mesh, which can't be used to rank
grasps. Across the edge does gather less cloth (0.28 against 0.54), but the fold ends no
better. The folds keep opening along the edge. `--opening 45` or `90` turns the hand in the
garment folds (not in the short top's side folds), and `run_grasp_angles.sh` compares the
three on whole garments; there is no longer a strong reason to run it.

**Other garments, both robot designs (`run_garment_types.sh`).** The routines are written
by hand, one per garment type, in terms of LeHome's key points, and were tuned on one
garment of each type. LeHome has 33 distinct meshes: 11 long tops, 5 short tops, 12 long
and 5 short trousers (`--assets all`, or names such as `Seen_1,Unseen_0`). Dry runs
without cloth (one position each) on the taller lift and the pitch arms:

- Long tops and all trousers: every point reached, no collisions, on both.
- Short tops: the two largest (`Seen_0`, `Seen_5`) are partly out of the pitch arms' reach
  (missed by 4.5 and 17.8 mm; on `Seen_0` the arm also jumps and dips into the table).
  The taller design misses `Seen_0` by 2.4 mm.
- On all five short tops the pitch arms' hands don't both fit on the folded hem, so the
  one-hand fallback is used.

Short trousers are now moved nearer the robot when their far edge would lie beyond 0.54 m.
Before that the pitch arms reached only 4 of 10 of FoldNet's short trousers; now all 10
(`paper_fold.py --kinds pant_short`). Runs up to ab1755e have them further out.

The designs now have the left arm on a 45 cm post (`tall_onepost`, `pitch_onepost`), and
the script uses those. On the 0.75 m table that arm still gets down to the cloth. With
three garments of each type from LeHome and from FoldNet, both designs reach everything
on long and short trousers, and on long tops except one large FoldNet T-shirt on the
pitch arms. FoldNet's short tops, with longer sleeves than the one the routine was laid
out for, are out of reach on both, and so is LeHome's largest (`Seen_0`).

**Correction, 2026-12-30: garments in loose pieces.** 17 of the 33 garments come as 2 to 7 pieces
(back panel, waistband, pockets) that touch along their seams but aren't joined, so a piece could be pulled
away while LeHome's rule, which looks at six points, still passed the fold
(`docs/runs/loose_pieces_1229`). `garments.load` now joins them (`sew`): all 33 are one piece. **Every result
from before that is counted as published below; without the passes in which a piece ended over 5 cm
farther away than it started, the figures are:**

| runs | published | without those passes |
| --- | --- | --- |
| all 33, seed 0, first version (`types_1229`), each design | 23/33 | 21/33 |
| all 33, seed 1, tall design (`types_tall_seed1_1229`) | 23/33 | 21/33 |
| long trousers, `peak` carry, seeds 0 and 1, both designs | 48/48 | 44/48 |
| the same, low carry, seed 0 | 23/24 | 21/24 |
| long tops and trousers with the refusals (`refuse_others_1229`) | 51/56 | 47/56 |
| of those, short trousers | 10/10 | 8/10 |
| short tops and long tops | | unchanged |

They are all long trousers `Seen_4` (a small piece, in every run) and short trousers `Seen_0` (one of its two
panels, in every run).

**Folded again as one piece, the 17 pass at least as often** (`docs/runs/sewn_1230`, usual friction, no refusals, nothing came apart).
Together with the 16 garments that were always one piece, with the current folds:

| | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| long tops, seed 0 | 10/11 | 9/11 |
| short tops, seed 0 | 4/5 | 1/5 |
| long trousers, seeds 0 and 1 | 24/24 | 24/24 |
| short trousers, seed 0 | 5/5 | 5/5 |
| all 33 at seed 0 | 31/33 | 27/33 |

So the 48 of 48 for long trousers holds after all, now with whole garments. The long tops that fail (`Seen_2` on both, `Seen_9` on the pitch arms) end with
their hem corners too close together; the rule can't be met for `Seen_2`. Four of the five short tops still fail on the pitch arms.
`--resume` can't continue older recordings of the 17, because joining removes the doubled points.

**Results on simulated cloth** (RTX 3090, one position each, code 2026-12-29 17:48 UTC;
summary in `docs/runs/types_1229`): 23 of 33 pass on each design.

| | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| long tops | 8/11 | 9/11 |
| short tops | 2/5 | 0/5 |
| long trousers | 8/12 | 9/12 |
| short trousers | 5/5 | 5/5 |

Causes:

1. *Long trousers (7 failures).* Both cuffs land on the waistband with 2.5 cm or more to
   spare, but the crotch ends 2 to 5 cm nearer the waist than it lay, up to 1.2 cm past the
   rule. See "Long trousers" below.
2. *Short tops on the pitch arms, and `Unseen_0` on the tall ones.* When both hands don't
   fit on the hem, one hand mid-hem bunched it. Now one corner at a time.
3. *Long top `Seen_5`, tall.* The corners were pulled out to shoulder width, wider than the
   hem, and sprang back. Now limited to 1.1 times the hem's width (`--no-hem-clamp` for
   the old way).
4. *The two largest short tops, `Seen_0` and `Seen_5`*, are partly out of reach. Not fixed.
5. *Long top `Seen_2`* can't pass: the rule wants its hem corners 16.2 cm apart, and they
   are 14.8 cm apart when it lies flat.

*Second position* (seed 1, tall design, `docs/runs/types_tall_seed1_1229`): 23 of 33 again,
with 31 of the 33 giving the same result.

*Tops with the two changes* (seed 0, `docs/runs/fix_tops_1229`): 22 of 32 against 19 of 32,
none worse. Short tops went from 2 to 4 of 5 on the tall design (the fifth met the rule, but
an arm jumped on its way to park; `park()` now takes another way when the straight one
ends in a posture the arm can't take). They stayed at 0 of 5 on the pitch arms: carrying the
hem's corners one after the other drags the second one along, and the two largest are out of
reach.

*Short tops laid differently* (`--layout auto`). As laid so far, the pitch arms' hands don't
both fit on any short top's hem. `LAYOUTS` holds other ways for the garment to lie; the first
one both arms can fold without cloth is used, and if none fits it stays as it was. The first
set of layouts passed only 3 of 20 on simulated cloth (`docs/runs/shorttops_auto_1229`): they
were turned 45 to 80 degrees and left the shirt hanging up to 10 cm over the table's near edge,
which the check without cloth doesn't know about, and one shirt slid off. The layouts are now turned
20 to 40 degrees and kept wholly on the table. On simulated cloth
(`docs/runs/shorttops_auto2_1229`, two positions) that passed 8 of 10 on the tall design against
5 of 10 as before, and 1 of 10 on the pitch arms, the same as before.

*Refusing what can't be done.* In those runs the pitch arms still pushed their fingers into the
table and their arms into each other on the largest shirts, where the arm couldn't reach. The
robot now checks a fold before it touches the cloth, and every move before it starts, and stops
(`Refused`) if a hand would miss by more than 1 cm, the fingers would go into the table, the
arms would touch or an arm would jump. A refused run counts as failed. When a sleeve is just out
of reach it first tries up to 5 cm further in. Without cloth, on both designs: none of the 28
other garments is refused; with `--layout auto`, a layout fits in all 10 short-top cases on the
tall design and 5 of 10 on the pitch arms, which refuse 3 of the 4 cases of the two largest shirts.
On simulated cloth (`docs/runs/refuse_shorttops_1229`, two positions) the fingers never went into the table and the arms
never touched. Short tops passed 9 of 10 on the tall design, none refused, and 1 of 10 on the
pitch arms, which refused 3. So `--layout auto` is now the default for short tops.

*Friction matters, and the values here are guesses.* All results above use 0.25 between layers of cloth and 0.61 for cloth
on the table and on the fingers. With 0.5 between layers (and 0.4 on the table) only short trousers still
passed: long tops and long trousers slipped out of the fingers as they were lifted (`docs/runs/pull_1229`). On the grasp
bench (5 mm mesh, one try each; vertices per layer held once lifted, of about 75):

| cloth on cloth | on the table | on the fingers | fingers closed to | held |
| --- | --- | --- | --- | --- |
| 0.25 | 0.61 | 0.61 | 8 mm | 73 |
| 0.25 | 0.4 | 0.61 | 8 mm | 78 |
| 0.5 | 0.61 | 0.61 | 8 mm | 25 |
| 0.5 | 0.4 | 0.61 | 8 / 6 / 4 mm | 12 / 34 / 51 |
| 0.5 | 0.4 | 0.9 | 8 / 6 mm | 71 / 75 |

So the fingers must grip cloth clearly better than cloth grips cloth. Silicone would: static friction of 0.95 to 1.28 was measured
for a silicone gripper on five cotton fabrics ([CDATP](https://cdatp.journals.qucosa.de/cdatp/article/download/140/123/1267), table 2).
`--friction CLOTH TABLE FINGERS` sets all three.

**The pad and grippy scores below are not to be trusted** (`pads_1230`, `grippy2_1230`, `hemfirst_pads_1230`, the pads half of `hemfirst4_1230`): 5 or
more cloth points were stuck in the table in 126 of those 162 runs (50 or more in 56), against none of 62 at the usual friction for
joined long tops, trousers and shorts. Usual-friction short tops had it in about 19 of 46, nearly always gone by the end. Counts:
`docs/runs/table_sink_1231`. All are to be rerun with the fix (22483a4).

*Grippy all over is wrong, though.* With 0.5, 0.4 and 1.0, 42 of 66 whole garments passed, against 58 with the usual values
(`docs/runs/grippy2_1230`): long trousers 21 of 24, tops 12 of 32. The cloth is held all the way to where it is let go, but then it
sticks to the outsides of the opening fingers, and the hem comes back 2 to 7 cm. The grasp bench shows it too. A fourth number is the
friction of the fingers everywhere but on their inner faces, as with silicone pads on plain plastic fingers
(the simulation has one friction per finger, so it switches to that value when the hand starts to open):

| fingers, 0.5 between layers, 0.4 on the table | held at 1.2 / 1.5 cm in | came up with the open hand | edge off, over the middle 6 cm |
| --- | --- | --- | --- |
| 1.0 all over | 75 / 78 | 396 / 366 vertices | 4.0 / 4.8 cm |
| 1.0 inside, 0.6 outside | 74 / 76 | none | 2.4 / 2.6 cm |
| 1.0 inside, 0.4 outside | 69 / 72 | none | 2.2 / 1.5 cm |
| usual: 0.25 and 0.61, fingers 0.61 | 79 / 80 | none | 3.3 / 2.4 cm |

(5 mm mesh, one try each. Both designs have the same fingers and give the same numbers. While carrying with grippy insides, 2 to 8 triangles of cloth were
more than 1.2 mm inside a finger, so the hold may be a little flattered.) So: silicone on the inner faces only, with
nothing sticky on the outsides or tips.

Whole garments, one position (`docs/runs/pads_1230`; passes on the tall / pitch design, sides first for short tops):

| | 0.5, 0.4, inside 1.0, outside 0.4 | 0.5, 0.4, 1.0 all over | usual values |
| --- | --- | --- | --- |
| long tops, of 11 | 7 / 7 | 5 / 4 | 10 / 9 |
| short tops, of 5 | 3 / 1 | 1 / 2 | 4 / 1 |
| short trousers, of 5 | 4 / 5 | 5 / 4 | 5 / 5 |
| open hand left with cloth on it | 0 of 42 runs | 25 of 42 | |

Long trousers pass 11 of 12 on each design with pads (11 / 10 all over, 12 / 12 usual), so all 33 garments on both designs give 49 of 66 with pads, 42 grippy all over and
58 at the usual values.

*The friction between layers of cloth is still a guess, and it decides much of this.* It can be measured at home: lay one garment flat on a board, taped down, put a
folded one on top, and tilt the board until the top one slides. The friction is the height of the raised end divided by the horizontal distance it spans.

The long tops that still fail do so in the last fold. The hands spread the hem as they carry it, to take out
wrinkles, but they hold it 1 to 2 cm in from its corners, so on most shirts it ends up 1 to 3 cm wider than when it lay flat. Once let go it
springs back to between 65 and 110% of its flat width, and the rule wants its corners well apart. Spreading the hands only as far as the hem's flat
width didn't help: 12 of 22 against 14 (`docs/runs/hemflat_pads_1230`), so that option is gone. In both runs the corners come in by about 4 cm in all
while the hands open, so the cause is in letting go, not in the spreading. Not solved.

*Hem first* (`--hem-first`, short tops). On the pitch arms the hem is the
problem: once the sides are folded in it is 8 to 11 cm wide, both hands don't fit, and taking its corners one
after the other gathers it. Folding it up first, at full width, leaves room for both hands; each side then
follows with one hand. Without cloth, both designs do this for 4 of 5 shirts from two positions, the largest
one included. The fifth (Seen_5) can't meet the rule this way: its hem corners must stay 13.5 cm apart and
start 13.2 cm apart.
First run on simulated cloth, one position: 2 of 5 on each design (pitch arms before: 0, tall design: 4). On two shirts the
second sleeve ended too far out, because its fold line was drawn from shoulders that the first side had pulled askew. Both
lines are now fixed beforehand. That version passed 0 of 7, because it also took the sleeves 3 cm in from the end
and the rest doubled back, as the grasp bench had already shown. They are now taken 1.2 cm in. With that, and with
grippy insides and stickier cloth as above, 7 of 10 pass from one position: 4 of 5 on the tall design and 3 of 5 on the pitch arms
(`docs/runs/hemfirst_pads_1230`), against 3 and 1 with the sides first. From a second position it is only 4 of 10 (1 and 3), so 11 of 20 in all; sides first with pads
also passes 4 of 10 there (2 and 2), so 8 of 20 in all, 6 of the other 12 being refusals (hem first: none; `docs/runs/pads_1230`). `Seen_5` fails every time and `Seen_0` never does. In 7 of the 9 failures the sleeve ends lie too far apart: over all 40 sleeves the end
came to rest a median 4.6 cm short of the hand's target, 1.5 cm of it while still held and the rest from springing back once let go. The hands now carry each sleeve
1.5 cm further (`HEM_FIRST_PAST`). That should have made 13 to 16 of the 20 pass, but didn't:
9 of 20 did (tall 3, pitch 6), and the sleeve ends finished no closer on average (closer in 11 pairs of runs by up to 5.9 cm, further apart in 8 by up to 7.0;
`docs/runs/hemfirst4_1230`). Where a sleeve comes to rest varies far more than 1.5 cm, so carrying it further isn't the answer. Not solved.

*Which order is the default* for short tops therefore depends on the design (passes over two positions, of 10):

| | tall, sides first | tall, hem first | pitch, sides first | pitch, hem first |
| --- | --- | --- | --- | --- |
| usual friction (`refuse_shorttops_1229`, `hemfirst4_1230`) | 9 | 3 | 1 | 5 |
| 0.5, 0.4, pads (`pads_1230`, `hemfirst_pads_1230`) | 5 | 5 | 3 | 6 |
| the same, sleeves 1.5 cm further (`hemfirst4_1230`) | | 3 | | 6 |

So the tall design folds the sides first and the pitch arms the hem first; `--hem-first` and `--no-hem-first` choose otherwise. (The sides-first runs at the usual
friction had some garments still in pieces.) With hem first, `Seen_5` and `Unseen_0` still fail every time at the usual friction, and `Seen_3` ends only 2.5 to 4.5 cm across the shoulders,
which its rule allows but isn't a good fold.

*Ending at the table's edge* (`--edge-out 0.05`), so that the hand that puts the garment away can grip an
edge without first pulling the fold there (72 s a piece in `sim/clothes_storage`). Only the open
edge can stick out, the one the last fold is laid onto. The folded edge can't, because the cloth beyond it
has to lie on the table to be picked up. Long tops and short trousers are folded toward the robot and
stick out over the front edge; without cloth this works on both designs for 10 of 11 long tops (Seen_2
can't pass anyway) and 5 of 5 short trousers. Long trousers and short tops are folded sideways, with the same
motions as before, and stick out over the table's left edge, so the robot has to drive round to it.
**On simulated cloth 5 cm is too much for long tops:** 5 of 10 passed on each design, against 8 and 10 of 11 without. The
shoulders and collar already hang down when folding starts; they pull the shirt askew, and two shirts slid off
the table in part or whole. What sticks out droops, so it reaches only 2 to 3 cm beyond the edge. Long trousers over
the left edge did worse still, 1 of 6 on each design (`docs/runs/edge_out_1229`). So don't use `--edge-out` for these two.
For the folded edge there is `--pull OUT PRESS`: straight after folding, one hand presses on the pile
and pulls it over the front edge, about 8 to 10 s. The arms of both designs can do it for long tops
and both kinds of trousers (4 of each tried, without cloth). On simulated cloth
pressing does **not** move the fold (`docs/runs/pull_1229`, 24 runs): the fingertips slid over it. It can only work if
they grip the cloth better than the table does. Grippier fingertips (friction 1.0, with 0.5 between layers and 0.4 on
the table) didn't move it either, 0 to 1.5 cm in 6 runs (`docs/runs/grippy_pull_1229`).
`--pull OUT 0` takes hold of the two ends of the near edge instead and draws the fold out. That moves it
1 to 4 cm, but the layer on top slides and the fold opens: 11 of 12 met the rule before, 4 of 12 after
(`docs/runs/draw_out_1229`).

*Folding on a drop-leaf table* (`sim/clothes_storage`: the last fold ends with its edge about 4 cm past the hinge, on the raised
leaf, which then swings down). With the leaf up this is the same flat table, so the folds don't change; only where the hinge
runs under them matters. Worked out without cloth for all 33 garments (seed 0; the pitch arms refuse one short top), the same on both designs.
Distances from the robot's middle, with a leaf 26 cm deep and its bar 3.5 cm in front of that:

| | folded edge ends | hinge | leaf's front edge | cloth starts |
| --- | --- | --- | --- | --- |
| long tops | 39 to 41 cm, facing the robot | 43 to 45 cm | 17 to 19 cm | 25 to 28 cm |
| short trousers | 39 to 44 cm, facing the robot | 43 to 48 cm | 17 to 22 cm | 25 to 35 cm |
| long trousers | 2 to 4 cm to the robot's right | 0 to 2 cm to its left | 24 to 26 cm to its right | 16 to 23 cm to its right |

So the garments stay where they are in front of the robot, and it stands up to 5 cm closer to the table than the 22 cm used so far
(8.5 cm with the bar). There is room: the base's front is at 7 cm, and in the folds tried (5 garments per design) no arm part other than
the fingers came nearer than 5.9 cm to a table starting at 13 cm. For long trousers the robot stands with the leaf on its right, so one leaf
is enough: it stands at another side of the table. The *open* edge can't face the robot over this leaf, since that edge ends
at 23 cm; it can be had by standing with the leaf on the left (long trousers). Short tops lie turned by 20 to 40
degrees on the pitch arms, so their edge isn't parallel to the hinge; not worked out.
*How accurately the edge lands* (`fold_edge.py` on the 56 folds of `refuse_others_1229`, simulated cloth, one position; table in
`docs/runs/fold_edges_1230`). Middle of the edge against the plan, + = further onto the leaf; the last column is how far it would
stick out, aiming at 4 cm, with the hinge moved by the steady part of the miss:

| | miss | steady part | sticks out |
| --- | --- | --- | --- |
| long tops | -18 to +30 mm | none | 2.2 to 7.0 cm |
| long trousers | -23 to -9 mm | -17 mm | 3.4 to 4.8 cm |
| short trousers | +8 to +54 mm | +20 mm | 2.8 to 7.4 cm |

Long trousers miss by nearly the same every time, so the hinge can allow for it. The edge isn't straight, though: single strips of it are
up to 6 cm off in garments that were in one piece. The 14 garments of these 28 that were in loose pieces have to be measured again.
Not known yet: whether a whole garment's fold stays together when the leaf goes down.

*Folding on a tray.* The leaf and the shelf have been dropped for a thin tray in a recess of the table, its top level with the table and with friction 0.6,
on which the last fold ends (`sim/clothes_storage`). For the cloth that is the table simulated here (friction 0.61), so the results with the
usual friction hold for it as they are; the tray isn't modelled separately. What matters is where the folds end. Planned, seed 0, cm from the robot's middle:

| | nearest to furthest edge | right to left edge | folded edge |
| --- | --- | --- | --- |
| long tops | 39-41 to 57-59 | 14-17 right to 9-12 left | near |
| short trousers | 39-44 to 51-53 | 13-18 right to 7-14 left | near |
| long trousers | 25-26 to 41-43 | 2-4 right to 11-17 left | right |
| short tops, tall design | 29-32 to 45-52 | 3-9 right to 4-20 left | right |

On simulated cloth the folded edge ends elsewhere by -11 to +35 mm (long tops), +13 to +36 (short trousers) and -25 to -9 (long trousers), + = toward the
robot or to its right (the 28 joined garments' folds in `docs/runs/sewn_1230`).

*A straight, parallel folded edge* (`--square aim` or `even`, long tops and short trousers; off by default). The storage task now
prefers a shelf that is pushed in under the table top, whose front is straight. Long top `Seen_8` slid off it: its folded
edge ran 8 degrees askew to the table, of which about 5 came from how the shirt lay and the rest from one half of the crease
being pulled less far than the other. `aim` moves the two hands' drops so that both halves of the crease come equally near the robot. Without
cloth that leaves most long tops within 1 degree of the table's edge (1.6 to 5.5 before), and up to 6 when the shirt lies 8 to 9 degrees askew.
`even` also looks at the crease before letting go and lets the hand on the lagging side go up to 3 cm further. Both designs do this on a coarse
cloth without errors; whether the edge gets straighter on a fine one isn't known yet. `fold_edge.py` reports `askew_deg` and `spread_mm`.

*Long tops from other positions.* Up to 2026-12-30 the pitch arms had folded long tops from one position only. From a second one, 4 cm
further away, they refuse the last fold of 8 of the 11 (checked without cloth). Long tops now lie as near as in the first position (`FAR_EDGE`): all 11 are in
reach from five positions (seeds 0 to 4). The tall design had no such trouble. On simulated cloth from the second position nothing is refused, and
10 of 11 pass on each design (`docs/runs/toplong_seed1_1230`); from the first it was 10 and 9. `Seen_2`, which can't meet the rule, fails every time.

*Long trousers.* A first fix, carrying the leg round an arc, was wrong: 9 of 24 on the two
designs against 17 of 24 (`docs/runs/fix_trousers_1229`). It is gone. `leg_bench.py` (a leg-sized strip, no arm, CPU) reproduces both: the crease is pulled
to the waist while the hand comes down, and the crotch, 14.5 cm from the waistband, turns
over with it. Where it ends, in cm (one run each):

| carry | cuff let go 1.2 cm short | 3 cm short |
| --- | --- | --- |
| low | 11.6 | 13.3 |
| round arc | 10.4 | |
| up and down at a slant | 12.8 | 13.8 |
| `peak`: slant up, steep down | 12.6 | 14.5 (unmoved) |

On whole trousers (`docs/runs/trousers_short_1229`, 12 pairs, both designs, one position):

| carry | 1.2 cm short | 3 cm short | smallest room to a rule, 3 cm |
| --- | --- | --- | --- |
| low | 17/24 | 23/24 | -0.9 cm |
| `peak` | | 24/24 | 0.6 cm |

So letting go 3 cm short is what helps; the two carries are too close to tell apart. The
default is now `peak` at 3 cm. A second position (seed 1, `docs/runs/trousers_default_seed1_1229`)
passed 24 of 24 too, so 48 of 48 over both designs (in 4 of them `Seen_4` lost a piece; run again as one piece, it passed all 4). Much more than 3 cm would start to break the rule on how
near the cuffs must be to the waistband.

*Did cloth pass through cloth?* `tangle_check.py RECORDING.npz` counts the cloth edges that pass through other cloth over
time, and where. Layers pushed through each other stay tangled and hold on to one another, which spoiled the first tests of
adult trousers ([adult_1230](../../docs/runs/adult_1230/README.md)). The same trousers once settled: 1838 crossings with 5
iterations, 96 with 20.

*Were the fingers through the cloth?* Newton keeps the cloth's points out of the fingers, not
the faces between them, so a finger can cut through (found on a 1 cm mesh in
`sim/clothes_storage`). `stab_check.py` looks for it in recordings. A sheet put through a
finger on purpose reads 7 to 10 mm deep. Over all 209 pinches of these 66 runs, passing runs
stay at or under 2.6 mm while gripping and 1.6 mm after letting go, which is the soft contact
giving way. Clear cuts (5 to 8 mm) are only in the pitch arms' short tops `Seen_0` and
`Seen_5`, which failed anyway; the tall design's `Seen_5`, also a failure, reads 3.7 mm. So no
pass rests on this flaw. LeHome's meshes have about 4.5 mm between points.

The other misses are 0.1 and 0.5 cm on long tops. 

**CPU runs at about 1000 vertices (seed 0, one at a time), for reference:**

- Short top: different versions each got parts right. The hem-onto-shoulders fold
  passed once, once the release point moved above the stack of layers. Each sleeve fold
  has failed at least once, with the cloth slipping out of the fingers or springing back.
- Long trousers: one cuff lands on the waistband (3.6 cm, rule ≤ 11 cm). The other slips
  out of the fingers partway through the 30 cm one-arm carry. (No recording was kept. It
  reads like the arm jump described above.)
- Long top and short trousers: run later at 500 to 4,000 vertices. They fail on these
  meshes too (see "The arms can't jump" and "Letting go" above).

What fixed real failures so far: release above the cloth already lying there (lower, the
fingertips sink into the layers and pull the fold open on the way up; see "Letting go" for
how far that had and hadn't been done). Grab sleeves
3 cm in from the end. Lower bending stiffness (`--bend 1`) helped on the simplified
meshes only; the default is back to 5.0, which passed at full resolution. The wrist only
turns ±90°, so each hand can work either way round; choose which once per fold, for the
whole path (choosing again at each point is what made the arms jump).

## What LeHome's data and FoldNet add (2026-12-29)

The question was whether *where to grab* and *how to grab* can be taken from other
people's work, leaving the arm motion to our planner.

**LeHome's demonstrations** (`lehome_grasps.py`). Its data and the winning policy
([lehome_solution](https://github.com/IliaLarchenko/lehome_solution)) work in the joint
angles of two SO-101 arms, so there is no grasp model to lift out. Forward kinematics turns
the 1,000 released episodes into 3,250 grasps with a hand position, checked against their
top-camera video. Median, and the middle half:

| | LeHome | Ours |
| --- | --- | --- |
| fingertips above the table | 1.2 mm (0.8 to 1.6) | 1 mm |
| gripper opening coming down | 5.8 cm (5.3 to 6.7) | 4 cm |
| lean from straight down | 9 degrees (3 to 14) | 0 |
| opening direction, 0 = across the carry | 22 degrees (10 to 37) | 0 where it can |
| closing to letting go | 0.9 s (0.7 to 1.1) | 3 s or more |
| height above the table when letting go | 7.5 cm (4.6 to 9.7) | about 1 cm above the stack |

For tops, the grasp is about 2.5 cm inside the garment's edge (first grasp of each arm,
from the outline in the first picture, about 200 episodes, one-off script not kept; the
outline fit failed for trousers).

**Do those grasps suit our fingers? No** (`grasp_sweep.py`). Each grasp is repeated with the
hand off by up to 3 mm, 4 degrees of yaw and 3 of lean, on the bench's loose patch with a
5 mm mesh. Good = edge within 2.5 cm of a clean fold and no cloth left on the hand.
On hal, 8 tries each ([docs/runs/grasp_sweep_1229](../../docs/runs/grasp_sweep_1229)), stock
fingers (`tall_onepost`, `pitch_onepost`, `tall_stock_gripper`, `pitch`):

| Grasp depth | Let go above the cloth | along the edge (ours) | 45 degrees | across |
| --- | --- | --- | --- | --- |
| 1.2 cm (ours) | 1.2 cm (ours) | **8 of 8** (6 beyond doubt, see below) | 5 | 4 |
| 1.2 cm | 6 cm (like LeHome) | 0 | 0 | 2 |
| 2.5 cm (like LeHome) | 1.2 cm | 0 | 0 | 1 |
| 2.5 cm | 6 cm | 0 | 0 | 0 |

So the bench gives no reason to change our depth, height or angle. A 1 cm mesh gives a
different order (turned hands looked best), so don't rank grasps on that mesh.

*Fingers through the cloth.* Newton keeps only the cloth's points out of the fingers, so a
finger can cut through between them. `grasp_sweep.py --check` over all 192 recordings:

- The wide pads (`tall`) were through the cloth while carrying it in 93 of 96. Cloth came up
  with the open hand in 30, and a pad was still through it in all 30. So **the pads' scores
  and their "cloth came up" counts say nothing about real pads.**
- Stock fingers were through it (over 1.2 mm deep) half-way through the carry in 24 of 96, and
  never once opened or leaving. Of the 8 good folds with our grasp, 2 are among the 24. So
  letting go is sound, and the hold is sound in 6 of 8.
- `stab_check.py` and `carry_check.py` count depths over 2 mm. The pads are 4 mm thick, so a
  pad through the cloth reads at most 2.0 mm there and isn't counted. `through()` in
  `grasp_bench.py` uses 1.2 mm.
- With the fingertips 3 mm above the table instead of 1 mm (`--grab-height`), no finger was
  through the cloth once it was carried. Stock fingers still held it every time (49 to 61 of about 73
  points), but only 2 of 5 folds along the edge were within 2.5 cm (1.8 to 3.5) and 3 of 3
  across it (0.5 to 2.2). The pads all but lost it along the edge (9 of 52 points, 1 try) and
  held half as much across (1 try). So the 8 of 8 needs the fingertips pressed right down,
  which a real hand has to do by touch.

**A camera in place of known key points.** A small network trained on LeHome's first
pictures, to point at where each arm first grabs, is within about 1 cm on garments it was
trained on (32) and 2 to 7 cm on the 8 it wasn't. Always guessing the same spot gives 3 to
7 cm. Too few different garments. FoldNet's thousands of shapes are the better source for
this, but they need rendering first. Not kept in the repository.

**FoldNet** ([code](https://github.com/chen01yx/FoldNet_code),
[garments](https://huggingface.co/datasets/Bowie375/FoldNet), CC BY 4.0). Its simulated
gripper has no fingers: it fixes every cloth point near the hand to the hand. So it says
nothing about *how* to grab. Its garments and its folding order are useful. The code
has no licence, so none of it is copied here.

- `foldnet.py` loads its garments as ours. The file's panels aren't joined at the seams;
  the loader joins them.
- `paper_fold.py` runs our routines and arms on any garment with ideal cloth (each flap
  mirrored over its fold line). It tests the plan, not the cloth. Passing everything (shape,
  reach, arms apart, no jumps), 10 garments of each type except where noted:

| | tall_stock_gripper | pitch |
| --- | --- | --- |
| FoldNet long tops | 10 | 9 |
| FoldNet short tops, our three-part fold | 0 | 1 |
| FoldNet short tops, `fold_top_foldnet` | **10** | **9** |
| FoldNet long trousers | 10 | 9 |
| FoldNet short trousers (pitch: 4 before the layout fix in fe0d5cf) | 10 | 10 |
| LeHome long tops | 9 | 9 |
| LeHome short tops (5 meshes), our three-part fold | 4 of 5 | 3 of 5 |
| LeHome short tops, `fold_top_foldnet` | 3 of 5 | 3 of 5 |

`fold_top_foldnet` turns each sleeve over about the shirt's side, so that it lands where its
own length puts it, then lays the hem on the shoulders. Our three-part fold was laid out for
a 13 cm wide shirt with 3 cm sleeves; FoldNet's are about 26 cm wide with 9 cm sleeves, and
the arms can't reach or get in each other's way. Neither routine covers every shirt.
`tall_onepost` and `pitch_onepost` give the same 10 and 9 with `fold_top_foldnet` on FoldNet's
short tops.

On simulated cloth (3.5 mm mesh, hal, `tall_onepost` and `pitch_onepost`), distance between
the sleeve ends at the finish, the limit that every failure but one broke:

| | `tshirt_sp_0` (limit 18.1 cm) | `tshirt_sp_2` (limit 15.2 cm) | `hooded_close_0` (limit 16.2 cm) |
| --- | --- | --- | --- |
| sleeves grabbed 3 cm in | 25.9 / 30.2, fail | 25.9 / 26.1, fail | not run |
| 1.2 cm in (`SLEEVE_INSET`) | 17.2 / 16.3, **pass** | 19.1 / 21.3, fail | 19.3 / 17.6, fail |
| 1.2 cm in, laid 1.5 cm further (`SLEEVE_PAST`) | 9.2, **pass** / 14.9, fail | 19.2 / 21.8, fail | 15.3, **pass** / 17.6, fail |

| the same, drawn back 3 cm (`--sleeve-drag 0.03`) | 18.3 / 14.2, fail | 16.4 / 19.3, fail | 17.3 / 19.8, fail |

(One run each, so differences of a few cm may be chance. `tshirt_sp_0` on `pitch_onepost`
missed only its left shoulder-to-hem limit, 9.4 cm, in the last two rows: 9.5 and 10.2.)

*Why the sleeve ends finish short.* The hand carries the cloth over but doesn't turn over
itself, so the strip between the fingers and the edge stays pointing back the way it came,
doubled under the flap. The edge then lies one grab depth short of the fingers instead of
one beyond them: at 1.2 cm in, 2.4 cm short. It is there at every sleeve's lay-down in the
twelve runs' traces, and in the grasp bench (its `flat` column: 1.5 = flat, -1.5 = doubled
back). At 3 cm in it cost 6 cm. On letting go it sometimes springs flat, sometimes not.
Laying the sleeve further doesn't cure it: `tshirt_sp_2`'s sleeves are too short for that
and come straight back.

Bench, stock fingers, 5 mm mesh, 6 tries each, cm from a clean fold:

| | middle of the edge | worst corner | doubled back? |
| --- | --- | --- | --- |
| 1.2 cm in | 1.7 | 5.0 | yes |
| 0.6 cm in | 2.1 | 5.5 | mostly |
| 1.2 cm in, laid 3 cm past and drawn back (`--sleeve-drag 0.03`) | 1.6 | **2.7** | yes |

Drawing back doesn't unroll the strip. The fold landed more evenly on the bench, but on whole
shirts it was no better: 0 of 6 passed against 2 of 6 without. So it stays off, and none of
these versions is ready to replace the three-part fold. 
*Tipping the hand over with the cloth doesn't help either* (`grasp_bench.py --lean 30
--lean-drop -60`: the fingers come in pointing 30 degrees into the cloth and leave pointing 60
degrees back). Stock fingers, 5 mm mesh, 23 tries over nine pairs of angles and three
depths, no finger through the cloth once it was carried:

- Starting within 20 degrees of straight down: the strip stays doubled back or nearly so.
- Starting at 30 degrees, 1.2 cm in: the strip does come out flat (`flat` 0.4 to 1.0 instead of
  about -1.3), but the hand holds a third as much cloth, and the edge lands 2.6 to 3.0 cm off
  against 1.1 to 3.2 without tipping (same three hand errors).
- Starting at 45 degrees or more, or grabbing 1.8 or 2.5 cm in: the cloth slipped out in 11 of 13.
- A first look at the arms (IK only, not followed up): `tall_onepost` managed about 15 degrees
  where sleeves are grabbed and laid, `pitch_onepost` none that the solver found.

So it wasn't tried on whole shirts. Untried: the other hand smoothing the strip out.

`tshirt_sp_2`'s limit is hard to meet even so: a perfectly flat fold leaves 0.9 cm to spare
without `SLEEVE_PAST`. The limits here are LeHome's median shares put on FoldNet's shapes,
not FoldNet's own.

`run_foldnet_tops.sh cuda:0` does three such shirts on both designs.

## What driving the arms kinematically hides

In both scripts the arm joints follow their planned path exactly, whatever the cloth
does, and the fingers hold the cloth only through contact friction. So the sim doesn't
show:

- **Motor limits.** No torque or speed limit on any joint. Cloth is light (tens of grams
  here), so torque is unlikely to matter for folding. Speed and acceleration could. Each
  run now reports its fastest joint, and one over 10 rad/s fails as a jump (see "The arms
  can't jump"). The planned moves peak at 1.7 to 3.4 rad/s, against about 5 rad/s for an
  unloaded STS3215, so some are still faster than the real arm would manage under load.
- **Grip force.** The fingers close to a fixed 8 mm gap rather than squeezing with a set
  force. Whether the real gripper's force holds a single thin layer, or pinches two
  layers when it should take one, isn't tested.
- **Position error.** The real arm sags and overshoots by millimetres. Grasps here aim
  1 to 2 cm from an edge, so a few millimetres of error can mean missing the cloth.
- **Cloth pulling back.** The cloth can't push the arm off its path.
- **Arm against arm, fingers against table.** Newton doesn't collide the robot with
  itself or with the table. Both are now measured in MuJoCo from the recorded poses (arm
  to arm, fingertips to table top), and a run with an overlap fails. Other links against
  the table are still unchecked (the wrist housing stays 7 cm above the fingertips with
  the hand pointing down).

All three flaws found so far (arms through each other, fingers in the table, arms
jumping) were of this kind, and none showed in the pass rule or was obvious in the
videos. The remaining check of this kind is cheap: replay the recorded joint paths (`qpos`
in the .npz) in MuJoCo with AhaRobot's real actuator limits and report peak torque,
acceleration and tracking error. Grip force needs a force-controlled finger in the cloth
sim, which is a bigger change.
