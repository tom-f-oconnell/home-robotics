# Clothes storage: pairing socks and putting folded clothes away

First simulation of two jobs that come after folding: find the socks that belong together,
and put each folded garment where its kind is kept, facing the same way as the others.
MuJoCo, runs on a CPU (`pip install -r requirements.txt`; rendering needs `MUJOCO_GL=egl`).
Only `carry_bench.py` needs the Newton environment from `sim/laundry_folding`.

| File | What |
| --- | --- |
| `socks.py` | Finds socks in one picture from above, pairs them, sets doubtful pairs aside. Works on any photo |
| `sock_scene.py`, `socks_eval.py` | Simulated socks, and the scores below |
| `dresser.py` | A dresser with four drawers, folded clothes in them, a side table, and the robot |
| `storage_map.py` | Learns from the head camera what is kept where and which way it faces, and picks a spot |
| `tray_eyes.py`, `drawer_eyes.py`, `run_eyes.sh` | The robot finds its own place, the tray, the fold, the drawer and the clothes in it by camera (`--eyes`); and the scoring run |
| `put_away.py` | The robot opens the drawer, looks in, picks up the garment, lays it down, closes the drawer |
| `carry_bench.py` | Newton cloth: does a finished fold survive being picked up and carried by one hand? |
| `two_hands_reach.py` | Which drawers both hands can reach while holding a garment together |
| `two_hands.py` | Both arms carry and lay the garment together (`put_away.py --two-hands`) |
| `drop_in.py` | One hand drops socks or underwear loose into their section of the top drawer |
| `sock_tube.py` | Joining a pair of socks with a short loose tube (being tried) |
| `sock_open.py` | Opening the cuff of a sock that lies flat, for the tube |
| `sock_slide.py` | The same by sliding one flat sock into the other (set aside) |
| `sock_join.py` | Joining a pair of socks: one gripper opens a cuff, the other pushes the second sock in (being tried); `run_socks.sh` on a GPU |
| `bag.py`, `compare_routes.py`, `base_top_reach.py` | Carrying laundry in the IKEA bag, where to fold, and what the arms reach over the robot's own base |
| `shelf_bench.py`, `run_shelf.sh`, `plate_bench.py` | Newton cloth: a pull-out shelf, a table leaf or a slippery plate that leaves the fold's edge sticking out |
| `run_release.sh`, `run_two_hands.sh`, `run_jaws.sh`, `carry_check.py` | `carry_bench.py` on a GPU, and the check that no finger went through the cloth |

> **All cloth scores on this page are unconfirmed (2026-12-31), except those marked "Latest" in the tray section.** The cloth simulation ignored contact between cloth that starts less than 5 mm apart. The layers of a fold do, so they could
> pass through each other: recordings show thousands of such crossings, in neat piles and in whole garments. This affects every test on cloth here: the tray (16 of 16 and 6 of 6), one hand, two hands, the jaws,
> shelf, leaf and friction. The neat four-layer pile of the benches also had a mistake of its own: it started with one fold passing through another layer (fixed 2026-12-31, `carry_bench.folded`). Whole garments didn't have that one. They'll be rerun with the corrected setting. First recheck (20 x 22 cm pile, friction 0.25, 1 cm mesh, one run, corrected solver of 48f4faf): the pile stays whole and doesn't shift on the tray, no lasting crossings, but it lands 2.3 cm out of place on average, just over the 2 cm aim. It slides about 2.5 cm down the sloping tray before the fingertips press. The scores of robots with garments that can't unfold, the drawer map and the socks don't use this simulation.

## Sizes: large men's clothes

Since 2026-12-30 the clothes are the sizes of a man who wears large tops, 32 x 34 trousers and low-cut ankle socks for shoe sizes 8 to 12 (`dresser.TYPES`, `sock_scene.py`).
Folded sizes in cm, along the folded edge x away from it x thickness. They are estimates from typical flat sizes (T-shirt 56 x 73 cm, trousers 113 cm long), not measurements:

| | lying flat | standing on its edge (width x height x thickness) | mass | before |
| --- | --- | --- | --- | --- |
| T-shirt | 28 x 25 x 2.5 | 28 x 12.5 x 5 | 0.19 kg (0.42 lb) | 20 x 22 x 2 |
| trousers | 28 x 29 x 4 | 28 x 14.5 x 6.5 | 0.55 kg (1.2 lb) | 18 x 26 x 2.6 |
| sweater | 30 x 28 x 5 | 30 x 14 x 8.5 | 0.50 kg (1.1 lb) | 25 x 25 x 3.6 |
| underwear | 15 x 13 x 1.6 | 15 x 8 x 2.8 | 0.08 kg (0.18 lb) | 12 x 12 x 1.4 |
| pair of socks | 9 x 12 x 2 | 9 x 9 x 2.8 | 0.045 kg (0.099 lb) | 9 x 13 x 2.2 |

The drawers stay 74 x 40 cm inside and 15 cm high; IKEA's 80 cm wide MALM chest is 43 cm deep inside.

Results in these sizes, on homes 60 to 63, which weren't used before:

| put away | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| `--tray`: T-shirts, trousers and sweaters that lie flat | 6 of 8 | 5 of 8 |
| `--gripper clothes_jaws`: all five kinds, flat or standing, homes 60 to 62 | 12 of 15 | 11 of 15 |

- Tray: all misses but one had no way found. The other T-shirt was laid facing the wrong way, because the robot misread how the others lie (since fixed, see "Where clothes go"; not rerun).
- Jaws: of the 7 misses, 3 were socks with no collision-free way, 2 sweaters pushed off others or themselves, 1 pair of trousers was dropped and 1 pair of socks pushed others.
- Four trials with thick standing clothes counted as misses at first, because the scoring added half their thickness to their height. Three were run again and passed. The fourth
  (`tall_onepost`, trousers) is counted as passed from its recorded numbers.
- These garments can't unfold, and for the jaws that matters, see below.

Checked against real clothes, measured from photos with a tape measure in them (about 5% uncertain): a men's L T-shirt is 58 cm wide and 70 long (here 56 x 73), trousers are 110 cm
long and 28 wide with one leg on the other (here 113). A button shirt is 52 x 74, shorts 44 long and 26 wide when halved, a thick quilted pullover 69 long with 61 cm sleeves.

**Cloth of this size** (`run_adult.sh` on the 3090, docs/runs/adult_piles_1230: neat four-layer piles, no robot arm, one run each; aim: cover 0.8 or more and spread under 2 cm):

| | cover | spread | meets the aim |
| --- | --- | --- | --- |
| tray: 28 x 25, 28 x 29 and 30 x 28 cm, two frictions each | 0.92 to 1.01 | 1.0 to 1.6 cm | 6 of 6 |
| 12 cm jaws: 28 x 25, 30 x 28 cm | 0.58, 0.55 | 3.6, 4.3 cm | 0 of 2 |
| 12 cm jaws: 28 x 12.5, 30 x 14 cm (folded once more, to stand) | 0.75, 0.71 | 2.5, 3.1 cm | 0 of 2 |
| stock fingers: 28 x 25, 28 x 12.5 cm | dropped, 0.54 | -, 5.1 cm | 0 of 2 |

So the jaws that worked for a 20 x 22 cm fold are too narrow for these. Their drawer scores above only say that the arms can reach, not that the clothes arrive neat. For T-shirts, trousers and
sweaters the tray is the only way here that keeps them folded, and it needs drawers where they lie flat.

Cloth can sink into the simulated table and stick there, which would hold a fold in place. Checked with `sink_check.py` on 2026-12-31 for the 48 recordings of docs/runs/tray_all_1230,
tray_tops_1230, adult_piles_1230 and jaws_1229: one ends with a single point more than 2 mm inside the table, in a variant that had failed and isn't used (3.5 cm hanging over, `--sweep`).

**All scores further down, except for socks and "Where clothes go", are for the smaller sizes.**

## Arranging the drawers for the robot (`--arranged`)

With random dressers the cheaper robot (`tall_onepost`) put away only 29 of 120 garments (homes 60 to 83, exact positions). Why:

| Where the garment belongs | Put away |
| --- | --- |
| standing on its edge (the tray can only lay things flat) | 0 of 47 |
| lying flat in the bottom drawer (out of reach, or the base meets the open drawer) | 0 of 24 |
| lying flat in one of the upper three drawers | 29 of 49 |

So the biggest gain costs nothing: **store everything lying flat, with the folded edge to the front, in the upper three drawers.** (The scores below still had it facing front or back; since 2027-01-01 `--arranged` always uses the front.) Small things (socks, underwear) lie beside the T-shirts in the top drawer;
trousers and sweaters each have the middle of a drawer below it. The bottom drawer is for things the robot doesn't handle. `dresser.random_home(seed, arranged=True)` makes such dressers.

| `tall_onepost`, exact positions, arranged | T-shirts | sweaters | underwear | socks | trousers | all |
| --- | --- | --- | --- | --- | --- | --- |
| homes 84 to 91, code as before | 8/8 | 5/8 | 6/8 | 6/8 | 5/8 | 30/40 |
| homes 92 to 99, first fixes | 8/8 | 7/8 | 7/8 | 3/8 | 5/8 | 30/40 |
| **homes 100 to 107, all fixes, not used for adjusting anything** | 8/8 | 8/8 | 7/8 | 8/8 | 5/8 | **36/40** |
| homes 100 to 107, all fixes, *not* arranged | 3/8 | 3/8 | 5/8 | 0/8 | 3/8 | 14/40 |

What was fixed in `tray_put.py`:
- The fold's far end caught on the handles of the closed drawer above. It now comes down 3 cm further in front of it.
- Beside socks the left hand's wrist met the tray before its fingertips reached the cloth, so nothing held them. Such hand poses are now refused, and small pieces are held nearer their middle.
- Trousers and sweaters slid down the tilted tray, because the fingertips pushed its far end down. They're now held 20 cm from that end, nearer the handle. Pressing harder made it worse (0 of 8 trials).
- The pressing hand gives way above 30 N (6.7 lbf); before, it reached 80 to 127 N (18 to 29 lbf) when the trousers were pushed 8 to 11 cm sideways.

What's left is mostly trousers, the heaviest piece: in the 3 misses of the last set the fingertips lost them while the tray was in the air, and they ended 8 to 10 cm too far forward.

Limits: the garments can't unfold or slide layer over layer, positions are exact (no `--eyes` yet with arranged dressers), only folded edges facing front or back were tried, and only one dresser size.

```bash
MUJOCO_GL=egl python sim/clothes_storage/put_away.py --tray --arranged --robot tall_onepost --homes 100,101,102,103,104,105,106,107 --workers 4 --out arranged.jsonl
```

## Two corners, one in each hand (`--two-hands --arranged`)

No tray: each hand takes the folded side 2 or 4 cm from a corner, carries the fold hanging, and lays it in the drawer with the folded side at the
front. The hands may tilt up to about 60 degrees while the cloth is laid down, since it hinges where it's held. That's what makes room for the wrists.

**No two parts of the robot may touch** (checked since 2027-01-02). With that check, homes 128 to 135 and, never used before, 140 to 142: **33 of 33**
(11 each of T-shirts, sweaters and trousers), at most 3.2 cm from the right spot, 1.8 cm typically, about 190 s a garment with the drawer.
Before, 2 of the first 3 dressers failed it: the arms leaned on each other with up to 63 N (14 lbf). What it took:

- planned motions keep 1 cm between any two parts of the robot, and the left arm is folded away before the right one pushes the garment back and closes the drawer;
- a fold that lands on others turns both wrists by up to 0.5 rad, far more than that 1 cm, so the plan leaves room for turned wrists;
- the plan had looked at closed fingers. Around a fold, and opening to let go of it, they are wider and pushed the drawer shut by 10 cm.

**A thick pullover belongs in the top drawer.** There, with nothing above it to lean on: 10 of 10 (`--top`, homes 221 to 230, never used before, exact positions). In a lower
drawer 0 of 3: it leans on the drawers above, and its weight turns the wrists by up to 0.9 rad. Shorts (26 x 22 x 3 cm) on homes 128 to 135: 8 of 8 with the check.

The tables below are from before the check, so their runs include some in which the arms touched each other. They don't count as passes:

| `tall_onepost`, exact positions, arranged dressers, drawers that stay open (`--drawer-stays`) | T-shirts | sweaters | trousers | all |
| --- | --- | --- | --- | --- |
| two corners, homes 128 to 135 (never used while adjusting) | 8/8 | 8/8 | 7/8 | **23/24** |
| two corners, homes 100 to 107 | 8/8 | 8/8 | 8/8 | 24/24 |
| two corners, homes 110 to 115 | 6/6 | 6/6 | 6/6 | 18/18 |
| tray, homes 100 to 107 (folded side front or back, drawers that slide easily) | 8/8 | 8/8 | 5/8 | 21/24 |

Other folds, drawers as above (`--fold`; the pullover's height is a guess, the rest follows measured clothes):

| | homes 128 to 135 | homes 136 to 139 |
| --- | --- | --- |
| shorts, 26 x 22 x 3 cm, 0.3 kg (0.7 lb) | 7/8 | 4/4 |
| thick quilted pullover, 30 x 28 x 6.5 cm, 0.65 kg (1.4 lb) | 8/8 | 4/4 |
| T-shirt and trousers, usual size | 15/16 | 8/8 |

Typically 1.2 cm from the right spot (at most 2.1 cm, the pullover 2.5 cm) and about 2 minutes a garment, drawer included. Both misses (home 131, trousers
and shorts) had one cause: the robot misread the trousers already there as facing left. Since every fold is stored with its folded side in front, it now takes that as
given with `--arranged`, and both pieces went in (rerun of that home only; homes 136 to 139 are with this change). Arranged dressers differ little: same dresser, same
layout, only the contents, their order and a few cm of position change, so the scores say nothing about other dressers.

Three mistakes only showed once the drawers stopped giving way (with easily sliding drawers it was 17/18 and 23/24, partly by luck):

- the hanging fold caught on the handles of the drawers above: the hands now keep 10 cm plus half the fold's thickness away from them;
- the wrist leaned on the drawer's front while pushing a garment to the back: the whole push is now checked, also 1.5 cm lower;
- the base crept back by up to 10 cm, because a simulated base told to stand still gives way to a steady push. Here its wheels hold their place (`stand_firm`).

A drawer that does slide on a real dresser could be stopped by a loose wedge. Loose tools that can be put away are preferred over fixed ones.

Since the arms moved 15 to 20 mm out to make room for touch sensors, homes 128 to 135 give 24/24 (with the facing fix above).

**On cloth** (`run_corners.sh` on a 3090, 7 mm mesh, one run each, folds 28 x 25 cm unless stated; 1.00 would be landing on just its own area):

| | held by the folded side: opened, covers | held by the open side: opened, covers |
| --- | --- | --- |
| one hand in the middle | 6.9 cm, 0.55 | 6.4 cm, 0.62 |
| two hands 14 cm apart | 4.0 cm, 0.87 | 2.5 cm, 0.92 |
| two hands 24 cm apart, near the corners | 3.2 cm, 0.91 | 1.7 cm, 0.99 |
| the same, grippier cloth | 2.6 cm, 0.89 | 1.7 cm, 0.95 |
| 30 x 28 cm, 26 cm apart | 2.0 cm, 0.87 | 1.3 cm, 0.93 |
| 28 x 29 cm, 24 cm apart | 2.0 cm, 0.85 | 1.7 cm, 0.99 |

In those runs the cloth stretched far too easily. The main cases again with stiffer cloth (`CASES=main run_corners.sh`, one run each,
[results](../../docs/runs/corners_0102/corners_stiff_24cc5be_carry.csv)):

| stiffer cloth | opened, covers | places where cloth passed through cloth |
| --- | --- | --- |
| 28 x 25 cm, one hand, folded side | 11.1 cm, 0.64 | 213 |
| 28 x 25 cm, two hands 24 cm apart, folded side | 2.0 cm, 0.96 | 19 |
| the same, open side | 2.1 cm, 1.06 | 6 |
| 30 x 28 cm, two hands 26 cm apart, folded side | 2.2 cm, 0.89 | 22 |
| 28 x 29 cm, two hands 24 cm apart, folded side | 1.8 cm, 0.92 | 5 |

So two hands near the corners keep a fold together and one hand doesn't. Which side they hold makes little difference; the drawer trials hold the folded side.
The folded sides stay within 0.3 cm in the fingers. Cloth passed through cloth in about 200 places with one hand and 2 to 59 with two, so the one-hand figures are the least certain.

Limits: in the drawer trials the garments are stiff plates on hinges, which can't crumple or lose a layer, and on cloth there is no drawer. The fingers start round the edge:
getting hold of a fold lying flat on a table isn't part of this. Positions are exact: `--eyes` only works with the tray.

```bash
MUJOCO_GL=egl python sim/clothes_storage/put_away.py --two-hands --arranged --drawer-stays --robot tall_onepost --homes 128-135 --types tshirt sweater trousers --workers 4
```

## Socks and underwear: dropped in loose, one hand (`drop_in.py`)

These aren't folded or stacked. One hand holds the piece over its section of the top drawer and lets go; the section already holds 3 to 8 loose
pieces. Good = nothing hangs over the drawer's front, the drawer closes, and the piece is then in its section. `tall_onepost`, exact positions,
about 100 s each, opening and closing the drawer included:

| no two parts of the robot touching, no dividers in the drawer, homes 161 to 180 (never used before) | put away |
| --- | --- |
| underwear, unfolded (33 x 33 cm flat, estimated from a photo), held by its middle | **20 of 20** |
| socks, 9 x 12 cm | **20 of 20** |

- **How it is held decides it.** By one edge, it hangs 33 cm down and ends up over the front (0 of 4). By the middle it opens out as it lands, the way the
  fingers open. Sideways, that is into the next section: on homes 146 to 160 only 7 of 15 pieces were put away. Front to back, where there is room, all were.
  An earlier 24 of 24 here (homes 100 to 123) mixed both ways and was partly luck.
- **What sticks up is pushed down** with the open fingers before the drawer is closed, up to four times. Before, a piece propped up against a wall could jam the drawer.
  Without `--eyes`, where it sticks up is taken from the simulator, to about 1 cm.
- Dividers between the sections (`--dividers`, boards 10 cm high) didn't reliably help a piece that opens out sideways: both pieces put away on 12 of 15 dressers, then on
  7 of 14. With the better hold they weren't needed.
- The underwear is a strip of seven hinged plates, which props itself up more than cloth would, and its halves pass through each other.
  What lies in the drawer already is stiff pieces. Not covered: finding the middle of a rumpled piece and picking it up from a pile (it starts
  at a table's edge, ready to grip).

```bash
MUJOCO_GL=egl python sim/clothes_storage/drop_in.py --homes 161-180 --workers 4
```

## Joining a pair of socks (`sock_join.py`, being tried)

So that a pair stays together in the drawer, without clips or other parts. One sock stands on the table with its opening up. One gripper goes into
the cuff and opens to stretch it, then leans away. The other pokes the second sock in, toe first, held 1 cm from the tip. The first
slides out, and the cuff closes on what's inside.

- Two fingers stretch the cuff into a slit about 12 x 3 cm. A bunched sock doesn't fit in from above, and the first gripper is in the way: 0 inside.
  Leaning the first gripper away and poking the toe in first left 44% of the second sock inside after both hands let go.
- Lifted by the first sock alone, the second came along. **Not confirmed**: that was one run on a coarse mesh (1.2 cm), in which cloth passed
  through cloth, so the two may have hung together by their tangled meshes. `run_socks.sh` repeats it on a fine mesh on a GPU.
- **Repeated on finer meshes with cloth that stretches less, it failed every time.** An error in the first fine runs (the first sock floated) explains six of
  them. Without it, a third of the second sock goes in with no cloth passing through cloth, but it comes out again with the hand that brought it: when the
  first hand leaves first, when the cuff is kept stretched until the second hand is out (`--stays`), and when the first hand holds both socks from outside meanwhile (`--pinch`).
  Sliding one flat sock into the other (`sock_slide.py`) got 31 to 44% in, but with the cloth tangled.
- Sock folded narrower, pushed deeper and then poked: 13% in.

**With a short loose tube** (`sock_tube.py`; 4 cm wide inside, 6 cm long, 3 mm wall): the second sock waits in the tube, the tube's end stands 3 cm deep in the
cuff, closed fingers push the sock through, and the tube is pulled up over the fingers. First run (10 mm mesh): all of the second sock inside, no cloth through
cloth (4 places at most, at the very end), and the pair stayed together when lifted by the first sock's cuff and by its toe (where the fingers may pinch both socks). But this skips the hard parts: the cuff stands open by itself, the sock is in the tube
already, and it is a small stand-in for a bunched sock. One set-up, no arms.

> **Two errors in the simulated socks, found 2027-01-02.** On a CPU, cloth had no friction with the table when fingers met its faces (`flags` in `fold_newton._pipeline`). And the sock's closed end
> had points crowded together, which pushed each other as if they were two layers: at 5 mm the sock glided off the table by itself. Both are fixed. The tube run was repeated with both
> fixed on a 6 mm mesh: joined, all of the second sock inside, and still together when lifted by the first sock's cuff and by its toe (2 places where cloth crossed cloth). All other sock runs above, those without a tube too, are from before and have to be repeated.

**Opening a limp cuff** (`sock_open.py`): the sock lies flat. Two fingers 4 cm apart press on it 2 cm from the cuff, 5 mm above the table, close and lift 4.5 cm. That gathers some of both layers,
and the cuff still hangs open 2.7 cm. The other hand, lying level, goes in with closed fingers and opens. When the first hand leaves, the cuff stays stretched, 7.4 cm wide (7 mm mesh, at most 7 places with cloth through cloth; 10 mm alike).
Pinched 3 cm from the cuff instead, the other hand did not get it stretched (2.5 cm wide at the end). At 6 mm above the table, or with the fingers 2.5 cm apart, they gathered nothing, so a real hand has to go down until it feels the sock. With slippery cloth (0.25) it opened as well, and stayed
stretched 9 cm wide once the first hand opened 4.4 cm to let go; at 2.4 cm it had taken the sock along. Floating hands, no arms, one sock.

- Not covered: getting the second sock into the tube, putting the tube into the stretched cuff, the arms, and sock sizes other than a men's 8 to 12 ankle sock (estimated dimensions).

## Going by the camera (`--eyes`)

Arranged dressers with the tray, by camera (homes 100 to 107, from before the check that no two parts of the robot touch): 29 of 40, T-shirts and sweaters 16 of 16, underwear 6 of 8, trousers 5 of 8, socks 2 of 8
(mostly no reachable motion with the tray). The ways that replaced the tray:

| `tall_onepost`, by camera, no two parts of the robot touching, homes never used before | put away |
| --- | --- |
| underwear and socks dropped in with one hand, homes 201 to 210 | **20 of 20** |
| trousers by two corners, homes 231 to 238 | **8 of 8** |
| T-shirts by two corners, homes 211 to 218 | 7 of 8 (the miss is fixed) |
| sweaters by two corners, homes 241 to 248 | 7 of 8; before, 3 of 5 on homes 231 to 235, because the arms touched when the right one backed off after pushing (fixed) |
| **all three with every fix below, homes 251 to 258** | **24 of 24**, at most 2.9 cm from the right spot and turned 13 degrees; 2.5 to 5 minutes a garment with the drawer |
- **What it sees for itself:** its own place, how far the drawer is open, what lies in the drawers and how high, the fold on the table (within about 1 mm in x and y beside the robot), what
  sticks up out of the drawer, and how far a fold still has to go to the back.
- **A fold in the drawer is found by its looks.** The robot remembers the fold as seen from above on the table and looks for the same picture in the drawer: at most 1 cm off in 54 views.
  Its far edge is often hidden by the dresser and its near one by the drawer's front, and the depth picture is up to 3 cm out on dark cloth, so measuring edges was 2 to 4 cm off in
  about one view in four. The simulated folds have a light band and lines on them, which makes this easier than a plain dark T-shirt would.
- **The arms have to get out of the picture,** up and over the drawer's front first: backing off with low hands, they caught on it, and the fold stayed 5 cm short.
- **Only fingertips may push.** A hand that leaned far pushed with its palm too, beside the fingertips and with up to 84 N (19 lbf), which turned a sweater by 16 degrees in five pushes.
  With the palm 2 cm above the fingertips: 3 degrees, two pushes.
- **One picture of the open drawer isn't always enough.** It was sure of 41% of the drawer's edges and needed 50%, though it had the place right within 2 mm. Two looks that agree within 4 mm now count too.

### What is still taken for granted, and when a run counts

Counts: the piece is within 4 cm and 15 degrees of its place (dropped pieces: in their section), lies flat, nothing else moved 3 cm, the drawer is shut within 3 cm, no two parts of the robot touched.

Taken for granted: folds can't come undone; the fold lies at the table's edge, ready to grip, and its kind and size are known; the drawer stays where it is against 60 N (13 lbf); whether the
fingers hold something and how hard they press; the arms' angles; the furniture's shape; the drawers are slid open without the robot when it first learns what is where; for dropped pieces, which section is theirs.

```bash
python sim/clothes_storage/put_away.py --tray --eyes --robot tall_onepost,pitch_onepost --homes 60-71
python sim/clothes_storage/storage_map.py --eyes --first 32 --homes 20 --robots tall_onepost,pitch_onepost
python sim/clothes_storage/socks_eval.py --scenes 20 --robot pitch_onepost
sim/clothes_storage/run_eyes.sh      # all of it, both robots, against the same with positions told by the simulator
```

Without `--eyes` the simulator tells the robot where things are. With it, the robot plans on its own copy of the scene, and corrects that copy
only from its one head camera, which has lens and depth faults and is mounted 3 mm and 0.3 degrees per axis off (`robot/vision`, `robot/aharobot/belief.py`). The simulator's positions are used only for scoring.

| What | How it's found | First looks, 6 cases |
| --- | --- | --- |
| The robot's own place | the dresser's and table's edges. Drawers that were moved don't count until they've been looked at | |
| Tray | printed markers on its handle, front edge and grip, also while it's in the hand | under 2 mm, 3 mm with a sweater lying askew on it |
| The fold on the tray | what differs from a picture of the empty tray, with the fold's size known | 1 to 4 mm, and up to 1 cm when only one marker shows |
| The open drawer | its edges | 2 to 8 mm |
| Clothes in a drawer | colour and depth, no labels. Kinds are told apart by size over the whole dresser at once | see the scores |
| Socks | the head camera beside the table, turned into a view from above | see the scores |

**Still taken from the simulator:** the arms' exact joint angles, the force on the fingertips and whether the hand holds the tray; the shapes of dresser, table, tray and folds
(a map made beforehand); what kind of garment is being put away (the robot has just folded it). While learning the map, the simulator slides the drawers open.
The scene is evenly lit and tidy, and the socks already lie flat and apart. Without `--tray`, garments are still told by the simulator.

Scores on the 3090 machine, on dressers and socks not used before (2026-12-31 and 2027-01-01):

| | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| Map of 20 dressers by camera: right drawer and column | 98 of 100 | 98 of 100 |
| stacked or standing | 98 of 100 | 98 of 100 |
| which way they face | 67 of 70 | 69 of 70 |
| chosen spot really free | 97 of 97 | 98 of 98 |
| Socks from the robot's camera: pairs right / wrong, of 340 | 253 / 12 | 242 / 7 |
| Put away with the tray, told where things are (37096b6) | 15 of 60 | 13 of 60 |
| the same by camera (d135cfc) | 14 of 60 | 7 of 60 |

- 25 of the 60 garments stand on their edge in the drawer, which the tray can't do, and for 16 to 18 more per robot no way was found even when told (out of reach, or the base in the way). That, not seeing, is most of what's missing.
- By camera, `pitch_onepost` couldn't see the tray with a sweater on it (3 times): its camera is lower, and the fold and the grip hid every marker. Other trials trusted a look at a single marker, which
  can be 2 to 8 cm off while the tray is in the hand. Since d5c2cce there are also markers on the tray's front edge and on the face of its grip, and two are needed in the hand. Of six failed cases tried again, five now work;
  the sixth, a sweater on `tall_onepost`, turns by 36 degrees while the tray is drawn out. These cases were used for the fix, so they aren't a score. On new dressers (homes 72 to 81, `tall_onepost`, af78775, which has the fix): 11 of 49 by camera and 11 of 49 when told, 7 of them the same garments.
  By camera 20 stopped with no spot for the tray, 11 with no way found, 6 failed the final check, and 1 crashed on a marker at the picture's border (fixed in b58a892).

## Pairing socks

```bash
python sim/clothes_storage/socks.py photo.jpg --out pairs.jpg
```

Lay the socks flat on a plain surface, not touching, and take the picture from straight
above. Socks that touch are seen as one, and socks cut off by the picture's edge are ignored.

Each sock is turned (and mirrored if needed) onto each other one, and compared by outline,
colour and pattern. A pair is confirmed only if it scores high and no clearly different third
sock fits about as well. The rest is listed as unsure, for a person to decide.

Scores on simulated piles of 12 socks (25 of each kind, not used for fitting; each sock has
its own fading, wear and stretch, up to 3%, and the light is uneven). Nine in ten are low-cut ankle socks, the rest crew socks:

| Pile | Pairs in it | Paired right | Paired wrong | Unsure | Missed |
| --- | --- | --- | --- | --- | --- |
| mixed: any designs, one dark pair, two singles | 125 | 102 | 0 | 22 | 1 |
| similar: each design has a near copy (size, cuff, stripe or accent colour changed) | 150 | 105 | 9 | 35 | 10 |
| dark: six pairs of plain black, charcoal and navy | 150 | 113 | 2 | 35 | 2 |

Low-cut socks say less by their shape: most wrong pairs are between near copies. With crew socks 2 of 425 were wrong.

"Unsure" counts pairs proposed for a person to check, right or not.

These socks are drawings with a clean outline. Real ones wrinkle, turn inside out and lose
their shape, so expect worse on real photos until the weights are fitted on some. Nothing
here picks a sock out of a pile, lays it flat or folds the pair yet.

## Where clothes go

`storage_map.learn` looks into each open drawer once with the robot's head camera. For every
kind of garment it records the drawer, the column, whether they lie in stacks or stand in a
row ("filed"), and which way the folded edge points. `choose_spot` then finds free space there.

Without `--eyes`, the simulator says which pixels belong to which garment and what kind it is, standing
in for a trained detector. Everything else comes from the colour and depth pictures. Which
way a garment faces is read from a light band at one end (standing in for a collar or
waistband), so plain garments without one can't be read.

Homes 200 to 229, not used before, 150 kinds of garment, no robot motion:

| | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| right drawer and column | 150 of 150 | 150 of 150 |
| stacked or filed | 150 of 150 | 150 of 150 |
| which way they face (stacked ones) | 97 of 98 | 98 of 98 |
| chosen spot really free | 150 of 150 | 150 of 150 |

Since 2026-12-30 the garment's shape also counts for which way it faces: folds aren't square, so their sides show which way the folded edge can point. That needs folds that come out
within about 1 cm of the usual size.

## Putting a garment away

```bash
MUJOCO_GL=egl python sim/clothes_storage/put_away.py --robot tall_onepost,pitch_onepost --homes 30-35
```

A trial counts if the garment ends within 4 cm of the chosen spot, within 15 degrees of the
others' direction (25 for standing ones), flat and below the drawer's rim, nothing else in
the drawer moved more than 3 cm, and the robot closed the drawer.

The right arm lays the garment. The left hand (on its 45 cm post) pinches the top edge of the
drawer's front so that the drawer can't slide. Six dressers that weren't used while writing it
(homes 30 to 35), five garments each, 2026-12-29:

| put away | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| **holding the drawer** | **22 of 30** | **21 of 30** |
| same code with one hand (`--one-hand`) | 17 of 30 | 19 of 30 |

Nine garments made it only with the drawer held, one only without. Every standing garment that was
tried made it (8 of 8 per robot, with or without holding); lying in stacks is the harder half.

The 17 failures with holding:

- **6 had no collision-free way to lay the garment down** (3 per robot, the same garments:
  underwear in homes 31 and 32, socks in 32).
- **1 planned for over 590 s** and was stopped (`tall_onepost`, home 31, socks). Looking for a
  place for the second hand is slow; most trials take well under a minute, a few take 5.
- **5 ended 4 to 9 cm too near the front** although the drawer stayed put.
- **1 ended 7 cm too near the front because the drawer slid**: no place was found for the second hand.
- **4 were laid askew** (5 to 9 cm sideways, or turned by 55 to 89 degrees). Not traced yet.

An earlier version scored 18 of 30 (`tall`) and 17 of 30 (`pitch`) on homes 10 to 15. Those are other
robots and other dressers, so the difference isn't a clean measure of the changes.

Between drags the simulator tells the robot where the garment lies, with an error of about 0.7 cm
added. A camera would have to do that.

### Wide flat finger pads against the stock fingers

Same dressers (homes 30 to 35), same code (a6ad357), drawer held, `--gripper stock` or `--gripper wide_flat_pads`:

| put away | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| stock fingers | 22 of 30 | 23 of 30 |
| wide flat pads | 19 of 30 | 20 of 30 |

Garment by garment, 8 made it only with the stock fingers and 2 only with the pads. That leans towards the
stock fingers but could be chance (sign test p = 0.11), and the motions were tuned with them; for the
pads only the 6 mm longer reach was corrected. Garments shifted as little when let go with either (median 0.8 to 0.9 cm).
These garments can't unfold; for how real cloth lets go, see below.
(`tall_onepost`, home 31, socks ran out of time at 590 s with both and counts as a failure.)

What is assumed: the garment is already folded and lies with one edge over the table's
front edge; the first look into all drawers happens with the drawers slid open by the
simulator (the robot opens the one it needs itself); garments are chains of thin plates
that bend but can't come unfolded, and those already in the drawers are blocks.

Things learned on the way:

- **The hand has to end up at the garment's edge, so the way it must face decides which edge
  to hold.** Clothes facing the back of the drawer have to be held by the end opposite the
  fold. So the folding step should know the drawer before it finishes, and leave the right
  edge accessible.
- **Lay it down along an arc, sideways first.** Going down first makes the garment belly
  out and fold up under the hand (misses of 5 to 15 cm).
- **The hand can't go in under the drawers above.** Garments that belong at the back are laid
  down nearer the front and moved back.
- **Drag, don't push.** Pushed by its near edge, a garment buckles and its far edge stays where it is.
  That, more than the drawer moving, was why many landed too near the front: holding the drawer alone
  changed none of 22 matched trials (homes 20 to 22). Pressing closed fingertips on top and dragging works, but it drags
  the drawer along too, by 4 to 9 cm in some trials, and that is where the second hand helps.
- **One drag isn't enough**, so the robot checks and repeats, up to 6 times.
- **Choose the edge and the hand's tilt before picking up.** Tilting the hand by 12 to 20 degrees keeps
  the wrist off the drawer's front for garments standing near it.

## Does a real fold survive this?

*All results in this section use one guess for friction: 0.25 between layers of cloth, 0.61 on the table and the fingers.* In the folding
simulation, garments slip out of the fingers with 0.5 between layers unless the fingers are grippier, so the carrying results may not hold either.
`run_carry_friction.sh` repeats them with 0.5 between layers, with fingers at 0.61 and at 1.0; not run yet.

`put_away.py` can't tell, because its garments can't unfold. `carry_bench.py` tries it on
cloth folded in half twice (4 layers, 20 x 22 cm), with a floating hand: level grip on the folded edge,
which sticks out over the table, then lift, carry, lay down, let go. 24 cases on the 3090, 5 mm mesh, one run each
(`docs/runs/release_1229`, 2026-12-29). Garments that arrived on the table:

| fingers closed to | stock (`tall_onepost`; `pitch_onepost` has the same hand) | wide flat pads (`tall`) |
| --- | --- | --- |
| 6 mm | 5 of 6 | 6 of 6 |
| 9 mm | 0 of 3 | 1 of 3 |
| 12 mm | 0 of 3 | 0 of 3 |

- **It stays folded while carried, if the fingers close to 6 mm.** 5 against 7 of 12 doesn't separate the two kinds of fingers.
- **Some holds were close to failing.** With the hand pointing straight down, 4 of the 7 holds closed to 6 mm had 0 to 2 cloth
  points of the weakest layer left between the fingers, after at least 28 at the pinch. Tilted by 45 degrees while carrying, all 4
  kept at least 14 in every layer, but those cases skipped the sideways swing, which makes them easier.
- **Letting go is clean** with both: cloth rose 0.3 to 0.8 cm with the leaving hand and nothing stayed up.
- **It arrives crumpled.** It covers about half (0.44 to 0.57) of the area it had before. Held at one point in the middle, a 20 cm wide garment
  hangs only 10 to 13 cm wide (1 cm mesh) and lands bunched up. Laying it down sideways first, as `put_away.py` does,
  hardly changed that (0.55 to 0.67 on the 1 cm mesh, against 0.61 and 0.62). Holding it at two points helps, see below.

So the put-away scores above are optimistic: the garment would get there, but not neatly.

**Two hands, 10 or 14 cm apart on the same edge, land it flat** (3090, 5 mm mesh, stock fingers, one run each, no arms;
`docs/runs/two_hands_1229`). A 20 x 22 cm garment covers 0.93 to 0.99 of its former area, against 0.46 to 0.62 with one hand,
and lies 1.1 to 1.4 cm from its folded shape on average, against 3.0 to 4.4. A 25 x 25 cm one was dropped by one hand; two got it
there, rumpled (0.74).

**The arms can do it too, since 2027-01-01**: see "Two corners, one in each hand". The earlier figure here, a motion in only 2 of 18 cases, came
from two mistakes in `two_hands.py`: the hands kept one fixed angle, and `rot()` turned them the wrong way.

**Wide jaws on one hand look like the better answer** (gripper `clothes_jaws`, hypothetical: a 12 cm bar on each finger of the right
hand). The left hand can still hold the drawer. 3090, 5 mm mesh, one run each, no arm (`docs/runs/jaws_1229`):

| garment | area covered, against before | from its folded shape, average |
| --- | --- | --- |
| 20 x 22 cm, jaws closed to 6 or 9 mm (5 runs) | 0.86 to 0.94 | 1.2 to 1.5 cm |
| 25 x 25 cm, jaws | 0.65 | 3.1 cm |
| 12 x 12 cm, jaws | void: a jaw went through the cloth | |
| 12 x 12 cm, one stock hand | 0.89 | 1.6 cm |

So: jaws for T-shirts and trousers, stock fingers for underwear and socks, and larger garments folded smaller or held by
something wider. Slip-on jaws would fit that better than fixed ones, and keep the hand free for dishes (a judgement, not tested).
At 9 mm the jaws still held, where the stock fingers dropped the garment in 3 of 3; one inner layer had slipped out of them in one case.

In `put_away.py`, homes 30 to 35, where garments can't crumple, they do about as well as the stock fingers:

| | stock fingers | 12 cm jaws |
| --- | --- | --- |
| `tall_onepost` | 22 of 30 | 21 of 30 |
| `pitch_onepost` | 23 of 30 | 21 of 30 |

9 of the 18 misses with jaws ended 4 to 24 cm too far forward, all after the six drags allowed. 7 had no
way to pick it up or lay it down without hitting something, mostly underwear. Not tested: whether the jaws get in the way of dishes, or how
they'd be put on and taken off.

**Can the real gripper close to 6 mm on four layers? Probably, for T-shirt fabric (estimate, not measured).**
The STS3215 servo is rated for 10 kg cm and stalls at 30 kg cm at 12 V ([Waveshare](https://docs.waveshare.com/ST3215_Servo)).
With a pinion of 10 to 15 mm radius (a guess; not published) shared by two fingers that is about 33 to 49 N (7.4 to 11 lbf) per finger
continuously, in line with the 40 N (9 lbf) assumed in the model. Over 3 to 5 cm2 of fingertip (also a guess) that presses with about 70 to 160 kPa.
At 100 kPa a 163 g/m2 cotton jersey was reported 0.19 mm thick
([Assefa 2020](https://journals.sagepub.com/doi/10.1177/1558925020928532)); allowing 0.7 mm a layer, four layers are at most 3 mm
and the eight of a T-shirt folded twice (front and back) at most 6 mm. A folded sweatshirt or jeans won't
squeeze to 6 mm. They don't have to: what counts is that the fingers press, which this bench doesn't model.

The cloth doesn't push back on the hand here, so grip force isn't tested.

**Earlier results are void** (`docs/runs/carry_1229_0953`, `carry_front_1229`, `sticks_1229`). Newton keeps cloth *points* out of the
fingers, not the faces between them, so a finger can go through the cloth, which then hangs on it: a fake
grip and a fake bad release. It happened when a lower fingertip closed up into the table's edge, when a finger was pushed
through the layers onto the table, and most easily with the thin pads. Now the tips stay in front of the table, the
pads are backed by 8 mm, and `carry_check.py` measures how deep cloth is inside a finger (a firm grip: up to about 2 mm).
In the table above it was at most 2.2 mm while hanging (stock) and 1.0 mm (pads).

```bash
sim/clothes_storage/run_release.sh cuda:0                # about 1.5 h; carry_runs/release_<date>/carry.csv, stabbed.csv
python sim/clothes_storage/carry_check.py carry_runs/... # the check on any recordings, no GPU
```

**With grippier cloth** (0.5 between layers, 0.4 on the table; docs/runs/carry_friction_1230, 16 cases): the garment stays in the hand in 15 of 16. One stock hand still lays it down crumpled
(cover 0.44 to 0.57). The 12 cm jaws lay it down well in 6 of 8 (0.88 to 1.00); in the other 2 it stayed hooked on a finger. Fingers at 1.0 slip less than at 0.61.

## From a finished fold to the closed drawer

`put_away.py --from-fold` starts where folding ends: the garment lies flat on the table, 6 to 18 cm in from its edge and turned by up
to 6 degrees, so there is nothing to grip. The robot pulls it out until an edge sticks out over the table's, grips that edge, puts the
garment in its place in the drawer and closes the drawer. With the 12 cm jaws, on dressers not used for tuning:

| put away | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| before the two fixes below, homes 40 to 45, edge already sticking out | 18 of 30 | 17 of 30 |
| after them, same homes | 26 of 30 | 25 of 30 |
| from a finished fold, homes 50 to 55 | 26 of 30 | 27 of 30 |

From a finished fold, T-shirts, trousers and sweaters made it in 35 of 36 trials, underwear and socks in 18 of 24. 5 of the 7 misses
are places in a drawer where no collision-free way was found.

- **Fingertips have to feel for the garment.** They used to drag at a fixed height and often skimmed over it. Now the hand goes down
  until it presses with 5 to 15 N (1.1 to 3.4 lbf). The simulator's contact force stands in for motor current.
- **The second arm knocked the hanging garment askew** on its way to hold the drawer. Its way is now planned around the garment
  (`robot/aharobot/planning.py`), and places where it would touch it are ruled out.
- **Pulling a fold to the edge:** press on top of a flat one, hook a small thick one from behind. More than 40% of its length over the edge
  and it falls off.
- **It takes about 72 s per piece** (4 runs), of about 190 s from opening to closing the drawer. A last fold that ends with an edge over the table's would save it.

**These scores need fingertips that grip cloth better than the table does.** The robot's fingers have a friction of 1.5 here (assumed),
cloth on wood and on cloth 0.6. With other values while the fingers press on a garment to drag it (`--press-friction`), same homes, 60 trials each:

| fingertip friction while dragging | from a finished fold | edge already sticking out | of the latter, garments that had to be dragged in the drawer |
| --- | --- | --- | --- |
| 1.5 (table above) | 53 | 51 | |
| 0.9 | 53 | 51 | 18 of 20 |
| 0.6, no better than the table | 23 | 39 | 6 of 20 |

Silicone on cotton was measured at 0.95 to 1.28 (source in ../laundry_folding/README.md), so silicone-covered fingertips should do for this
part. **But the garments here can't slide layer over layer, and real folds can.** On simulated cloth, with fingers no grippier than the table,
pressing on a finished fold and pulling moved it in 0 of 18 runs: the fingertips slid over it (docs/runs/pull_1229). Nobody has tried it on cloth with
grippy fingertips yet. So pulling a fold to the table's edge, and dragging one to the back of a drawer, are unproven for real clothes,
and so are the 72 s for it. Drawing it out by its near edge spoils it (docs/runs/draw_out_1229). The next section avoids pulling.

Still not joined: the folding itself runs in another simulator with real cloth (sim/laundry_folding), and here garments can't unfold or crumple.
Whether a real fold survives being pulled along a table is untested. The edge that must face the robot depends on the drawer, so the
folding has to know it (assumed here). Where the garment lies comes from the simulator, with 0.5 to 0.7 cm of error added.

## Putting a finished fold in the drawer without gripping it: a tray with a long handle

**Current best way.** Clothes are folded on top of a thin tray. One hand carries the tray by its handle and lowers it into the drawer, sloping
over the drawer's front. The other hand's closed fingertips press the fold's far edge onto the floor. Then the tray is drawn out from under the fold: its far end slides along the
floor, and the tray gets steeper as it comes over the front. Nothing grips the fold or drags it, and it may land a few cm off on the tray.

**Latest (2026-12-31): a slick tray, and the fingertips hold the fold from before the tray tilts.** These are the only cloth scores in this file run
with the corrected solver and with cloth faces kept out of the fingers and tray (`run_hold_faces.sh`, `run_hold_inside.sh`, [docs/runs/tray_faces_1231](../../docs/runs/tray_faces_1231)).
With layers that slide easily (0.25), neat piles in adult sizes land 0.7 to 1.8 cm out of place with a tray of friction 0.2, against 3.2 cm with 0.6 and
5.9 cm without the hold (that last one is rough: the fingertips cut in for a while). Holding 3 to 13 cm in from the tray's far end met the aim (under 2 cm) in 12 of 12 runs. The tray's friction is a guess at what a slick coating gives,
and whole garments haven't been rerun. The tables below are older and used the faulty solver.

Two more simulator faults (contacts looked for too far away, fixed in a8bf5b7; the friction threshold in the wrong unit, fixed in 45a4a99) were found after the first runs.
The numbers here are from the rerun with both fixed (3a381c1); none moved by more than 0.5 cm. One run per case, and repeats of a small pile scattered by up to 1 cm.

What a slick tray asks of the robot (`tray_put.py`, MuJoCo):

- **A handle that fits the fingers.** They are 2 cm wide. With the posts 6 cm apart the loaded tray rocked by 24 degrees and clothes slid off; with 2.3 cm it rocks by about 4.
- **Lining up by eye.** The base stops about 3 mm off, enough to jam on the closer posts, so the hand corrects itself from where it sees the handle (the simulator gives that position).
- **Taking up the play before lifting:** the hand turns until the tray's far end just comes up, then lifts and levels it.
- **`noslip_iterations="10"`** in the scenes. Without it, held things creep out of closed fingers; scores from before 2026-12-31 were run without it.

Garments put away with the slick tray and the hold (`put_away.py --tray`; T-shirts, trousers and sweaters that lie flat; code of 2026-12-31, stiff garments that can't unfold):

| Dressers | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 64 to 67, not used while tuning the tray (some cases of `tall_onepost` were traced to fix the handle) | 6 of 9 | 6 of 9 |
| 60 to 63, used for tuning | 6 of 8 | 6 of 8 |

In 9 of the 10 misses the planner found no way to reach. In the other the trousers lay well, but the empty tray wasn't back on the table (`pitch_onepost`, home 67).
Garments ended 0.4 to 3.5 cm from their place, and one takes about 160 s. While the tray goes down, garments still creep 1 to 2 cm on it with `pitch_onepost` and 1 to 9 cm with
`tall_onepost`. Planning is slow with `pitch_onepost`, up to several minutes a garment.

Neat 20 x 22 cm fold, four layers, 1 cm mesh, one run per case, no sideways carrying (`tray_bench.py`). Cover is the area at the end as a share of before.

| tray | friction (cloth, floor, tray and fingertips) | cover | moved |
| --- | --- | --- | --- |
| **long handle, far end stays on the floor** (`--slope`) | 0.25, 0.61, 0.6 and 0.5, 0.4, 0.6 | 0.92 and 0.90 | 0.6 and 0.3 cm |
| drawn out along a fixed slope | 0.25, 0.61, 0.6 and 0.5, 0.4, 0.6 | 0.71 and 0.69: the cloth drops off the rising end and gathers | -0.5 and -1.2 cm |
| the same | 0.5, 0.4, 0.4 | 0.31: slides down the slope | -5.3 cm |
| short, lies flat in the drawer, then tilted out | 0.25, 0.61, 0.4 and 0.5, 0.4, 0.4 (also with 6 cm of fold past its far end) | 0.85, 0.90 (0.91) | 0.2, 0.0 (2.2) cm |
| the same | 0.5, 0.4, 0.2 | 0.19: slides off while carried | -4.9 cm |

So the tray needs a friction of about 0.6 with cloth. With one that lies flat in the drawer, 0.4 is enough, but then the hand has to reach into the drawer.

**Can the arms do it?** (`tray_reach.py`, T-shirts, trousers and sweaters that lie flat, homes 50 to 55; a search for motions that touch nothing, not physics)

| | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| long handle, right hand on it, left fingertips press (`--slope`) | 11 of 13 | 9 of 13 |
| short tray with a lip | 3 of 13 | 0 of 13 |

The misses with the long handle are trousers in the lowest drawer on both designs, and on `pitch_onepost` also the third drawer, where the left hand doesn't get down to the
fold: its arm sits on the post.

**Whole garments** (`run_tray.sh` on the 3090, docs/runs/tray_all_1230: the last frame of eight folding recordings, one run each; aim: cover 0.8 or more,
points under 2 cm out of place on average):

| friction (cloth, floor, tray) | arrived neat | cover |
| --- | --- | --- |
| 0.25, 0.61, 0.6 | 8 of 8 | 0.98 to 1.09 |
| 0.5, 0.4, 0.6 | 8 of 8 | long tops 0.86 to 0.91, trousers 0.97 to 1.02 |

They end within 1.8 cm of where the tray had them, short trousers up to 3.1. This is with 1.5 cm of the fold hanging past the tray's far end. With 3.5 cm, the 4 long tops failed at the
second friction (docs/runs/tray_1230). Drawing the overhanging part flat while setting down (`--sweep`) didn't help (docs/runs/tray_tops_1230).
The tray starts in the right place under the fold here. A fold that lands a few cm off, as real ones do, hasn't been tried.

**The robots doing it, in physics** (`tray_put.py`, or `put_away.py --tray`): the right hand takes the loaded tray off the table by an upright grip at the end of
its handle, lowers it into the open drawer, the left fingertips press, the right hand draws the tray out and puts it back on the table, and the robot shuts the drawer. T-shirts, trousers
and sweaters that lie flat; counted as a success only if the garment is in place, the others haven't moved and the tray is back.

| homes | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 56 to 59, not used before | 3 of 5 | 3 of 5 |
| 50 to 55, used for tuning | 10 of 13 | 10 of 13 |

- Only 5 of the 12 garments on the new homes lie flat in their drawer. The other 7 stand on their edge, and the tray can't do those.
- Whenever a motion was found, the garment ended in place: within 3.3 cm on the new homes, 3.7 cm on the others.
- All misses are "no way found" in 2,500 tries, mostly for the lowest drawer, where the base runs into the open drawer. The planning mostly takes 0.5 to 5 minutes on one core and stops at the first motion that works.
- Sweaters are the weak spot: drawing the tray out drags them 3 to 4 cm on `tall_onepost`. On `pitch_onepost`, 3 of 4 were set down about 6 cm off, because the arm couldn't correct for the sagging tray,
  and drawing the tray out happened to drag them back. These stiff boxes stay on the tray's edge longer than cloth would.
- The left fingertips press with 12 to 25 N (2.7 to 5.6 lbf). At 6 N (1.3 lbf) sweaters came along by up to 4.6 cm.
- One piece takes about 140 to 160 s from table to shut drawer, simulated, not tuned for speed.
- The handle's grip leans toward the drawer, 28 degrees for the stock arm and 20 for the pitch arm, because the loaded tray sags about 10 degrees in the fingers.

These garments can't unfold, in these scores the robot knew where the tray and garment are from the simulator (see `--eyes` above for going by camera), and the garment starts on the tray facing the way it must face in the drawer.

**Still to do:** folding on the tray. A shirt laid out is much bigger than the tray, so the tray should lie in a recess, level with the table; with friction 0.6 that is the same as the
table in the folding simulation. Folded edges land up to 3.5 cm nearer than planned (long tops -1.1 to +3.5 cm, short trousers +1.3 to +3.6, long trousers -2.5 to -0.9), so the tray here reaches 3 cm past
the near edge, and should be placed for the steady part of the miss. Folds differ by up to 11 cm in width within a type, so either a few tray sizes or one for the largest. Garments that stand
on their edge in the drawer can't be put away this way.

## Tried before: a table with a pull-out shelf, to get an edge to grip

On real (simulated) cloth, no way of pulling a finished fold to the table's edge has worked (docs/runs/pull_1229, draw_out_1229): the
layers slide over each other. So the support should leave, not the fold. This one was a pull-out shelf right under a thin table top.
The shelf is out while clothes are folded, and they lie across both. The last fold ends with its edge on the shelf. The robot looks where
the edge landed and pushes the shelf in until about 3 cm of the edge stick out over the shelf's front.

Looking matters because folds of whole garments land up to 2.5 cm nearer or further than planned, and a gripper only takes an edge that sticks
out about 2.5 to 4.5 cm. Further out, cloth hangs straight down: with the 12 cm jaws, 5.5 cm lost two of the four layers and 7.5 cm couldn't be gripped at all.

Neat 20 x 22 cm fold, four layers, 1 cm mesh, one run per case (`shelf_bench.py`, `plate_bench.py`):

| | friction (cloth, table, support) | result |
| --- | --- | --- |
| **shelf pushed in**, edge 7.5 cm in front of the table top | 0.25, 0.61, 0.2 and 0.5, 0.4, 0.4 | 2 of 2: the edge sticks out, the rest moved 0.3 cm at most |
| the same with a shelf no slipperier than wood | 0.25, 0.61, 0.6 | fails: the edge rides in with the shelf |
| shelf, edge 4 cm out | 0.5, 0.4, 0.6 | works |
| a leaf that swings down, edge 4 cm past the hinge | 0.25, 0.61, 0.61 and 0.5, 0.4, 0.6; also 25 x 25 cm | 3 of 3, but only for edges that land 2.5 to 4.5 cm out |
| a slippery plate drawn out while fingertips press the fold's far edge onto the table | 0.25, 0.61 or 0.5, 0.4, each with 0.2 and 0.4 | 4 of 4, but the plate then lies where the hand has to grip |
| the plate drawn out, a bar holds the near edge back | the same four | 1 of 4: the fold buckles against the bar |
| the plate tilted by 5 or 10 degrees, nothing holds the fold | two sets | 0 of 4: it rides along or slides off too soon |
| slots in the table's edge for a fork-shaped jaw | two sets | with 0.5, 0.4 the cloth creeps into the slots (code not kept) |

**Whole garments** (`run_shelf.sh`, last frames of recorded folds, about 10,000 points each, edge 7 cm in front of the table top, docs/runs/shelf_1230, 24 cases, shelf pushed
in once until 3.5 cm should stick out): long trousers come out well in 5 of 6. The others show two opposite faults:

- **The shelf is too slippery (0.3):** four long tops, only 16 to 20 cm deep, slid off by 4 to 18 cm. At 0.4 none went that far; one hung 6.7 cm down.
- **The edge rides in with the shelf:** short trousers in 3 of 6, so almost nothing sticks out.

So the shelf now has a friction of 0.4, 3.2 cm is the aim, and the robot looks again and pushes further if the edge rode in. On the neat pile this rescued the case that
failed above (friction 0.6). 
**The rerun with whole garments failed too often** (docs/runs/shelf2_1230, 16 cases): 8 left enough edge to grip. All 8 garments that needed one push stayed in place, none of the 8 that
needed a second one did, and short trousers never left an edge. Pushing the shelf in squeezes limp cloth together at the table's edge, and when that lets go, too much hangs over at once.

**With the robots** (`put_away.py --shelf`, 12 cm jaws, homes 50 to 55): the right hand takes a bar on a front corner of the shelf, pushes the shelf in, grips
the fold, puts it away, and pulls the shelf out again. The edge starts 4 to 9 cm in front of the table top.

| put away | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| shelf | 27 of 30 | 26 of 30 |
| pulling the fold (earlier section) | 26 of 30 | 27 of 30 |

The shelf never failed. Five of the 7 misses are places where no collision-free way was found. Pushing it in takes about 30 s and pulling it out 29 s, driving included,
against 72 s for pulling the fold. One push was always enough here.

**Assumed, not tested:** a 3 mm table top, a 5 mm shelf that comes out 26 cm, slides with 4 N (0.9 lbf) and has a friction of 0.4 with cloth, and 0.5 cm of error in seeing
the edge. The folding simulation doesn't have such a table yet: a garment might shift on a slippery shelf while it's being folded. The shelf's front is straight, so a wavy
edge sticks out by different amounts. In the robot simulation garments can't unfold.

## From the laundry bag to the drawers: where to fold?

Two ways, both with the big blue IKEA bag (55 x 37 x 35 cm): (A) fold somewhere, carry the folded clothes in the bag, put them away;
(B) carry the unfolded laundry to the dresser, fold each piece there and put it away at once. `compare_routes.py`, 20 pieces,
4 drawers, minutes for `tall_onepost` / `pitch_onepost`:

Each piece includes 59 s for pushing the table's shelf in under the fold's edge and pulling it out again (see the section above). `--edge pull` counts 72 s for pulling the fold instead, which
hasn't worked on cloth; `--edge none` leaves the step out (65 / 68 minutes for the first row).

| | drawer openings | total |
| --- | --- | --- |
| B, pieces in the order they come | 15 | 85 / 87 |
| B, choosing among the 5 on top for the drawer that's open | 7 | 79 / 80 |
| B, perfectly sorted | 4 | 77 / 78 |
| A, in the bag (two trips, 10 standing pieces each) | 8 | 101 / 103 |
| A, on a tray that holds all 20 | 4 | 98 / 99 |

B is quicker even unsorted: handling a folded piece once more costs about 62 s, opening and closing a drawer 43 to 49 s. **This is
rough.** Drawer, pick-up and placing times are simulated (homes 20 to 23) and folding takes 16 to 39 s there, for small garments.
Taking a piece out of the heap and spreading it out (60 s), setting one down in the bag (35 s) and moving the bag (60 s) are guesses. The first
is the same in every row. Choosing by drawer needs the robot to recognise crumpled clothes, which it can't yet.

**The bag** (`bag.py`): both designs lift the bag of loose laundry off the floor, a handle in each hand, carry it 1.2 m sideways and set it
down with 2 and 5 kg (4.4 and 11 lb) in it, in about 48 s. With 8 kg (18 lb) both drop it, because the handles slip out of the fingers. One run each. At 5 kg (11 lb) the taller
design's wrists work at 59% of their stall torque, more than a servo should hold for long. Assumed: handles that stand up, friction of 1.5,
known positions, and balls instead of cloth.

**On top of the robot's own base** (`base_top_reach.py`): the lift column stands at the front, so an enclosure would have about 52 x 56 cm of clear top *behind*
it, where the arms hardly get. Of 54 spots there at heights of 35 to 95 cm, `tall_onepost` reaches 6 to 9 with either hand, all at the edges, and
`pitch_onepost` 35 to 37, with gaps. So it can't be a folding surface, and not a tray that the taller design could load or unload.

**In front of the robot** both designs reach about 50 cm deep and 70 cm wide with one hand or the other, at any height from 55 to 95 cm. That is
the working area on any surface, a fold-out board included, and it's smaller than an adult T-shirt laid flat with its sleeves. Such a
garment has to be shifted while folding, whatever it lies on. A board on the robot would also sit between it and the drawers. That leaves a bed or
a folding table next to the dresser; the dresser's top is deep enough only for small pieces.
