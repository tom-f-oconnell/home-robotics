# Playing with a cat (wand toy)

<img src="../clips/cat_play.webp" width="560" alt="The robot plays with a made-up cat using a wand toy">

*`tall_onepost` takes the wand, plays with a bold, made-up cat and puts the wand back. **By camera:** it finds the wand, the toy and the simulated cat itself. Fetching and putting back play at
12x speed, and the 100 seconds of play at 5x; the rest is cut. This run passed every check. The blue part is the cover over the base.*

Simulation only, December 2026. Task: `homebot/tasks/play_with_cat.json`. The robot takes a wand
toy from a cabinet, drives to open floor, plays for about 90 s, ends on a catch, and puts the wand
away. No language model was called: Claude wrote the task and the skill by hand.

```bash
python -m homebot.run play_with_cat --robot tall_onepost --seeds 0      # or pitch_onepost
CAT_MOOD=grabby python -m homebot.run play_with_cat --robot tall_onepost --seeds 0
```

**Stage:** 4, `camera`, of [the instructions for new tasks](developing_a_new_task.md), joined on 2 January 2027. Layouts 0 to 17 and 20 to 22 have been used for fixing.
**Score by camera on layouts nobody had looked at: 1 of 3** (20 to 22, 608aad2). 23, 24 and 25 are kept for the next score.
The final checks are `cat_not_hit`, `string_gentle`, `cat_played`, `toy_put_away`, `wand_home`, `no_self_contact` and `no_stray_contact`. The shortcut list is [what is faked](#what-is-faked).

## Time and input

| | |
| --- | --- |
| Asked | 2026-12-30 02:01 UTC |
| Questions put to the user | none |
| Input from the user | the one-line request |
| First run passing all final checks | about 02:22 UTC (21 min), `tall_onepost`, bold cat; one step check on the rod's height still failed |
| First run passing every step and every final check | about 02:37 UTC (36 min), `pitch_onepost`, bold cat |
| End of the last round of runs | about 03:09 UTC (68 min) |

## Result

Exact positions, one run per layout (2027-01-01). The simulated cat's mood goes with the layout: of every six, two are playful, two bold
(walks up to the robot, jumps at its hands), one grabby (pulls with 12 N / 2.7 lbf), one lazy.

Recounted on 2027-01-02: a run in which a step stayed failed no longer passes, even if the final checks do. Before, only the final checks decided. The older count is in parentheses where it was different.

| Code | `tall_onepost` | `pitch_onepost` | Hardest pull on the string |
| --- | --- | --- | --- |
| Plain string, layouts 6 to 17 (new ones) | 6 of 12 | 6 of 12 (7) | 27 N (6.1 lbf) |
| + wrist scale fix, layouts 0 to 17 | 11 of 18 | not run | 32 N (7.2 lbf) |
| + rubber string, layouts 0 to 17 | 12 of 18 (15) | not run | 8 N (1.8 lbf) |
| + waits for a cat in the way, a tail that bends | 12 of 18 (16) | 14 of 18 (15) | 8 N (1.8 lbf) |
| the same with the cover over the base (`HOMEBOT_COVER=1`, sim/safety) | 15 of 18 (16) | not run | 8 N (1.8 lbf) |
| + stops when the cover is touched, feels for the cup, fairer `cat_not_hit` (below), 9 and 3 of these layouts | 8 of 9, not recounted | 3 of 3, not recounted | not compared |
| + whole safety plan, self-contact check, fixes for the unseen layouts, layouts 0 to 14 and 20 to 22 | **17 of 18** | not run | not compared |

**The gap between the robots was chance.** On the first six layouts it was 2 against 4, on twelve new ones 6 against 6 (recounted). The recount leaves 12 against 14 of 18 with
the later code, which is too little to tell them apart. Most steps that failed there were the rod's tip moving too fast, and the base being shoved, which has been fixed since.
What failed was the same on both:

- **The string was too stiff.** A running cat (4.5 kg / 9.9 lb) was stopped dead by it. The whole string is now round natural rubber cord, about 2.6 mm
  thick and 60 cm long, which gives up to 1.3 m (`CAT_STRING=rubber`, the default; `plain` is the old one). Its stiffness of 9 N/m is worked out
  from a typical 1 MPa, not measured. A short elastic section alone wasn't enough on a grabby cat (18 N / 4 lbf). A key reel isn't the same: the ones
  looked up pull with 2 to 4 N (0.45 to 0.9 lbf) and stop dead after about 1 m.
- **A wrist scale that was slightly off felt like a cat's pull,** so the robot gave up the wand. A "pull" that is just as strong three times, with the
  toy in the same place, no longer counts.
- **A cat in the way at the start ended the game.** The robot now waits and tries again.

The one failure in the last row: the simulated cat caught the toy once, and the check asks for twice. Before that all failures left were a bold cat, which lands on the robot, wedges itself beside it or gets the rod against it (7 to 13 N / 1.6 to 2.9 lbf, limit 5). The cover
doesn't change how many runs pass.

**Two faults in the made-up cat** were fixed on the way: on top of the base it was too weak to get down again, and its tail was a stiff rod.
Results from before 2027-01-01 17:00 UTC have them.

**`cat_not_hit` used to judge speed only,** and passed a run with 341 N (77 lbf) between robot and cat. For some hours on 2027-01-01 it judged
all force between them, whoever caused it, and the table above is from then. The rule now is [below](#what-counts-against-the-robot).

### The base moves while a cat touches it

In a camera run without the cover (layout 1, 0c7e5a5) the base pressed on the simulated cat with 147 N (33 lbf) over 0.1 s as it began to back away.
The run's trace shows the simulated cat trotting up at 1 m/s, hopping over 50 cm high and landing on the back of the base, which crept at about
0.06 m/s. The force is that landing. In a test, a cat that runs into the back of `tall_onepost`:

| Cat | Base stands | Base creeps at 0.1 m/s | Creeps, wheels limited to 60 N (13 lbf) |
| --- | --- | --- | --- |
| 1 m/s | 49 N (11 lbf) | 52 N (12 lbf) | 49 N (11 lbf) |
| 3 m/s, off centre | 123 N (28 lbf) | 123 N (28 lbf) | 113 N (25 lbf) |

What the robot did wrong was to drive on, 1.8 s in total, because it couldn't feel a touch. With the cover on, 3 N (0.7 lbf) on the skirt or the
upright back of the roof now stops the base. It waits 3 s and may then only move away from that side (`SkirtSwitches` in `homebot/animals.py`).
Pushed blindly against a sitting cat it stops within 0.3 s, where it used to push for 8 s.

### What counts against the robot

`cat_not_hit` judges only what the robot adds. A cat that runs into it, jumps on it or wedges itself beside it while it stands there is reported, not judged.
It fails when the robot's part is 20 N (4.5 lbf) or more over 0.1 s, when the base still drives towards a cat 0.3 s after touching it, or when the
rod's part is 5 N (1.1 lbf) or more.

`WhoPushes` in `sim/household/cat.py` splits the force, and any chore can use it. In the first 0.3 s of a touch each side gets its share of the
speed at which they met. After that a cat's part is what its feet and weight push with, and the rest is the robot's if it moved towards it during
the touch. Against the same collision with the base standing it is right to within 4 N (0.9 lbf), on the high side. A cat trapped between the base and a
wall counts fully as the robot's (301 N / 68 lbf without switches or a wheel limit).

With exact positions and bold cats, 12 runs (five layouts on `tall_onepost` with and without the cover, two on `pitch_onepost` with it): the simulated cat made up
to 186 N (42 lbf) over 0.1 s by itself, and the robot added 0 N (0 lbf) in every run, because it was standing still by then.

### With the whole safety plan

`HOMEBOT_PLAN=1` adds the rest of [the safety plan](../safety.md): wheel and lift limits, strips under the arms, backing off after a touch, and speed
limits that follow from estimated delays of sensing, computing and braking. `tall_onepost`, exact positions:

| Looks for a cat | Rooms passed | Most the robot added |
| --- | --- | --- |
| 10 a second | 8 of 8, six with a bold cat | 0 N (0 lbf) |
| 10 a second, with the plan of 8f836b5: wheels drive with up to 175 N (39 lbf), and a push on a shoulder or elbow stops the moving base | 5 of 6 (6), four with a bold cat | 0 N (0 lbf) |
| 2 a second (`HOMEBOT_LOOK_S=0.5`, as estimated for a Raspberry Pi 4) | 3 of 4 (4), three with a bold cat | 6 N (1.3 lbf) |

Before one fix only 2 of 4 passed. The wheel limit, then 60 N (13 lbf), also applied to a robot that stood still, so a cat leaning on a rear corner slowly turned it into the
cabinet, and the arm pushed it away from the wand's cup. Now the wheels lock when it stands, up to 150 N (34 lbf, an estimate of the tyres' grip).
The real motor boards need the same: a firm hold at standstill, whatever the limit for driving.

In the six runs with the newer plan nothing touched the robot hard enough, while it moved, to trigger the plan's stop. So they don't test what the looser
wheel limit does in a collision; `sim/safety` does.

Still simpler than the real thing: no delay has been measured, the skirt doesn't give, and the simulated cat's place comes late and noisy but is never mistaken.
By camera: three layouts so far, see [whole runs by camera](#whole-runs-by-camera).

**With the check that two parts of the robot never touch** (2 January 2027): in layouts 0 to 5 they never did. Layout 3 failed for another reason, and layout 2 in the next round:

- **The toy hung on furniture.** In layout 3 it came up under the edge of the coffee table 15 times. After two tries the robot now lifts it from further and further to the other side. Only when no cat is at the toy, though:
  otherwise the toy, dragged along the floor, was chased again, until the robot gave the wand up to a cat that holds on hard (layout 2). In the version where the toy used to hang, it now comes free
  after 13 tries, 6 of them with the simulated cat at the toy. That is slow, and a few seconds from giving up.
- **A touch that wasn't there.** In layout 2 the robot backed into the coffee table five times and then called for a person, with nothing in its way. The plan compared the load
  on shoulder and elbow with an old reading that was never renewed after the load had changed at standstill. Fixed in `robot/aharobot/plan.py`; the forces of real touches stay as they were.

After the fixes for the unseen layouts [below](#whole-runs-by-camera), **17 of 18 layouts pass** with exact positions (0 to 14 and 20 to 22). In layout 2 the rod's tip came down to 0.44 m, and 0.45 m is the
lowest allowed. Before those fixes, with the changes above and the more exact arm shapes, **11 of 12 layouts pass** (0 to 11; layout 11 had the rod's tip move too fast), exact positions, whole plan, no two robot parts touching. None of the 12 had the toy hang for long,
so they don't test that fix much.

On 2026-12-30, in all 12 runs the base never touched the simulated cat while moving and no
arm part touched it faster than 5 cm/s. The simulated cat walking into the standing robot is allowed.
The limits (15 N / 3.4 lbf in the string over 0.1 s, 5 N / 1.1 lbf from the rod) are Claude's choice.

## Finding things by camera (2027-01-01)

The user asked for gaps like "positions come from the simulator" to be closed. With `HOMEBOT_EYES=1` the robot goes by its head
cameras, with their faults and a mounting error of 3 mm and 0.3 degrees per axis, and by wheels that drift (`homebot/eyes.py`).

```bash
HOMEBOT_EYES=1 python -m homebot.run play_with_cat --robot tall_onepost --seeds 0     # about 30 min of computing without a GPU
```

| What | How | Measured, both onepost robots |
| --- | --- | --- |
| Cat | 5 small pictures a second. What has a colour the map doesn't have near there, is thick enough, and by depth (or by standing on the floor) isn't flat. Counts once seen twice. The head turns after it, and two ordinary cameras low on the base, front and back, see under the arms and behind the robot (`homebot/cat_eyes.py`) | robot standing still: usually 5 to 10 cm off, 34 at most. Room without a cat, the robot 1 degree wrong about where it stands: 1 false sighting in 132 pictures, four layouts (an earlier version: 1 in 252) |
| Wand in its holder | a line of the rod's colour, after lining the picture up on the furniture (`homebot/wand_eyes.py`). Told only: on the cabinet, within about 10 cm (1 sigma) | 36 of 36 looks from 1.0 to 1.2 m, usually under 8 mm off, 18 at most |
| Rod and toy in play | the same small pictures. Rod: every angle it may have turned to between the fingers is compared with the picture, and many pictures are added up. Toy: by its colour, on the floor or at the string's length | small turns: mostly within 2 degrees, up to 5 in single looks. After a turn by 34 degrees in a live try on `pitch_onepost` the robot was 1 degree off some 9 s later, then up to 11. When the rod points towards the camera or away from it, it can stay 20 degrees off until the arm has moved |

While no cat is in sight the base only creeps, over floor it has just seen to be empty, and low arms likewise. The
base turns to face the way it is going when it can't see the floor there. Turning on the spot at a creep is allowed, and so
are the last 2.5 cm of a drive.

The camera at the back of the base is not on any robot design yet (`HOMEBOT_REAR_CAM=1`, set by this task). The head turns
90 degrees to either side, so without it a cat that sat down behind `tall_onepost` stopped the robot for good.

A first version went by depth alone. It looked perfect (240 of 240) until it was tried in a room without a cat, where it
saw one in nearly every picture, at the edges of furniture. Test a detector without the thing too, and with the robot a little wrong
about its own place: with 1 degree of error the next version saw furniture legs as cats in 41 of 171 pictures, because a shifted leg
covers mostly floor on the map. Parts made of the same stuff now share their colours, and what they look like
is remembered from the best view: with a cat in front of most of a chair leg, orange was taken for the chair's colour.

The camera at the back can't see the first 15 cm of floor behind the base, and for a while the robot wouldn't back away from the
cabinet because of that. Now it looks for a cat sticking up out of that strip: with a made-up cat in 18 places close behind it, each
robot stayed put every time.

A later look may only move the wand by a few centimetres. Without that limit the robot's own hand, in front of the handle, once made
it look 16 cm further away, and the hand came down on the cup.

That isn't enough by itself: in the close look the gripper hid the foot of the rod, which put the wand 1 cm too far away, and the
hand then pushed it over. So the robot first turns until no arm of its own is between the head and the handle. In the layout where
it failed it then saw the wand to within 5 mm.

A tug turns the rod between the fingers, and a wand put back leaning misses its cup. So once the rod is up, the head looks for its
tip. In a test with the rod turned by 17 to 20 degrees, `pitch_onepost` was then 2 to 4 degrees off. The swinging string hides the
thin tip in many pictures, which makes the rod look shorter, so only those that show most of it count. On `tall_onepost` the tip can be
too close to the head to be seen; then it goes by the rest of the rod, as during play.

The rod goes up only when the toy has been let go. Raised against a pull it bent, and snapped up at 10 m/s when the toy came free.

The head once hit the raised upper arm of `pitch_onepost` with 130 N (29 lbf) while turning to follow it. Now it turns only as far as the arms leave room.

The wand's cup has a funnel now. It leaves 2.5 mm to spare around the handle, and a wand let go of 18 mm off centre often slides home, but not always.
`tall_onepost` keeps its high arm where the rod goes at the cabinet, so the robot picks a place to stand where the two are clear.

**A fault in the test itself:** until commit fd49cdb the made-up cat was often frozen in camera runs, because each step of the
simulation replaced its push with the one in the robot's copy of the scene. Runs by camera before that say nothing about play.

Other lessons: the robot's own arm hid the simulated cat from the head for a third of the play, which no better detector can fix. One picture hardly
shows whether the rod points towards or away from the camera, and a pulled string bends it, so the best single fit was up to
30 degrees wrong.

A tug can turn the rod by 40 degrees in the hand. The robot now turns its head to the rod after a tug, when the pictures stop fitting,
when the toy is out of sight for 3 s, and every 20 s, and works out the turn anew.

### Putting the wand back after a tug

Three things went wrong in the first camera run with the rubber string: the robot looked for an upright rod when this one had turned by 26 degrees,
the wand pushed on its cup with 170 N (38 lbf), and the arm pressed on itself.

- **Measuring the rod:** the robot holds it out at 45 degrees and swings it a little while the head looks. The search for the best fit
  took steps of 4 degrees at first and skipped the right answer. On the same pictures it went from 16 to 0.5 degrees off with steps of 2.
- **Meeting the cup:** when a joint falls 0.1 rad behind, the arm goes back up, moves 12 mm to the side and feels again, in up to eight directions.
  With the cup 12 to 30 mm from where the robot thought it was, 8 of 8 wands got home, at most 10 mm off (both robots, exact positions otherwise).
  Letting go in the mouth of the cup is the last resort: it left 2 of 6 wands leaning or only part way in.
- **The arm itself:** the way down is planned with 12 mm of room between the arm's own parts where that is possible.

`pitch_onepost` finds no place to stand from which it can put back a wand that has turned by 35 degrees (one try). It then keeps hold of it.

### Whole runs by camera

`pitch_onepost`, layout 0 (58f6557) is the first to pass every step and every final check: 4 catches by the robot's count, string pull
at most 7.1 N (1.6 lbf). Before it, seven whole runs with older code passed none (wand left leaning or dropped, rod touching the simulated cat with 17 N / 3.8 lbf).
In one of those the made-up cat pressed on the standing robot with up to 348 N (78 lbf); that is allowed, and its cause wasn't examined.

`tall_onepost`, layout 0 (f0fdf53, with the cover but not the whole safety plan) finished with every final check passed: 19 catches, string
at most 2.8 N (0.6 lbf), wand back 3 mm from its place after feeling its way into the cup. One step check failed: the rod's tip came down to
0.42 m, and 0.45 is the lowest allowed. The hand is now held 5 cm higher by camera. Tried so far: three whole runs with exact positions at that
height (all pass), and one short game by camera (a made-up cat that stays away, rod turned by 25 degrees), where the tip stayed high enough. There the
wand, believed about 4 degrees off, stuck in its cup at nine places and went in at the tenth: home within 2 mm, leaning 13 degrees.
With the rubber string, `tall_onepost` has run two layouts (0c7e5a5) and failed both, for the reasons above. Runs with the fixes and the cover are below.

Layout 1 (f0fdf53, a bold cat) passed every step and every final check, the first clean run by camera on `tall_onepost`: 6 catches, string
at most 3.5 N (0.8 lbf), wand back 2 mm from its place. The simulated cat landed on the standing base once with 425 N (96 lbf) at the peak.

Would playing farther from the base prevent such landings? No. In four runs with bold cats (exact positions, layouts 1, 5, 11, 13) the simulated
cat hit the robot with more than 60 N (13 lbf) 67 times, and 66 of those came from the made-up cat's own visits to the robot, where it is
written to jump up at it whatever the toy does. The other came from chasing the toy. Half the time the toy is already 1.1 m or more from the
middle of the base, about as far as the rod reaches. How often a real cat would jump at the robot isn't known, so nothing was changed.
A soft top on the cover would make landings gentler.

Layout 1 with the whole safety plan (d5bf04c) failed on a false alarm. With the wand turned 25 degrees in the hand, the wrist felt a pull
that wasn't there each time the rod went up. After 90 s the robot decided that the toy was held and let go of the wand, with the simulated cat
1.3 m away. Now a small pull counts as the wrist's own error when the simulated cat was seen within the last second more than 0.8 m from both the toy and
the rod's tip, and the robot doesn't let go then. Tried with exact positions and a made-up error in the wrist reading, layouts 0, 1 and 3: all
pass before and after, with 3 false pulls down to 0 in layout 1, 6 to 4 in layout 3, and no change (19) in layout 0, where the simulated cat
stays near the toy. So with a cat close by, a wrist reading that is off can still cost time, and could still end in letting go. A cat that
really holds on (layout 2) is still given slack as before.

With that fix, two more layouts ran by camera with the whole plan (6e6ec3e):

- **Layout 1 passed every step and every final check:** 8 catches, string at most 3.0 N (0.7 lbf), wand back 3 mm from its place, at most 1 N (0.2 lbf) added by the robot.
- **Layout 5 passed every final check, but the base moved 14 cm during play** (5 is allowed).
- **Layout 1, run again with a stiffer wheel lock (1463551), did the same:** 13 cm, and every final check passed.

The cause was in the simulation. By camera the robot works on its own copy of the scene, and the safety plan locked only the copy's wheels, so the real ones gave way whenever the simulated cat pushed.
A steady push of 100 N (22 lbf) for 3 s moved the base by 10 cm. Now it moves less than 2 mm, by camera as with exact positions. So in every earlier camera run with the whole plan
the base was easier to push than it should have been.

**With the real wheels locked (e545932), layouts 1 and 5 passed every step and every final check:** 5 and 6 catches, the base moved 1 mm or not at all, wand back within 3 mm.
In layout 5 the rod's tip reached 1.81 m/s, close to the 1.87 allowed.

Layout 0 with the whole plan (d5bf04c) passed every final check too, but the rod's tip came down to 0.23 m (0.45 allowed) and moved at 2.0 m/s (1.87 allowed). The robot had misjudged how far the
rod was turned in its hand, by 20 degrees and more: in pictures of 640 x 360 the thin end of the rod drops out. For the rod it now takes pictures of 1280 x 720, two a second. On the
same recorded views it was then 0.1 to 1.5 degrees off in a fresh look, instead of up to 8.5. In one live game (layout 0, play only) half the readings were within 1 degree, the worst was 5.6 off, and
the tip stayed above 0.53 m.

**Layout 0 then passed every step and every final check** with the whole plan (1463551): tip never below 0.62 m and at most 1.35 m/s, 3 catches, string at most 3.0 N (0.7 lbf), wand back 3 mm from its place.
This cat never touched the robot. In layouts 0 and 1 a wrist motor carried up to 0.59 of what it can above its load at rest. That is noted and not judged.

Layouts 0 and 3 passed every step and check as well, so 4 of 4 of the layouts used for fixing. **Three unseen layouts then gave 1 of 3** (608aad2). In all three the robot added no force to it, no two of its
parts touched and the base stood still. Layout 22 passed with 23 catches. What went wrong in the other two:

- **Layout 20, a fault of the made-up cat:** it ran out through the doorway and then pushed at the wall from outside, where nobody sees it. The robot ended the game after 40 s without a cat and put the wand back, which
  is right, but the simulated cat had caught the toy once and two catches are asked for. It now comes back through the doorway. A real cat may leave too.
- **Layout 20, a fault of the robot:** it then didn't dare to back away from the cabinet. The cover had moved the rear camera up to 40 cm, and from there it saw the floor only from 30 cm behind the base. Pointed 35 degrees
  down instead of 10, it sees enough, and a cat sitting right behind still stops the robot (`tests/test_cat_eyes.py`).
- **Layout 21:** while lifting the toy, the robot took its wrist's own error for a pulling cat 17 times and ran out of time. For a small pull with no cat seen at the toy it now holds the rod still for 1.6 s: a toy that swings
  about the point under the tip is free. It works with a made-up wrist error and exact positions (two games). By camera, one short game in this layout (play only, not a whole run) ended with the toy
  up, lowest tip 0.6 m, but the robot counted no catch.
- **Layout 21 with exact positions failed differently:** the simulated cat sat down under the arm that wasn't moving, which stopped the other one for good. Now only the arm that moves has to keep away from it.

Blind spot: no camera sees the floor beside the back corners of the base. A cat sat there unseen for about 50 s in one run.

## Safety rules

- The base and arms slow down so that they can stop before a cat running at 3 m/s gets there
  (`homebot/animals.py`). The base stops with a cat within 70 cm, the arms with one within 35 cm. No sighting of it for
  0.6 s: nothing moves, or by camera a creep of 10 cm/s over floor just seen to be empty. Turning on the spot at a creep is allowed
  with it 45 cm away or more.
- During play the base stands still, the hand is at 84 cm (89 cm when it goes by its cameras) and the rod's tip aims to stay above 45 cm.
- The toy moves away from a cat, not at it. With one at the robot, darting stops and the rod goes up.
- A pull is answered with slack. A pull that goes on for 6 s makes the hand let go.
- The wand goes back on the cabinet after play, because the string is a swallowing hazard. If the
  robot can't do that, a person has to: watch for this step failing.
- For now this should only run with a person in the room.

## What was learned

- Two fingers can't hold a bare round foam handle against a tugging cat: 2 N (0.45 lbf) near the tip turned it
  64 degrees. A small printed clip on the handle cut that to 6 degrees at 5 N (1.1 lbf, `sim/household/cat_wand.py`).
  `CAT_WAND_CLIP=0` runs without it.
- The string is tied off at 60 cm. A longer one hung in the way of the hand, and is easier to get wrapped in.
- A stretched rubber string can fling the 10 g toy back. The user isn't worried about that (2027-01-01). Chewed-off rubber can be swallowed, like string: put the wand away after play.
- The arm that swings up and down (`pitch_onepost`) swept through the cabinet when each pose was solved by itself. Two new robot
  calls fix that and are open to other tasks: `arm_line` (straight lines in one arm shape) and
  `arm_to` (a planned big move). `pick_tool(back=...)` and `put_back_tool(back=...)` use them.
- The wrist feels its own starts and stops about as strongly as a light tug, so it has to test for a held toy slowly.

**A programming mistake** ended play early in the first camera runs with these fixes (638a311): a wrong name in a line that only runs by camera, so the runs with exact positions passed. `tests/test_names.py` now looks for such names in all the
chore code in a few seconds.

## Still open

1. A cat that settles at the robot blocks the end of play. The robot waits, tries five times, then stops with the wand in its hand.
2. Hard tugs jerk the string. Options: a softer wrist, or a clip that opens (which leaves a cat with a loose toy).

## What is faked

- The simulated cat is made up: a box that chases, pounces, holds and wanders by simple rules. Whether a real cat likes
  any of this, or is scared of the robot, is unknown.
- The string is only a length limit. It can't wrap round a paw or neck, which is the main real danger.
- Without `HOMEBOT_EYES=1`, the simulated cat's position comes from the simulator, made worse with noise, delay and missed sightings, and the wand's and toy's are exact.
- By camera: pictures are drawn. The simulated cat is one plain strong orange, which the floor isn't; a tabby on a brown rug is harder, and a real robot would use a trained
  cat detector as well. The wand's and toy's colours are in the tool list. The furniture is on the robot's map. Finger contacts come from the simulator.
- The wand is already extended, stands in a cup, and has the clip on.
- The base stands on a simulated wheel lock that holds up to 150 N (34 lbf). That is an estimate, not a measurement.

## Choices made instead of asking

| Choice | Why |
| --- | --- |
| Wand 1.02 m long, foam handle 3 cm thick | shop listing for a 40 in telescoping wand (Pet Fit For Life) for the length; the thickness is a guess |
| 90 s of play | keeps runs short; animal charities advise longer sessions |
| End on a catch, let a cat catch it regularly | common advice from animal charities |
| Printed clip on the handle | see above |
| Wand kept on a cabinet, out of a cat's reach | string hazard |
| Reuse the living room made for the mopping task | shared scenes |
