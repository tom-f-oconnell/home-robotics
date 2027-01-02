# Teaching the robot new tasks

First version, simulation only (December 2026). Code: [`homebot/`](../homebot/README.md)
and the test scene [`sim/print_bed/`](../sim/print_bed/README.md).

## Short answers

| Question | Answer in this version |
| --- | --- |
| How should the robot learn a new task? | A large model (Claude) writes the task as a list of steps from a library of tested skills, tries it in simulation on several room layouts, reads the diagnostics, and changes it. A new skill is only added to the library after it passes repeated trials and a person says yes. |
| A small LLM on the robot, Claude by sign-in, or a LAN computer? | Claude on a LAN computer, signed in through Claude Code. The robot keeps motor control, limits and the saved skills, so it can stop safely without the network. A small local model is supported for simple jobs (choosing a saved task, a first look at a run); it should not write skills. The connection is one swappable class (`homebot/llm.py`). |
| MCP? | Yes, as the interface between Claude and the library, the house tool list, the trials and their diagnostics (`homebot/mcp_server.py`, 22 tools). Not for motor control: nothing in it moves a joint directly. |
| RAG? | Not yet. The skill library and tool list are small enough to list and filter. It becomes useful once there are manuals and hundreds of past run reports to search. Where things are belongs in a plain database, not in embeddings. |
| Units shared across tasks? | Skills: one function each, with a start condition, success checks and a recovery note. 15 are tested; they take tool-list ids, not scene internals, so "pick a tool", "wipe an area" or "put it back" carry over. The model proposes how to split a task; the checks decide whether a unit is kept. |
| What tools are in the house? | `homebot/data/house_tools.yaml`: where each thing is, what it does, where to hold it, and its limits. Skills look things up there by id, and so does the model. |
| Can the LLM help evaluate? | Yes. Every run saves per-step checks, key frames from four cameras, two videos, joint and hand traces, how hard each arm motor is working, a record of what touched what and how hard, and the failure reason. The model reads these through MCP, writes a judgement in a fixed format, and can start more trials. Its opinion is stored apart from the measured checks, and the two are compared. Judging runs that had passed every check found five real problems. Three are fixed and four are now measured checks. The fifth, a pad in the robot's hand striking the printer's frame, is neither yet (see Results). |

## The loop

```
person: "clear the print bed"            LAN computer                         robot (here: simulated)
        |                                     |                                     |
        v                                     |                                     |
  Claude  --list_skills, find_house_tools-->  skill library, house tool list        |
  Claude  --validate_task, save_task------->  tasks/<name>.json (steps = skills)    |
  Claude  --start_runs(seeds=[...])-------->  one trial per layout  ------------->  skills run, checks measured
  Claude  <--get_report, get_frames, -------  runs/<id>/: report, frames, traces, video
             get_trace_stats, compare_runs
  Claude  --submit_judgement--------------->  runs/<id>/judgements/<judge>.json  (opinion, kept apart)
  Claude  --start_runs(overrides=...) or propose_skill(code)--> candidates/ (simulation only)
  person  --python -m homebot.promote------>  skills/learned/  (after >= 3 layouts pass, no judge objects)
```

The pattern is close to NVIDIA's [ASPIRE](https://research.nvidia.com/labs/gear/aspire/assets/aspire.pdf):
a coding agent writes robot code, works out why it failed, and keeps verified fixes as skills.

## Where things run

| Where | What | Why |
| --- | --- | --- |
| Robot | Motor control, joint and force limits, the saved skills and tasks, cameras | Must keep working, and stop safely, if the network drops |
| LAN helper, optional | Finding things in pictures and planning moves for a robot with a small computer ([robot/compute](../robot/compute/README.md)) | The robot can do the same alone, more slowly |
| LAN computer | Simulator, MCP server, run records, Claude Code signed in | Trials are cheap here; Claude never talks to motors |
| Anthropic (or a local model) | The model | Swappable: Claude Code sign-in, Claude API, an OpenAI-compatible local server, or a person |
| Printer | OctoPrint (or PrusaLink) | Software can read the state and start a print; `homebot/devices/octoprint.py` has the client and a mock |

## Skills

A skill is `fn(ctx, **params) -> SkillResult`, registered with what must hold before it
starts, what its checks measure, and what to try when it fails:

```python
@skill(start="the hand is empty; the tool's grasp point is reachable",
       success="the hand holds the tool and lifted it at least 5 cm",
       recovery="re-plan with another base pose; if the tool slid, look again and re-grasp",
       hands="one", tags=("tool", "pick"))
def pick_tool(ctx, item, hand="left", point="side", lift=0.08): ...
```

Skills only see the `Robot` interface in `homebot/robot.py` (named hands, hand poses in
the world frame, a base, grippers), never joints or servos, because the hardware is not
chosen. A different arm needs a new `Robot` implementation, not new skills.

| Skill | Hands | Reused by |
| --- | --- | --- |
| `printer_status`, `printer_gcode`, `start_print` | none | any printer job |
| `inspect_surface` | none | "is it clear / is it in place" before anything irreversible |
| `two_hand_grasp`, `peel_about_edge`, `seat_on_fixture` | two | sheets, trays, oven racks |
| `press_over_edge`, `hold_over`, `level_held` | two | emptying a tray or dustpan into a bin |
| `pick_tool`, `put_back_tool` | one | cat wand, WetJet, any tool with a home |
| `wipe_area` | one | counters; mopping is the same rows with the base moving |
| `back_away`, `tuck_arms` | any | every task |
| `stand_clear` (candidate) | none | before starting any machine that moves by itself: printer, dishwasher, washing machine |

The one-handed skills first park the idle arm at its side, out of the working arm's way.
`tuck_arms` folds a parked arm back in only when its way is clear, and otherwise backs
the base away first (up to 40 cm) to where it is.

Underneath the skills, the motion layer keeps the robot off itself in three ways, all
added after the runs described under Results:

- **Planning keeps 12 mm** between any two parts of the robot, at every pose a skill
  asks for and every 5 cm along the straight moves between them. (If the arms start a
  skill with less room than that, the plan may go at most 1 mm below what they have.) A skill
  that goes straight to its first pose says so (`straight_in`), and then that move is
  checked too, from where the hands are.
- **`move_hands` refuses** any commanded pose that would leave less than 4 mm between
  two parts of the robot, unless the command moves them apart. The step then fails with
  the two parts named, with the hands where the last accepted command put them. A real
  robot would run the same check on its own joint targets.
- **Two-hand grasps roll the hands** so that both wrists are on the outer side. On
  AhaRobot the wrist sits 7 cm to one side of the fingers, so the roll decides whether
  the forearm has room or has to fold back over the hand.

The gripper closes at 5 cm/s per finger and is not commanded shut in one step, and both
grasp skills measure where the hand is a second time, after the fingers have closed
(see "A fault that was not the arms" under Results).

`flex_held` is kept as a failed candidate: rolling the wrists bends the sheet only 2
degrees, because the pinched tabs turn in the fingers. Its recovery note points to
`press_over_edge`, which is what a model should find when it searches for "flex".

For the two other tasks: cat play needs one new skill (move a held tool's tip along a
path under a speed limit) and a way to see the cat; mopping with the WetJet needs
"push a held tool along a floor path", which is now the candidate skills `mop_floor` and
`hang_up_tool` (see [new_tasks/wetjet_mopping.md](new_tasks/wetjet_mopping.md)).

## Tasks

A task is JSON: steps (`id`, `skill`, `args`, `on_fail`: abort, continue or retry n,
and `why`) and the final checks that define success. `homebot/tasks/clear_print_bed.json`
has 18 steps. I (Claude, in the project thread) wrote it by hand through the same
`validate_task` and `save_task` calls a model would use; no model call produced it,
because the sandbox this was built in has no Claude sign-in.

## House tool list

One YAML file, one entry per thing: `location`, `uses`, `grasp_points` (position,
approach direction, finger direction), `features` (edges, surfaces, openings), `limits`
(plain sentences the model must respect), for a machine a `keep_clear` box that the robot
must be out of before the machine moves, and a `seen` entry with the time and place
whenever a skill puts the thing somewhere. Entries so far: the printer, its steel sheet, the heatbed seat, the waste
bin, the wiping pad, and placeholders for the Swiffer WetJet, cat wand and laser pointer.
In simulation the list is told the true positions at the start of each run; on the real
robot that is a "look around and update the list" step that does not exist yet.

## Evaluation

Every check says where its value comes from:

| Source | Meaning | On the real robot |
| --- | --- | --- |
| `robot` | joint encoders, commanded against measured hand position, gripper opening, finger contact | same |
| `device` | OctoPrint state | same |
| `perception` | a camera image | same, less certain |
| `sim_state` | simulator ground truth (where the print landed, how far the sheet is from its seat) | not available; each such check names its stand-in (camera, probe, scale) |
| `llm` | never a check; judgements are stored separately | same |

A run directory holds `report.md` / `report.json` (the measured result), `events.jsonl`,
`frames/` (first and last frame of every step from four cameras), `video.mp4` (the room)
and `video_printer_cam.mp4` (a close view of the bed), `traces.npz` and `traces.png` (per
hand: measured, commanded and goal positions, gripper opening, contact; each arm motor's
effort as a share of its limit; base pose; tracked objects), and
`judgements/<judge>.json`. Each step in the report also lists what first touched what
during it, with the time and the largest force between the two, and which arm motors
spent time at 90% of their limit or more. A motor at its limit is the usual reason a hand
stops short of where it was told to go, and the real servos report their load.

Three things are watched over the whole run, not per step. Two are looked at on every
physics step, with the largest force and the time in contact: whether any part of the
robot pressed on another part of it, and whether the robot pressed on anything that is
not its work. Its work is the things it handles (the sheet, the pad), and only its
fingers may press on those. The third is how far the robot is from a machine's
`keep_clear` box when that machine is started.

A judgement has a fixed format: verdict, confidence, per-step assessment with the
evidence it rests on, disagreements with measured checks, likely causes, next trials
(as argument overrides and seeds) and missing diagnostics. `submit_judgement` compares it
with the checks and reports where they differ, in both directions.

Five examples of why step checks alone are not enough, all from this work:

- In the first fixed-room runs a tall print tumbled off the tilted sheet, flew past the
  bin and landed on the floor. All 17 step checks passed. Only the final check "print is
  in the bin" failed. The tipping skill now checks where things landed itself.
- "Sheet is in place" was first measured as "sheet touches the bed". A sheet lying 5
  degrees skewed passes that. It now requires 2 mm, 1 degree and flat.
- Six recorded runs passed every step check and every final check while the robot hit
  itself and started the print with its hands over the bed. Nothing measured either.
  A judge reading the pictures and traces found both (see Results).
- A later run passed every check while the robot leaned on the table's edge with 10 N (2.2 lbf).
  The judge read it in the record of what touched what. It is now a final check, and
  that layout fails it.
- With that check in place, a run passed all eight checks while the pad in the robot's
  hand struck the printer's frame with 4.2 N (0.94 lbf). The judge read it in the same record. The
  check watches the robot's own parts and not what they carry.

A candidate skill is promoted only by a person (`python -m homebot.promote`), and only
if it ran on at least 3 layouts, all its steps passed, those tasks succeeded, and no
stored judgement flagged it.

## MCP tools

| Group | Tools |
| --- | --- |
| Skills | `list_skills`, `describe_skill`, `propose_skill` |
| House tools | `find_house_tools`, `get_house_tool`, `update_house_tool_location` |
| Tasks | `list_scenes`, `list_tasks`, `get_task`, `validate_task`, `save_task` |
| Trials | `start_runs`, `run_status`, `list_runs` |
| Diagnostics | `get_report`, `get_frames`, `get_video_frames`, `get_trace_plot`, `get_trace_stats` |
| Judging | `judgement_schema`, `submit_judgement`, `compare_runs` |

What they cannot do: command a motor, promote a skill, run more than three trials at
once, or read files outside `runs/`. Proposed skill code is linted (imports, file and
program access) and only runs if the server was started with `--allow-candidate-code`,
and then only in simulation. The lint catches mistakes; it is not a sandbox, so read
proposed code before allowing it.

## Connecting a model

```
claude mcp add homebot -- python -m homebot.mcp_server      # then ask Claude Code to teach or judge a task
python -m homebot.evaluate runs/<id> --judge claude-code     # one-shot judgement through `claude -p`
python -m homebot.evaluate runs/<id> --judge anthropic       # Claude API; ant auth login, or set ANTHROPIC_API_KEY
python -m homebot.evaluate runs/<id> --judge local           # OpenAI-compatible server on the LAN
python -m homebot.evaluate runs/<id> --judge manual          # writes the prompt to a file, reads the answer from a file
```

The ant CLI is described at https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart.
For the API route, `homebot/llm.py` defaults to Claude Opus 5.6, which needs 30-day data
retention on the account (under zero data retention use `--model claude-opus-5-5`), and
it switches refusal fallbacks on.

Not yet run against a real model: the `claude-code` and `anthropic` connections are
tested only against stand-ins (a fake `claude` program and a stubbed SDK client), and
the local one against a fake server. The MCP server was exercised over stdio with the
MCP client library (list tools, start trials, read status and reports, frames, video
frames and trace statistics, submit a judgement), not from Claude Code itself.

The twelve judgements stored so far, one for each of twelve recorded runs, were written
by Claude in the project thread, by hand, from what those MCP tools returned, and
submitted with `submit_judgement` under the judge name `claude-in-thread-by-hand`. No
model API call was made. They show the interface carries enough to judge a run; they do
not show how well a model left to itself would do it. In one place a judgement used a
hint from outside the tools, and says so (layout 2, below).

## Results so far

**Newer results, with `tall_onepost` and a loose stand instead of the bar on the bin, are in [clear_print_bed.md](new_tasks/clear_print_bed.md).** What follows is the stock robot in December 2026.

All in simulation, task "clear the print bed": raise the head, lift the magnetic sheet
off, bow it over a bar to release the print, tip the print into the bin, put the sheet
back on its pins, wipe it, return the pad, fold the arms, back out of the printer's
space, confirm the bed is clear by camera, start the next print through (mock)
OctoPrint. Success means every final check passes: print in the bin, sheet seated, sheet
clean, pad back in its place, robot clear of the printer, no part of the robot pressing
on another, the robot pressing on nothing but its work, printer printing. The three
checks about the robot itself were each added after a judge found the problem in runs
that had passed without them (see "What a judge found in runs that passed" and "What
the judge found on layout 5").

| Code | Rooms | Recorded | Result |
| --- | --- | --- | --- |
| First version | one fixed room, 3 runs | yes | 2 of 3. A tall print tumbled past the bin |
| Same, with that fixed | 4 varied layouts | yes | 1 of 4 |
| After the four fixes below | the same 4 layouts | no | 4 of 4 |
| Task version 2 (five final checks) | 6 varied layouts | yes, started through the MCP server | 6 of 6 by its own checks. 0 of 6 by the checks added afterwards: the robot was inside the printer's space at print start every time |
| Task version 3 (seven final checks) | layouts 0 and 3 | no | all 18 steps pass and 6 of 7 final checks pass on both. `no_self_contact` fails on both |
| Task version 3 | layout 3 | yes | the same: 18 of 18 steps, 6 of 7 final checks. The right gripper pressed on its own forearm with up to 7.6 N (1.7 lbf) after letting go of the sheet |
| Task version 3, first try at the self-contact (hands rolled wrists-out, 12 mm kept at planned poses) | layouts 0 to 3 | no | 2 of 4. No self-contact on layouts 1, 2 and 3. Layout 0 failed while moving the sheet to the bar (54 N / 12 lbf, arm on itself), and on layout 2 the parked arm jammed against the printer's frame |
| Task version 3, second try (moves checked, base lines the sheet up with the bar, parked arm checked, command guard, gripper speed limit) | 6 varied layouts | no | 6 of 6: 18 of 18 steps and 7 of 7 final checks on every layout. No two parts of the robot touched at all |
| The same code | layout 3 | yes | 18 of 18 steps, 7 of 7 final checks. The record of what touched what has the fingers on the sheet's tabs and on the pad, and no other contact by the robot |
| The same, plus motor effort in the diagnostics and the hands checked again after the fingers close | layouts 0, 1, 2 and 5 | yes | 18 of 18 steps and 7 of 7 final checks on all four. On layout 5 the left arm leans on the table's edge, which nothing measured |
| Task version 4 (eight final checks: the robot presses on nothing but its work) | 6 varied layouts | no | 5 of 6. Layout 5 fails the new check and passes the other seven |
| The same code | 6 varied layouts | yes, every run judged | 5 of 6 by the checks: the same result. By the judgements 4 of 6: on layout 1 the pad in the robot's hand strikes the printer's frame, which the checks do not see |

So the work itself gets done on all six layouts: print in the bin, sheet back in place
and clean, pad on its stand, print started with the robot out of the way. All eight
checks pass on five layouts. What is known to be wrong or thin:

- **Layout 5 fails the eighth check.** While the robot takes hold of the sheet, the part
  of its left hand below the fingers presses on the table's front edge with up to 10 N (2.2 lbf)
  for almost 4 s. Everything else in that run passes. See "What the judge found on
  layout 5".
- **On layout 1 the pad strikes the printer's frame** with 4.2 N (0.94 lbf) while the hand carries
  it back to its stand. All eight checks pass, because the eighth watches the robot's
  own parts and not what it carries. See "All six layouts, recorded and judged".
- **On layout 2 a finger passes 2 mm from the printer's frame** as the arms fold at the
  end. Nothing touches, so every check passes. A robot that stops 1 cm from where it
  meant to would hit the frame, and in a test with a stiffer base it did, with 11 N (2.5 lbf).
  Only a parked arm's way home is checked before it folds; the arm that was working is
  not.
- **One step check passes by a hair on every layout:** how far the sheet bends. Both
  wrist motors are at their limit there (see "What this says about the arm").
- **The hand trails its commands by centimetres in fast moves:** up to 3.6 cm while
  wiping (layout 4) and 5 cm while setting off with the pad (layout 2), with a shoulder
  motor at its limit. Nothing reads that.
- **The simulated base gives way slowly when pushed**, which lowers contact forces and
  hides small errors (see "What the simulation fakes").

### What failed on varied layouts

All four causes were found from the recorded traces and frames:

- **Sheet put back skewed.** The planner chose a standing spot at an angle to the
  printer, and the sheet was turned into line right next to the printer's frame. Its
  corner caught on a Z column, the hands were blocked for 3.5 s, then it snapped free
  and slipped 1 cm in the fingers. The trace showed hand tracking error climbing to
  19 mm with no motion, then 60 mm. Fix: shape the arms for the approach while still
  away from the printer, stop short, drive straight in, and measure again where the
  sheet sits in the hands.
- **Base clipped the bin.** The quick footprint test sampled 25 points and missed a
  turned bin's corner. The base stalled against it for 14 s, and the skill carried on
  from the wrong place. Fix: an exact footprint test, a check of every route with the
  robot's real collision shapes and whatever it carries, a stall stop, and every skill
  now stops if the base did not arrive.
- **Pad swept off its stand.** The hand moved in a straight line from the carry pose to
  the approach point and passed through the pad. Fix: come down from above.
- **Wiping missed the back of the sheet.** The pad pressed with 15 to 20 N (3.4 to 4.5 lbf), lagged
  2 to 3 cm behind the hand and snagged on the bed's rear locating pins. Fix: the tool
  list's wipe area stops 1 cm short of the pins, and the pad is lowered until the
  surface holds the hand up by 1.5 mm (about 6 N / 1.3 lbf), which is also a robot-side check
  that the pad really pressed.

### What a judge found in runs that passed

I judged one failed run and two of the six passing runs of task version 2 through the
MCP tools. The measured result of both passing runs was "success"; the verdict on both
was "partial". Three problems, none of which any check measured at the time:

- **The print was started with the robot's hands over the bed.** Seen in the bed
  camera's last frame of the `print` step: a gripper hangs beside the print head.
  Measured afterwards from where each of the six runs ended: the nearest part of the
  robot was 13 to 15 cm inside the printer's space every time. Now the tool list gives
  the printer a `keep_clear` box, `stand_clear` backs the robot out of it, `start_print`
  refuses while any part of the robot is inside (and sends nothing to the printer), and
  `robot_clear` is a final check. Checked from each of the six end poses: the print is
  refused, the robot backs up 30 to 35 cm, and then the print starts.
- **The arms hit each other when the wiping hand lifted.** First a guess from the
  traces: the idle hand, which holds nothing and was not told to move, was 3 cm off its
  commanded place. The record of what touched what, added because the judgement of the
  failed run had asked for it, confirmed it in all three runs that had the record, and
  the close-up video shows the wiping arm under the other hand. With forces recorded,
  a rerun gave 42 and 86 N (9.4 and 19 lbf). Now the idle arm is parked at its side before one-handed
  work. In unrecorded reruns on two layouts the arms no longer touch.
- **A gripper pressed on its own forearm** after letting go of the sheet (45 N / 10 lbf in the
  rerun). Opening the gripper 12 mm instead of 30 mm there brought it down to about
  8 N (1.8 lbf) but not to zero, and the whole-run check added for it showed more of the same
  kind: on layout 0 the left gripper's housing pressed on the left forearm with up to 74 N (17 lbf). So
  task version 3 failed its own `no_self_contact` check. How that was traced and
  stopped is the next section.

The judgement of the failed run also proposed a trial (hold the sheet higher above the
bed before it is turned and lowered). It was not run, because the skill was rewritten
instead.

### How the robot was stopped from pressing on itself

The cause came out of the recorded joint traces, by rebuilding the robot's pose at
every sample and measuring the gaps between its own parts. No new runs were needed for
that.

- **Which way the hand was rolled.** The right hand held the sheet with its wrist on
  the inner side, between the two hands. While it set the sheet down on the bed its
  forearm was folded 87 degrees over its own hand, 10 mm from the gripper housing. When
  the hands let go and drew back 6 cm the fold went to 101 degrees, and the forearm met
  the opened finger. The left arm, wrist outward, made the same moves folded 58 to
  64 degrees and kept 20 mm. A map of either arm's reach at that height shows the
  difference for a hand 11 cm to the side of the robot's centre line, which is where
  the hands are when the robot stands square to the sheet. Wrist inward, the forearm
  and the gripper housing overlap wherever the hand is nearer than about 35 cm in front
  of the base's centre. Wrist outward, there are 20 mm of room from 22 to 58 cm in
  front. (The one exception found: with the hand on the robot's own centre line and
  22 cm in front, the right arm folds onto itself.)
- **Standing too close and off to one side.** Bowing the sheet over the bar, the robot
  stood with its hands 22 to 24 cm in front of the base's centre and its left hand on
  its own centre line. The left forearm was folded back 152 degrees, 3 to 10 mm from
  that arm's gripper housing. On layout 3 that was a near miss; on layout 0 the same
  two parts pressed on each other with 74 N (17 lbf). The planner accepted the spot because it
  only rejected a pose when parts overlapped by more than 3 mm.
- **Only the poses were checked, not the moves.** With those two fixed (the first try),
  layout 0 got worse. The planner picked a spot from which the sheet had to turn by
  more than half a radian on the way to the bar, and each hand moved there in its own
  straight line, which brings the hands up to a centimetre closer together half way.
  The sheet between them does not give. The left gripper housing was pressed onto that
  arm's forearm (54 N / 12 lbf) and upper arm (27 N / 6.1 lbf), the right hand lost its hold, and the step
  ended with the hands 45 cm from where they were told to be.
- **A parked arm was swung back without looking.** On layout 2 it met the printer's
  frame and stopped 0.3 rad short of folded. The robot then could not get the 5 cm
  clear of the printer that the next step asks for.

What changed, in two tries of the three the work was limited to:

1. Hands rolled wrists-out for two-hand grasps, and 12 mm kept between the robot's own
   parts at every planned pose.
2. The same margin along the straight moves between poses. For bowing the sheet, the
   robot first brings the sheet to carry height, then picks a spot at one end of the
   bar from which the sheet already points along it (within 0.3 rad, or 0.6 if nothing
   else works), so it is carried over as one piece and not swung. A parked arm folds in
   only if its way is clear; otherwise the base backs off first, which happened on four
   of the six layouts. And `move_hands` refuses commands that would bring two parts of
   the robot within 4 mm of each other.

In the six quick runs afterwards no two parts of the robot touched. The smallest gap
seen during any of them was 9 mm (layout 0, pressing the sheet down), against the 12 mm
planned: the hands are re-aimed under load, and the arm that carries out a pose is not
exactly the arm that was planned.

### What this says about the arm

These points come from the simulated AhaRobot and matter for the hardware choice.

- **The arm's shape does not rule this work out.** With the wrists on the outer side
  there is room for two-handed work from 22 cm in front of the base outward.
- **The room is small.** The gripper housing's collision box is 9 x 12 x 20 cm and
  overlaps the forearm in height, so a hand cannot fold back under its own forearm.
  Which way a hand is rolled has to be planned; it cannot be left to how a grasp point
  happens to be defined.
- **The same box limits low grasps from the side.** To pinch a flat sheet from the
  front, the fingers open up and down, and then the housing reaches 10 cm below them.
  The sheet's tabs are 7.6 cm above the table, so the hand can only come in as far as
  the table's edge. On layout 5 (printer turned 7 degrees, left tab 7.7 cm in from the
  edge) the left housing pressed on the table's front edge with up to 10 N (2.2 lbf) for almost
  4 s while the fingers closed. The planner allows up to 3 mm of overlap with the
  surroundings, so it does not rule such a pose out. Since task version 4 a final check
  does, and that layout fails it.
- **An arm parked at the side needs free space there to come back.** Next to a machine
  or a wall the robot has to back off before it can fold its arms.
- **Pressing down with the fingertips is limited by the wrist pitch servo**, at about
  18 to 20 N (4 to 4.5 lbf) per hand. Told to press the sheet 12 mm down over the bar, both arms sit at
  that servo's 3.4 N m limit, the joint is 4 degrees behind its command, and the hands
  stop 2.7 mm short. Pressing deeper does not bend the sheet more:

  | Press depth asked | Wrist pitch torque | Hands short by | Sheet bends | Step |
  | --- | --- | --- | --- | --- |
  | 6 mm | 1.3 to 1.4 of 3.4 N m | 1.0 mm | 4.6 deg | fails: print still stuck |
  | 9 mm | 2.8 | 1.4 mm | 6.8 deg | passes |
  | 12 mm (the task) | 3.4, at the limit | 2.7 mm | 7.7 deg | passes, bend 1% above its threshold |
  | 15 mm | 3.4 | 4.6 mm | 7.7 deg | fails its bend check |
  | 18 mm | 3.4 | 6.8 mm | 7.6 deg | fails its bend check |

  (Layout 3, quick runs up to that step.) The simulated print lets go past 6 degrees,
  so 7.7 is enough here, but the arms cannot give more. The bend check asks for 60%
  of the angle the press depth implies and gets 60 to 61% on every layout: it passes by
  a hair because the wrist gives way, not because the fingers slip. I left its
  threshold alone. Whether 18 N (4 lbf) per hand bows a real spring steel sheet far enough to
  free a print is not known: the sheet's stiffness and the 6 degrees are both guesses.
  Since motor effort went into the diagnostics, every report shows it: both wrist pitch
  motors at 100% of their limit for about 3 s in that step, on every recorded layout.
- **The shoulder motors reach their limit too, when a hand is told to move fast.** In
  the six recorded runs a shoulder (6.8 N m) reaches 100% and stays at 90% or more for
  0.2 to 0.8 s while an arm wipes (layouts 2 and 5), sets off with the pad (layouts 0,
  2 and 3) or reaches for the sheet (layout 2), and for 1.6 s while wiping on layout 4.
  In these moves the hand trails its commands by about 2 cm on every layout, motor at
  its limit or not, by 3.6 cm on layout 4 and by 5 cm on layout 2. It is the speed
  asked for and not the load: pressing the pad more lightly changes nothing (see "All
  six layouts, recorded and judged"), and none of these moves carries more than the
  pad. A heavier tool or a longer reach needs slower moves or stronger shoulders.

### A fault that was not the arms

After the second try five layouts passed and layout 5 failed while peeling the sheet off
the bed: one hand 16.5 mm off its commanded place, limit 15. The record showed no
self-contact, and with the old hand roll the same layout also failed at the peel, so
it was not the change. Tracing the grasp showed a force of 1.3 kN (292 lbf) between a finger and
the sheet's tab at the moment the gripper closed, after which the base stood 17 mm
from its planned spot and the right arm's shoulder and elbow sat at their torque
limits.

The gripper had been commanded shut in one step. The simulated fingers then reach
1 m/s, which is 2 mm per physics step, and the tab is 1.2 mm thick: a finger could end
up inside it, and the contact model threw it out again. Whether that happens depends on
a fraction of a millimetre, so any layout could have been the one. The gripper now
closes at 5 cm/s per finger (my guess for a hobby-servo gripper; measure the real one).
Peak finger force while grasping went from 25 N (5.6 lbf) to 9 N (2 lbf) on the layouts that had worked,
and from 1.3 kN (292 lbf) to 13 N (2.9 lbf) on layout 5.

A real gripper would not pass through steel, but a step command on a real servo is
also the wrong way to close on a thin part, and the lesson for the evaluation is the
same either way: the step that failed was the peel, and the cause was in the grasp
before it, whose own checks had passed. `two_hand_grasp` measured the hands before the
fingers closed, not after.

Both grasp skills now measure a second time, after the fingers have closed, with the
same 4 mm limit. In the faulty run the hands were 5.7 and 23.3 mm off at that point, so
the grasp itself would have failed, one step before the peel. In the recorded runs the
hands are 0.5 or 0.6 mm off after closing on the sheet on five layouts, and 2.7 and
2.9 mm on layout 5.

### The judge on the new run

I judged the recorded run on layout 3 the same way as before: by hand, from what the
MCP tools returned (the report, the trace statistics, twelve video frames at chosen
times). Verdict "success", in agreement with the measured result. The three earlier
problems are gone: the record has no contact between parts of the robot, the idle hand
stays within 1.7 mm of its place while the other wipes (29.5 mm before), and the bed
camera shows no hand over the bed when the print starts.

One step was marked "unclear": bowing the sheet. It worked, but the bend check passed at
7.71 against 7.61 and the hands were 2.7 mm short, and nothing the tools return says
what held them back. The judgement asks for motor effort per joint in the traces, and
for trials at other press depths. I ran those depths with a debug script that reads
the simulator's motor forces directly (the table above), which is how the wrist servo
was identified. A judge working only through the MCP tools could not have found that
then. It can now: motor effort is in the traces, in each step of the report and in
`get_trace_stats`, and the judgements of the later runs quote it.

### What the judge found on layout 5

With motor effort in the diagnostics I recorded layouts 5 and 0 and judged both the same
way. Both had passed all seven checks of task version 3. On layout 0 the verdict was
"success", with only the bend marked unclear as before. On layout 5 it was "success"
too, but with one step marked as a problem and one as unclear:

- **Taking hold of the sheet.** The step's record of what touched what has the left arm
  on the table top, 1.6 s before the left fingers reach the sheet's tab. After the
  fingers closed, the hands were 2.7 and 2.9 mm from where they were meant to be. On the
  other layouts that is 0.5 or 0.6 mm, and the limit is 4.
- **Peeling the sheet off.** The base moved 2.3 cm during a step in which it does not
  drive, and the sheet pressed on its left locating pin with 13.7 N (3.1 lbf).

The traces filled in the rest. Through the peel the base creeps backwards at a steady
2.5 mm/s. The simulated base is held by a speed controller, with nothing that brings it
back to where it stood, so a steady push moves it, and 2.5 mm/s is what about 7.5 N (1.7 lbf)
does. The likely chain: the hand leans on the table's edge, the fingers close a few
millimetres off, the sheet sits slightly skewed in them, turning it presses it onto its
pin, and the base gives way.

Three things came out of that.

**The base.** A test script that holds the base in place while it is not driving (not
part of this code) gave: all six layouts still pass the seven checks, with no
self-contact. On layout 5 the hand then pressed on the table harder, 15 N (3.4 lbf) for 4.5 s,
the base stayed put, and the hands were 2.2 and 0.4 mm off after closing. On layout 2
the test turned up something new: a finger hit the printer's frame with 11 N (2.5 lbf) while the
arms folded at the end. In the normal run that finger passes the frame at 2 mm, with
the gripper open. On the other five layouts the robot keeps at least 2 cm from the
printer while it folds its arms and fetches and returns the pad.

**An eighth final check,** `no_stray_contact`. On every physics step the robot's
contacts with anything but itself and the floor are noted, per part of the robot and
thing touched. The check fails if any part pressed with 2 N (0.45 lbf) or more on something that
is not the robot's work, or pressed on its work with anything but the fingers. With it,
layout 5 fails: left arm on the table top, 9.7 N (2.2 lbf) at most, in contact for 3.84 s between
11.78 and 15.63 s. (The 7.8 N / 1.8 lbf in the step's record is the same contact as sampled 25
times a second.) I judged that recorded run again. The verdict is now "partial", in
agreement with the measured failure, and the judgement notes that the failure is
reported for the whole run and not at the step that caused it.

**The trial the judgement proposed:** press the sheet 9 mm over the bar, not 12. Run to
that step on layout 5, the wrist motors drop to 80% of their limit and the hands stop
1.4 mm short instead of 2.5, but the sheet bends 6.6 degrees instead of 7.65. The bend
check passes with more room, because it asks for 60% of the commanded bend and 9 mm
commands less. The print has less room: it lets go at 6 degrees. So 12 mm stays.

![The left hand at the sheet's tab on layout 5, as drawn and with collision shapes](img/print_bed_hand_on_table_edge.png)

The picture is the pose from the recorded run at 13.0 s, rebuilt from the recorded
joint positions and seen from the side. Left: the robot as drawn. Right: the same with
the shapes the physics uses. The fingers (red) are at the sheet's tab at the front of
the bed, and the lower edge of the hand's box (blue) sits on the table's front edge.
The drawn gripper's rails hang about as low as the box does, so this is not only the
box being cruder than the hand.

### All six layouts, recorded and judged

Task version 4 was then recorded on every layout, one run each, and every run judged
the same way.

| Layout | Checks | Judge | What the judgement points at |
| --- | --- | --- | --- |
| 0 | 8 of 8 | success | nothing new |
| 1 | 8 of 8 | partial | putting the pad back: the pad strikes the printer's left upright with 4.2 N (0.94 lbf) |
| 2 | 8 of 8 | success, less sure | four steps with little room (below) |
| 3 | 8 of 8 | success | nothing new |
| 4 | 8 of 8 | success | wiping: left shoulder motor at its limit for 1.6 s, hand 3.6 cm behind its command |
| 5 | 7 of 8 | partial | agrees with the failed check: left arm on the table's edge |

Every judgement also marks the bend as unclear, as before.

**Layout 1 is the third run on which a judge's verdict disagrees with a pass,** and the
first since the checks about the robot itself were added. The step's record of what
touched what has the pad on the printer's left upright at 160.68 s with up to 4.2 N (0.94 lbf),
and the bed camera shows the pad against the upright at that moment. The traces give
the rest: the robot moves its base a little to reach the stand, arrives at 160.40 s
with the pad still over the left side of the bed, and then takes the pad in a straight
line to above its stand. On this layout that line passes the upright, and the pad's edge catches it
0.3 s into the move. `put_back_tool` checks the hand's goal poses for room with the pad
left out of the test, and does not check the way there for the pad at all. The new
check did not catch it either: it watches the robot's own parts, and the pad is not
one. By that check's own limit of 2 N (0.45 lbf) this run would have failed if a thing in the
hand counted as part of the hand. It should, and that is the next change to make.

![Bed camera on layout 1 while the pad is carried to its stand](img/print_bed_pad_at_printer_upright.png)

Four frames of the bed camera from that run. The pad (blue) is in the left gripper, and
the printer's left upright is the dark column at the upper left. The record has the pad
on the upright from 160.68 s.

**Layout 4, wiping.** The judgement proposed a trial: press the pad more lightly (1.0 mm
of deflection, not 1.5). Run to that step, nothing changes: the shoulder is at 90% of
its limit or more for 1.4 s instead of 1.6, and the hand trails by 3.5 cm either way.
In the recorded run the motor is there as each sweep starts, where the hand is told to
go at about 20 cm/s from standing, and on the moves back, 3 cm above the sheet, at over
30 cm/s. The 3.6 cm is on one of those moves back, so it cost no wiping. So the cause
is the speed that is asked for, not the pad's drag. The time for a row is fixed in the
skill and should be an argument.

**Layout 2** passes everything and nothing touches, but four steps have little room:

- At the end of the peel the left hand is where it should be while its commands point
  14 mm elsewhere, with no motor near its limit. On the other layouts that distance is
  back to 2 or 3 mm by the end of the step. The likeliest reading is that the two arms
  are pulling against each other through the sheet. Nothing measures that, so it is a
  reading and not a finding.
- The bend, as everywhere.
- Setting off with the pad, the hand is 5 cm from where its commands put it for a
  moment, over the front of the bed, with the shoulder motor at its limit.
- Folding the arms, the open left gripper passes right beside the printer's upright.
  This is the 2 mm found earlier. The bed camera shows the gripper at the upright, but
  nothing the tools return says how close it came, and I looked at that moment only
  because I knew of the 2 mm from a probe outside the tools. The judgement says so. A
  judge with only the tools would most likely have missed it.

Not fixed, on purpose: the lean on the table, the pad against the frame, the 2 mm at the
upright, the speed of the fast moves, and the base. Each needs a decision or a change to
planning (see Next steps). The point of this round was to have them measured or, where
no check exists yet, written down from the diagnostics.

### Evidence for the library

The promotion rule, applied to the six recorded and judged runs of version 4:

- **Over all six runs, no skill meets it.** The run on layout 5 failed as a whole, and
  the rule counts a failed run against every skill used in it.
- **Over the five runs that passed,** 15 of the 16 skills the task uses meet it,
  the candidate `stand_clear` among them. `put_back_tool` does not: a judgement flags
  its step on layout 1.
- Two skills have a judgement against them: `two_hand_grasp` (layout 5, the lean on the
  table) and `put_back_tool` (layout 1, the pad against the frame).

So nothing is promoted, and I would not promote on this evidence yet. The rule is blunt
in both directions. It blames all 16 skills for one hand on a table, because a failed
final check is not tied to the step that caused it. And over the passing runs it lets
through `press_over_edge`, whose step every judgement marks "unclear", and `wipe_area`,
`peel_about_edge` and `tuck_arms`, each marked "unclear" on one layout: only "problem"
counts. A final check that names the step, and a person reading the "unclear" notes
before promoting, would fix both. (The 15 skills labelled "tested" carry that label
because I wrote them into the library that way. None of them earned it through this
rule.)

## What the simulation fakes

Listed in every report and in [`sim/print_bed/README.md`](../sim/print_bed/README.md).
The ones that matter most before trusting any of this on hardware:

- The sheet bends at one hinge line, and the print lets go at a fixed bend angle.
- The sheet's corner tabs, the bar across the bin and the pad's stand are inventions.
  The user's real sheet has no tabs, and the model has its width and depth swapped by 1 cm.
- Object positions come from the simulator, not from cameras. Perception is not built.
- The simulated base can move sideways. AhaRobot's real base is differential drive, so
  real routes need turn, drive, turn.
- The route check knows the room's exact shapes. A real robot would need a map.
- The gripper may squeeze past closed to hold a 1 mm sheet with its full force, and its
  closing speed (5 cm/s) is a guess.
- Contact forces are only as good as the contact model. Thin parts and fast fingers gave
  1.3 kN (292 lbf) that no real gripper would produce (see "A fault that was not the arms").
- The base does not hold its place while it is not driving. A steady push moves it,
  about 1 mm/s for every 3 N (0.67 lbf), so the robot gives way where a real one with braked or
  position-held wheels would not. That lowers contact forces and lets small errors
  slide (see "What the judge found on layout 5").
- The sheet's stiffness is a guess, so how far a given push bows it is too.
- The printer's `keep_clear` box (54 x 60 x 45 cm) is from memory of Prusa's listed size
  plus a margin. Measure the real printer with its spool and cables.

## Next steps

1. Run it with a real model: register the MCP server with Claude Code on the LAN
   computer, ask it to judge the recorded runs, then to write a variation of the task.
2. Decide what to do about the hand leaning on the table (layout 5). Either the planner
   refuses a grasp pose in which anything but the fingers touches the surroundings and
   looks for another place to stand, or bracing on a table is allowed on purpose and
   the check is told which surfaces may be leaned on. On the real printer it also
   depends on how the sheet is held without tabs.
3. Count what the robot carries as part of the robot: in the eighth check, and in
   `put_back_tool`, which should plan the pad's way to its stand with room around it
   (layout 1).
4. Check the working arm's way home before it folds, as is already done for a parked
   arm, and keep a minimum distance from machines along every move (layout 2).
5. Hold the base in place while the arms work, in simulation as on the robot, and run
   the six layouts again.
6. Make the speed of the fast moves an argument, and slow down when the hand trails
   (wiping on layout 4, setting off with the pad on layout 2).
7. Tie a failed final check to the step it happened in, so that the promotion rule can
   count it against the skill responsible and not against all of them.
8. Measure the real sheet: how to hold it without tabs, and how hard it has to be
   pushed to release a print. The wrist allows about 18 N (4 lbf) per hand.
9. Set up OctoPrint or PrusaLink and point `OctoPrintClient` at it (read-only first).
10. Cat play with the wand, as the first task a model writes from the library.
11. Perception for "where is the tool" and "is the bed clear", replacing `sim_state`.
12. Diagnostics the judgements asked for that are still missing: how long each contact
    in a step lasted, the base moving while it is not driving, the closest the robot
    and what it carries came to things it is not handling, how hard two hands pull
    against each other through a thing they both hold, and a limit on how far a hand
    may trail its command.
