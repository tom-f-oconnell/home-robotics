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
| Can the LLM help evaluate? | Yes. Every run saves per-step checks, key frames from four cameras, two videos, joint and hand traces, a record of what touched what and how hard, and the failure reason. The model reads these through MCP, writes a judgement in a fixed format, and can start more trials. Its opinion is stored apart from the measured checks, and the two are compared. Judging two runs that had passed every check found three real problems (see Results). |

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

`flex_held` is kept as a failed candidate: rolling the wrists bends the sheet only 2
degrees, because the pinched tabs turn in the fingers. Its recovery note points to
`press_over_edge`, which is what a model should find when it searches for "flex".

For the two other tasks: cat play needs one new skill (move a held tool's tip along a
path under a speed limit) and a way to see the cat; mopping with the WetJet needs
"push a held tool along a floor path". Both tools already have placeholder entries with
their safety limits in the tool list.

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
hand: measured, commanded and goal positions, gripper opening, contact; base pose;
tracked objects), and `judgements/<judge>.json`. Each step in the report also lists what
first touched what during it, with the time and the largest force between the two.

Two things are watched over the whole run, not per step: whether any part of the robot
pressed on another part of it (every physics step, with the peak force), and how far the
robot is from a machine's `keep_clear` box when that machine is started.

A judgement has a fixed format: verdict, confidence, per-step assessment with the
evidence it rests on, disagreements with measured checks, likely causes, next trials
(as argument overrides and seeds) and missing diagnostics. `submit_judgement` compares it
with the checks and reports where they differ, in both directions.

Two examples of why step checks alone are not enough, both from this work:

- In the first fixed-room runs a tall print tumbled off the tilted sheet, flew past the
  bin and landed on the floor. All 17 step checks passed. Only the final check "print is
  in the bin" failed. The tipping skill now checks where things landed itself.
- "Sheet is in place" was first measured as "sheet touches the bed". A sheet lying 5
  degrees skewed passes that. It now requires 2 mm, 1 degree and flat.
- Six recorded runs passed every step check and every final check while the robot hit
  itself and started the print with its hands over the bed. Nothing measured either.
  A judge reading the pictures and traces found both (see Results).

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

The three judgements stored so far were written by Claude in the project thread, by
hand, from what those MCP tools returned and nothing else, and submitted with
`submit_judgement` under the judge name `claude-in-thread-by-hand`. No model API call
was made. They show the interface carries enough to judge a run; they do not show how
well a model left to itself would do it.

## Results so far

All in simulation, task "clear the print bed": raise the head, lift the magnetic sheet
off, bow it over a bar to release the print, tip the print into the bin, put the sheet
back on its pins, wipe it, return the pad, fold the arms, back out of the printer's
space, confirm the bed is clear by camera, start the next print through (mock)
OctoPrint. Success means every final check passes: print in the bin, sheet seated, sheet
clean, pad back in its place, robot clear of the printer, no part of the robot pressing
on another, printer printing. The two checks about the robot itself were added after the
first six-layout runs, for the reasons under "What a judge found" below.

| Code | Rooms | Recorded | Result |
| --- | --- | --- | --- |
| First version | one fixed room, 3 runs | yes | 2 of 3. A tall print tumbled past the bin |
| Same, with that fixed | 4 varied layouts | yes | 1 of 4 |
| After the four fixes below | the same 4 layouts | no | 4 of 4 |
| Task version 2 (five final checks) | 6 varied layouts | yes, started through the MCP server | 6 of 6 by its own checks. 0 of 6 by the checks added afterwards: the robot was inside the printer's space at print start every time |
| Task version 3 (seven final checks) | layouts 0 and 3 | no | all 18 steps pass and 6 of 7 final checks pass on both. `no_self_contact` fails on both |
| Task version 3 | layout 3 | yes | the same: 18 of 18 steps, 6 of 7 final checks. The right gripper pressed on its own forearm with up to 7.6 N after letting go of the sheet |

So no run of the current task counts as a success yet. The goals of the job (print in
the bin, sheet back within 0.2 mm, sheet wiped, pad returned, print started with the
robot out of the way) are met in the recorded version 3 run; the one failing check is
about the robot touching itself.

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
- **Wiping missed the back of the sheet.** The pad pressed with 15 to 20 N, lagged
  2 to 3 cm behind the hand and snagged on the bed's rear locating pins. Fix: the tool
  list's wipe area stops 1 cm short of the pins, and the pad is lowered until the
  surface holds the hand up by 1.5 mm (about 6 N), which is also a robot-side check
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
  a rerun gave 42 and 86 N. Now the idle arm is parked at its side before one-handed
  work. In unrecorded reruns on two layouts the arms no longer touch.
- **A gripper pressed on its own forearm** after letting go of the sheet (45 N in the
  rerun). The gripper now opens 12 mm instead of 30 mm there, which brings it down to
  about 8 N but not to zero. **This is still open**, and the new whole-run check shows
  more of the same kind: on layout 0 the left wrist presses on the left forearm with up
  to 74 N somewhere between bowing the sheet and putting it back. So task version 3
  fails its own `no_self_contact` check on both layouts tried. What is known about the
  cause: the planner only rejects a pose when the robot's parts overlap by more than
  3 mm, and only at the key poses of a move, so a pose that just touches is accepted and
  the servos then push into it. Rebuilding the robot's pose from the recorded joint
  traces shows where: while bowing the sheet over the bar the robot stood so close that
  its hands were 22 cm in front of the base's centre, where the forearm has to fold back
  over the hand, and while putting the sheet back the right wrist was 5 mm from its own
  forearm. Whether AhaRobot's arm shape leaves enough room to do this work from further
  back is not known yet.

The judgement of the failed run also proposed a trial (hold the sheet higher above the
bed before it is turned and lowered). It was not run, because the skill was rewritten
instead.

Evidence for the library, from `homebot.promote` over the six recorded runs of version 2
and the judgements of two of them: 13 of the 15 tested skills meet the promotion rule.
`start_print` and `wipe_area` do not, because a judge flagged their steps. Those two and
`pick_tool`, `put_back_tool` and `seat_on_fixture` were changed after those runs, so
their evidence has to be collected again. `stand_clear` has no recorded run of a
succeeding task yet and stays a candidate. (I labelled the 15 "tested" by hand when I
wrote them; the rule was applied to them only here.)

## What the simulation fakes

Listed in every report and in [`sim/print_bed/README.md`](../sim/print_bed/README.md).
The ones that matter most before trusting any of this on hardware:

- The sheet bends at one hinge line, and the print lets go at a fixed bend angle.
- The sheet's corner tabs, the bar across the bin and the pad's stand are inventions.
  Tom's real sheet has no tabs, and the model has its width and depth swapped by 1 cm.
- Object positions come from the simulator, not from cameras. Perception is not built.
- The simulated base can move sideways. AhaRobot's real base is differential drive, so
  real routes need turn, drive, turn.
- The route check knows the room's exact shapes. A real robot would need a map.
- The gripper may squeeze past closed to hold a 1 mm sheet with its full force.
- The printer's `keep_clear` box (54 x 60 x 45 cm) is from memory of Prusa's listed size
  plus a margin. Measure the real printer with its spool and cables.

## Next steps

1. Stop the robot pressing on itself: a self-clearance margin in the motion layer, for
   every pose of a move and not only the key ones. This also says how much room
   AhaRobot's arms really have for two-handed work close to the body.
2. Run it with a real model: register the MCP server with Claude Code on the LAN
   computer, ask it to judge the recorded runs, then to write a variation of the task.
3. Measure the real sheet and decide how the robot would hold it without tabs.
4. Set up OctoPrint or PrusaLink and point `OctoPrintClient` at it (read-only first).
5. Cat play with the wand, as the first task a model writes from the library.
6. Perception for "where is the tool" and "is the bed clear", replacing `sim_state`.
