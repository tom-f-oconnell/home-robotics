# Developing a new task: instructions

**Version 1.3, 2 January 2027.** For tasks started from now on. Change the version with every edit, since each task's log records it. The user may change anything here.

The aim is a chore that would plausibly work on the real robot, in as little time as possible. Work on `tall_onepost`. A stage ends at its "good enough", not when it's perfect.

**Before starting**

- Log the request, every stage and every run with [`tools/devlog.py`](new_task_dev-time_benchmarking.md#logging-a-task).
  - **One name for the task, which no other task has:** `python tools/devlog.py tasks` lists those in use. `start` refuses a name that's taken. To go on with that same task in another session, use `start --join`. Push the log right after `start`, so that
    others see the name.
  - **The model's work is sorted from the same log.** In a terminal this happens by itself at every `step` and `mark`. In the cloud, do it once at the end, which takes [a few calls](new_task_dev-time_benchmarking.md#cloud-sessions).
  - `mark done` at the end, and before going on to another task in the same session. Commit the log with the work.
- Look up what there is to reuse in [reusable_parts.md](reusable_parts.md). At the end, add what the next task could reuse.
- **Test the simulator for the things at hand,** alone and before the chore: does it slide, stretch, weigh, and grip as the real thing would, and is gravity on? Write down what was compared with what.
- Write the final checks now, **computed from the simulator's state**: what must be true at the end, and what must never happen (spills, hard contact, touching a pet). They alone decide pass or fail. **Two
  parts of the robot touching, however lightly, always fails a run** (built in, see [below](#checks-that-are-built-in)). Say what else the robot may press on, and how hard. The checks may use exact
  positions at every stage; the robot's own decisions may not from stage 4. If a check turns out wrong later, say so in the log and score older runs again.
- Set aside three layouts for stage 3 and three more for stage 4. Don't look at them until then.
- Start the **shortcut list**: everything the simulator does or knows for the robot, such as exact positions, a thing that is glued, moved or opened by itself, or extra friction. Add to it as you go.

| Stage | Do | Good enough |
| --- | --- | --- |
| 1. `feasible` | Work out reach, weight, forces and room for the hands. Try the one or two hardest contacts alone in the simulator, such as the grip that carries the most | The numbers leave a margin of about 1.5, and the hard contact works a few times in a row. If not, change the tool or the method now |
| 2. `exact` | The whole chore in one go, with exact positions and real contact. Nothing in the robot's path moves by itself | One full run passes every check. **This is the prototype:** mark it, and show a clip |
| 3. `varied` | Move everything about. Look at some runs by eye ([which](#which-runs-to-look-at)). Then, before polishing: take the camera pictures the chore needs and see whether the things can be found in them, and try a few full runs with the hand 3 mm off and with less grip | The three unseen layouts pass, or the reason is known and written down |
| 4. `camera` | The robot finds itself and every object by its own cameras, with realistic noise and light. The [safety limits](../safety.md) are on from here (`HOMEBOT_PLAN=1`) | Three new unseen layouts pass, or the reason is known. What is still told by the simulator is on the shortcut list |
| 5. `stress` | Make the guesses worse one at a time with [`sim/stress`](../../sim/stress/README.md), an arm that sags included (`sag=2.5`, in mm). A simulated pet, so far always a cat, only for the safety tests and for chores about pets | It's known which guess fails first, and at what value |

**All along**

- Take the shortcuts off the list one at a time, the most doubtful first. Give a reason for each that stays.
- Suspect the simulator when something works or fails oddly. Look at the contact before tuning the robot around it.
- **Plan before simulating.** Ask the motion planner for the whole chore's moves on every layout first, which takes seconds. Where it finds no way without touching, try other places to stand, then report the layout and what was
  in the way. That it found none doesn't prove there is none.
- **Stop early.** End a run at its first definite failure (`HOMEBOT_SELF_CHECK=stop`; something dropped, too much force), and a batch once it can't reach its target: [`tools/batch.py`](../../tools/batch.py) runs 3 layouts, then
  10, then the rest. Options being compared get the same layouts. Say how many weren't run.
- Test one step from a saved state instead of the whole chore. Run layouts side by side.
- If a fault survives three fixes, stop and change the method.
- **Set a limit of time and cost for each stage,** at the start. When it's reached, stop and report briefly: what works, what is in the way, and what more would cost.
- Ask the user only what would change the goal. Otherwise choose, and note the choice.

**At the end, say first what was given up:** things skipped, checks loosened, layouts not run. Then write the task's page: clip, results on unseen layouts, shortcut list, time and compute per stage, and **one cheap real test** for the guess that matters most, such as pulling on a real handle with a luggage scale.

## Checks that are built in

[`self_check.py`](../../robot/aharobot/self_check.py) runs at every step of every chore that moves the arms through the shared control (`Controller`):

- **Touching itself:** any contact between two parts of the robot, except the two fingers of one hand. Another exception needs a name and a reason in `ALLOWED`. In a script, `judge(row)` fails the result.
- **About to touch itself:** commanded joints that would leave less than 4 mm between two parts. Noted by default, refused with `HOMEBOT_SELF_CHECK=refuse`.
- **Pressing on other things,** with the arm or with what it holds: only reported for now (`HOMEBOT_CONTACT_LOG=FILE`), until each chore has its own limits.

The cloth simulation of folding moves the arms itself and has the same check in `fold_garment.py`, but no batches or clips.

## What counts as passed

A run passes only if its final checks pass **and** no step stayed failed or crashed, even one with `"on_fail": "continue"`. A later try of the same step makes up for it, and so does a later step that says so with `"recovers": ["tidy"]`.
`tools/batch.py` applies the same rule to scripts, by their log and notes. `python tools/batch.py --out FOLDER --recount` goes over an old batch again (with the same `--ok`, if it had one).

## Which runs to look at

Failures are grouped by what the program noted: the first failed check, the step, and the parts involved (`failures.note`, which homebot tasks call by themselves). `tools/batch.py` prints the groups, names the runs to look at, and
writes a page with a clip of one or two failures per group. `python tools/batch.py --tally` shows which failures are common over all tasks. Look at:

- one or two of each group. If their causes differ, split the group by another recorded number and look at more;
- every failure without a noted reason. If all runs fail alike, look at one first: the test itself may be wrong;
- of those that passed, the first two, the ones nearest a limit, and two at random. All of them if there are five or fewer.

Look before the camera stage, and at a few again at the end. Best by someone who didn't write the code: a fresh session, or the user. Turn what is found into a check; the look itself never changes a score.

## Joining partway

For work that was already going. At its next stopping point, without redoing finished stages:

1. Its stage is the first one whose "good enough" it hasn't met. Write that on its page.
2. Before stage 4: follow this page from there on. In stage 4 or 5: take only what saves time or keeps the score honest, which is the rest of this list.
3. Write down its final checks and its shortcut list as they are now. Results from before the self-contact check don't count as passes until run again.
4. Set aside three layouts nobody has looked at, and score on those.
5. Run many layouts only through `tools/batch.py`, and log from now on with `tools/devlog.py`. Don't reconstruct earlier times.

## Where this comes from

The first six tasks in this folder followed roughly these stages, but not by plan:

- **Stage 1 was mostly skipped.** They went straight to whole runs with exact positions, with forces worked out along the way. Cat play passed its first full run after 36 minutes. Its string, though, turned out to pull too hard two days later.
- **Cameras came last,** for all six at once, two days later, and for most took longer than the first round: 7 h against 5 h for wet food, and about 5.5 h against 3 h for clearing the floor. Trying views earlier is meant to cut that.
- **Shortcuts were listed,** under "What is faked", but at the end.
- **Unseen layouts** were tried for several tasks, but few, and some were then used for fixing. Checks also changed midway, as with `cat_not_hit` in [cat play](cat_play.md).
- **Stress tests** started on 1 January 2027, after most of the work. They found that the simulated arms knew their joints exactly, and that some chores fail when a joint is 0.25 to 0.5 degrees off.

The 1.5 margin, the 3 mm and the three layouts are first guesses. The [benchmark idea](new_task_dev-time_benchmarking.md#the-benchmark-idea) could compare versions of this page.
