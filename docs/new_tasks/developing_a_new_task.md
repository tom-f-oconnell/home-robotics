# Developing a new task: instructions

**Version 0.2-draft, 1 January 2027.** Not in force yet: the user hasn't approved it. Change the version with every edit, since each task's log records it.

The aim is a chore that would plausibly work on the real robot, in as little time as possible. Work on `tall_onepost`. A stage ends at its "good enough", not when it's perfect.

**Before starting**

- Log the request, every stage and every run with [`tools/devlog.py`](new_task_dev-time_benchmarking.md#logging-a-task).
- Look for skills, scenes and things to reuse in `homebot/skills`, `sim/household` and `sim/rooms`.
- Write the final checks now, **computed from the simulator's state**: what must be true at the end, and what must never happen (spills, hard contact, touching the cat). They alone decide pass or fail. The checks may use exact
  positions at every stage; the robot's own decisions may not from stage 4. If a check turns out wrong later, say so in the log and score older runs again.
- Set aside three layouts for stage 3 and three more for stage 4. Don't look at them until then.
- Start the **shortcut list**: everything the simulator does or knows for the robot, such as exact positions, a thing that is glued, moved or opened by itself, or extra friction. Add to it as you go.

| Stage | Do | Good enough |
| --- | --- | --- |
| 1. `feasible` | Work out reach, weight, forces and room for the hands. Try the one or two hardest contacts alone in the simulator, such as the grip that carries the most | The numbers leave a margin of about 1.5, and the hard contact works a few times in a row. If not, change the tool or the method now |
| 2. `exact` | The whole chore in one go, with exact positions and real contact. Nothing in the robot's path moves by itself | One full run passes every check. **This is the prototype:** mark it, and show a clip |
| 3. `varied` | Move everything about. Then, before polishing: take the camera pictures the chore needs and see whether the things can be found in them, and try a few full runs with the hand 3 mm off and with less grip | The three unseen layouts pass, or the reason is known and written down |
| 4. `camera` | The robot finds itself and every object by its own cameras, with realistic noise and light | Three new unseen layouts pass, or the reason is known. What is still told by the simulator is on the shortcut list |
| 5. `stress` | Make the guesses worse one at a time with [`sim/stress`](../../sim/stress/README.md), and add the cat and [people](../safety.md) | It's known which guess fails first, and at what value |

**All along**

- Take the shortcuts off the list one at a time, the most doubtful first. Give a reason for each that stays.
- Suspect the simulator when something works or fails oddly. Look at the contact before tuning the robot around it.
- Test one step from a saved state instead of the whole chore. Run layouts side by side.
- After stages 2 and 4, have someone who didn't write the code look at a video of a run that passed: a fresh session, or the user. This is to find what no check covers. Turn each problem found into a check; the look itself
  never changes a score.
- If a fault survives three fixes, stop and change the method.
- Ask the user only what would change the goal. Otherwise choose, and note the choice.

**At the end,** write the task's page: clip, results on unseen layouts, shortcut list, time and compute per stage, and **one cheap real test** for the guess that matters most, such as pulling on a real handle with a luggage scale.

## Where this comes from

The first six tasks in this folder followed roughly these stages, but not by plan:

- **Stage 1 was mostly skipped.** They went straight to whole runs with exact positions, with forces worked out along the way. Cat play passed its first full run after 36 minutes. Its string, though, turned out to pull too hard two days later.
- **Cameras came last,** for all six at once, two days later, and for most took longer than the first round: 7 h against 5 h for wet food, and about 5.5 h against 3 h for clearing the floor. Trying views earlier is meant to cut that.
- **Shortcuts were listed,** under "What is faked", but at the end.
- **Unseen layouts** were tried for several tasks, but few, and some were then used for fixing. Checks also changed midway, as with `cat_not_hit` in [cat play](cat_play.md).
- **Stress tests** started on 1 January 2027, after most of the work. They found that the simulated arms knew their joints exactly, and that some chores fail when a joint is 0.25 to 0.5 degrees off.

The 1.5 margin, the 3 mm and the three layouts are first guesses. The [benchmark idea](new_task_dev-time_benchmarking.md#the-benchmark-idea) could compare versions of this page.
