# How long new tasks take to develop: logging now, a benchmark later

Two things are here:

1. **Logging, in use from 2 January 2027:** wall time by step, CPU-hours, GPU-hours, model, effort, tokens and turns for every new task.
2. **An idea for later, not built:** give the same tasks to new sessions that start with no knowledge of them, and compare how close they get and how long they take.

## Logging a task

`tools/devlog.py` needs only Python. Set the task's name once per shell, or give `--task` each time.

```bash
export DEVLOG_TASK=wash_windows
python tools/devlog.py start --at 2027-01-02T10:00Z --prompt request.txt   # when the user asked, and a file with the exact request
python tools/devlog.py tasks                                 # names in use, here and on main. start refuses them, unless given --join
python tools/devlog.py step exact                            # a stage starts, and the one before it ends
python tools/devlog.py run -- python sim/windows/run.py 0    # put this in front of every simulation, render, test or training run
python tools/devlog.py step wait:user                        # waiting is a step too: wait:user, wait:gpu
python tools/devlog.py mark prototype                        # first plausible solution
python tools/devlog.py mark all_pass                         # first run that passes every check
python tools/devlog.py report wash_windows --until prototype
```

Use the stages of [Developing a new task](developing_a_new_task.md) as steps: `feasible`, `exact`, `varied`, `camera`, `stress`. Add `write-up` and the waits. `start` also logs the version
of those instructions, the commit, and a fingerprint of the request. The request's own words belong with the transcript, outside this repository. Commit the log with the work, and once right after `start`, which takes the name. It goes to
`docs/new_tasks/dev_time/TASK/`, one file per session, so sessions on several machines can log the same task.

| What | How it is measured |
| --- | --- |
| Wall time by step | From one `step` to the next in the same session. Two sessions at once each count, so steps can add up to more than the total |
| CPU-hours | Processor time of the command and all it started, as the system counts it. Something left running in the background after the command ends is missed |
| GPU-hours held | Time during which the command, or something it started, had the GPU open. **The main number** |
| GPU-hours busy | The same, times its own share of the GPU's time, looked up every 5 s. On a shared GPU this leaves the other jobs out. Through NVIDIA's sharing service (MPS), as the cloth runs go, it's only an estimate ("about"): the service's share, split evenly among the programs using it. Programs that only draw pictures show no share, so theirs is "unknown" |
| Runs side by side | "Some run going" counts overlapping runs once; "runs added up" counts each |
| Runs cut off with their machine | Counted as runs that never reported an end. Their time is missing |

### Model, effort, tokens and turns

Where the session's transcript is on disk (Claude Code in a terminal), one command reads it all, subagents included:

```bash
python tools/devlog.py llm --transcript ~/.claude/projects/PROJECT/SESSION.jsonl
```

A cloud session has no transcript on its disk. It can look up its own events with the `list_events` tool (`kinds: ["result"]`, `limit: 100`).
The newest `result` event holds totals for the whole session, so one is enough. Copy these fields:

```bash
echo '{"modelUsage": {"MODEL": {"inputTokens": 0, "cacheCreationInputTokens": 0, "cacheReadInputTokens": 0, "outputTokens": 0, "thinkingTokens": 0}},
       "duration_api_ms": 0, "total_cost_usd": 0}' | python tools/devlog.py llm --result - --new-turns 12
```

- **When:** at each mark and when a stage ends. An event appears only once its turn has ended, so the numbers lag by the turn that is going. Log them again at the start of the next one.
- **Turns** are the model's replies. In an event, count `begun_message_ids`. Its `num_turns` is a different, higher count. Turns that were cut off by a restart are missing, so
  the report says "at least".
- **Effort** comes from `$CLAUDE_EFFORT`. If a session changes effort or model midway, log once before the change.
- **A session that did other work first:** log once with `--baseline` at the start. The report takes that off.

### What kind of work

**A draft.** Every reply of the model is sorted by task, by activity and by subject, by fixed rules that read the session's own record. No model is asked.

- **Claude Code in a terminal:** it happens by itself at every `step` and `mark`. Work after the last `mark` is added by `python tools/devlog.py work`.
- **Cloud sessions:** once at the end, [as below](#cloud-sessions).
- **By hand, for any session:** `python tools/devlog.py work --transcript ~/.claude/projects/PROJECT/SESSION.jsonl`. For a session that logged nothing, add `--task NAME`, and all of it goes there.

**Which task a reply was for** comes from what the session logged:

- A task begins with the user's message before its first `step`, or at the time given to `start --at`, but never before the last record of the task before it.
- It ends with the first record of another task, or with the user's next message after `mark done`. Logging a step again reopens it.
- A subagent counts for the task that was going when it started. Two tasks worked on at the same time in one session can't be told apart.
- Several sessions can work on one task: each writes its own file, and the report adds them up.

The report adds tables by activity, by subject and by model and effort: replies, the model's time, time in tools, tokens, and list price. The log gets numbers and labels only, in `dev_time/TASK/work/`. Running the command again replaces the session's file.

| Activity | Told by |
| --- | --- |
| plan | Plan mode, briefs for subagents, and replies that were nearly all thinking |
| look up | Reading, searching, the web, throwaway scripts outside the repository |
| build | Changes to the repository's files |
| diagnose | Reading a run's results, looking at pictures, and any reading after a failed run until the next change |
| run | Starting a run, waiting for it, looking whether it still goes. Time in tools is booked here, also the wait between turns for a run in the background |
| write up | Changes to docs, commits, merges, messages, answers |

**Subject** is motion, sensing, task logic, scene and simulator, checks, tool CAD, shared code, or none, by the files touched (`FILES` in [`work_kinds.py`](../../tools/work_kinds.py)). A run counts for what was changed before it. "Mixed" and "unknown" are left as they are.

**A try** is a change followed by the same run again, counted from a failure until that run passes. Two things can mislead it: a run whose failure isn't in its exit code or in words such as FAILED, and a change that loosens the check.

#### How far to trust it

- **Tokens, time and price:** taken from the record. With a transcript, the price came out the same to the cent as Claude Code's own total, in one made-up session.
- **Activity:** on 34 replies labelled by hand that weren't used to write the rules, 24 agreed (71%).
- **Subject:** 23 of 31 there, but most of those were "none". The files of 43 commits gave the same subject as the commit message in only 24 (56%). The older chores keep motion, sensing and logic in one script, so "task logic" holds some of each.
- **Not tested on ordinary robot coding.** The replies came from a session running batches and from sessions reading and writing about this repository. No fix with several tries was among them, so that count is only tested on made-up records.

Check it on the first real task: `work --sheet FILE.csv` writes 60 random replies to label by hand, and `work --score FILE.csv` counts how often the rules agree.

`work --ask claude-haiku-5-5 --max-usd 0.05` lets a small model label what is mixed, unknown or "task logic", through the `claude` command. It is off unless asked for, sees shortened commands and code with known kinds of keys removed, and hasn't been tried with a real model yet.

#### Cloud sessions

| | Terminal | Cloud session with one repository | Thread of a cloud project |
| --- | --- | --- | --- |
| Transcript on disk | Yes | Not checked | No |
| Tools, files and times of each reply | Yes | From its events | From its events |
| Input and cache tokens of each reply | Yes | From its events | From its events |
| Output tokens of each reply | Yes | Estimated. Exact for a turn | Estimated. Exact for a turn |
| Subagents' output | Yes | Rough guess | Rough guess |
| Effort | Each reply | One level for the session | One level for the session |
| Hooks in `.claude/settings.json` | [Yes](https://code.claude.com/docs/en/hooks) | [Yes](https://code.claude.com/docs/en/cloud-environments#what-carries-over-from-your-setup) | [No](https://code.claude.com/docs/en/claude-projects#what-threads-pick-up-from-your-repositories) |

**At the end of the work, before the last commit:**

1. Call the `list_events` tool with this session's own id (`get_session` without an id shows it), `kinds: ["user", "assistant", "result", "system"]` and `limit: 100`. The answer is too long for the model, so it's saved to a file under
   `/tmp/claude-tool-results`, for under 1,000 tokens. Don't read the file.
2. Run `python tools/devlog.py work`. It finds this session's files there and leaves out those of other sessions.
3. If it says that the events don't go back to the start, call `list_events` again with the `before_id` it names, and repeat.

- **Only the session can do this.** The tool belongs to the model, so a script can't fetch the events. A session without that tool leaves this out. Leave no page out: `work` says when replies are missing in between.
- **A page that is short comes back in full** and isn't saved. Ask for 100 events at once, so that this only happens in very short sessions.
- **How good the estimate is:** in two sessions the replies added up to 89% and 95% of what the session's own cost counter rose by ($7.16 of $8.06, $2.83 of $2.98). The rest is probably calls that the events don't show.
- **A hook isn't needed.** One could log tool, file and time, but project threads don't run a repository's hooks, and the events hold the same.
- **Exact numbers in the cloud** would need Claude Code's [telemetry](https://code.claude.com/docs/en/monitoring-usage#telemetry-from-cloud-sessions-and-claude-tag), set in the environment's variables. It gives tokens, time and effort for each request, but needs a collector that the sessions can reach. Not tried.

#### What it can and can't decide

- **Can:** where the money and time go; which separate jobs (finding data, tool CAD, looking at clips) are large enough to hand to a cheaper model; whether waiting for runs or the model is the larger part.
- **Can't:** whether a cheaper model or lower effort would have done as well. That takes the same work done both ways, which is the benchmark below. Comparing different tasks would mostly compare the tasks.
- **Expect little from effort alone.** For cat play below, thinking was about 5% of the list price and all output about 21%. The rest is reading the conversation again with every reply, so fewer replies and shorter conversations save more. A cheaper model lowers all of it.

### Transcripts

Transcripts stay out of this repository, which is public. They hold everything a session read, which can include keys and personal details.

- **On disk:** `python tools/devlog.py transcript SESSION.jsonl FOLDER --remove NAME` saves a copy without common kinds of keys, email addresses, home folder names and the words given.
  It refuses a folder inside a git repository. It can't know every kind of secret, so read a copy before sharing it. Claude Code deletes transcripts after
  [30 days](https://code.claude.com/docs/en/sessions) unless `cleanupPeriodDays` is set higher.
- **Cloud sessions:** the transcript stays with the session on claude.ai. Every commit's `Claude-Session` line links to it. A session can save its events a page at a time, [as above](#cloud-sessions). No way to download one in bulk was found.

### What can't be logged

- What the model was thinking about. `work` sorts a reply by what it did next, and the other token counts are split only by when they were logged.
- Load on the model's servers. It is part of the model's own time.
- What a subscription is charged. The cost in the logs is the list price.

## What the first six tasks show

CPU-hours and GPU-hours were not kept and can't be recovered. Model totals could be read back from the sessions, all Claude Opus 5.6.

**First round only,** from the request to the end of the first round of work:

| Task | Wall time | Model's own time | Share | Output tokens | List price |
| --- | --- | --- | --- | --- | --- |
| [Water and dry food](water_and_dry_food.md) | 2 h 25 min | 26 min | 18% | 187,000 | $14 |
| [Wet food](wet_food.md) | 5 h 8 min | 54 min | 17% | 370,000 | $33 |

**So in these two, over 80% of the time was not the model.** It was runs, other commands, waiting, and sharing code with the other sessions. How much of that was simulation is not
known. The [litter box log](litter_box.md) says most of its time went on waiting for simulations, and the water and dry food log that a large part went on faults in the simulator. If all of it took no time at all, the work would have been 5 to 6 times faster. Real gains will be smaller.

**Everything since,** up to the evening of 1 January 2027. This includes finding things by camera and later fixes, so it is not the cost of a prototype:

| Task | Model's own time | Output tokens (thinking) | List price |
| --- | --- | --- | --- |
| [Cat play](cat_play.md) | 1 h 56 min | 802,000 (205,000) | $76 |
| [Mopping](wetjet_mopping.md) | 1 h 40 min | 651,000 (165,000) | $60 |
| [Litter box](litter_box.md) | 1 h 28 min | 620,000 (173,000) | $58 |
| [Wet food](wet_food.md) | 1 h 28 min | 615,000 (177,000) | $57 |
| [Clearing the floor](clear_floor.md) | 1 h 19 min | 545,000 (141,000) | $55 |
| [Water and dry food](water_and_dry_food.md) | 46 min | 334,000 (92,000) | $30 |

None of these sessions used subagents, as far as the events read show. The effort level of the earlier rounds was not recorded. The first-round split of the other four can still be read back.

Run logs in `docs/runs` do keep seconds per run: about 1,500 runs, 150 hours added up, mostly garment folding. Many ran side by side on a shared GPU, so these are not GPU-hours.

## The benchmark idea

**Question:** if the process started over, in new sessions without what this project has learned, how close would they get to the same performance, and how long would it take?
Then change one thing at a time: the model, the effort level, more cores or GPUs, or the version of the [instructions](developing_a_new_task.md), and see what moves.

### What has to be fair

- **No leaks.** The repository holds the answers: skills, task files, tests, write-ups, clips and git history. So does any saved project memory. A new session needs a copy from a fixed commit with
  the task's own files and the history removed, no memory, and no access to the public repository. A newer model may also have seen this repository in training, so at least one task should be new and unpublished.
- **Two kinds of start, kept apart.** "Has the shared skills, lacks this task" measures the next new task. "Has the robot and simulator only" measures the whole process.
- **Scoring by computed checks the session can't see or touch.** Pass or fail is computed from the simulator's state, as in the tasks here, and never judged by eye. Fix the checks beforehand. Keep the final checks and a set of unseen layouts outside its copy. Sessions here have changed checks midway, sometimes because the check was wrong. Score the existing solution on the
  same layouts with the same checks, since its published numbers come from layouts it was tuned on.
- **The same help.** Write down in advance what the user would answer to likely questions, and count the questions.
- **The same machine, with nothing else on it.** Otherwise a busy GPU looks like a slow model.
- **Repeats.** The same start can end very differently. Three runs each give a rough idea; small differences need more. Report every run, and give unfinished runs a fixed time limit instead of dropping them.

### What to measure

- **A curve, not one number:** the score on unseen layouts against wall time, against tokens and against CPU-hours and GPU-hours. Save a commit at every mark, and score them all afterwards.
- **Times** to the first plausible solution, to the first full pass, and to the existing solution's score.
- **Where the time went:** model, runs the session waited for, runs in the background, waiting for the user or a GPU, and setting up.
- **Passes that shouldn't be:** a separate reviewer, a person or another model, looks at some of the passing videos. Their finds are reported beside the score and become checks for the next round. This is needed: for the
  [printer bed](../task-learning.md), 5 of 6 runs passed the checks, and a judge reading the records accepted only 4 of them.

### How much speed could help

The report ends with the most that faster runs could save: the time with some run going, or the time that wasn't the model's, whichever is smaller. If a share *p* of the wall time is waiting for runs and these get *s* times
faster, the whole gets 1 / (1 − *p* + *p* / *s*) times faster. With *p* = 0.6, runs 4 times faster give 1.8 times, and no speed gives more than 2.5 times.

Three different things can be sped up, and they need different fixes:

| If the time goes to | Then try |
| --- | --- |
| Many layouts, one after another | More cores or machines. Compare CPU-hours with "some run going": if that is far below the number of cores, there is room |
| One long run | A faster simulator, starting from a saved state close to the step being worked on, or shorter tests of one step. More cores don't help |
| Many rounds of fix and try | Better failure reports, several fixes tried at once, or a stronger model |

This can be tested without a model: run the recorded commands of one task again with 1, 4 and 16 cores.

### How to run it

Use Claude Code on one's own machine without a person at it: `claude -p --output-format stream-json --verbose` [gives every event](https://code.claude.com/docs/en/headless), with tokens, model and cost, so the transcript and
the numbers come for free. Its `--max-budget-usd` can cap a run. Other model makers' tools can be wrapped the same way, as long as they report tokens. Compare those by money and time, since their tokens are not the same size.

### Suggested first round

Two tasks, one easy and one hard, such as water and dry food and wet food. Three repeats each, same model and effort, skills kept. At the list prices above that is about $140 of model use, as a guess: a session without this project's notes may need more.
It shows how much the results vary between repeats. Only then is it clear how many runs a comparison between models or effort levels needs.

### Still to decide

- Whether to stop a run at the first prototype, which is cheaper, or at a fixed score.
- Whether several sessions may share work, as they did here. That made these tasks faster in some ways and slower in others, and is hard to repeat exactly.
- How many layouts to keep unseen, and who keeps them.
