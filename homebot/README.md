# homebot

How the robot is taught a new task, and how each attempt is measured. The design and the
results so far are in [docs/task-learning.md](../docs/task-learning.md). Everything runs
in simulation; nothing here drives real hardware.

| File | What |
| --- | --- |
| `core.py` | `Skill`, `Check`, `SkillResult`, the registry, and the `Context` a skill runs in |
| `robot.py` | The arm-independent `Robot` interface skills are written against, and its simulated AhaRobot version |
| `reach.py`, `nav.py` | Where to stand to reach straight down, and routes the base can drive; for tasks all over a room |
| `skills/` | The library: `manipulation.py`, `tidy.py` (loose things: pick up, put away, put back), `devices.py` (OctoPrint), `perception.py`; `candidates/` for proposals (among them `lights.py`, which works light switches, and `lenses.py`, which asks for dirty cameras to be wiped), `learned/` for promoted ones |
| `tasks.py`, `tasks/*.json` | Tasks as JSON step lists, with loops over what a skill found (`for_each`); validation; the runner |
| `scenes.py` | Simulated scenes a task can run in, and their final checks (the task's goals, robot clear of the printer, no part of the robot pressing on another, and the robot pressing on nothing but its work) |
| `data/house_tools.yaml`, `tooldb.py` | The house tool list: where things are, what they do, where to hold them, and the space a machine needs kept clear |
| `devices/` | OctoPrint client with an in-process mock; a stand-in robot vacuum |
| `recorder.py` | Per-run diagnostics: events, traces (with each arm motor's effort), key frames, two videos, what touched what and how hard |
| `alerts.py` | Messages to the phone through ntfy, for every alert: alarms repeat until cleared, `send` never blocks or raises. Only kept in a log unless `HOMEBOT_ALERTS=1`; its docstring says how to set it up |
| `evaluate.py` | Measured reports, the judgement format, comparing a judgement with the checks, summaries over runs |
| `llm.py`, `llm_local.py` | The swappable model connection: Claude Code sign-in, Claude API, a local model, or by hand |
| `mcp_server.py` | The same library, tool list, trials and diagnostics as MCP tools for Claude |
| `promote.py` | Checks the evidence for a candidate skill and moves it into the library (a person runs this) |

```
python -m homebot.run clear_print_bed --seeds 0 1 2            # run trials; writes runs/<id>/
python -m homebot.evaluate --summary runs/*                    # pass counts over runs
python -m homebot.evaluate runs/<id> --judge claude-code       # ask a model to judge one run
python -m homebot.mcp_server                                   # MCP server (stdio)
claude mcp add homebot -- python -m homebot.mcp_server         # register it with Claude Code
python -m pytest tests -q                                      # fast tests (no full run)
```

`runs/` is not committed. Set `HOMEBOT_RUNS` to keep runs somewhere else.
