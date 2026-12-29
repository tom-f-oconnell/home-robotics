Skills proposed by an LLM (or a person) that have not earned a place in the library yet.

One file per skill, each defining a function decorated with
`@skill(..., status="candidate")`. They are not imported unless asked for
(`homebot.skills.load_candidates()`, `python -m homebot.run --candidates`, or the MCP
server started with `--allow-candidate-code`), and they only ever run in simulation.

`python -m homebot.promote <skill> runs/...` checks the evidence and, with `--apply`,
moves the file to `../learned/` with status "tested". Review the code first: the lint in
`homebot/skills/__init__.py` catches mistakes, it is not a sandbox.
