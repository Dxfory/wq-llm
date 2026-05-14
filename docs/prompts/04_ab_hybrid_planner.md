# Prompt 04: A-B Hybrid Planner v1

Read AGENTS.md first.

Implement only A-B Hybrid Planner v1.

Prerequisite:
A-B Parent Sampler exists and tests pass.

Goal:
Create a planning-only module that proposes A-B hybrid candidate structures from `ab\\\\\\\_pair\\\\\\\_plan.jsonl`.

Do not directly submit candidates.
Do not change Step4 generation yet.
Do not change Step5, GUI, simulator, storage schema, or database files.

Allowed files:

* generation\_two/core/ab\_hybrid\_planner.py
* generation\_two/tools/plan\_ab\_hybrids.py
* generation\_two/tests/test\_ab\_hybrid\_planner.py

Allowed generated artifacts:

\- generation\_two/memory/ab\_hybrid\_candidates.jsonl

Do not modify:

* generation\_two/core/controlled\_ts\_expression\_builder.py
* generation\_two/core/result\_aware\_generation.py
* generation\_two/core/economic\_alpha\_library.py
* generation\_two/core/mutation\_engine.py
* generation\_two/storage/
* generation\_two/gui/
* generation\_two/wqg2/
* generation\_two\_backtests.db

Required behavior:

1. Read `generation\\\\\\\_two/memory/ab\\\\\\\_pair\\\\\\\_plan.jsonl` safely.
2. Generate planning records only.
3. Supported modes v1:

   * weak\_gate
   * mild\_modifier
   * correlation\_breaker
   * settings\_variant
4. Do not emit unsafe production expressions yet.
5. Do not directly use `trade\\\\\\\_when` in v1 unless explicitly marked as future/risky.
6. Candidate records should include:

   * candidate\_id
   * parent\_a
   * parent\_b
   * mode
   * expression\_template
   * resolved\_expression: null
   * status: planned
   * risk notes
7. Output:

   * `generation\\\\\\\_two/memory/ab\\\\\\\_hybrid\\\\\\\_candidates.jsonl`
8. Tests:

   * handles missing pair plan
   * creates planned candidates
   * preserves A as main signal
   * uses B only as weak modifier/correlation breaker
   * does not submit or modify DB
   * writes JSONL safely

Run:
python -m compileall -x ".*wqg2.*" generation\_two
python -m pytest generation\_two/tests/test\_ab\_hybrid\_planner.py -q
python -m pytest generation\_two/tests -q

Final report:

* Show changed files.
* Confirm planning-only.
* Confirm full suite has 0 failed.
* Confirm Step4/Step5/GUI/storage/simulator/database schema were not modified.

