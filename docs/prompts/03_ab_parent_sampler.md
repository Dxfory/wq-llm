# Prompt 03: A-B Parent Sampler v1

Read AGENTS.md first.

Implement only A-B Parent Sampler v1.

Prerequisite:
Elite Seed Pool + Seed Family Dedup exists and tests pass.

Goal:
Create an analysis-only module that samples diverse A-B parent pairs from `elite\_seed\_pool.jsonl`.

Do not change generation behavior.
Do not submit candidates.
Do not change Step4, Step5, GUI, simulator, storage schema, or database files.

Allowed files:

* generation\_two/core/ab\_parent\_sampler.py
* generation\_two/tools/plan\_ab\_pairs.py
* generation\_two/tests/test\_ab\_parent\_sampler.py

Allowed generated artifacts:

\- generation\_two/memory/ab\_pair\_plan.jsonl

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

1. Read `generation\_two/memory/elite\_seed\_pool.jsonl` safely.
2. Sample A-B pairs where:

   * A is the stronger seed
   * B is from a different seed family when possible
   * B is heterogeneous by field family/operator/lookback
   * repeated parent usage is limited
3. A-B principle:

   * A is main signal carrier
   * B is weak gate / regime condition / risk filter / data-source perturbation / correlation breaker
   * do not create destructive A+B or aggressive A\*B directly
4. Output:

   * `generation\_two/memory/ab\_pair\_plan.jsonl`
5. Each pair record should include:

   * pair\_id
   * a\_seed\_id
   * b\_seed\_id
   * a\_family
   * b\_family
   * tag\_pair
   * purpose
   * allowed\_modes
   * reason
6. Tests:

   * handles missing elite pool
   * avoids same family when alternatives exist
   * prefers high-quality A
   * limits repeated parent usage
   * writes JSONL safely
   * does not modify DB

Run:
python -m compileall -x ".*wqg2.*" generation\_two
python -m pytest generation\_two/tests/test\_ab\_parent\_sampler.py -q
python -m pytest generation\_two/tests -q

Final report:

* Show changed files.
* Confirm planning-only.
* Confirm full suite has 0 failed.
* Confirm Step4/Step5/GUI/storage/simulator/database schema were not modified.

