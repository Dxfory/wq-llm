# Prompt 02: Elite Seed Pool + Seed Family Dedup v1

Read AGENTS.md first.

Implement only Elite Seed Pool + Seed Family Dedup v1.

Goal:
Build an analysis-only sidecar that reads backtest\_results and extracts high-quality alpha seeds, deduplicated by structural family.

Do not change generation behavior.
Do not change Step4, Step5, GUI, simulator, storage schema, or real database files.

Allowed files:

* generation\_two/core/seed\_family.py
* generation\_two/tools/build\_elite\_seed\_pool.py
* generation\_two/tests/test\_seed\_family.py
* generation\_two/tests/test\_build\_elite\_seed\_pool.py

Allowed generated artifacts:

\- generation\_two/memory/elite\_seed\_pool.jsonl

\- generation\_two/memory/family\_memory.jsonl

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

1. Read `generation\_two\_backtests.db` safely.
2. Extract candidate seeds using thresholds:

   * official: sharpe >= 0.7 by default
   * bootstrap option: sharpe >= 0.4
   * or fitness >= 0.5 if available
   * or quality\_tag in elite/excellent/spectacular if available
   * CLI args to override thresholds
3. Parse each template/expression:

   * operators
   * fields
   * lookbacks
   * first ts operator
   * field family
   * template family
4. Compute structure family key:

   * replace concrete fields with field-family tokens
   * keep operator structure
   * bucket lookbacks
5. Examples:

   * `ts\_rank(anl10\_cpsfq1\_smart\_ests\_v1\_2357, 20)`
-> `ts\_rank(ANALYST\_REVISION\_FIELD, LB\_20)`
   * `ts\_zscore(anl14\_actual\_value\_cfps\_fy0, 20)`
-> `ts\_zscore(ACTUAL\_VALUE\_FIELD, LB\_20)`
6. Deduplicate:

   * keep best Sharpe seed per structure family
   * record duplicates skipped
7. Output JSONL:

   * `generation\_two/memory/elite\_seed\_pool.jsonl`
   * `generation\_two/memory/family\_memory.jsonl`
8. Each seed record should include:

   * source row id
   * alpha\_id
   * expression/template
   * sharpe
   * fitness
   * returns
   * turnover
   * drawdown
   * field\_family
   * operators
   * fields
   * lookbacks
   * structure\_family\_key
   * created\_at
9. Do not modify DB.
10. Tests:
* parses operator/field/lookback
* computes stable structure key
* buckets lookbacks
* deduplicates same family
* keeps best seed
* handles missing DB
* handles missing optional columns
* writes JSONL safely
* does not modify DB

Run:
python -m compileall -x ".*wqg2.*" generation\_two
python -m pytest generation\_two/tests/test\_seed\_family.py -q
python -m pytest generation\_two/tests/test\_build\_elite\_seed\_pool.py -q
python -m pytest generation\_two/tests -q

Final report:

* Show changed files.
* Confirm analysis-only.
* Confirm full suite has 0 failed.
* Confirm Step4/Step5/GUI/storage/simulator/database schema were not modified.
* Confirm real generation\_two\_backtests.db was not modified.

