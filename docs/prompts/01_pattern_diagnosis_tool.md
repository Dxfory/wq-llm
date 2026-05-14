# Prompt 01: Pattern Diagnosis Tool v1

Read AGENTS.md first.

Implement only Pattern Diagnosis Tool v1.

Goal:
Create a CLI tool that analyzes `generation\_two\_backtests.db` and reports which operators, fields, field families, lookbacks, and template patterns are performing well or badly.

Do not change generation behavior.
Do not change Step4, Step5, GUI, simulator, storage schema, or real database contents.

Allowed files:

* generation\_two/tools/diagnose\_alpha\_patterns.py
* generation\_two/tests/test\_diagnose\_alpha\_patterns.py

Do not modify:

* generation\_two/core/controlled\_ts\_expression\_builder.py
* generation\_two/core/result\_aware\_generation.py
* generation\_two/core/economic\_alpha\_library.py
* generation\_two/core/mutation\_engine.py
* generation\_two/storage/
* generation\_two/gui/
* generation\_two/wqg2/
* generation\_two\_backtests.db

Allowed generated artifacts:

\- generation\_two/memory/pattern\_diagnosis\_latest.json

Required behavior:

1. Read `generation\_two\_backtests.db` safely.
2. Support CLI args:

   * `--db generation\_two\_backtests.db`
   * `--limit 30`
   * `--since-id optional`
   * `--min-count default 2`
   * `--out generation\_two/memory/pattern\_diagnosis\_latest.json`
3. Analyze:

   * total rows
   * positive count
   * negative count
   * avg Sharpe
   * best Sharpe
   * worst Sharpe
   * operator performance
   * lookback performance
   * field performance
   * field family performance
   * top 10 alpha records
   * bottom 10 alpha records
   * candidate bad patterns
4. Parse template/expression to extract:

   * ts operators
   * fields
   * lookbacks
   * template family
5. Field family rules:

   * `anl10\_cpsfq` -> analyst quarterly forecast
   * `anl10\_cpsfy` -> analyst yearly forecast
   * `anl10\_cpsinnovation` -> innovation score
   * `anl14` -> actual/value/fundamental actual
   * `annual\_basic` -> annual fundamental
   * `mdl140` -> model/qes score
   * unknown fallback
6. Recommendations:

   * operators to increase/reduce
   * lookbacks to increase/reduce
   * field families to increase/reduce
   * heavy operator warning
   * ts\_min/ts\_max warning
7. Output readable terminal report and JSON report.
8. Tests:

   * handles missing DB
   * handles missing optional columns
   * parses operators/fields/lookbacks
   * computes operator stats
   * computes field family stats
   * produces recommendations
   * does not modify DB

Run:
python -m compileall -x ".*wqg2.*" generation\_two
python -m pytest generation\_two/tests/test\_diagnose\_alpha\_patterns.py -q
python -m pytest generation\_two/tests -q

Final report:

* Show changed files.
* Confirm analysis-only.
* Confirm full suite has 0 failed.
* Confirm database was not modified.

