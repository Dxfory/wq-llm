# Prompt 05: SA Readiness Analyzer v1

Read AGENTS.md first.

Implement only SA Readiness Analyzer v1.

Goal:
Analyze whether the current RA pool is ready for SuperAlpha construction.

Do not build or submit SuperAlpha yet.
Do not change generation behavior.
Do not change Step4, Step5, GUI, simulator, storage schema, or database files.

Allowed files:

* generation\_two/tools/sa\_readiness\_report.py
* generation\_two/core/sa\_weighting\_policy.py
* generation\_two/tests/test\_sa\_weighting\_policy.py
* generation\_two/tests/test\_sa\_readiness\_report.py

Allowed generated artifacts:

\- generation\_two/reports/sa\_readiness\_report.json

\- generation\_two/memory/combo\_candidates.jsonl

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

1. Read:

   * `generation\_two/memory/elite\_seed\_pool.jsonl`
   * optional family memory
   * optional pattern diagnosis
2. Check SA readiness:

   * RA count >= 10
   * seed family diversity
   * estimated self-correlation risk
   * turnover sanity
   * returns sanity
   * Sharpe/Fitness quality
   * drawdown sanity
   * long/short balance if available
3. Support weighting policies:

   * equal weight baseline
   * inverse volatility concept:
`stat = generate\_stats(alpha); 1 / ts\_std\_dev(stat.returns, 252)`
   * Sharpe-weighted placeholder
   * Fitness-weighted placeholder
   * correlation-aware placeholder
4. Output:

   * `generation\_two/reports/sa\_readiness\_report.json`
   * readable terminal report
5. Tests:

   * handles missing elite pool
   * reports not ready if RA count < 10
   * reports family diversity
   * includes equal-weight baseline
   * includes inverse volatility weighting policy description
   * does not modify DB

Run:
python -m compileall -x ".*wqg2.*" generation\_two
python -m pytest generation\_two/tests/test\_sa\_weighting\_policy.py -q
python -m pytest generation\_two/tests/test\_sa\_readiness\_report.py -q
python -m pytest generation\_two/tests -q

Final report:

* Show changed files.
* Confirm analysis-only.
* Confirm full suite has 0 failed.
* Confirm Step4/Step5/GUI/storage/simulator/database schema were not modified.

