\# Prompt 05: Submission Check Parser v1



Read AGENTS.md first.



Implement only Submission Check Parser v1.



Goal:

Parse WorldQuant submission/check/failure information into structured feedback categories so future generation can understand why alphas failed.



Do not change generation behavior.

Do not change Step4, Step5, GUI, simulator, storage schema, or real database files.



Allowed files:

\- generation\_two/core/feedback\_classifier.py

\- generation\_two/tools/parse\_submission\_checks.py

\- generation\_two/tests/test\_feedback\_classifier.py

\- generation\_two/tests/test\_parse\_submission\_checks.py



Allowed generated artifacts:

\- generation\_two/memory/failure\_feedback.jsonl



Do not modify:

\- generation\_two/core/controlled\_ts\_expression\_builder.py

\- generation\_two/core/result\_aware\_generation.py

\- generation\_two/core/economic\_alpha\_library.py

\- generation\_two/core/mutation\_engine.py

\- generation\_two/storage/

\- generation\_two/gui/

\- generation\_two/wqg2/

\- generation\_two\_backtests.db



Required behavior:



1\. Parse common failure/check messages into stable labels:

&#x20;  - low\_sharpe

&#x20;  - low\_fitness

&#x20;  - high\_self\_correlation

&#x20;  - high\_production\_correlation

&#x20;  - high\_turnover

&#x20;  - weight\_concentration

&#x20;  - low\_subuniverse

&#x20;  - runtime\_timeout

&#x20;  - submit\_failed

&#x20;  - unknown



2\. Support input from:

&#x20;  - raw text logs

&#x20;  - JSON-like dict records

&#x20;  - database rows if available

&#x20;  - missing/empty input safely



3\. Output feedback records to:

&#x20;  - generation\_two/memory/failure\_feedback.jsonl



4\. Each feedback record should include:

&#x20;  - alpha\_id if available

&#x20;  - expression/template if available

&#x20;  - failure\_label

&#x20;  - raw\_message

&#x20;  - suspected\_cause

&#x20;  - recommended\_fix

&#x20;  - created\_at



5\. Do not modify DB.



6\. Tests:

&#x20;  - classifies LOW\_SHARPE

&#x20;  - classifies LOW\_FITNESS

&#x20;  - classifies HIGH\_SELF\_CORRELATION

&#x20;  - classifies HIGH\_TURNOVER

&#x20;  - classifies runtime timeout

&#x20;  - handles unknown messages

&#x20;  - handles missing input

&#x20;  - writes JSONL safely

&#x20;  - does not modify DB



Run:

python -m compileall -x ".\*wqg2.\*" generation\_two

python -m pytest generation\_two/tests/test\_feedback\_classifier.py -q

python -m pytest generation\_two/tests/test\_parse\_submission\_checks.py -q

python -m pytest generation\_two/tests -q



Final report:

\- Show changed files.

\- Confirm parser-only / analysis-only.

\- Confirm full suite has 0 failed.

\- Confirm Step4/Step5/GUI/storage/simulator/database schema were not modified.

\- Confirm real generation\_two\_backtests.db was not modified.

