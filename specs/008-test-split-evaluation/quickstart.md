# Quickstart: Test-split evaluation

Order matters: the test split can be opened once.

1. **Tests and lint.** `uv run pytest`; `ruff check --fix && ruff format`.
2. **Rehearsal** (about 1 h, no test data):
   `caffeinate -s uv run python experiments/final_evaluation.py rehearse`
   Expected: 4 recipes PASS (trace identical; nested and provisional metrics equal).
3. **Pre-register**: `uv run python experiments/final_evaluation.py preregister`.
   Expected: `specs/008-test-split-evaluation/preregistration.json` and its hash.
4. **Owner confirms and commits** the code and the pre-registration.
5. **Run once** (under 2 h):
   `caffeinate -s uv run python experiments/final_evaluation.py run`
   Expected: 8 refits, 10 pipeline evaluations on 10 test animals, comparisons; exit 0.
6. **Run again**: refuses and prints the completed result (SC-002).
7. **README**: test-split section from `show` output, with run IDs.
