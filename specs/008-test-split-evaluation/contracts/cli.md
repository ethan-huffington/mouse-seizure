# Contract: `experiments/final_evaluation.py`

```
uv run python experiments/final_evaluation.py preregister   # write preregistration.json
caffeinate -s uv run python experiments/final_evaluation.py rehearse [--recipe NAME]
caffeinate -s uv run python experiments/final_evaluation.py run
uv run python experiments/final_evaluation.py show
```

| command | reads test split | behaviour | exit |
|---|---|---|---|
| `preregister` | IDs only (manifest) | builds the definition, writes the file, prints its hash and the git commands to commit it; refuses to overwrite a committed file that differs unless `--replace` | 0 written; 1 refused |
| `rehearse` | no | per recipe: PASS/FAIL lines, trace and metric mismatches, timings; logs nothing to `test-split` | 0 all pass; 1 any fail |
| `run` | yes, after checks | refuses (nothing read) if: a completed evaluation exists (prints it); the pre-registration is missing, untracked, modified, hash-invalid, or differs from the live definition (prints the differing keys). Otherwise refits, predicts, scores, logs, prints the results | 0 done; 1 refused or failed |
| `show` | no (reads logged results) | prints the completed evaluation, or says none exists | 0 |

Printed results (`run`, `show`): per pipeline mean ± SD over 10 test animals beside the
development number (selected maximum); the comparison table with n, n≠0, p and "noise";
seed spread; sample-level metrics beside the cited benchmark; U-Net compute beside the
24 h budget. No burden or count error.
