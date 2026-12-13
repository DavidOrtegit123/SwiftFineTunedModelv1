## Appendix: HumanEval-Swift overlap audit

This appendix is embedded verbatim in both model cards and the README. It lists task numbers and definitions only, with no raw training rows.

**Scope.** After release we audited the v3 supervised training data, the validation split used to pick checkpoints, and the RL problem pool (6,788 rows in all) against all 158 MultiPL-E `humaneval-swift` tasks. Task numbers below are the number in the task name (`HumanEval_<n>_…`). We classified each candidate pair by hand against fixed criteria written before the review. The audit covered HumanEval-Swift only. We have not audited SwiftEval-25 overlap to the same standard.

**Definitions.**
- **Strict:** a training row contains the task itself, either as its specification or as a solution in any language (translations included).
- **Strict, uncertain:** strict tasks that rest on uncertain evidence. Without them the strict count is 32 instead of 38.
- **Broad:** strict tasks plus tasks whose modified or evolved variants appear in training.
- **Functional only:** tasks not in the broad set that match a generic textbook exercise. This reflects equivalent content, not copying.

These lists are a lower bound. Detection was lexical and can miss renamed or translated variants, so more overlap may remain. Exposure means a matching row was present in training. It does not show that a model memorized it. Every derived training row came from supervised data built from public evolved-instruction and translation sources. The RL pool contained none.

| Scope | Level | Count | Task numbers |
|---|---|---:|---|
| Training | Strict | 38 | 3, 5, 6, 7, 9, 10, 20, 23, 27, 31, 36, 39, 42, 45, 47, 48, 57, 59, 60, 64, 70, 72, 74, 75, 84, 91, 100, 104, 115, 116, 121, 124, 135, 143, 153, 154, 158, 160 |
| Training | Strict, uncertain only | 6 | 7, 10, 48, 57, 115, 135 |
| Training | Broad (includes strict) | 84 | 1, 2, 3, 5, 6, 7, 9, 10, 20, 23, 25, 27, 28, 29, 30, 31, 33, 36, 37, 39, 41, 42, 45, 47, 48, 51, 52, 57, 59, 60, 63, 64, 65, 67, 68, 70, 71, 72, 74, 75, 79, 80, 83, 84, 85, 91, 94, 99, 100, 101, 102, 103, 104, 105, 108, 109, 110, 111, 113, 115, 116, 117, 119, 121, 124, 125, 126, 128, 130, 135, 136, 140, 141, 143, 145, 147, 149, 151, 153, 154, 155, 158, 160, 163 |
| Training | Functional only | 7 | 13, 35, 43, 53, 55, 58, 96 |
| Validation | Strict | 2 | 64, 118 |
| Validation | Broad (includes strict) | 8 | 30, 47, 64, 110, 118, 135, 140, 158 |
| RL pool | Functional only | 2 | 31, 57 |

Task 118 appears in validation only. Tasks 31 and 57 are also strict training matches; the RL pool matches are functional.
