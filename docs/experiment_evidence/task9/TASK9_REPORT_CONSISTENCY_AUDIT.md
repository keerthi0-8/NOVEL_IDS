# Task 9 report consistency audit V1
Date: 26 December 2026
Scope: read-only comparison of the consolidated V3 report, original-spec clause crosswalk V1, self-rebuild CSV and audit JSON. No model inference, label access, threshold changes or source-data changes.

## Confirmed consistency
- The five per-capture values in the self-rebuild CSV agree with the values printed in report section 5 to the displayed precision.
- The self-rebuild audit JSON records PASS for all five capture groups, 19,864 rows, and an output CSV SHA-256 identical to its reference table: c40c05b966a0e39ae958dc4d9d0e66be9ac35e1265de8089ae530e349c90c25e.
- The audit JSON records the frozen prediction, truth and reference-table hashes. The report's printed truth hash matches the audit JSON.
- The crosswalk correctly states that original full-scope Task 9 remains PARTIAL; it separately identifies the blind ToN-IoT test, five paired differences/95% interval and another-student rebuild as unmet.
- The report consistently labels IoT-23v2 as an alternate dataset and the binary score as not a 12-class NOVEL-IDS Macro-F1. It retains 0% accepted coverage and undefined accepted-record error.

## Editorial inconsistency requiring explicit interpretation
The V3 report's Task 9 status table describes independent-student reproduction as "NOT PART OF SOLE-RESEARCHER PLAN", while the original-spec crosswalk marks the requirement "NOT MET". These statements are reconciled as follows:
- The project execution arrangement is sole-researcher, as user-directed.
- The original experiment specification nevertheless explicitly requires another student to rebuild a results table.
- Therefore the requirement is NOT MET against the original specification. It may be described as outside the current sole-researcher execution arrangement, but it must not be marked complete or waived unless the responsible authority formally changes the specification.
- The same-researcher rebuild is a distinct, useful reproducibility check and does not satisfy the separate-student requirement.

## Final consistency disposition
No numerical mismatch was found in the five-row per-capture rebuild table. One status-label ambiguity is documented above. Preserve the original V3 report and crosswalk unchanged; use this addendum alongside them. Task 9 remains PARTIAL against the original specification.
