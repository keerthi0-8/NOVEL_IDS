# NOVEL-IDS Stage 7 handoff checklist — preparation only

**Status:** Not implemented; not authorized to train. This checklist is based on Section 7.2 of `NOVEL_IDS_MASTER_SPEC.md` and is deliberately limited to recorded Stage 7 requirements.

## Fixed Stage 7 concept in the master specification

- Inputs: shared representation `Z_s` and Stage 6 residual `R`.
- Gate: `G = sigmoid(W_g[Z_s;R] + b_g)`.
- Fused representation: `Z_f = Z_s + G (.) R`.
- Project `R` to the dimension of `Z_s` if required.
- Initialize gate bias conservatively (example in spec: `b_g = -2`).
- Gate values must remain in `(0,1)`; residual must not overwhelm shared information.
- Log gate mean, standard deviation, and histogram per class and per dataset every epoch.
- Master specification explicitly states exact Stage 7 implementation choices require review before implementation.

## Handoff gates — all must be satisfied before Stage 7 work

- [ ] Stage 6 screening is complete and its final report is reviewed.
- [ ] Stage 6 candidate eligibility/finalist selection follows the existing approved gates; no fallback candidate is invented.
- [ ] Any required finalist seeds 42/43/44 are complete and assessed.
- [ ] Stage 6 validation probes and their per-dataset results are reported as required by the approved Stage 6 addendum.
- [ ] Stage 6 checkpoint and provenance are frozen and accepted for downstream use.
- [ ] Stage 7 exact implementation choices are reviewed and explicitly approved.
- [ ] A separate Stage 7 implementation/training authorization is obtained.

## Not to do now

- Do not implement the fusion gate, change Stage 6, train Stage 7, or jointly fine-tune Stages 5–7.
- Do not use test or unseen data to tune the fusion gate.
- Do not infer that Stage 8's `[GO]` label authorizes Stage 7; the master spec gives Stage 7 its own review requirement.

This is a planning checklist only; it does not approve any Stage 7 design detail or execution.
