## 1. Scientific calculation

- [x] 1.1 Add `normalize_pareto_front()` with explicit `(L_mst, D_sat)` references.
- [x] 1.2 Add `infimum_pareto_front()` with componentwise minima per alpha and previous-point inheritance.
- [x] 1.3 Return exactly one point per requested alpha (120 by default), including leading-gap filling.

## 2. Output integration

- [x] 2.1 Compute the overall infimum and per-batch common fronts in the analysis workflow.
- [x] 2.2 Write `report_infimum_<timestamp>.csv` with 120 columns and one row pair per front.
- [x] 2.3 Add the overall infimum to the clustering figure.
- [x] 2.4 Add the overall infimum and batch common fronts to the PERMANOVA/PERMDISP figure.
- [x] 2.5 Keep front traces toggleable, hide dominated points in plots while leaving the 120-pair CSV unchanged, and show alpha/costs on native hover without an RSA hover payload.
- [x] 2.6 Show each RSA's interpolated alpha in the clustering hover label.

## 3. Documentation

- [x] 3.1 Document the infimum formula and alpha inheritance in `docs/scientific-methods.md`.
- [x] 3.2 Document the wide CSV layout in `docs/output-fields.md`.
- [x] 3.3 Update the README and CHANGELOG.

## 4. Verification

- [x] 4.1 Add normalization and infimum unit tests.
- [x] 4.2 Add CSV layout tests for one and three batches.
- [x] 4.3 Add rendering tests for clustering and PERMANOVA/PERMDISP front traces, marker-per-alpha rendering, and alpha/cost hover text.
- [x] 4.4 Run the full test suite (285 passed, 1 skipped) and validate OpenSpec.
