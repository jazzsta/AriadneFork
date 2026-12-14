# Output Fields Reference

This document describes the CSV fields produced by **Ariadne 0.3.6**.

Ariadne writes two per-root CSV reports per analysis run, plus an optional third 3D report and a wide synthetic-front report when 2D fronts are available. All per-root reports contain one row per analyzed root and include a `filename` column.

| Report | Contents | Data source |
|---|---|---|
| `report_rsa_<timestamp>.csv` | Basic RSA measurements: root lengths, average travel distance, lateral-root counts and angles, zones, tortuosity, barycenter, convex-hull area. | Original digitized graph. No straightening and no Pareto/random analysis. |
| `report_pareto_<timestamp>.csv` | 2D Pareto analysis: front costs, optimality distance, random baseline, tradeoff fields, and optional region classification. | Straightened RSA and generated Pareto/random architectures. |
| `report_3d_<timestamp>.csv` | Optional 3D Pareto analysis with path coverage as a third objective. | Original digitized graph. |
| `report_infimum_<timestamp>.csv` | Wide alpha-by-alpha overall infimum front and, for multiple batches, each batch-wide common front. | Synthetic summary of the normalized 2D fronts. No individual RSA. |

## Changes from Ariadne 0.2.0

Ariadne 0.3.6 keeps the split between `report_rsa_*.csv` and `report_pareto_*.csv`, and keeps the optional 3D analysis in its own `report_3d_*.csv`. It adds `report_infimum_*.csv` for the overall infimum and, when several batches are analyzed, each batch-wide common front. The digitized-RSA report keeps the measurements that depend only on the traced root system; the Pareto report keeps the straightened-tree and optimality analysis.

- 2D Pareto values, `alpha`, scaling distance, and tradeoff values can differ from 0.2.0 because the 2D front now uses the analytical tip-preserving generator and compares against the straightened RSA.
- The tradeoff metric is retained from earlier releases. Its components are `Length_ratio = actual_length / L_steiner` and `Distance_ratio = actual_distance / D_frontsat`, where `D_frontsat` is the front's constrained minimum-travel corner. The separate common-space references `L_mst` and `D_sat` are retained for the objective-space plots and are not used by `calculate_tradeoff()`.
- Zone lengths now assign each primary-root segment to the zone in which it ends, so segments ending at the first and last lateral-root insertions are counted in the basal and branched zones respectively.
- `Total root length (random)`, `Average travel distance (random)`, `alpha (random)`, and `scaling (random)` now describe the randomized analytical baseline rather than the 0.2.0 random-spanning-tree model.
- Scaling is now dimension-aware: lengths use the scale factor, areas use its square, and inverse-length densities use its inverse.
- The 3D report remains separate as `report_3d_<timestamp>.csv` and uses the original digitized graph. The old spanning-tree 3D baseline is unchanged from 0.2.0.
- When region classification is disabled, the six classification columns and the sampling report are omitted.

## Units and Scaling

Length measurements are reported in the units selected during analysis:

- if scaling was configured (for example `mm`), lengths use those units;
- otherwise, lengths are in pixels.

Scaling is applied according to each field's dimension:

| Dimension | Scaling rule | Examples |
|---|---|---|
| Length | multiply by `s` | `PR length`, `Average travel distance`, `L_mst`, `D_sat`, `L_steiner`, `D_frontsat`, `Steiner_length`, `Barycenter x displacement` |
| Area | multiply by `s²` | `Convex Hull Area` |
| Inverse length | divide by `s` | `LR density`, `Branched Zone density` |
| Dimensionless | unchanged | `alpha`, `Tradeoff`, `Tortuosity`, angles, counts, 3D ratios |

Here `s` is the configured length scale factor (real units per pixel). Ratios, angles, and counts are dimensionless.

### Common Per-Root Metadata Columns

The per-root reports (`report_rsa_*.csv`, `report_pareto_*.csv`, and `report_3d_*.csv`) include:

| Field | Description | Units |
|---|---|---|
| `filename` | Input sample name without the `.json` extension | text |
| `batch` | User-assigned batch label | text |
| `batch_min_length_cm` | Batch minimum/nude-zone length used for the run | cm |
| `min_length_pixels` | Same minimum length in graph pixels; this column is intentionally not converted to user units | pixels |

The wide `report_infimum_*.csv` is not a per-root table and has no header or metadata columns.

---

## RSA Measurements (`report_rsa_<timestamp>.csv`)

These fields come directly from the digitized graph. They do not use the straightened RSA, the Pareto front, or random architectures.

### Basic Digitized Measurements

| Field | Description | Units | Range |
|---|---|---|---|
| `Total root length` | Sum of all edge lengths in the digitized root network | length | > 0 |
| `Number of tips` | Number of tips used to compute the average travel distance | count | ≥ 1 |
| `Average travel distance` | Mean path length from the base to all root tips along the digitized network | length | > 0 |

The digitized total root length is also equal to `PR length + Σ LR lengths` when all root axes are included.

### Primary Root Metrics

| Field | Description | Units | Range |
|---|---|---|---|
| `PR length` | Length of the primary root along its digitized axis | length | > 0 |
| `PR_minimal_length` | Straight-line distance from the hypocotyl to the primary-root tip (the unique tip with `LR_index is None`) | length | > 0 |

### Lateral Root Metrics

| Field | Description | Units | Range |
|---|---|---|---|
| `LR count` | Number of lateral roots | count | ≥ 0 |
| `LR density` | Lateral-root count divided by primary-root length | 1/length | ≥ 0 |
| `Mean LR lengths` | Mean lateral-root length | length | > 0 |
| `Median LR lengths` | Median lateral-root length | length | > 0 |
| `Mean LR minimal lengths` | Mean straight-line distance from each LR tip to its insertion on its parent root | length | ≥ 0 |
| `Median LR minimal lengths` | Median straight-line LR distance to the insertion on its parent root | length | ≥ 0 |
| `sum LR minimal lengths` | Sum of straight-line LR distances to the insertion on its parent root | length | ≥ 0 |
| `Mean LR angles` | Mean lateral-root set-point angle relative to gravity | degrees | 0–180 |
| `Median LR angles` | Median lateral-root set-point angle relative to gravity | degrees | 0–180 |
| `LR lengths` | Array of individual lateral-root lengths | length[] | > 0 |
| `LR angles` | Array of individual lateral-root angles relative to gravity | degrees[] | 0–180 |
| `LR minimal lengths` | Array of individual straight-line distances from each LR tip to its insertion on its parent root | length[] | ≥ 0 |

`LR count` and the lateral-root arrays include all root axes with an `LR_index`, including first-order and higher-order laterals.

### Zone Measurements

| Field | Description | Units | Range |
|---|---|---|---|
| `Basal Zone length` | Length along the primary root from the hypocotyl to the first lateral-root insertion, including the segment ending at that insertion node | length | ≥ 0 |
| `Branched Zone length` | Length along the primary root from the first insertion to the last insertion, including the segment ending at the last insertion node | length | ≥ 0 |
| `Apical Zone length` | Length along the primary root after the last insertion to the primary-root tip | length | ≥ 0 |
| `Branched Zone density` | LR count divided by branched-zone length | 1/length | ≥ 0 |

### Other Digitized Measurements

| Field | Description | Units | Range |
|---|---|---|---|
| `Barycenter x displacement` | Absolute horizontal displacement from the uppermost node to the mean of the convex-hull vertices | length | ≥ 0 |
| `Barycenter y displacement` | Absolute vertical displacement from the uppermost node to the mean of the convex-hull vertices | length | ≥ 0 |
| `Total minimal Distance` | Primary-root base-to-tip straight-line distance plus the sum of lateral-root insertion-to-tip straight-line distances | length | > 0 |
| `Tortuosity` | Summed digitized root-axis lengths (`PR length + Σ LR lengths`) divided by `Total minimal Distance`; it measures axis straightness, not the straightened `Total root length` divided by `Total minimal Distance` | ratio | ≥ 1 |
| `Convex Hull Area` | Area of the convex hull enclosing all root nodes | area | > 0 |
| `Ramosity` | Tip-equalized mean relative sharing overhead of the digitized network: `(1/N) Σ (q_i - p_i) / q_i`, where `p_i` is the base-to-tip path length and `q_i` is the path length weighted by edge sharing; 0 for a satellite-like tree and increases with shared branching | ratio | 0 ≤ R ≤ 1, or NaN if undefined |
| `Centered Ramosity` | `(T_total - L_total) / T_total = 1 - L_total / T_total`, where `L_total` is total root length and `T_total` is cumulative base-to-tip travel over all tips; 0 for a satellite-like tree and increases with shared branching | ratio | 0 ≤ R_c ≤ 1, or NaN if undefined |

---

## Pareto Analysis (`report_pareto_<timestamp>.csv`)

These fields use the straightened RSA and the 2D Pareto/random analysis. The optional 3D analysis is written to a separate `report_3d_<timestamp>.csv`.

### 2D Pareto Fields

The 2D analysis evaluates the trade-off between total root length (material cost) and average travel distance (transport cost) on the straightened RSA. The static and interactive 2D Pareto plots display common-space ratios, `L / L_mst` and `(D/N) / D_sat`; the CSV retains the absolute lengths and the reference values.

| Field | Description | Units | Range |
|---|---|---|---|
| `Total root length (straightened)` | Sum of all edge lengths in the straightened root network | length | > 0 |
| `Number of tips` | Number of tips used to compute the average travel distance | count | ≥ 1 |
| `Average travel distance (straightened)` | Mean base-to-tip path length in the straightened network; total travel distance = this value × `Number of tips` | length | > 0 |
| `alpha` | Interpolated trade-off parameter α on the 2D Pareto front | ratio | [0, 1] |
| `scaling distance to front` | Multiplicative ε-indicator measuring distance from the 2D front; `1` means on-front, `> 1` dominated by the front, and `< 1` dominates the selected front point | ratio | ≥ 0 |
| `Total root length (random)` | Mean total root length of the analytical random baseline | length | > 0 |
| `Average travel distance (random)` | Mean base-to-tip path length of the analytical random baseline | length | > 0 |
| `alpha (random)` | Interpolated α for the mean random baseline | ratio | [0, 1] |
| `scaling (random)` | ε-indicator for the mean random baseline | ratio | ≥ 1 |

#### Interpretation

- `alpha = 0`: minimum-travel (satellite-like) endpoint.
- `alpha = 1`: minimum-length (Steiner-like) endpoint.
- `scaling distance to front ≈ 1`: root lies close to the Pareto front.
- `scaling distance to front >> 1`: root is far from optimal.

The 0.3.6 report uses the **analytical randomized** null model: α is random, every connection is random among valid analytical attachments, and tips/minimum-length constraints are enforced. The default is 100 random trees; the GUI uses 500.

### Tradeoff Fields and Common-Space References

`Tradeoff` and its `Length_ratio` / `Distance_ratio` components use only the greedy front corners. `L_mst` and `D_sat` are the separate objective-space normalizers used by the plots, sampling, and infimum fronts.

| Field | Description | Units | Range |
|---|---|---|---|
| `Tradeoff` | `(actual_length / L_steiner) / (actual_distance / D_frontsat)` | ratio | > 0 or `None` |
| `L_mst` | Euclidean MST length spanning the base and all root tips; material normalizer for the common objective space | length | > 0 |
| `D_sat` | Satellite tree mean direct base-to-tip travel distance; transport normalizer for the common objective space | length | > 0 |
| `L_steiner` | Total root length at the minimum-length point of the greedy front; tradeoff material reference (same value as `Steiner_length`) | length | ≥ 0 |
| `D_frontsat` | Average travel distance at the minimum-travel point of the greedy front; constrained satellite reference for the tradeoff (same value as `Satellite_distance`) | length | ≥ 0 |
| `Steiner_length` | Total root length at the minimum-length point of the greedy front | length | > 0 or `None` |
| `Steiner_distance` | Average travel distance at the minimum-length point of the greedy front | length | > 0 or `None` |
| `Satellite_length` | Total root length at the minimum-travel point of the greedy front | length | > 0 or `None` |
| `Satellite_distance` | Average travel distance at the minimum-travel point of the greedy front | length | > 0 or `None` |
| `Length_ratio` | `actual_length / L_steiner` | ratio | ≥ 0 or `None` |
| `Distance_ratio` | `actual_distance / D_frontsat` | ratio | ≥ 0 or `None` |
| `Ramosity (straightened)` | Tip-equalized mean relative sharing overhead `(1/N) Σ (q_i - p_i) / q_i` on the straightened RSA; 0 for a satellite-like tree and increases with shared branching | ratio | 0 ≤ R ≤ 1, or NaN if undefined |
| `Centered Ramosity (straightened)` | `(T_total - L_total) / T_total = 1 - L_total / T_total` on the straightened RSA; 0 for a satellite-like tree and increases with shared branching | ratio | 0 ≤ R_c ≤ 1, or NaN if undefined |

A `Tradeoff` above 1 indicates that the actual straightened root is relatively closer to the greedy minimum-travel front corner than to the greedy minimum-length front corner; a value below 1 indicates the opposite. `Tradeoff`, `Length_ratio`, and `Distance_ratio` are dimensionless and are not rescaled when length units are configured. `Ramosity (straightened)` and `Centered Ramosity (straightened)` are also dimensionless and are not rescaled.

### Region Classification Fields

These six fields are present only when **“-> Run region classification (adds report columns)”** is enabled. They are computed from semi-random analytical architectures sampled inside an elliptical region around the actual straightened tree. The default is 2000 samples with radius 1.0; inside points are weighted by the quartic kernel `(1 - d_norm²)²`.

| Field | Description | Units | Range |
|---|---|---|---|
| `mean_rounds_normalized` | Weighted mean optimization level inside the target region, normalized by the maximum number of rounds | ratio | [0, 1] |
| `ci_low_normalized` | Lower bound of the confidence interval for `mean_rounds_normalized` | ratio | [0, 1] |
| `ci_high_normalized` | Upper bound of the confidence interval for `mean_rounds_normalized` | ratio | [0, 1] |
| `local_mean_alpha` | Weighted mean trade-off direction α inside the target region | ratio | [0, 1] |
| `local_alpha_ci_low` | Lower bound of the confidence interval for `local_mean_alpha` | ratio | [0, 1] |
| `local_alpha_ci_high` | Upper bound of the confidence interval for `local_mean_alpha` | ratio | [0, 1] |

When classification is disabled, all six columns are omitted from the Pareto CSV and no sampling HTML is generated.

## Synthetic Front Report (`report_infimum_<timestamp>.csv`)

This report is not a per-root table. It has **one column per alpha** on the 120-value front grid and **no header row**. Each synthetic front is written as two rows:

1. `L / L_mst` values for all 120 alphas;
2. `(D/N) / D_sat` values for all 120 alphas.

The first pair of rows is the overall infimum across all analyzed RSAs. When at least two batches contribute fronts, each batch-wide common front follows in the batch order shown in the analysis UI. A single batch therefore writes 2 rows; two batches write 6 rows; three batches write 8 rows (2 overall + 2 per batch).

For each alpha, the infimum is the componentwise minimum of the normalized length and travel values across the contributing RSAs. If no RSA has a front point at an alpha, the previous non-empty alpha point is carried forward. Leading gaps, if any, use the first available point, so every row pair contains exactly 120 finite coordinates.

These rows describe synthetic summaries and do not correspond to individual RSAs. The CSV keeps all 120 alpha pairs. The interactive clustering and PERMANOVA/PERMDISP plots draw the same fronts without RSA hover payloads but hide dominated points and duplicate coordinates; each remaining marker's native hover label reports its alpha value and both normalized costs.

## 3D Pareto Analysis (`report_3d_<timestamp>.csv`, Optional)

These fields are written to the separate `report_3d_<timestamp>.csv` when **"-> Add path tortuosity to Pareto (3D, slower)"** is enabled. The 3D analysis uses the original digitized graph, not the straightened RSA. Its `Total root length` is the digitized total length; its `Travel distance` is the cumulative base-to-tip path length, whereas the RSA report reports `Average travel distance`.

#### Actual Tree Metrics

| Field | Description | Units | Range |
|---|---|---|---|
| `Total root length` | Total edge length of the original graph | length | > 0 |
| `Travel distance` | Sum of path lengths from the base to every root tip in the original graph | length | > 0 |
| `Path tortuosity` | Sum of tortuosity values over all root paths | ratio | ≥ number of paths |
| `alpha_3d` | Interpolated α weight for material cost | ratio | [0, 1] |
| `beta_3d` | Interpolated β weight for transport cost | ratio | [0, 1] |
| `gamma_3d` | Coverage weight, `1 - alpha_3d - beta_3d` | ratio | [0, 1] |
| `epsilon_3d` | Multiplicative ε-indicator for the 3D front | ratio | ≥ 1 |
| `epsilon_3d_material` | `actual_length / optimal_length` | ratio | > 0 |
| `epsilon_3d_transport` | `actual_distance / optimal_distance` | ratio | > 0 |
| `epsilon_3d_coverage` | `actual_coverage / optimal_coverage` | ratio | > 0 |

#### Random Baseline (3D)

| Field | Description | Units | Range |
|---|---|---|---|
| `Total root length (random)` | Mean random-baseline material cost | length | > 0 |
| `Travel distance (random)` | Mean random-baseline transport cost | length | > 0 |
| `Path tortuosity (random)` | Mean random-baseline coverage | ratio | ≥ number of paths |
| `alpha_3d (random)` | α for the mean random baseline | ratio | [0, 1] |
| `beta_3d (random)` | β for the mean random baseline | ratio | [0, 1] |
| `gamma_3d (random)` | γ for the mean random baseline | ratio | [0, 1] |
| `epsilon_3d (random)` | ε-indicator for the mean random baseline | ratio | ≥ 1 |
| `epsilon_3d_material (random)` | Material ratio for the random baseline | ratio | > 0 |
| `epsilon_3d_transport (random)` | Transport ratio for the random baseline | ratio | > 0 |
| `epsilon_3d_coverage (random)` | Coverage ratio for the random baseline | ratio | > 0 |

#### Corner Reference Costs

| Field | Description | Weight configuration |
|---|---|---|
| `Steiner_length_3d` | Root length of the Steiner corner | α = 1, β = 0, γ = 0 |
| `Steiner_distance_3d` | Travel distance of the Steiner corner | α = 1, β = 0, γ = 0 |
| `Steiner_tortuosity_3d` | Path coverage of the Steiner corner | α = 1, β = 0, γ = 0 |
| `Satellite_length_3d` | Root length of the Satellite corner | α = 0, β = 1, γ = 0 |
| `Satellite_distance_3d` | Travel distance of the Satellite corner | α = 0, β = 1, γ = 0 |
| `Satellite_tortuosity_3d` | Path coverage of the Satellite corner | α = 0, β = 1, γ = 0 |
| `Coverage_length_3d` | Root length of the Coverage corner | α = 0, β = 0, γ = 1 |
| `Coverage_distance_3d` | Travel distance of the Coverage corner | α = 0, β = 0, γ = 1 |
| `Coverage_tortuosity_3d` | Path coverage of the Coverage corner | α = 0, β = 0, γ = 1 |

---

## See Also

- [Scientific Methods](scientific-methods.md) — formulas, algorithms, and references
- [README](../README.md) — installation, GUI usage, and notebook instructions
