# Scientific Methods

This document describes the scientific calculations implemented in **Ariadne 0.3.5**. It covers the Pareto framework, the analytical tip-preserving tree generators, the common objective space, clustering, PERMANOVA/PERMDISP, the random null models, the 3D path-tortuosity extension, and the region-classification procedure.

## Changes from Ariadne 0.2.0

Ariadne 0.3.5 changes the **2D Pareto analysis**, adds **region classification**, and splits the output into a digitized-RSA report, a 2D Pareto-analysis report, and a separate optional 3D report. It does not change the trace GUI or the 3D path-tortuosity calculations.

- The 2D front now uses the continuous analytical tip-preserving generator in fully greedy mode. The 0.2.0 fixed-spacing greedy front is replaced.
- The 2D actual reference is now the straightened RSA, and dominated front points are removed.
- The Pareto CSV random baseline is now the randomized analytical generator, which uses the same biological constraints as the front. The 0.2.0 random-spanning-tree model remains part of the research workflow and is still used for the 3D baseline.
- Region classification adds an optional sampling procedure and six optional Pareto-CSV fields.
- 2D numerical values, `alpha`, scaling distance, and tradeoff values can differ from 0.2.0 because the underlying 2D algorithms changed.
- Scaling is dimension-aware: lengths use the scale factor, areas its square, and inverse-length densities its inverse.

Ariadne 0.3.5 writes two CSV reports, plus an optional third report for 3D analysis:

- `report_rsa_<timestamp>.csv` contains measurements of the original digitized graph: total root length, average travel distance, primary/lateral root lengths and angles, zones, `Total minimal Distance`, axis-based `Tortuosity`, barycenter, and convex-hull area. It does not use the straightened RSA, the Pareto front, or random architectures.
- `report_pareto_<timestamp>.csv` contains the straightened-RSA 2D Pareto analysis: front costs, `alpha`, scaling distance, analytical random baseline, tradeoff fields, and optional region classification.
- `report_3d_<timestamp>.csv` contains the optional 3D Pareto analysis. The 3D calculation uses the original digitized graph, not the straightened RSA.

## Table of Contents

1. [Changes from Ariadne 0.2.0](#changes-from-ariadne-020)
2. [Pareto Optimality in Root Systems](#pareto-optimality-in-root-systems)
3. [Graph Straightening and Tip Preservation](#graph-straightening-and-tip-preservation)
4. [2D Pareto Analysis](#2d-pareto-analysis)
5. [Distance to the 2D Front](#distance-to-the-2d-front)
6. [Tradeoff Metric](#tradeoff-metric)
7. [Ramosity and Centered Ramosity](#ramosity-and-centered-ramosity)
8. [Common Objective Space](#common-objective-space)
9. [Clustering in the Common Objective Space](#clustering-in-the-common-objective-space)
10. [PERMANOVA and PERMDISP](#permanova-and-permdisp)
11. [3D Pareto Analysis](#3d-pareto-analysis)
12. [Random Null Models](#random-null-models)
13. [Region Classification](#region-classification)
14. [References](#references)

---

## Pareto Optimality in Root Systems

Root systems face competing costs:

- **Material cost / wiring cost:** total root length, interpreted as the metabolic investment in building the network.
- **Transport cost / conduction delay:** sum of path lengths from the root base to every root tip.
- **Path coverage / tortuosity:** sum of path-length-to-straight-line ratios over all root paths. This is used only in the 3D analysis.

A root architecture is **Pareto optimal** if no other architecture can improve one objective without worsening another. Ariadne computes a normative Pareto front and compares each observed root against that front.

The framework follows Chandrasekhar & Navlakha (2019) and Conn et al. (2017, 2019).

---

## Graph Straightening and Tip Preservation

The digitized RSA contains many intermediate points that reflect the tracing resolution rather than biological structure. For the 2D Pareto analysis, Ariadne works with a **straightened graph** that keeps:

- the root base (node `0`),
- all root tips (degree-1 nodes),
- all branch points (degree ≥ 3).

Intermediate degree-2 points are removed, and retained nodes are connected by straight edges weighted by Euclidean distance. This straightened graph is the reference for the 2D Pareto CSV; the digitized-RSA report and the 3D analysis use the original digitized graph.

Ariadne 0.3.5 uses a **tip-preserving analytical generator**. Every original tip remains a terminal node; tips are never consumed as internal branch points. Constructions also enforce:

- binary branching (each new internal node has two children; with multiple connections to the root base, direct base-to-tip edges are also allowed, so the base may have more than one child),
- a minimum length / nude-zone constraint,
- a basal-tip fallback when the closest tip is too close to the base.

When the input has multiple connections to the root base, the generator adds a direct base-to-tip attachment as a candidate at every step. It does not preserve the actual number of basal roots and does not assign tips to pre-existing basal subtrees; the number of base children emerges from the optimization or random sampling. Every non-base attachment still remains binary.

The analytical generator places each new attachment point anywhere along an existing edge, rather than restricting it to a fixed discrete grid.

---

## 2D Pareto Analysis

### Cost Function

For a tree with total root length `L`, average travel distance `D_avg`, and weight `α`, the main analysis uses the normalized excess-over-best cost:

```text
Cost(α) = α · L / L_best + (1 - α) · D_avg / D_sat
```

The analytical geometry receives cumulative travel `T`, but `α` is never transformed. Two travel divisors are evaluated:

```text
average:    D_avg = T / m
cumulative: D_avg = T / N
```

where `m` is the number of tips attached so far and `N` is the final number of tips.

- `α = 0`: minimize transport cost only (minimum-travel endpoint).
- `α = 1`: minimize material cost only (minimum-length endpoint).

Implementation: `pareto_functions.py`, function `_pareto_cost_excess_over_best()`.

### Front Construction

The main 2D excess-over-best front is computed by:

1. Evaluating `α` over `DEFAULT_FRONT_ALPHAS` (the standard `0.00` to `1.00` grid in steps of `0.01`, plus 20 extra samples from `0.0005` to `0.0100`).
2. For each `α`, running the fully greedy analytical tip-preserving generator twice: once with `strategy="average"` and once with `strategy="cumulative"`.
3. Recording `(total root length, average travel distance)` for both trees.
4. If one result Pareto-dominates the other in `(L, D_avg)`, discarding the dominated result. If neither dominates, retaining both.
5. Removing globally dominated and duplicate points with `clean_pareto_front()`.

The `α = 0` endpoint is the binary, minimum-length-constrained **analytical approximation** of the satellite architecture. It is not the non-binary satellite tree. The `α = 1` endpoint is the analytical Steiner-like endpoint.

Implementation: `pareto_functions.py`, functions `pareto_front_excess_best()`, `pareto_steiner_fast_excess_best()`, and `clean_pareto_front()`.

The unnormalized research costs `_pareto_cost_average_travel()` and `_pareto_cost_cumulative()` live in `research.py`. The non-excess `pareto_steiner_fast()` / `pareto_front()` path is retained for research and legacy comparisons. Research comparisons must stay on this raw path: `research.sample_region()` defaults to `normalized_cost=False`, and the research semi-random/random wrappers are called without the production normalizers. Do not compare a normalized production front or sampler with the raw fixed-spacing workflows.

---

## Distance to the 2D Front

The distance from an actual tree to the front uses the multiplicative ε-indicator:

```text
ε = min over front points r of max(actual_length / r_length,
                                  actual_distance / r_distance)
```

`ε ≥ 1`, with `ε = 1` meaning the tree lies on the front. Here `actual_distance` and `r_distance` are average base-to-tip travel distances.

For reporting, Ariadne takes the two front points with the smallest ε and interpolates their α values:

```text
α_interp = (ε₂ · α₁ + ε₁ · α₂) / (ε₁ + ε₂)
```

with the closer point receiving the larger weight.

Implementation: `quantify.py`, function `distance_from_front()`.

---

## Tradeoff Metric

The tradeoff metric compares the actual root’s total length and average travel distance with the corresponding Steiner and Satellite reference costs:

```text
Length_ratio   = actual_length / steiner_length
Distance_ratio = actual_distance / satellite_distance
Tradeoff       = Length_ratio / Distance_ratio
```

The Steiner point is the front point with minimum total length; the Satellite point is the front point with minimum average travel distance. A high `Tradeoff` indicates that the root stays closer to the minimum-travel (Satellite) reference than to the minimum-length (Steiner) reference; a low value indicates the opposite.

Implementation: `quantify.py`, function `calculate_tradeoff()`.

---

## Ramosity and Centered Ramosity

Ramosity measures how much base-to-tip paths share edges. For tip `i`, let:

- `P_i` be the set of edges on the base-to-tip path,
- `p_i = Σ_{e ∈ P_i} length(e)` be the path length,
- `c_e` be the capacity of edge `e`, i.e. the number of tip paths that use it,
- `q_i = Σ_{e ∈ P_i} c_e · length(e)` be the capacity-weighted path length.

The per-tip relative sharing overhead is `(q_i − p_i) / q_i`, and **Ramosity** is its tip-equalized mean:

```text
R = (1/N) Σ_i (q_i − p_i) / q_i
  = 1 − (1/N) Σ_i p_i / q_i
```

A satellite-like tree has `c_e = 1` on every used edge, so `q_i = p_i` and `R = 0`. Shared branching increases `R`.

**Centered Ramosity** uses the whole-tree totals:

```text
R_c = (T_total − L_total) / T_total
    = 1 − L_total / T_total
```

where `L_total` is total root length and `T_total = Σ_i p_i` is cumulative base-to-tip travel over all tips. It is also `0` for a satellite-like tree and increases with shared branching.

Both metrics are dimensionless. They are reported:

- as `Ramosity` and `Centered Ramosity` for the digitized graph in `report_rsa_*.csv`;
- as `Ramosity (straightened)` and `Centered Ramosity (straightened)` for the straightened graph in `report_pareto_*.csv`.

They satisfy `0 ≤ R < 1` and `0 ≤ R_c < 1` for ordinary trees with positive path lengths; they are `NaN` when the corresponding denominator is zero. Neither metric is length-scaled.

Centered Ramosity is related to the tradeoff metric. If `L_A` is the actual straightened length, `D_A` its average travel distance, and `N` its tip count, then:

```text
R_c,A = 1 − L_A / (N · D_A)
```

The tradeoff metric is the complement of `R_c,A`, normalized by the front's own corner ratio; it is a relative position metric, while Ramosity is an absolute geometric sharing measure.

Implementation: `quantify.py`, functions `ramosity()` and `centered_ramosity()`.

---

## Common Objective Space

The 2D analyses compare architectures after removing the plant-specific absolute scale. Let `L_best` be the minimum total root length on the 2D Pareto front (the Steiner corner) and `D_sat` the minimum average base-to-tip travel distance (the Satellite corner). Each architecture is represented by:

```text
L' = L / L_best
D' = (D/N) / D_sat
```

where `L` is total root length and `D/N` is average travel distance per tip. Both coordinates are dimensionless and satisfy `L' >= 1` and `D' >= 1` for trees on or beyond the front.

This is the same normalization used by the production 2D front cost:

```text
Cost(α) = α · L / L_best + (1 − α) · (D/N) / D_sat
```

The analytical front, random baseline, and region-classification sampler therefore optimize or randomize in the same common space. The 3D path-tortuosity analysis is not normalized this way.

The Pareto CSV retains the absolute straightened costs and also exposes the common-space coordinates as `Length_ratio = L / L_best` and `Distance_ratio = (D/N) / D_sat`. Pareto and sampling plots display the ratios directly.

Implementation: `pareto_functions.py`, `excess_over_best_cost_factory()`; `analyze.py`, `pareto_calcs()`; `visual_js.py`, Pareto and sampling plots.

---

## Clustering in the Common Objective Space

For a single batch, Ariadne clusters the points `(L'_i, D'_i)` directly in the common objective space. No PCA, PCoA, or other ordination is used.

The production workflow clusters the raw common-space coordinates; no additional standardization is applied.

The clustering is **Ward agglomerative clustering**, which merges clusters to minimize the increase in within-cluster sum of squares. Ariadne evaluates candidate solutions over:

```text
k = 2, ..., min(8, n_points − 1)
```

and selects the solution with the highest silhouette score. For a point `i`, the silhouette is:

```text
s(i) = (b(i) − a(i)) / max(a(i), b(i))
```

where `a(i)` is the mean distance to points in its own cluster and `b(i)` is the mean distance to points in the nearest other cluster. The displayed solution is the one with the largest mean silhouette.

The interactive report shows cluster assignments, centroids, and Voronoi-like nearest-centroid frontiers. Clicking a cluster toggles it; double-clicking isolates it.

Implementation: `quantify_cos.py`, `ClusterResult`, `silhouette_score()`, and `ward_cluster()`; orchestration and HTML writing in `analyze.py`; rendering in `visual_js.py`.

---

## PERMANOVA and PERMDISP

For multiple batches, Ariadne tests whether batches differ in the common objective space. The input is the two-column matrix `[L/L_best, (D/N)/D_sat]`; Euclidean distances between these points form the distance matrix used by both tests. No PCA or PCoA is performed.

- **PERMANOVA** tests differences in group centroids using a pseudo-`F` statistic and permutation of group labels.
- **PERMDISP** tests homogeneity of multivariate dispersions using distances to group medians (`test="median"` in scikit-bio) and permutation.

By default, Ariadne uses 999 permutations, `alpha = 0.05`, and a fixed seed for reproducibility.

Global PERMANOVA and PERMDISP are always reported. If either global test has `p < alpha`, Ariadne runs pairwise PERMANOVA and PERMDISP for every batch pair. Pairwise p-values are Benjamini-Hochberg adjusted separately within each test, and a pair is called different when either adjusted test is significant. This separates a difference in location (PERMANOVA) from a difference in dispersion (PERMDISP); when both are significant, both labels are reported.

The interactive report shows semi-transparent group hulls. Clicking a batch toggles it; double-clicking isolates it.

Implementation: `quantify_cos.py`, `run_permanova_permdisp()`; orchestration and report writing in `analyze.py`; rendering in `visual_js.py`.

---

## 3D Pareto Analysis

### Cost Function

The 3D analysis operates on the original digitized graph and its results are written to `report_3d_<timestamp>.csv` when enabled. Its `Total root length` matches the digitized total length; its `Travel distance` is cumulative base-to-tip path length, while the 2D RSA report uses `Average travel distance`. It adds path coverage as a third objective:

```text
Cost(α, β) = α · L + β · D - γ · C
γ = 1 - α - β
```

with `α, β, γ ≥ 0` and `α + β + γ = 1`.

Corner cases:

| Corner | Weights | Optimizes |
|---|---|---|
| Steiner | α = 1, β = 0, γ = 0 | Minimum material cost |
| Satellite | α = 0, β = 1, γ = 0 | Minimum transport cost |
| Coverage | α = 0, β = 0, γ = 1 | Maximum path coverage |

The 3D front is computed over valid `(α, β)` pairs with `α + β ≤ 1`.

Implementation: `pareto_functions.py`, functions `pareto_cost_3d_path_tortuosity()`, `pareto_front_3d_path_tortuosity()`, and `pareto_steiner_fast_3d_path_tortuosity()`.

### Path Coverage (Tortuosity)

For each path from the base to a tip:

```text
tortuosity_i = path_length_i / straight_line_distance_i
PathCoverage = Σ tortuosity_i
```

A perfectly straight path has tortuosity `1.0`.

### Distance to the 3D Front

The 3D distance uses the same multiplicative ε-indicator over three objectives:

```text
ε = min over front points r of max(actual_length / r_length,
                                  actual_distance / r_distance,
                                  actual_coverage / r_coverage)
```

Ariadne then interpolates `(α, β)` from the three nearest front points using inverse-distance weighting, clamps the result to the valid simplex, and computes `γ = 1 - α - β`.

Implementation: `quantify.py`, function `distance_from_front_3d()`.

---

## Random Null Models

Ariadne uses constrained random architectures as null models—networks generated without optimization pressure, against which the actual root and the Pareto front can be compared.

### 2D Pareto baseline

The baseline used in the Pareto CSV report is the **randomized analytical** generator:

- α is drawn uniformly from `[0, 1]`;
- `optimization_rounds = 0`, so every connection is chosen randomly among valid analytical attachments;
- when greedy rounds are requested, candidate attachments are evaluated with the same `α·L/L_best + (1−α)·(D/N)/D_sat` common-space cost.
- minimum-length, nude-zone, binary-branching, and tip-completeness constraints are enforced.

The reported random costs are the means over the generated trees. The UI uses 500 random trees; `analyze()` defaults to 100 unless overridden.

Implementation: `pareto_functions.py`, function `random_steiner_wrapper_analytical()`.

### Research null models

The research workflow also includes:

- the corrected random spanning-tree model, with travel distance normalized by the ratio of original critical nodes to generated tips;
- a top-down generator;
- a bottom-up generator;
- the randomized analytical generator;
- the optimization-rounds landscape, interpolating between fully greedy (`k ≥ number of tips`) and fully random (`k = 0`) analytical constructions.

These are demonstrated in `Ariadne0.3_Exploration.ipynb` and implemented in `research.py`.

---

## Region Classification

Region classification estimates how much greedy optimization and which trade-off direction best describe an actual root.

### Target region

Let `s` be the actual tree’s scaling distance to the front. The scaling excess is:

```text
excess = max(0, (s - 1) / s)
```

An ellipse is centered at the actual tree with semi-axes:

```text
radius_length  = region_factor · excess · actual_length
radius_travel  = region_factor · excess · actual_travel
```

If the actual tree lies on the front, a tiny non-zero radius is used so the normalized distance remains defined. The default `region_factor` (the UI “radius”) is `1.0`.

Pareto and sampling plots display these costs as excess-over-best ratios, `L / L_best` and `(D/N) / D_sat`, rather than absolute lengths.

### Sampling

For each of `n_samples` iterations (default `2000`):

- draw `α ~ Uniform(0, 1)`;
- draw `rounds ~ Uniform{0, 1, ..., n_tips}`;
- generate a semi-random analytical tree, with candidate attachments evaluated
  in the common objective space using
  `α·L/L_best + (1−α)·(D/N)/D_sat`;
- retain only complete trees containing every original tip;
- compute the normalized elliptical distance `d_norm` and accept the tree if `d_norm ≤ 1`.

Accepted trees receive weight:

```text
weight = (1 - d_norm²)²
```

so trees near the actual root count more than trees near the ellipse boundary.
The quartic kernel is smooth at the center and at the boundary.

### Weighted statistics

For optimization rounds and α, Ariadne computes weighted means and 95% confidence intervals. The effective sample size uses Kish’s formula:

```text
n_eff = (Σ w_i)² / Σ w_i²
```

The result is a probabilistic classification:

- **mean optimization level:** how much greedy construction is needed to produce architectures with costs comparable to the real root;
- **local mean α:** the trade-off direction that best describes the root’s position in the Pareto plane.

Implementation: `quantify.py`, function `estimate_rounds_for_region()`; orchestration wrapper `classify_region()` in `analyze.py`.

---

## References

1. Chandrasekhar, A., & Navlakha, S. (2019). Neural arbors are Pareto optimal. *Proceedings of the Royal Society B*, 286(1902), 20182727. https://doi.org/10.1098/rspb.2018.2727
2. Conn, A., Pedmale, U. V., Chory, J., & Navlakha, S. (2017). High-resolution laser scanning reveals plant architectures that reflect universal network design principles. *Cell Systems*, 5(1), 53–62. https://doi.org/10.1016/j.cels.2017.06.017
3. Conn, A., Chandrasekhar, A., van Rongen, M., Leyser, O., Chory, J., & Navlakha, S. (2019). Network trade-offs and homeostasis in Arabidopsis shoot architectures. *PLOS Computational Biology*, 15(9), e1007325. https://doi.org/10.1371/journal.pcbi.1007325
4. Zitzler, E., Thiele, L., Laumanns, M., Fonseca, C. M., & da Fonseca, V. G. (2003). Performance assessment of multiobjective optimizers: an analysis and review. *IEEE Transactions on Evolutionary Computation*, 7(2), 117–132. https://doi.org/10.1109/TEVC.2003.810758
5. Kish, L. (1965). *Survey Sampling*. Wiley.

---

## Code References

| Calculation | File | Function |
|---|---|---|
| Graph loading | `quantify.py` | `get_graph_from_json()` |
| Single-RSA pipeline | `analyze.py` | `analyze()` |
| 2D Pareto results | `analyze.py` | `pareto_calcs()` |
| 3D Pareto results | `analyze.py` | `pareto_calcs_3d_path_tortuosity()` |
| Interactive HTML reports | `visual_js.py` | `save_pareto_html()`, `save_sampling_html()`, `tree_hover_script()` |
| 2D Pareto cost | `pareto_functions.py` | `pareto_cost()` |
| 2D front | `pareto_functions.py` | `pareto_front_excess_best()` |
| Greedy analytical generator | `pareto_functions.py` | `pareto_steiner_fast_excess_best()` |
| Semi-random analytical generator | `pareto_functions.py` | `pareto_steiner_fast_analytical_preserve_tips_semi_random()` |
| 2D distance to front | `quantify.py` | `distance_from_front()` |
| 2D tradeoff | `quantify.py` | `calculate_tradeoff()` |
| Ramosity | `quantify.py` | `ramosity()` |
| Centered Ramosity | `quantify.py` | `centered_ramosity()` |
| Common-space clustering | `quantify_cos.py` | `ClusterResult`, `ward_cluster()`, `silhouette_score()` |
| PERMANOVA / PERMDISP | `quantify_cos.py` | `run_permanova_permdisp()` |
| Multivariate HTML reports | `analyze.py` | `write_clustering_html()`, `write_permanova_html()` |
| 3D Pareto cost | `pareto_functions.py` | `pareto_cost_3d_path_tortuosity()` |
| 3D distance to front | `quantify.py` | `distance_from_front_3d()` |
| 2D random baseline | `pareto_functions.py` | `random_steiner_wrapper_analytical()` |
| 3D random baseline | `pareto_functions.py` | `random_tree_3d_path_tortuosity()` |
| Region classification | `quantify.py` | `estimate_rounds_for_region()` |
