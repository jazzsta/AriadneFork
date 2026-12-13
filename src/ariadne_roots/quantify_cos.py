"""Statistical analyses for the common objective space of Ariadne RSAs.

This module provides the multi-RSA statistical layer:

- Ward agglomerative clustering on 2-D points, with automatic k selection
  by silhouette.
- PERMANOVA and PERMDISP via scikit-bio, including global tests, pairwise
  tests when at least one global test is significant, and
  Benjamini-Hochberg correction.

Figure construction, hover payloads and HTML report writing live in
``visual_js`` and ``analyze``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, pdist, squareform
from skbio import DistanceMatrix
from skbio.stats.distance import permdisp, permanova


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def _as_points(points: Any) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("points must be a 2-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError("points contain NaN or infinite values")
    return array


def _standardize(points: np.ndarray) -> np.ndarray:
    mean = points.mean(axis=0)
    scale = points.std(axis=0, ddof=0)
    scale = np.where(scale == 0, 1.0, scale)
    return (points - mean) / scale


def _unique_ids(ids: Iterable[Any] | None, n: int) -> list[str]:
    if ids is None:
        return [f"s{i}" for i in range(n)]
    raw = [str(value) for value in ids]
    if len(raw) != n:
        raise ValueError("ids length does not match the number of samples")
    seen: dict[str, int] = {}
    unique: list[str] = []
    for value in raw:
        count = seen.get(value, 0) + 1
        seen[value] = count
        unique.append(value if count == 1 else f"{value}__{count}")
    return unique


def _group_order(groups: Sequence[Any]) -> list[str]:
    return list(dict.fromkeys(str(group) for group in groups))


@dataclass
class ClusterResult:
    points: np.ndarray
    labels: np.ndarray
    centroids: np.ndarray
    n_clusters: int
    silhouette: float | None
    silhouette_scores: dict[int, float]
    linkage: np.ndarray | None
    standardized: bool
    solutions: dict[int, dict[str, Any]] = field(default_factory=dict)


def _cluster_solution(
    points: np.ndarray,
    raw_labels: np.ndarray,
    silhouette: float | None,
) -> dict[str, Any]:
    """Relabel a solution to 0..k-1 and compute its centroids and counts."""
    unique = np.unique(raw_labels)
    order = {value: index for index, value in enumerate(unique)}
    labels = np.array([order[value] for value in raw_labels], dtype=int)
    n_clusters = len(unique)
    centroids = np.vstack(
        [points[labels == cluster].mean(axis=0) for cluster in range(n_clusters)]
    )
    counts = np.bincount(labels, minlength=n_clusters)
    return {
        "labels": labels,
        "centroids": centroids,
        "counts": counts,
        "n_clusters": n_clusters,
        "silhouette": silhouette,
    }


def silhouette_score(points: Any, labels: Sequence[int]) -> float:
    """Mean silhouette coefficient for a hard clustering.

    A singleton cluster contributes 0. A one-cluster labelling returns NaN
    because the between-cluster term is undefined.
    """
    points = _as_points(points)
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) < 2:
        return float("nan")
    if len(labels) != len(points):
        raise ValueError("labels length does not match points")

    distance = cdist(points, points, metric="euclidean")
    scores = np.zeros(len(points), dtype=float)
    for index in range(len(points)):
        own = labels == labels[index]
        own[index] = False
        if not np.any(own):
            scores[index] = 0.0
            continue
        a = float(distance[index, own].mean())
        b = min(
            float(distance[index, labels == cluster].mean())
            for cluster in unique
            if cluster != labels[index]
        )
        denominator = max(a, b)
        scores[index] = 0.0 if denominator == 0 else (b - a) / denominator
    return float(scores.mean())


def ward_cluster(
    points: Any,
    *,
    n_clusters: int | None = None,
    k_range: tuple[int, int] = (2, 8),
    standardize: bool = False,
) -> ClusterResult:
    """Ward hierarchical clustering with optional silhouette-based k.

    Parameters
    ----------
    points
        ``n x p`` feature matrix.  For the Ariadne objective-space plot this
        is usually the two columns ``L / L_mst`` and ``(D/N) / D_sat``.
    n_clusters
        Fixed number of clusters.  If ``None``, k is selected by the maximum
        mean silhouette over ``k_range``.
    k_range
        Candidate k range used when ``n_clusters`` is None.
    standardize
        Z-score the columns before clustering.  Leave ``False`` for the raw
        normalized objective space; set ``True`` when both axes should have
        equal influence.
    """
    points = _as_points(points)
    n = len(points)
    if n < 2:
        raise ValueError("Ward clustering needs at least two points")

    used = _standardize(points) if standardize else points.copy()

    if n_clusters is not None:
        if n_clusters < 1 or n_clusters > n:
            raise ValueError("n_clusters must be between 1 and n")
        if n_clusters == 1:
            labels = np.zeros(n, dtype=int)
            solution = _cluster_solution(used, labels, None)
            return ClusterResult(
                points=used,
                labels=solution["labels"],
                centroids=solution["centroids"],
                n_clusters=1,
                silhouette=None,
                silhouette_scores={1: float("nan")},
                linkage=None,
                standardized=standardize,
                solutions={1: solution},
            )

    k_linkage = linkage(used, method="ward", metric="euclidean")
    low = max(2, int(k_range[0]))
    high = min(int(k_range[1]), n - 1)
    if high < low:
        raise ValueError("k_range does not contain any valid k")

    scores: dict[int, float] = {}
    labels_by_k: dict[int, np.ndarray] = {}
    for k in range(low, high + 1):
        raw_labels = fcluster(k_linkage, k, criterion="maxclust") - 1
        labels_by_k[k] = raw_labels
        scores[k] = silhouette_score(used, raw_labels)

    if n_clusters is None:
        valid = {
            k: score for k, score in scores.items() if np.isfinite(score)
        }
        if not valid:
            raise ValueError("could not compute a finite silhouette score")
        chosen_k = max(valid, key=valid.get)
    else:
        chosen_k = int(n_clusters)
        if chosen_k not in labels_by_k:
            labels_by_k[chosen_k] = fcluster(
                k_linkage, chosen_k, criterion="maxclust"
            ) - 1
        if chosen_k not in scores:
            scores[chosen_k] = silhouette_score(
                used, labels_by_k[chosen_k]
            )

    solutions: dict[int, dict[str, Any]] = {}
    for k, raw_labels in labels_by_k.items():
        solutions[k] = _cluster_solution(
            used, raw_labels, scores.get(k, float("nan"))
        )
    chosen_solution = solutions[chosen_k]

    return ClusterResult(
        points=used,
        labels=chosen_solution["labels"],
        centroids=chosen_solution["centroids"],
        n_clusters=chosen_k,
        silhouette=float(scores.get(chosen_k, float("nan"))),
        silhouette_scores=scores,
        linkage=k_linkage,
        standardized=standardize,
        solutions=solutions,
    )


# ---------------------------------------------------------------------------
# PERMANOVA / PERMDISP
# ---------------------------------------------------------------------------


def _bh_adjust(pvalues: Sequence[float]) -> np.ndarray:
    values = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(values), np.nan, dtype=float)
    valid = np.isfinite(values)
    if not np.any(valid):
        return adjusted
    indices = np.where(valid)[0]
    ordered = np.argsort(values[indices])
    ranked = values[indices][ordered]
    m = len(ranked)
    step = ranked * m / np.arange(1, m + 1)
    step = np.minimum.accumulate(step[::-1])[::-1]
    step = np.clip(step, 0.0, 1.0)
    adjusted[indices[ordered]] = step
    return adjusted


def _series_result(series: pd.Series) -> dict[str, Any]:
    return {
        "method": str(series.get("method name", "")),
        "statistic_name": str(series.get("test statistic name", "")),
        "statistic": float(series.get("test statistic", np.nan)),
        "p": float(series.get("p-value", np.nan)),
        "n": int(series.get("sample size", 0)),
        "n_groups": int(series.get("number of groups", 0)),
        "permutations": int(series.get("number of permutations", 0)),
    }


def run_permanova_permdisp(
    features: Any | None = None,
    groups: Sequence[Any] | None = None,
    *,
    ids: Sequence[Any] | None = None,
    distance_matrix: Any | None = None,
    metric: str = "euclidean",
    permutations: int = 999,
    seed: int | None = 42,
    alpha: float = 0.05,
    standardize: bool = False,
    pairwise: bool = True,
    feature_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run global PERMANOVA and PERMDISP, then pairwise tests if needed.

    Supply either a feature matrix or a precomputed distance matrix.  When a
    feature matrix is used, it is used as supplied by default; set
    ``standardize=True`` only if you explicitly want z-scored columns.
    For the common objective space pass the two columns
    ``[L/L_mst, (D/N)/D_sat]`` and leave ``standardize=False``.  No PCA or
    PCoA is applied to the input coordinates; PERMANOVA uses the Euclidean
    distances directly, while PERMDISP uses scikit-bio's internal PCoA
    ordination to compute dispersions. Global tests use
    ``permdisp(test="median")``.

    Pairwise PERMANOVA and PERMDISP are run when either global test has
    p < alpha.  Pairwise p-values are Benjamini-Hochberg adjusted separately
    for the two tests.  A pair is called different when either adjusted test
    is significant.
    """
    if groups is None:
        raise ValueError("groups are required")
    groups_array = np.asarray([str(group) for group in groups])
    n = len(groups_array)
    if n < 2:
        raise ValueError("at least two samples are required")

    prepared_features: np.ndarray | None = None
    used_points: np.ndarray | None = None
    estimated_names: list[str] | None = None
    if distance_matrix is None:
        if features is None:
            raise ValueError("features or distance_matrix is required")
        if isinstance(features, pd.DataFrame):
            estimated_names = [str(column) for column in features.columns]
            prepared = features.to_numpy(dtype=float)
        else:
            prepared = np.asarray(features, dtype=float)
            if prepared.ndim == 1:
                prepared = prepared[:, None]
        if prepared.ndim != 2 or len(prepared) != n:
            raise ValueError("features must be n x p and match groups")
        if standardize:
            prepared = _standardize(prepared)
        prepared_features = prepared
        used_points = prepared.copy()
        unique_ids = _unique_ids(ids, n)
        distance = squareform(pdist(prepared, metric=metric))
        dm = DistanceMatrix(distance, unique_ids)
    else:
        if isinstance(distance_matrix, DistanceMatrix):
            dm = distance_matrix
        else:
            matrix = np.asarray(distance_matrix, dtype=float)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError("distance_matrix must be square")
            if len(matrix) != n:
                raise ValueError("distance_matrix size does not match groups")
            unique_ids = _unique_ids(ids, n)
            dm = DistanceMatrix(matrix, unique_ids)
        unique_ids = [str(value) for value in dm.ids]

    if len(dm.ids) != n:
        raise ValueError("distance matrix IDs do not match groups")

    global_permanova = _series_result(
        permanova(
            dm,
            groups_array,
            permutations=permutations,
            seed=seed,
        )
    )
    # skbio's PERMDISP defaults to 10 PCoA dimensions.  Cap the request at
    # the actual sample count so small multivariate batches do not raise
    # "cannot extend distance matrix size".
    global_permdisp = _series_result(
        permdisp(
            dm,
            groups_array,
            test="median",
            permutations=permutations,
            seed=seed,
            dimensions=min(10, dm.shape[0]),
        )
    )

    global_significant = (
        global_permanova["p"] < alpha
        or global_permdisp["p"] < alpha
    )
    pair_results: list[dict[str, Any]] = []
    if pairwise and global_significant:
        group_values = _group_order(groups_array)
        for group_a, group_b in itertools.combinations(group_values, 2):
            mask = np.array(
                [value in (group_a, group_b) for value in groups_array]
            )
            indices = np.where(mask)[0]
            if len(indices) < 4:
                continue
            sub_dm = DistanceMatrix(
                dm.data[np.ix_(indices, indices)],
                [unique_ids[index] for index in indices],
            )
            sub_groups = groups_array[indices]
            try:
                perm = _series_result(
                    permanova(
                        sub_dm,
                        sub_groups,
                        permutations=permutations,
                        seed=seed,
                    )
                )
            except Exception:
                perm = {
                    "statistic": float("nan"),
                    "p": float("nan"),
                    "statistic_name": "pseudo-F",
                }
            try:
                disp = _series_result(
                    permdisp(
                        sub_dm,
                        sub_groups,
                        test="median",
                        permutations=permutations,
                        seed=seed,
                        dimensions=min(10, sub_dm.shape[0]),
                    )
                )
            except Exception:
                disp = {
                    "statistic": float("nan"),
                    "p": float("nan"),
                    "statistic_name": "F-value",
                }
            pair_results.append(
                {
                    "group_a": group_a,
                    "group_b": group_b,
                    "n": int(len(indices)),
                    "n_a": int(np.sum(sub_groups == group_a)),
                    "n_b": int(np.sum(sub_groups == group_b)),
                    "permanova_stat": perm["statistic"],
                    "permanova_p": perm["p"],
                    "permdisp_stat": disp["statistic"],
                    "permdisp_p": disp["p"],
                }
            )

        if pair_results:
            perm_adjusted = _bh_adjust(
                [pair["permanova_p"] for pair in pair_results]
            )
            disp_adjusted = _bh_adjust(
                [pair["permdisp_p"] for pair in pair_results]
            )
            for pair, perm_p_adj, disp_p_adj in zip(
                pair_results, perm_adjusted, disp_adjusted
            ):
                pair["permanova_p_adj"] = float(perm_p_adj)
                pair["permdisp_p_adj"] = float(disp_p_adj)
                pair["significant_permanova"] = bool(
                    np.isfinite(perm_p_adj) and perm_p_adj < alpha
                )
                pair["significant_permdisp"] = bool(
                    np.isfinite(disp_p_adj) and disp_p_adj < alpha
                )
                labels = []
                if pair["significant_permanova"]:
                    labels.append("PERMANOVA")
                if pair["significant_permdisp"]:
                    labels.append("PERMDISP")
                pair["different"] = bool(labels)
                pair["conclusion"] = (
                    " + ".join(labels) if labels else "not different"
                )

    significant_pairs = [
        pair for pair in pair_results if pair.get("different", False)
    ]

    return {
        "global": {
            "permanova": global_permanova,
            "permdisp": global_permdisp,
        },
        "global_significant": bool(global_significant),
        "pairwise_performed": bool(pairwise and global_significant),
        "pairwise": pair_results,
        "significant_pairs": significant_pairs,
        "alpha": float(alpha),
        "metric": metric,
        "permutations": int(permutations),
        "feature_names": (
            list(feature_names)
            if feature_names is not None
            else estimated_names
        ),
        "standardized": bool(standardize and prepared_features is not None),
        "points": used_points,
        "distance_matrix": dm,
        "ids": unique_ids,
        "groups": groups_array,
    }
