"""Quantitative analyses for the common objective space of Ariadne RSAs.

This module provides:

- Ward agglomerative clustering on 2-D points, with automatic k selection
  by silhouette and a Plotly view with Voronoi-like nearest-centroid
  frontiers.
- PERMANOVA and PERMDISP via scikit-bio, including global tests, pairwise
  tests when at least one global test is significant, Benjamini-Hochberg
  correction, a common objective-space view with semi-transparent group
  hulls, and an HTML results panel.
- All HTML writers require an RSA tree payload for every plotted point and
  attach the shared hover panel; holding left click magnifies it 3x.

The HTML writers use Plotly and expect ``plotly.min.js`` to be available
next to the generated HTML when ``include_plotlyjs="directory"``.
"""

from __future__ import annotations

import html
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.colors as plotly_colors
import plotly.graph_objects as go
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist, pdist, squareform
from skbio import DistanceMatrix
from skbio.stats.distance import permdisp, permanova

from . import quantify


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


def _palette(n: int) -> list[str]:
    colors = list(plotly_colors.qualitative.Dark24)
    if n <= len(colors):
        return colors[:n]
    extra = list(plotly_colors.qualitative.Light24)
    return (colors + extra)[:n]


def _group_color_map(
    groups: Sequence[Any],
    group_colors: Mapping[str, str] | None = None,
) -> dict[str, str]:
    group_values = _group_order(groups)
    colors = dict(group_colors or {})
    palette = _palette(len(group_values))
    for index, group in enumerate(group_values):
        colors.setdefault(group, palette[index % len(palette)])
    return colors


def _hex_to_rgba(color: str, alpha: float) -> str:
    value = color.lstrip("#")
    red = int(value[0:2], 16)
    green = int(value[2:4], 16)
    blue = int(value[4:6], 16)
    return f"rgba({red},{green},{blue},{alpha})"


def _format_p(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return "< 0.001"
    return f"{value:.3f}"


def _sig_badge(significant: bool) -> str:
    if significant:
        return '<span class="badge sig">significant</span>'
    return '<span class="badge ns">not significant</span>'


def _difference_badge(label: str) -> str:
    if label == "not different":
        return '<span class="badge ns">not different</span>'
    return f'<span class="badge sig">{html.escape(label)}</span>'


# ---------------------------------------------------------------------------
# Clustering: Ward + silhouette + Voronoi-like view
# ---------------------------------------------------------------------------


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
        is usually the two columns ``L / L_best`` and ``(D/N) / D_sat``.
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


def _cluster_grid(
    points: np.ndarray,
    resolution: int = 280,
) -> tuple[np.ndarray, np.ndarray]:
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    pad_x = max((x_max - x_min) * 0.08, 0.02)
    pad_y = max((y_max - y_min) * 0.08, 0.005)
    grid_x = np.linspace(x_min - pad_x, x_max + pad_x, resolution)
    grid_y = np.linspace(y_min - pad_y, y_max + pad_y, resolution)
    return grid_x, grid_y


def _nearest_grid(
    centroids: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> np.ndarray:
    mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)
    grid_points = np.column_stack([mesh_x.ravel(), mesh_y.ravel()])
    nearest = cdist(
        grid_points, centroids, metric="euclidean"
    ).argmin(axis=1)
    return nearest.reshape(mesh_x.shape)


def clustering_figure(
    result: ClusterResult,
    *,
    sample_labels: Sequence[Any] | None = None,
    group_labels: Sequence[Any] | None = None,
    x_label: str = "x",
    y_label: str = "y",
    title: str = "Ward clusters",
    subtitle: str = "",
    colors: Sequence[str] | None = None,
) -> go.Figure:
    """Plot clusters with Voronoi-like nearest-centroid frontiers."""
    points = result.points
    labels = result.labels
    n = len(points)
    if n == 0:
        raise ValueError("cannot plot an empty clustering")
    if sample_labels is None:
        sample_labels = [f"s{i}" for i in range(n)]
    if group_labels is None:
        group_labels = [""] * n
    if len(sample_labels) != n or len(group_labels) != n:
        raise ValueError("label lengths do not match the points")

    palette = list(colors) if colors is not None else _palette(
        max(result.n_clusters, 1)
    )
    if len(palette) < result.n_clusters:
        palette = (palette * result.n_clusters)[: result.n_clusters]

    figure = go.Figure()

    # Voronoi-like frontiers: assign every grid point to the nearest
    # cluster centroid.  This is exact for k-means and a useful
    # nearest-centroid approximation for Ward clusters.
    if result.n_clusters > 1 and len(result.centroids) > 1:
        grid_x, grid_y = _cluster_grid(points)
        nearest = _nearest_grid(result.centroids, grid_x, grid_y)
        level_end = max(0.5, float(result.n_clusters - 1.5))
        figure.add_trace(
            go.Contour(
                x=grid_x,
                y=grid_y,
                z=nearest,
                contours=dict(
                    start=0.5,
                    end=level_end,
                    size=1,
                    coloring="lines",
                    showlines=True,
                ),
                line=dict(
                    color="rgba(55,55,55,0.58)",
                    width=1.2,
                ),
                showscale=False,
                hoverinfo="skip",
                name="Voronoi-like frontiers",
                showlegend=False,
            )
        )

    # One trace for all RSA points keeps the point order fixed when k
    # changes.  The tree-hover payload list therefore stays valid.
    point_colors = [
        palette[int(label) % len(palette)] for label in labels
    ]
    customdata = [
        [
            str(sample_labels[index]),
            str(group_labels[index]),
            float(points[index, 0]),
            float(points[index, 1]),
            int(labels[index]) + 1,
        ]
        for index in range(n)
    ]
    figure.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="markers",
            name="RSA points",
            showlegend=False,
            marker=dict(
                color=point_colors,
                symbol="circle",
                size=9,
                opacity=0.92,
                line=dict(color="#333333", width=0.6),
            ),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "cluster: %{customdata[4]}<br>"
                "group: %{customdata[1]}<br>"
                + x_label
                + ": %{customdata[2]:.4f}<br>"
                + y_label
                + ": %{customdata[3]:.4f}<extra></extra>"
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=result.centroids[:, 0],
            y=result.centroids[:, 1],
            mode="markers",
            name="Centroids",
            marker=dict(
                symbol="x",
                size=12,
                color="#111111",
                line=dict(color="#111111", width=1.0),
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    for cluster in range(result.n_clusters):
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=f"Cluster {cluster + 1}",
                marker=dict(
                    color=palette[cluster % len(palette)],
                    symbol="circle",
                    size=9,
                ),
                showlegend=True,
                hoverinfo="skip",
            )
        )

    figure.update_layout(
        template="plotly_white",
        title=dict(
            text=title
            + (
                "<br><sup>" + subtitle + "</sup>"
                if subtitle
                else ""
            ),
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(title=x_label, zeroline=False),
        yaxis=dict(title=y_label, zeroline=False),
        hovermode="closest",
        dragmode="zoom",
        legend=dict(
            title="cluster",
            font=dict(size=10),
            orientation="h",
            x=0,
            y=1.02,
            xanchor="left",
            yanchor="bottom",
        ),
        margin=dict(l=65, r=35, t=135, b=65),
        height=700,
        autosize=True,
    )
    return figure


def _checked_tree_payloads(
    tree_payloads: Sequence[Any] | None,
    n: int,
) -> list[Any]:
    if tree_payloads is None:
        raise ValueError(
            "RSA tree payloads are required.  Never write an RSA hover "
            "plot without a tree payload for every point."
        )
    payloads = list(tree_payloads)
    if len(payloads) != n:
        raise ValueError(
            "tree_payloads length must match the plotted points"
        )
    missing = [index for index, payload in enumerate(payloads) if not payload]
    if missing:
        raise ValueError(
            "missing RSA payloads for point indices: "
            + ", ".join(str(index) for index in missing[:10])
        )
    return payloads


def _checked_tree_titles(
    tree_titles: Sequence[Any] | None,
    sample_labels: Sequence[Any] | None,
    n: int,
) -> list[str]:
    if tree_titles is not None:
        titles = [str(value) for value in tree_titles]
    elif sample_labels is not None:
        titles = [str(value) for value in sample_labels]
    else:
        titles = [f"sample {index}" for index in range(n)]
    if len(titles) != n:
        raise ValueError("tree_titles length must match the plotted points")
    return titles


def _append_tree_hover_script(
    plot_html: str,
    trees_by_trace: Mapping[str, list[Any]],
    titles_by_trace: Mapping[str, list[str]],
    div_id: str,
) -> str:
    script = quantify._tree_hover_script(
        [],
        None,
        trees_trace_name="",
        actual_trace_name="",
        trees_title_prefix="",
        actual_title="",
        trees_by_trace=dict(trees_by_trace),
        trees_titles_by_trace=dict(titles_by_trace),
    ).replace("{plot_id}", div_id)
    return plot_html + "\n<script>\n" + script + "\n</script>"


def _cluster_tree_maps(
    result: ClusterResult,
    payloads: Sequence[Any],
    titles: Sequence[str],
) -> tuple[dict[str, list[Any]], dict[str, list[str]]]:
    trees: dict[str, list[Any]] = {}
    title_map: dict[str, list[str]] = {}
    for cluster in range(result.n_clusters):
        indices = np.where(result.labels == cluster)[0]
        name = f"Cluster {cluster + 1}"
        trees[name] = [payloads[index] for index in indices]
        title_map[name] = [titles[index] for index in indices]
    return trees, title_map


def _group_tree_maps(
    groups: Sequence[Any],
    payloads: Sequence[Any],
    titles: Sequence[str],
) -> tuple[dict[str, list[Any]], dict[str, list[str]]]:
    groups_array = np.asarray([str(group) for group in groups])
    trees: dict[str, list[Any]] = {}
    title_map: dict[str, list[str]] = {}
    for group in _group_order(groups_array):
        indices = np.where(groups_array == group)[0]
        trees[group] = [payloads[index] for index in indices]
        title_map[group] = [titles[index] for index in indices]
    return trees, title_map


def _cluster_panel(result: ClusterResult) -> str:
    counts = np.bincount(result.labels, minlength=result.n_clusters)
    total = int(counts.sum())
    palette = _palette(max(result.n_clusters, 1))
    rows = []
    for cluster, count in enumerate(counts):
        share = 100.0 * count / total if total else 0.0
        color = palette[cluster % len(palette)]
        rows.append(
            f'<tr data-cluster="{cluster}">'
            f'<td><span style="color:{color};font-weight:600">'
            f"Cluster {cluster + 1}</span></td>"
            f"<td>{int(count)}</td>"
            f"<td>{share:.1f}%</td>"
            "</tr>"
        )

    silhouette_text = (
        f"{result.silhouette:.3f}"
        if result.silhouette is not None
        and np.isfinite(result.silhouette)
        else "NA"
    )
    score_rows = []
    for k, score in sorted(result.silhouette_scores.items()):
        selected = " selected" if k == result.n_clusters else ""
        score_text = (
            f"{score:.3f}" if np.isfinite(score) else "NA"
        )
        score_rows.append(
            f'<tr class="k-row{selected}" data-k="{k}">'
            f"<td>{k}</td><td>{score_text}</td></tr>"
        )

    return (
        '<div class="panel-section">'
        "<h2>Cluster result</h2>"
        f'<p><strong id="selected-k">k = {result.n_clusters}</strong><br>'
        f'silhouette = <strong id="selected-silhouette">'
        f"{silhouette_text}</strong></p>"
        "<table><thead><tr><th>cluster</th><th>n</th><th>share</th>"
        '</tr></thead><tbody id="cluster-summary-body">'
        + "".join(rows)
        + "</tbody></table>"
        "</div>"
        '<div class="panel-section">'
        "<h2>k selection</h2>"
        "<table><thead><tr><th>k</th><th>silhouette</th></tr></thead>"
        '<tbody id="k-selection-body">'
        + "".join(score_rows)
        + "</tbody></table>"
        "<p class=\"note\">Click a k row to update the plot. "
        "Click a cluster name or its legend entry to toggle it on or off; "
        "double-click to isolate it. Selected k is the maximum finite "
        "silhouette. "
        "The frontiers are nearest-centroid Voronoi boundaries; for Ward "
        "they are a visual approximation of the hierarchical partition.</p>"
        "</div>"
    )


def _cluster_k_script(
    result: ClusterResult,
    *,
    sample_labels: Sequence[Any],
    group_labels: Sequence[Any],
    x_label: str,
    y_label: str,
    div_id: str,
) -> str:
    max_k = max(result.solutions) if result.solutions else result.n_clusters
    palette = _palette(max_k)
    if len(palette) < max_k:
        palette = (palette * max_k)[:max_k]

    points = np.asarray(result.points, dtype=float)
    points_list = points.tolist()
    point_x = [point[0] for point in points_list]
    point_y = [point[1] for point in points_list]
    grid_x, grid_y = _cluster_grid(points)
    grid_x_list = grid_x.tolist()
    grid_y_list = grid_y.tolist()
    hovertemplate = (
        "<b>%{customdata[0]}</b><br>"
        "cluster: %{customdata[4]}<br>"
        "group: %{customdata[1]}<br>"
        + x_label
        + ": %{customdata[2]:.4f}<br>"
        + y_label
        + ": %{customdata[3]:.4f}<extra></extra>"
    )

    trace_data: dict[str, Any] = {}
    panel_data: dict[str, Any] = {}
    visibility_data: dict[str, Any] = {}
    # Precompute everything that depends on k. Switching k in the browser is
    # then just Plotly.react() plus a couple of DOM assignments.
    for k, solution in sorted(result.solutions.items()):
        nearest = _nearest_grid(
            solution["centroids"], grid_x, grid_y
        )
        labels = np.asarray(solution["labels"], dtype=int).tolist()
        centroids = np.asarray(
            solution["centroids"], dtype=float
        ).tolist()
        counts = np.asarray(solution["counts"], dtype=int).tolist()
        silhouette = solution.get("silhouette")
        if silhouette is None or not np.isfinite(silhouette):
            silhouette = None
        else:
            silhouette = float(silhouette)

        point_colors = [
            palette[label % len(palette)] for label in labels
        ]
        customdata = [
            [
                sample_labels[index],
                group_labels[index],
                point_x[index],
                point_y[index],
                labels[index] + 1,
            ]
            for index in range(len(points_list))
        ]
        point_trace = {
            "x": point_x,
            "y": point_y,
            "mode": "markers",
            "name": "RSA points",
            "showlegend": False,
            "marker": {
                "color": point_colors,
                "symbol": "circle",
                "size": 9,
                "opacity": 0.92,
                "line": {"color": "#333333", "width": 0.6},
            },
            "customdata": customdata,
            "hovertemplate": hovertemplate,
        }
        contour_trace = {
            "type": "contour",
            "x": grid_x_list,
            "y": grid_y_list,
            "z": nearest.tolist(),
            "contours": {
                "start": 0.5,
                "end": max(0.5, k - 1.5),
                "size": 1,
                "coloring": "lines",
                "showlines": True,
            },
            "line": {
                "color": "rgba(55,55,55,0.58)",
                "width": 1.2,
            },
            "showscale": False,
            "hoverinfo": "skip",
            "name": "Voronoi-like frontiers",
            "showlegend": False,
        }
        centroid_trace = {
            "x": [point[0] for point in centroids],
            "y": [point[1] for point in centroids],
            "mode": "markers",
            "name": "Centroids",
            "marker": {
                "symbol": "x",
                "size": 12,
                "color": "#111111",
                "line": {"color": "#111111", "width": 1.0},
            },
            "hoverinfo": "skip",
            "showlegend": False,
        }
        legend_traces = [
            {
                "x": [None],
                "y": [None],
                "mode": "markers",
                "name": f"Cluster {cluster + 1}",
                "marker": {
                    "color": palette[cluster % len(palette)],
                    "symbol": "circle",
                    "size": 9,
                },
                "showlegend": True,
                "hoverinfo": "skip",
            }
            for cluster in range(k)
        ]
        trace_data[str(k)] = [
            contour_trace,
            point_trace,
            centroid_trace,
            *legend_traces,
        ]

        total = sum(counts)
        summary_rows = []
        for cluster, count in enumerate(counts):
            share = (
                f"{100 * count / total:.1f}"
                if total
                else "0.0"
            )
            color = palette[cluster % len(palette)]
            summary_rows.append(
                f'<tr data-cluster="{cluster}"><td>'
                f'<span style="color:{color};font-weight:600">'
                f"Cluster {cluster + 1}</span></td>"
                f"<td>{count}</td><td>{share}%</td></tr>"
            )
        panel_data[str(k)] = {
            "k_text": f"k = {k}",
            "silhouette_text": (
                "NA" if silhouette is None else f"{silhouette:.3f}"
            ),
            "summary_html": "".join(summary_rows),
        }
        visibility_data[str(k)] = {
            "labels": labels,
            "counts": counts,
        }

    template = r"""
<script>
(function () {
  const gd = document.getElementById("__DIV__");
  if (!gd || !window.Plotly) return;

  const traceData = __TRACE_DATA__;
  const panelData = __PANEL_DATA__;
  const visibilityData = __VISIBILITY_DATA__;
  const config = {responsive: true, displaylogo: false, scrollZoom: true};
  let currentK = __SELECTED_K__;
  let isolatedCluster = null;
  const hiddenClusters = new Set();
  const clickTimers = new Map();

  function updatePanel(k) {
    const panel = panelData[String(k)];
    if (!panel) return;
    document.getElementById("selected-k").textContent = panel.k_text;
    document.getElementById("selected-silhouette").textContent =
      panel.silhouette_text;
    document.getElementById("cluster-summary-body").innerHTML =
      panel.summary_html;
    document.querySelectorAll(".k-row").forEach((row) => {
      row.classList.toggle(
        "selected", Number(row.dataset.k) === Number(k)
      );
    });
  }

  function clusterIsVisible(cluster) {
    if (isolatedCluster !== null) return cluster === isolatedCluster;
    return !hiddenClusters.has(cluster);
  }

  function applyVisibility() {
    const visibility = visibilityData[String(currentK)];
    if (!visibility) return;
    const pointIndex = gd.data.findIndex(
      (trace) => trace.name === "RSA points"
    );
    const centroidIndex = gd.data.findIndex(
      (trace) => trace.name === "Centroids"
    );
    if (pointIndex >= 0) {
      const opacity = visibility.labels.map(
        (cluster) => clusterIsVisible(cluster) ? 0.92 : 0.0
      );
      Plotly.restyle(
        gd, {"marker.opacity": [opacity]}, [pointIndex]
      );
    }
    if (centroidIndex >= 0) {
      const opacity = visibility.counts.map(
        (_, cluster) => clusterIsVisible(cluster) ? 0.92 : 0.0
      );
      Plotly.restyle(
        gd, {"marker.opacity": [opacity]}, [centroidIndex]
      );
    }
  }

  function singleToggle(cluster) {
    if (isolatedCluster !== null) {
      isolatedCluster = null;
      hiddenClusters.clear();
    }
    if (hiddenClusters.has(cluster)) {
      hiddenClusters.delete(cluster);
    } else {
      hiddenClusters.add(cluster);
    }
    applyVisibility();
  }

  function isolateCluster(cluster) {
    if (isolatedCluster === cluster) {
      isolatedCluster = null;
      hiddenClusters.clear();
    } else {
      isolatedCluster = cluster;
      hiddenClusters.clear();
    }
    applyVisibility();
  }

  function scheduleSingle(cluster) {
    const pending = clickTimers.get(cluster);
    if (pending) clearTimeout(pending);
    const timer = window.setTimeout(() => {
      clickTimers.delete(cluster);
      singleToggle(cluster);
    }, 240);
    clickTimers.set(cluster, timer);
  }

  function handleClusterClick(cluster, event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    event.stopPropagation();
    if (event.detail > 1) {
      const pending = clickTimers.get(cluster);
      if (pending) {
        clearTimeout(pending);
        clickTimers.delete(cluster);
      }
      return;
    }
    scheduleSingle(cluster);
  }

  function handleClusterDouble(cluster, event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    event.stopPropagation();
    const pending = clickTimers.get(cluster);
    if (pending) {
      clearTimeout(pending);
      clickTimers.delete(cluster);
    }
    isolateCluster(cluster);
  }

  function bindLegendEntries() {
    document.querySelectorAll(".legend .traces").forEach((entry) => {
      if (entry.dataset.rsaClusterBound === "1") return;
      const text = (entry.textContent || "").trim();
      if (!text.startsWith("Cluster ")) return;
      entry.dataset.rsaClusterBound = "1";
      entry.style.cursor = "pointer";
      const cluster = parseInt(
        text.slice("Cluster ".length), 10
      ) - 1;
      entry.addEventListener(
        "click",
        (event) => handleClusterClick(cluster, event),
        true
      );
      entry.addEventListener(
        "dblclick",
        (event) => handleClusterDouble(cluster, event),
        true
      );
    });
  }

  function selectK(k) {
    currentK = Number(k);
    isolatedCluster = null;
    hiddenClusters.clear();
    for (const timer of clickTimers.values()) clearTimeout(timer);
    clickTimers.clear();
    Plotly.react(gd, traceData[String(k)], gd.layout, config).then(() => {
      updatePanel(k);
      bindLegendEntries();
    });
  }

  document.querySelectorAll(".k-row").forEach((row) => {
    row.addEventListener("click", () => selectK(Number(row.dataset.k)));
  });

  const summaryBody = document.getElementById("cluster-summary-body");
  if (summaryBody) {
    summaryBody.addEventListener("click", function (event) {
      const row = event.target.closest
        ? event.target.closest("tr[data-cluster]")
        : null;
      if (!row) return;
      handleClusterClick(Number(row.dataset.cluster), event);
    });
    summaryBody.addEventListener("dblclick", function (event) {
      const row = event.target.closest
        ? event.target.closest("tr[data-cluster]")
        : null;
      if (!row) return;
      handleClusterDouble(Number(row.dataset.cluster), event);
    });
  }

  bindLegendEntries();
})();
</script>
"""
    return (
        template.replace("__DIV__", div_id)
        .replace(
            "__TRACE_DATA__",
            json.dumps(trace_data, separators=(",", ":")),
        )
        .replace(
            "__PANEL_DATA__",
            json.dumps(panel_data, separators=(",", ":")),
        )
        .replace(
            "__VISIBILITY_DATA__",
            json.dumps(visibility_data, separators=(",", ":")),
        )
        .replace("__SELECTED_K__", json.dumps(int(result.n_clusters)))
    )


def write_clustering_html(
    result: ClusterResult,
    path: str | Path,
    *,
    tree_payloads: Sequence[Any],
    tree_titles: Sequence[Any] | None = None,
    sample_labels: Sequence[Any] | None = None,
    group_labels: Sequence[Any] | None = None,
    x_label: str = "x",
    y_label: str = "y",
    title: str = "Ward clusters",
    subtitle: str = "",
    include_plotlyjs: str = "directory",
) -> Path:
    n = len(result.points)
    payloads = _checked_tree_payloads(tree_payloads, n)
    titles = _checked_tree_titles(tree_titles, sample_labels, n)
    sample_labels_list = (
        [str(value) for value in sample_labels]
        if sample_labels is not None
        else [f"s{index}" for index in range(n)]
    )
    group_labels_list = (
        [str(value) for value in group_labels]
        if group_labels is not None
        else ["" for _ in range(n)]
    )
    trees_by_trace = {"RSA points": payloads}
    titles_by_trace = {"RSA points": titles}

    figure = clustering_figure(
        result,
        sample_labels=sample_labels,
        group_labels=group_labels,
        x_label=x_label,
        y_label=y_label,
        title=title,
        subtitle=subtitle,
    )
    div_id = "quantify-cos-plot"
    plot_html = figure.to_html(
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        div_id=div_id,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
    )
    plot_html = _append_tree_hover_script(
        plot_html,
        trees_by_trace,
        titles_by_trace,
        div_id,
    )
    extra_script = _cluster_k_script(
        result,
        sample_labels=sample_labels_list,
        group_labels=group_labels_list,
        x_label=x_label,
        y_label=y_label,
        div_id=div_id,
    )
    page = _html_page(
        page_title=title,
        subtitle=subtitle,
        plot_html=plot_html,
        panel_html=_cluster_panel(result),
        extra_script=extra_script,
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output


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
    ``[L/L_best, (D/N)/D_sat]`` and leave ``standardize=False``.  No PCA or
    PCoA is performed.  Global tests use ``permdisp(test="median")``.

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


def objective_space_figure(
    points: Any,
    groups: Sequence[Any],
    *,
    ids: Sequence[Any] | None = None,
    sample_labels: Sequence[Any] | None = None,
    x_label: str = "L / L_best",
    y_label: str = "(D/N) / D_sat",
    title: str = "Common objective space",
    subtitle: str = "",
    group_colors: Mapping[str, str] | None = None,
) -> go.Figure:
    """Plot points directly in the excess-over-best objective space.

    No PCA or PCoA is performed.  The x/y coordinates are the normalized
    objective values themselves; Euclidean distances between these points
    are the distances used by PERMANOVA and PERMDISP.
    """
    points = _as_points(points)
    if points.shape[1] != 2:
        raise ValueError(
            "the objective-space plot needs exactly two columns: "
            "L/L_best and (D/N)/D_sat; no PCA is performed"
        )
    groups_array = np.asarray([str(group) for group in groups])
    n = len(groups_array)
    if len(points) != n:
        raise ValueError("points and groups have different lengths")
    if ids is None:
        ids = [f"s{index}" for index in range(n)]
    if sample_labels is None:
        sample_labels = ids
    if len(sample_labels) != n or len(ids) != n:
        raise ValueError("sample label lengths do not match groups")

    group_values = _group_order(groups_array)
    colors = _group_color_map(groups_array, group_colors)

    x = points[:, 0]
    y = points[:, 1]
    figure = go.Figure()

    # Semi-transparent convex hulls, drawn first so the samples stay on top.
    for group in group_values:
        mask = groups_array == group
        if np.sum(mask) < 3:
            continue
        group_points = np.column_stack([x[mask], y[mask]])
        try:
            hull = ConvexHull(group_points)
        except Exception:
            continue
        vertices = list(hull.vertices)
        hull_x = [float(group_points[index, 0]) for index in vertices]
        hull_y = [float(group_points[index, 1]) for index in vertices]
        hull_x.append(hull_x[0])
        hull_y.append(hull_y[0])
        color = colors[group]
        figure.add_trace(
            go.Scatter(
                x=hull_x,
                y=hull_y,
                mode="lines",
                fill="toself",
                fillcolor=_hex_to_rgba(color, 0.18),
                line=dict(color=color, width=1.3),
                name=f"{group} hull",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    for group in group_values:
        mask = groups_array == group
        color = colors[group]
        customdata = [
            [
                str(sample_labels[index]),
                group,
                float(x[index]),
                float(y[index]),
            ]
            for index in np.where(mask)[0]
        ]
        figure.add_trace(
            go.Scatter(
                x=x[mask],
                y=y[mask],
                mode="markers",
                name=group,
                marker=dict(
                    color=color,
                    symbol="circle",
                    size=9,
                    opacity=0.9,
                    line=dict(color="#333333", width=0.6),
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "batch: %{customdata[1]}<br>"
                    + x_label
                    + ": %{customdata[2]:.4f}<br>"
                    + y_label
                    + ": %{customdata[3]:.4f}<extra></extra>"
                ),
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[1.0],
            y=[1.0],
            mode="markers",
            name="ideal (1,1)",
            marker=dict(
                symbol="x",
                size=12,
                color="#111111",
                line=dict(color="#111111", width=1.0),
            ),
            hoverinfo="skip",
            showlegend=True,
        )
    )

    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    figure.update_layout(
        template="plotly_white",
        title=dict(
            text=title
            + (
                "<br><sup>" + subtitle + "</sup>"
                if subtitle
                else ""
            ),
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(
            title=x_label,
            range=[min(0.95, x_min - 0.05), x_max + 0.08],
            zeroline=False,
        ),
        yaxis=dict(
            title=y_label,
            range=[min(0.995, y_min - 0.005), y_max + 0.012],
            tickformat=".3f",
            zeroline=False,
        ),
        hovermode="closest",
        dragmode="zoom",
        legend=dict(
            title="batch",
            font=dict(size=10),
            orientation="h",
            x=0,
            y=1.02,
            xanchor="left",
            yanchor="bottom",
        ),
        margin=dict(l=65, r=35, t=135, b=65),
        height=700,
        autosize=True,
    )
    return figure


def _test_panel(
    result: Mapping[str, Any],
    group_colors: Mapping[str, str] | None = None,
) -> str:
    alpha = float(result["alpha"])
    colors = _group_color_map(result["groups"], group_colors)

    def colored_group(name: Any) -> str:
        value = str(name)
        color = colors.get(value, "#333333")
        escaped = html.escape(value)
        return (
            f'<span data-group="{escaped}" '
            f'style="color:{color};font-weight:600">'
            f"{escaped}</span>"
        )
    perm = result["global"]["permanova"]
    disp = result["global"]["permdisp"]
    perm_sig = bool(np.isfinite(perm["p"]) and perm["p"] < alpha)
    disp_sig = bool(np.isfinite(disp["p"]) and disp["p"] < alpha)

    global_rows = [
        "<tr>"
        "<td>PERMANOVA</td>"
        f"<td>{html.escape(perm['statistic_name'])} = "
        f"{perm['statistic']:.3f}</td>"
        f"<td>{_format_p(perm['p'])}</td>"
        f"<td>{_sig_badge(perm_sig)}</td>"
        "</tr>",
        "<tr>"
        "<td>PERMDISP</td>"
        f"<td>{html.escape(disp['statistic_name'])} = "
        f"{disp['statistic']:.3f}</td>"
        f"<td>{_format_p(disp['p'])}</td>"
        f"<td>{_sig_badge(disp_sig)}</td>"
        "</tr>",
    ]

    parts = [
        '<div class="panel-section">',
        "<h2>Global tests</h2>",
        f"<p class=\"note\">alpha = {alpha:g}; "
        f"{result['permutations']} permutations; "
        f"metric = {html.escape(result['metric'])}.</p>",
        "<table><thead><tr><th>test</th><th>statistic</th>"
        "<th>p</th><th>result</th></tr></thead><tbody>",
        "".join(global_rows),
        "</tbody></table>",
        "<p class=\"note\">Click a batch label here or in the legend to "
        "toggle it; double-click to isolate it.</p>",
        "</div>",
    ]

    if not result["pairwise_performed"]:
        parts.extend(
            [
                '<div class="panel-section">',
                "<h2>Pairwise tests</h2>",
                "<p class=\"note\">Not performed: both global tests have "
                "p &ge; alpha.</p>",
                "</div>",
            ]
        )
        return "".join(parts)

    parts.extend(
        [
            '<div class="panel-section">',
            "<h2>Pairwise tests</h2>",
            "<p class=\"note\">At least one global test is significant, so "
            "pairwise PERMANOVA and PERMDISP were run. p-values are "
            "Benjamini-Hochberg adjusted within each test.</p>",
            "<table><thead><tr><th>pair</th><th>n</th>"
            "<th>PERMANOVA<br>p(BH)</th><th>PERMDISP<br>p(BH)</th>"
            "<th>different</th></tr></thead><tbody>",
        ]
    )
    for pair in result["pairwise"]:
        parts.append(
            "<tr>"
            f"<td>{colored_group(pair['group_a'])} vs "
            f"{colored_group(pair['group_b'])}</td>"
            f"<td>{pair['n']}</td>"
            f"<td>{_format_p(pair.get('permanova_p_adj'))}</td>"
            f"<td>{_format_p(pair.get('permdisp_p_adj'))}</td>"
            f"<td>{_difference_badge(pair['conclusion'])}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")

    significant = result["significant_pairs"]
    if significant:
        parts.append(
            "<p class=\"summary\"><strong>Significant pairs:</strong> "
            + "; ".join(
                f"{colored_group(pair['group_a'])} vs "
                f"{colored_group(pair['group_b'])} "
                f"({html.escape(pair['conclusion'])})"
                for pair in significant
            )
            + "</p>"
        )
    else:
        parts.append(
            "<p class=\"note\">No pair remains significant after "
            "correction.</p>"
        )
    parts.append("</div>")
    return "".join(parts)


def _group_interaction_script(
    groups: Sequence[Any],
    group_trace_indices: Mapping[str, Sequence[int]],
    div_id: str,
) -> str:
    group_values = _group_order(groups)
    template = r"""
<script>
(function () {
  const gd = document.getElementById("__DIV__");
  if (!gd || !window.Plotly) return;
  const groups = __GROUPS__;
  const groupTraceIndices = __GROUP_TRACE_INDICES__;
  const hiddenGroups = new Set();
  let isolatedGroup = null;
  const clickTimers = new Map();

  function groupIsVisible(group) {
    if (isolatedGroup !== null) return group === isolatedGroup;
    return !hiddenGroups.has(group);
  }

  function applyVisibility() {
    const indices = [];
    const visible = [];
    for (const group of groups) {
      const show = groupIsVisible(group) ? true : "legendonly";
      for (const index of groupTraceIndices[group] || []) {
        indices.push(index);
        visible.push(show);
      }
    }
    if (indices.length) {
      Plotly.restyle(gd, {"visible": visible}, indices);
    }
  }

  function singleToggle(group) {
    if (isolatedGroup !== null) {
      isolatedGroup = null;
      hiddenGroups.clear();
    }
    if (hiddenGroups.has(group)) {
      hiddenGroups.delete(group);
    } else {
      hiddenGroups.add(group);
    }
    applyVisibility();
  }

  function isolateGroup(group) {
    if (isolatedGroup === group) {
      isolatedGroup = null;
      hiddenGroups.clear();
    } else {
      isolatedGroup = group;
      hiddenGroups.clear();
    }
    applyVisibility();
  }

  function scheduleSingle(group) {
    const pending = clickTimers.get(group);
    if (pending) clearTimeout(pending);
    const timer = window.setTimeout(() => {
      clickTimers.delete(group);
      singleToggle(group);
    }, 240);
    clickTimers.set(group, timer);
  }

  function handleClick(group, event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    event.stopPropagation();
    if (event.detail > 1) {
      const pending = clickTimers.get(group);
      if (pending) {
        clearTimeout(pending);
        clickTimers.delete(group);
      }
      return;
    }
    scheduleSingle(group);
  }

  function handleDouble(group, event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    event.stopPropagation();
    const pending = clickTimers.get(group);
    if (pending) {
      clearTimeout(pending);
      clickTimers.delete(group);
    }
    isolateGroup(group);
  }

  function bindLegend() {
    document.querySelectorAll(".legend .traces").forEach((entry) => {
      if (entry.dataset.rsaGroupBound === "1") return;
      const text = (entry.textContent || "").trim();
      if (!groups.includes(text)) return;
      entry.dataset.rsaGroupBound = "1";
      entry.style.cursor = "pointer";
      entry.addEventListener(
        "click",
        (event) => handleClick(text, event),
        true
      );
      entry.addEventListener(
        "dblclick",
        (event) => handleDouble(text, event),
        true
      );
    });
  }

  const panel = document.querySelector(".panel");
  if (panel) {
    panel.addEventListener("click", function (event) {
      const element = event.target.closest
        ? event.target.closest("span[data-group]")
        : null;
      if (!element) return;
      handleClick(element.dataset.group, event);
    });
    panel.addEventListener("dblclick", function (event) {
      const element = event.target.closest
        ? event.target.closest("span[data-group]")
        : null;
      if (!element) return;
      handleDouble(element.dataset.group, event);
    });
  }

  bindLegend();
  gd.on("plotly_afterplot", bindLegend);
})();
</script>
"""
    return (
        template.replace("__DIV__", div_id)
        .replace("__GROUPS__", json.dumps(group_values))
        .replace(
            "__GROUP_TRACE_INDICES__",
            json.dumps(
                {
                    group: list(indices)
                    for group, indices in group_trace_indices.items()
                },
                separators=(",", ":"),
            ),
        )
    )


def write_permanova_html(
    result: Mapping[str, Any],
    path: str | Path,
    *,
    tree_payloads: Sequence[Any],
    tree_titles: Sequence[Any] | None = None,
    sample_labels: Sequence[Any] | None = None,
    title: str = "PERMANOVA and PERMDISP",
    subtitle: str = "",
    x_label: str = "L / L_best",
    y_label: str = "(D/N) / D_sat",
    group_colors: Mapping[str, str] | None = None,
    include_plotlyjs: str = "directory",
) -> Path:
    points = result.get("points")
    if points is None or np.asarray(points).ndim != 2 or np.asarray(points).shape[1] != 2:
        raise ValueError(
            "write_permanova_html needs the two common objective-space "
            "coordinates; pass features=[L/L_best, (D/N)/D_sat] and "
            "standardize=False. No PCA/PCoA is performed."
        )
    n = len(result["groups"])
    payloads = _checked_tree_payloads(tree_payloads, n)
    titles = _checked_tree_titles(
        tree_titles,
        sample_labels if sample_labels is not None else result["ids"],
        n,
    )
    trees_by_trace, titles_by_trace = _group_tree_maps(
        result["groups"], payloads, titles
    )

    figure = objective_space_figure(
        points,
        result["groups"],
        ids=result["ids"],
        sample_labels=sample_labels,
        x_label=x_label,
        y_label=y_label,
        title=title,
        subtitle=subtitle,
        group_colors=group_colors,
    )
    group_values = _group_order(result["groups"])
    # Map each group to the Plotly trace indices for its points and hull, so
    # the browser does not have to search gd.data by name on every toggle.
    group_trace_indices: dict[str, list[int]] = {
        group: [] for group in group_values
    }
    for index, trace in enumerate(figure.data):
        name = str(trace.name)
        if name in group_trace_indices:
            group_trace_indices[name].append(index)
        elif name.endswith(" hull"):
            group = name[: -len(" hull")]
            if group in group_trace_indices:
                group_trace_indices[group].append(index)
    group_trace_indices = {
        group: indices
        for group, indices in group_trace_indices.items()
        if indices
    }
    div_id = "quantify-cos-plot"
    plot_html = figure.to_html(
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        div_id=div_id,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
    )
    plot_html = _append_tree_hover_script(
        plot_html,
        trees_by_trace,
        titles_by_trace,
        div_id,
    )
    extra_script = _group_interaction_script(
        result["groups"], group_trace_indices, div_id
    )
    page = _html_page(
        page_title=title,
        subtitle=subtitle,
        plot_html=plot_html,
        panel_html=_test_panel(result, group_colors),
        extra_script=extra_script,
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output


# ---------------------------------------------------------------------------
# Shared HTML shell
# ---------------------------------------------------------------------------


def _html_page(
    *,
    page_title: str,
    subtitle: str,
    plot_html: str,
    panel_html: str,
    extra_script: str = "",
) -> str:
    safe_title = html.escape(page_title)
    safe_subtitle = html.escape(subtitle)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
:root {{
  --ink: #20242a;
  --muted: #5d6673;
  --line: #d8dde5;
  --panel: #ffffff;
  --bg: #f3f5f8;
  --green: #1d7a46;
  --red: #a23232;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 18px 20px 28px;
  background: var(--bg);
  color: var(--ink);
  font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont,
    sans-serif;
}}
header {{ max-width: 1680px; margin: 0 auto 14px; }}
h1 {{ margin: 0 0 4px; font-size: 24px; }}
.subtitle {{ margin: 0; color: var(--muted); font-size: 13px; }}
.layout {{
  max-width: 1680px;
  margin: 0 auto;
  display: flex;
  align-items: flex-start;
  gap: 14px;
}}
.plot {{ flex: 1 1 auto; min-width: 0; }}
.panel {{
  flex: 0 0 330px;
  max-width: 330px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 10px;
  box-shadow: 0 3px 14px rgba(28, 36, 48, 0.08);
  padding: 12px 13px;
  font-size: 11px;
}}
.panel-section + .panel-section {{
  border-top: 1px solid var(--line);
  margin-top: 12px;
  padding-top: 10px;
}}
h2 {{ margin: 0 0 6px; font-size: 14px; }}
p {{ margin: 6px 0; line-height: 1.4; }}
.note {{ color: var(--muted); font-size: 11px; }}
.summary {{ font-size: 11px; }}
table {{
  width: 100%;
  border-collapse: collapse;
  margin: 6px 0;
  font-size: 10.5px;
}}
th, td {{
  text-align: left;
  padding: 4px 5px;
  border-bottom: 1px solid #edf0f4;
  vertical-align: top;
}}
th {{ color: var(--muted); font-weight: 600; }}
tr.selected {{ background: #eef6ff; }}
.k-row {{ cursor: pointer; }}
.k-row:hover {{ background: #f1f6ff; }}
span[data-group] {{ cursor: pointer; }}
.badge {{
  display: inline-block;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 600;
  white-space: nowrap;
}}
.badge.sig {{ color: var(--green); background: #e5f5eb; }}
.badge.ns {{ color: var(--muted); background: #eef1f4; }}
@media (max-width: 760px) {{
  .layout {{ flex-direction: column; }}
  .panel {{ flex: 1 1 auto; max-width: none; width: 100%; }}
}}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <p class="subtitle">{safe_subtitle}</p>
</header>
<div class="layout">
  <main class="plot">{plot_html}</main>
  <aside class="panel">{panel_html}</aside>
</div>
{extra_script}
</body>
</html>
"""
