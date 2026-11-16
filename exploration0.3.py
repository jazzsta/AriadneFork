"""Exploration sandbox for Ariadne 0.3 scientific work.

This is the single scratchpad for new scientific code. Experimental
algorithms, benchmarks, and figures live here first; nothing is promoted to
``src/ariadne_roots`` until the approach has been reviewed and validated.

Ground rules
------------
- Headless and import-safe: no GUI imports and no work at import time.
- The current 0.3 implementation is the reference baseline.
- Seed stochastic experiments explicitly so runs can be reproduced.
- Keep new code easy to lift into the package later.

Typical use::

    python exploration0.3.py
    python exploration0.3.py path/to/graph.json
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import spearmanr

from ariadne_roots import pareto_functions, quantify

DEFAULT_GRAPH = (
    Path("tests")
    / "data"
    / "_set1_day1_20230320-154926_001_EtOH_EXP2_plantB_day11.json"
)
JSON_ARCHIS = Path(
    r"C:\Users\delivori\PycharmProjects\AriadneForkCopy\jsonArchis"
)
MIN_WELL_DEVELOPED_TIPS = 10


def load_graph(path):
    """Load a digitized RSA graph from an Ariadne JSON file."""
    return quantify.get_graph_from_json(path)


def graph_summary(G):
    """Return the structural landmarks used by the Pareto analysis."""
    critical_nodes = pareto_functions.get_critical_nodes(G)
    tips = [node for node in G.nodes() if node != 0 and G.degree(node) == 1]
    branch_points = [node for node in G.nodes() if G.degree(node) >= 3]
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "critical_nodes": len(critical_nodes),
        "tips": len(tips),
        "branch_points": len(branch_points),
    }


def tip_travel_distances(G, include_primary=True):
    """Return the base-to-tip path length for every selected root tip.

    This mirrors the travel-distance accounting in
    :func:`ariadne_roots.pareto_functions.graph_costs`, but keeps the
    individual per-tip values instead of summing them. The graph base is
    node 0 and the tips are the critical nodes other than the base.

    The primary root tip is the unique tip whose ``LR_index`` is ``None``.
    Set ``include_primary=False`` to keep only lateral-root tips.
    """
    for u, v in G.edges():
        if "weight" not in G[u][v]:
            G[u][v]["weight"] = pareto_functions.point_dist(
                G.nodes[u]["pos"], G.nodes[v]["pos"]
            )

    distance_to_base = nx.single_source_dijkstra_path_length(
        G, 0, weight="weight"
    )
    tips = [
        node
        for node in pareto_functions.get_critical_nodes(G)
        if node != 0
    ]
    if not include_primary:
        tips = [
            node
            for node in tips
            if G.nodes[node].get("LR_index") is not None
        ]
    return {tip: distance_to_base[tip] for tip in tips}


def travel_distance_stats(G, include_primary=True):
    """Summarize the per-tip travel-distance distribution of one graph."""
    all_tips = [
        node
        for node in pareto_functions.get_critical_nodes(G)
        if node != 0
    ]
    distances = np.fromiter(
        tip_travel_distances(G, include_primary=include_primary).values(),
        dtype=float,
    )
    if distances.size == 0:
        raise ValueError("Graph has no selected root tips.")

    mean = float(np.mean(distances))
    median = float(np.median(distances))
    return {
        "n_all_tips": int(len(all_tips)),
        "n_tips": int(distances.size),
        "sum": float(np.sum(distances)),
        "mean": mean,
        "median": median,
        "std": float(np.std(distances, ddof=1))
        if distances.size > 1
        else 0.0,
        "q25": float(np.percentile(distances, 25)),
        "q75": float(np.percentile(distances, 75)),
        "min": float(np.min(distances)),
        "max": float(np.max(distances)),
        "mean_minus_median": mean - median,
        "relative_gap": (mean - median) / mean if mean else 0.0,
    }


def short_label(path):
    """Return a compact, unique label for a plant JSON filename."""
    stem = Path(path).stem
    match = re.search(r"_(\d{3})_plant([A-Za-z])_day(\d+)", stem)
    if match:
        return f"{match.group(1)}{match.group(2).upper()}"
    return stem


def collect_travel_distance_stats(
    json_dir, include_primary=True, min_all_tips=None
):
    """Compute travel-distance statistics for every JSON graph in a folder.

    ``min_all_tips`` filters plants using their full tip count before any
    primary-root exclusion, so the same set of plants can be selected for
    both the all-tip and lateral-tip analyses.
    """
    rows = []
    for path in sorted(Path(json_dir).glob("*.json")):
        row = {"file": path.name, "label": short_label(path)}
        row.update(
            travel_distance_stats(load_graph(path), include_primary=include_primary)
        )
        if min_all_tips is not None and row["n_all_tips"] < min_all_tips:
            continue
        rows.append(row)
    return rows


def plot_median_vs_mean_travel(rows, dest=None, tip_noun="tip"):
    """Scatter mean against median per-tip travel distance for many plants."""
    if not rows:
        raise ValueError("No plants to plot.")

    mean = np.array([row["mean"] for row in rows])
    median = np.array([row["median"] for row in rows])
    n_tips = np.array([row["n_tips"] for row in rows])

    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    lo = min(mean.min(), median.min())
    hi = max(mean.max(), median.max())
    pad = 0.06 * (hi - lo) if hi > lo else 1.0
    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        color="0.65",
        linestyle="--",
        linewidth=1.2,
        label="mean = median",
        zorder=1,
    )

    scatter = ax.scatter(
        mean,
        median,
        c=n_tips,
        cmap="viridis",
        s=90,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    for row in rows:
        ax.annotate(
            row["label"],
            (row["mean"], row["median"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
            color="0.25",
        )

    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label(f"Number of {tip_noun}s")

    correlation = np.corrcoef(mean, median)[0, 1]
    mean_abs_gap = np.mean(np.abs(mean - median) / mean)
    ax.text(
        0.03,
        0.97,
        f"Pearson r = {correlation:.4f}\n"
        f"mean |gap| / mean = {mean_abs_gap:.1%}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Mean travel distance per {tip_noun} (graph units)")
    ax.set_ylabel(f"Median travel distance per {tip_noun} (graph units)")
    ax.set_title(
        f"Median vs mean {tip_noun} travel distance "
        f"({len(rows)} plants)"
    )
    ax.grid(True, color="0.9", linewidth=0.7)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()

    if dest is not None:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {dest}")

    return fig


def longest_tip_path(G):
    """Return the longest base-to-tip path length of an RSA."""
    distances = tip_travel_distances(G, include_primary=True)
    if not distances:
        raise ValueError("Graph has no root tips.")
    return float(max(distances.values()))


def normalized_costs(G, critical_nodes=None, normalizer=None):
    """Return total length and average travel distance normalized by M.

    M is the longest base-to-tip path for the plant's actual RSA. The same M
    is used for the actual tree and for every generated tree belonging to that
    plant, so the Pareto geometry is only rescaled, not reweighted.
    """
    if critical_nodes is None:
        critical_nodes = pareto_functions.get_critical_nodes(G)

    total_length, average_travel = pareto_functions.graph_costs(
        G, critical_nodes=critical_nodes
    )
    if normalizer is None:
        normalizer = longest_tip_path(G)
    return (
        float(total_length / normalizer),
        float(average_travel / normalizer),
        normalizer,
    )


def pareto_front_normalized(G, per_tree=False):
    """Build the normalized front from the average-travel generated trees.

    By default, the normalized metrics are ``L/M`` and ``D_avg/M``, where M is
    the longest base-to-tip path of the plant's actual straightened RSA. The
    same M is applied to the actual tree and to every generated front tree.
    With ``per_tree=True``, each tree is instead normalized by its own M.
    """
    for u, v in G.edges():
        if "weight" not in G[u][v]:
            G[u][v]["weight"] = pareto_functions.point_dist(
                G.nodes[u]["pos"], G.nodes[v]["pos"]
            )

    critical_nodes = pareto_functions.get_critical_nodes(G)
    straight = pareto_functions.straighten_tree(G)
    normalizer = None if per_tree else longest_tip_path(straight)
    actual = normalized_costs(
        straight, critical_nodes=critical_nodes, normalizer=normalizer
    )[:2]

    front = {}
    for alpha in pareto_functions.DEFAULT_ALPHAS:
        tree = pareto_functions.pareto_steiner_fast(G, float(alpha))
        if tree is None:
            continue
        normalized_length, normalized_travel, _ = normalized_costs(
            tree,
            critical_nodes=critical_nodes,
            normalizer=normalizer,
        )
        front[alpha] = [normalized_length, normalized_travel]

    return pareto_functions.clean_pareto_front(front), actual


def random_steiner_wrapper_normalized(
    G, n, critical_nodes=None, normalizer=None, per_tree=False
):
    """Random analytical baseline expressed in normalized metrics."""
    if critical_nodes is None:
        critical_nodes = pareto_functions.get_critical_nodes(G)
    if not per_tree and normalizer is None:
        normalizer = longest_tip_path(
            pareto_functions.straighten_tree(G)
        )
    _, trees = pareto_functions.random_steiner_wrapper_analytical(G, n)
    costs = [
        normalized_costs(
            tree,
            critical_nodes=critical_nodes,
            normalizer=normalizer,
        )[:2]
        for tree in trees
    ]
    return costs, trees


def collect_normalized_scaling_comparison(
    json_dir,
    min_all_tips=MIN_WELL_DEVELOPED_TIPS,
    n_random=0,
    per_tree=False,
):
    """Compare average-travel and normalized scaling distances per plant."""
    rows = []
    for path in sorted(Path(json_dir).glob("*.json")):
        G = load_graph(path)
        critical_nodes = pareto_functions.get_critical_nodes(G)
        n_tips = sum(1 for node in critical_nodes if node != 0)
        if n_tips < min_all_tips:
            continue

        front_average, actual_average = pareto_functions.pareto_front(G)
        _, epsilon_average = quantify.distance_from_front(
            front_average, actual_average
        )

        normalizer = None
        if not per_tree:
            normalizer = longest_tip_path(
                pareto_functions.straighten_tree(G)
            )
        front_normalized, actual_normalized = pareto_front_normalized(
            G, per_tree=per_tree
        )
        _, epsilon_normalized = quantify.distance_from_front(
            front_normalized, actual_normalized
        )

        row = {
            "file": path.name,
            "label": short_label(path),
            "n_tips": n_tips,
            "epsilon_average": float(epsilon_average),
            "epsilon_normalized": float(epsilon_normalized),
        }

        if n_random > 0:
            random_average, random_trees = (
                pareto_functions.random_steiner_wrapper_analytical(G, n_random)
            )
            if random_average:
                mean_average = (
                    float(np.mean([x[0] for x in random_average])),
                    float(np.mean([x[1] for x in random_average])),
                )
                _, row["epsilon_random_average"] = quantify.distance_from_front(
                    front_average, mean_average
                )

                random_normalized = [
                    normalized_costs(
                        tree,
                        critical_nodes=critical_nodes,
                        normalizer=normalizer,
                    )[:2]
                    for tree in random_trees
                ]
                mean_normalized = (
                    float(np.mean([x[0] for x in random_normalized])),
                    float(np.mean([x[1] for x in random_normalized])),
                )
                _, row["epsilon_random_normalized"] = (
                    quantify.distance_from_front(
                        front_normalized, mean_normalized
                    )
                )

        rows.append(row)
    return rows


def print_normalized_scaling_comparison(rows, per_tree=False):
    """Print average-versus-normalized scaling-distance statistics."""
    if not rows:
        raise ValueError("No plants to compare.")

    scope = "per generated tree" if per_tree else "plant actual RSA"
    print(f"Normalization scope: {scope} longest path")

    average = np.array([row["epsilon_average"] for row in rows])
    normalized = np.array([row["epsilon_normalized"] for row in rows])
    has_random = all(
        "epsilon_random_average" in row
        and "epsilon_random_normalized" in row
        for row in rows
    )

    header = (
        f"{'plant':>8} {'n':>5} {'average':>12} {'normalized':>12} "
        f"{'difference':>12} {'relative':>10}"
    )
    if has_random:
        header += (
            f" {'rand. avg.':>12} {'rand. norm.':>12} "
            f"{'rand. diff.':>12}"
        )
    print(header)

    for row in rows:
        difference = row["epsilon_normalized"] - row["epsilon_average"]
        relative = difference / row["epsilon_average"]
        line = (
            f"{row['label']:>8} {row['n_tips']:>5d} "
            f"{row['epsilon_average']:>12.6f} "
            f"{row['epsilon_normalized']:>12.6f} "
            f"{difference:>12.6f} {relative:>9.4%}"
        )
        if has_random:
            random_difference = (
                row["epsilon_random_normalized"]
                - row["epsilon_random_average"]
            )
            line += (
                f" {row['epsilon_random_average']:>12.6f} "
                f"{row['epsilon_random_normalized']:>12.6f} "
                f"{random_difference:>12.6f}"
            )
        print(line)

    print()
    print(f"Plants: {len(rows)}")
    print(f"Pearson correlation: {np.corrcoef(average, normalized)[0, 1]:.6f}")
    print(
        "Spearman correlation: "
        f"{spearmanr(average, normalized).statistic:.6f}"
    )
    print(
        "Mean absolute difference: "
        f"{np.mean(np.abs(normalized - average)):.6f}"
    )
    print(
        "Maximum absolute difference: "
        f"{np.max(np.abs(normalized - average)):.6f}"
    )
    print(
        "Mean absolute relative difference: "
        f"{np.mean(np.abs(normalized - average) / average):.4%}"
    )

    rank_average = np.argsort(np.argsort(average))
    rank_normalized = np.argsort(np.argsort(normalized))
    rank_shift = np.abs(rank_average - rank_normalized)
    print(f"Maximum rank shift: {int(rank_shift.max())}/{len(rows) - 1}")

    if has_random:
        random_average = np.array(
            [row["epsilon_random_average"] for row in rows]
        )
        random_normalized = np.array(
            [row["epsilon_random_normalized"] for row in rows]
        )
        print()
        print("Random-baseline scaling distances")
        print(
            "Pearson correlation: "
            f"{np.corrcoef(random_average, random_normalized)[0, 1]:.6f}"
        )
        print(
            "Mean absolute difference: "
            f"{np.mean(np.abs(random_normalized - random_average)):.6f}"
        )
        print(
            "Maximum absolute difference: "
            f"{np.max(np.abs(random_normalized - random_average)):.6f}"
        )
        print(
            "Mean absolute relative difference: "
            f"{np.mean(np.abs(random_normalized - random_average) / random_average):.4%}"
        )


def plot_normalized_scaling_comparison(rows, dest=None, per_tree=False):
    """Scatter average against normalized scaling distances."""
    if not rows:
        raise ValueError("No plants to plot.")

    average = np.array([row["epsilon_average"] for row in rows])
    normalized = np.array([row["epsilon_normalized"] for row in rows])
    n_tips = np.array([row["n_tips"] for row in rows])

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    lo = min(average.min(), normalized.min())
    hi = max(average.max(), normalized.max())
    pad = 0.06 * (hi - lo) if hi > lo else 1.0

    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        color="0.65",
        linestyle="--",
        linewidth=1.2,
        label="average = normalized",
        zorder=1,
    )

    scatter = ax.scatter(
        average,
        normalized,
        c=n_tips,
        cmap="viridis",
        s=90,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    for row in rows:
        ax.annotate(
            row["label"],
            (row["epsilon_average"], row["epsilon_normalized"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
            color="0.25",
        )

    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Number of tips")

    correlation = np.corrcoef(average, normalized)[0, 1]
    mean_gap = np.mean(np.abs(normalized - average) / average)
    ax.text(
        0.03,
        0.97,
        f"Pearson r = {correlation:.6f}\n"
        f"mean |gap| / value = {mean_gap:.3%}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    scope = "per tree" if per_tree else "plant"
    ax.set_xlabel("Scaling distance, average travel")
    ax.set_ylabel(f"Scaling distance, normalized metrics ({scope} M)")
    ax.set_title(
        "Scaling distance with average vs normalized metrics "
        f"({scope} normalization, {len(rows)} plants)"
    )
    ax.grid(True, color="0.9", linewidth=0.7)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()

    if dest is not None:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {dest}")

    return fig


def print_travel_comparison(rows, tip_noun="tip"):
    """Print the per-plant travel-distance table and comparison statistics."""
    mean = np.array([row["mean"] for row in rows])
    median = np.array([row["median"] for row in rows])

    print(f"Tip set: {tip_noun}s")
    print(
        f"{'plant':>8} {'n':>5} {'mean':>9} {'median':>9} "
        f"{'difference':>11} {'relative':>9}"
    )
    for row in rows:
        print(
            f"{row['label']:>8} {row['n_tips']:>5d} "
            f"{row['mean']:>9.3f} {row['median']:>9.3f} "
            f"{row['mean_minus_median']:>11.3f} "
            f"{row['relative_gap']:>8.1%}"
        )

    corr = np.corrcoef(mean, median)[0, 1]
    print()
    print(f"Plants: {len(rows)}")
    print(f"Pearson correlation (mean vs median): {corr:.4f}")
    print(
        "Across-plant CV: "
        f"mean = {np.std(mean, ddof=1) / np.mean(mean):.3f}, "
        f"median = {np.std(median, ddof=1) / np.mean(median):.3f}"
    )
    print(
        "Median is below mean for "
        f"{int(np.sum(median < mean))}/{len(rows)} plants "
        "(right-skewed tip-distance distributions)."
    )


def main():
    """Run one of the exploration entry points."""
    parser = argparse.ArgumentParser(
        description="Ariadne 0.3 scientific exploration sandbox."
    )
    parser.add_argument(
        "graph",
        nargs="?",
        default=str(DEFAULT_GRAPH),
        help="Path to an Ariadne JSON graph (default: bundled test graph).",
    )
    parser.add_argument(
        "--travel-scatter",
        action="store_true",
        help="Compare median and mean per-tip travel distance over jsonArchis.",
    )
    parser.add_argument(
        "--json-dir",
        default=str(JSON_ARCHIS),
        help="Folder of JSON graphs used by --travel-scatter.",
    )
    parser.add_argument(
        "--exclude-primary",
        action="store_true",
        help="Exclude the primary-root tip from travel-distance statistics.",
    )
    parser.add_argument(
        "--well-developed-only",
        action="store_true",
        help=(
            "Keep only plants with at least --min-tips total tips "
            f"(default {MIN_WELL_DEVELOPED_TIPS})."
        ),
    )
    parser.add_argument(
        "--min-tips",
        type=int,
        default=MIN_WELL_DEVELOPED_TIPS,
        help="Tip-count threshold for --well-developed-only.",
    )
    parser.add_argument(
        "--normalized-scaling",
        action="store_true",
        help=(
            "Compare scaling distances with average-travel and normalized "
            "metrics over jsonArchis."
        ),
    )
    parser.add_argument(
        "--n-random",
        type=int,
        default=0,
        help="Number of random trees per plant for the scaling comparison.",
    )
    parser.add_argument(
        "--per-tree-normalization",
        action="store_true",
        help=(
            "Normalize every generated tree by its own longest path instead "
            "of by the plant's actual longest path."
        ),
    )
    parser.add_argument(
        "--dest",
        default=None,
        help="Output path for the scatterplot.",
    )
    args = parser.parse_args()

    if args.normalized_scaling:
        rows = collect_normalized_scaling_comparison(
            args.json_dir,
            min_all_tips=args.min_tips,
            n_random=args.n_random,
            per_tree=args.per_tree_normalization,
        )
        print_normalized_scaling_comparison(
            rows, per_tree=args.per_tree_normalization
        )
        if args.dest is not None:
            dest = args.dest
        elif args.per_tree_normalization:
            dest = "output/scaling_average_vs_normalized_per_tree.png"
        else:
            dest = "output/scaling_average_vs_normalized_plant.png"
        plot_normalized_scaling_comparison(
            rows,
            dest=dest,
            per_tree=args.per_tree_normalization,
        )
        return

    if args.travel_scatter:
        include_primary = not args.exclude_primary
        min_all_tips = args.min_tips if args.well_developed_only else None
        rows = collect_travel_distance_stats(
            args.json_dir,
            include_primary=include_primary,
            min_all_tips=min_all_tips,
        )
        tip_noun = "lateral tip" if args.exclude_primary else "tip"

        dest = args.dest
        if dest is None:
            stem = "output/travel_median_vs_mean"
            if args.exclude_primary:
                stem += "_lateral"
            if args.well_developed_only:
                stem += "_well_developed"
            dest = stem + ".png"

        print_travel_comparison(rows, tip_noun=tip_noun)
        plot_median_vs_mean_travel(rows, dest=dest, tip_noun=tip_noun)
        return

    G = load_graph(args.graph)
    summary = graph_summary(G)
    print(f"Graph: {args.graph}")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
