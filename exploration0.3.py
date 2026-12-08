"""Exploration sandbox for Ariadne 0.3 scientific work.

This is the single scratchpad for new scientific code. Experimental
algorithms, benchmarks, and figures live here first; nothing is promoted to
``src/ariadne_roots`` until the approach has been reviewed and validated.

Ground rules
------------
- Headless: no GUI imports.
- The 15 well-developed ``jsonArchis`` graphs are loaded into the module-level
  list ``graphs`` at import time for interactive use.
- The current implementation is the reference baseline.
- Seed stochastic experiments explicitly so runs can be reproduced.
- Keep new code easy to lift into the package later.

Typical IPython use: execute the module code above the ``main()`` entry point,
then run e.g.::

    G = graphs[0]
    alpha_scaling_sampling(G, n_samples=3000, region_factor=1.0)

Typical command-line use::

    python exploration0.3.py
    python exploration0.3.py path/to/graph.json
"""


import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import spearmanr

from ariadne_roots import pareto_functions, quantify, quantify_cos, visual_js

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


def graph_label(G):
    """Return the short label attached when the graph was loaded."""
    return G.graph.get("label") or G.graph.get("filename") or "graph"


def load_all_graphs(
    json_dir=JSON_ARCHIS,
    min_all_tips=MIN_WELL_DEVELOPED_TIPS,
):
    """Load all well-developed graphs from jsonArchis as a list."""
    graphs = []
    for path in sorted(Path(json_dir).glob("*.json")):
        G = load_graph(path)
        n_tips = len(pareto_functions.get_critical_nodes(G)) - 1
        if n_tips < min_all_tips:
            continue
        G.graph["source_path"] = str(path)
        G.graph["filename"] = path.stem
        G.graph["label"] = short_label(path)
        graphs.append(G)
    return graphs


graphs = load_all_graphs()


def collect_travel_distance_stats(
    graph_list, include_primary=True, min_all_tips=None
):
    """Compute travel-distance statistics for a list of graphs.

    ``min_all_tips`` filters plants using their full tip count before any
    primary-root exclusion, so the same set of plants can be selected for
    both the all-tip and lateral-tip analyses.
    """
    rows = []
    for G in graph_list:
        row = {
            "file": G.graph.get("filename", graph_label(G)),
            "label": graph_label(G),
        }
        row.update(
            travel_distance_stats(G, include_primary=include_primary)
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
    graph_list,
    min_all_tips=MIN_WELL_DEVELOPED_TIPS,
    n_random=0,
    per_tree=False,
):
    """Compare average-travel and normalized scaling distances per plant."""
    rows = []
    for G in graph_list:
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
            "file": G.graph.get("filename", graph_label(G)),
            "label": graph_label(G),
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


def make_length_normalization_example_graphs():
    """Return two four-tip binary RSAs that invert under length normalization."""
    A = nx.Graph()
    positions_A = {
        0: (0, 0),
        1: (0, 10),
        2: (0, 20),
        3: (10, 10),
        4: (0, 21),
        5: (1, 20),
        6: (11, 10),
        7: (10, 11),
    }
    edges_A = [(0, 1), (1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)]
    for node, position in positions_A.items():
        A.add_node(node, pos=position)
    A.add_edges_from(edges_A)
    for u, v in A.edges():
        A[u][v]["weight"] = pareto_functions.point_dist(
            A.nodes[u]["pos"], A.nodes[v]["pos"]
        )

    B = nx.Graph()
    positions_B = {
        0: (0, 0),
        1: (0, 1),
        2: (0, 2),
        3: (1, 1),
        4: (0, 3),
        5: (1, 2),
        6: (2, 1),
        7: (1, 0),
    }
    edges_B = [(0, 1), (1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)]
    for node, position in positions_B.items():
        B.add_node(node, pos=position)
    B.add_edges_from(edges_B)
    for u, v in B.edges():
        B[u][v]["weight"] = pareto_functions.point_dist(
            B.nodes[u]["pos"], B.nodes[v]["pos"]
        )

    return {"A": A, "B": B}


def example_length_normalization_inversion(dest=None):
    """Show two four-tip RSAs where L_A > L_B but L_A/M_A < L_B/M_B."""
    graphs = make_length_normalization_example_graphs()
    rows = []
    for name, graph in graphs.items():
        total_length, average_travel = pareto_functions.graph_costs(
            graph, critical_nodes=pareto_functions.get_critical_nodes(graph)
        )
        longest_path = longest_tip_path(graph)
        rows.append(
            {
                "name": name,
                "graph": graph,
                "length": float(total_length),
                "average_travel": float(average_travel),
                "longest_path": float(longest_path),
                "normalized_length": float(total_length / longest_path),
                "normalized_travel": float(average_travel / longest_path),
            }
        )

    print(
        f"{'RSA':>3} {'tips':>5} {'L':>8} {'D_avg':>8} "
        f"{'M':>8} {'L/M':>8} {'D_avg/M':>9}"
    )
    for row in rows:
        n_tips = len(pareto_functions.get_critical_nodes(row["graph"])) - 1
        print(
            f"{row['name']:>3} {n_tips:>5d} {row['length']:>8.3f} "
            f"{row['average_travel']:>8.3f} {row['longest_path']:>8.3f} "
            f"{row['normalized_length']:>8.3f} "
            f"{row['normalized_travel']:>9.3f}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, row in zip(axes, rows):
        graph = row["graph"]
        positions = {
            node: tuple(data["pos"]) for node, data in graph.nodes(data=True)
        }
        nx.draw_networkx_edges(
            graph, positions, ax=ax, edge_color="#3D2B1F", width=1.5
        )
        nx.draw_networkx_nodes(
            graph,
            positions,
            ax=ax,
            node_size=40,
            node_color="#2E8B57",
            edgecolors="black",
            linewidths=0.5,
        )
        nx.draw_networkx_labels(
            graph, positions, ax=ax, font_size=8, font_color="white"
        )
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
        ax.set_title(
            f"RSA {row['name']}: L={row['length']:.1f}, "
            f"M={row['longest_path']:.1f}, "
            f"L/M={row['normalized_length']:.3f}"
        )

    fig.suptitle(
        "Total length vs longest-path-normalized length for two 4-tip RSAs"
    )
    fig.tight_layout()

    if dest is not None:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {dest}")

    return rows


def normalized_objective_space_data(G, n_random=200):
    """Return a plant's front and random cloud normalized by its actual M."""
    critical_nodes = pareto_functions.get_critical_nodes(G)
    straight = pareto_functions.straighten_tree(G)
    normalizer = longest_tip_path(straight)
    actual_payload = quantify._tree_hover_payload(straight, None, None)

    front_payload_map = {}
    front_raw, actual_raw = pareto_functions.pareto_front(
        G, tree_payloads=front_payload_map
    )

    front_items = sorted(front_raw.items(), key=lambda item: item[1][0])
    front_points = []
    front_payloads = []
    front_alphas = []
    for alpha, (total_length, average_travel) in front_items:
        front_points.append(
            (total_length / normalizer, average_travel / normalizer)
        )
        front_alphas.append(float(alpha))
        payload = front_payload_map.get(alpha)
        if payload is not None:
            payload["a"] = float(alpha)
        front_payloads.append(payload)

    random_costs, random_trees = (
        pareto_functions.random_steiner_wrapper_analytical(G, n_random)
    )
    random_points = []
    random_payloads = []
    for (total_length, average_travel), tree in zip(
        random_costs, random_trees
    ):
        random_points.append(
            (total_length / normalizer, average_travel / normalizer)
        )
        payload = quantify._tree_hover_payload(tree, None, 0)
        random_payloads.append(payload)

    return {
        "normalizer": float(normalizer),
        "front": front_points,
        "front_alphas": front_alphas,
        "front_payloads": front_payloads,
        "random": random_points,
        "random_payloads": random_payloads,
        "actual": (
            actual_raw[0] / normalizer,
            actual_raw[1] / normalizer,
        ),
        "actual_payload": actual_payload,
    }


def collect_normalized_objective_spaces(
    graph_list, min_all_tips=MIN_WELL_DEVELOPED_TIPS, n_random=200
):
    """Collect normalized objective spaces for a list of graphs."""
    rows = []
    for G in graph_list:
        n_tips = len(pareto_functions.get_critical_nodes(G)) - 1
        if n_tips < min_all_tips:
            continue

        data = normalized_objective_space_data(G, n_random=n_random)
        data["label"] = graph_label(G)
        data["n_tips"] = n_tips
        rows.append(data)
    return rows


def plot_normalized_objective_spaces_html(rows, dest):
    """Write an interactive normalized objective-space plot for many plants."""
    import plotly.colors as plotly_colors
    import plotly.graph_objects as go

    if not rows:
        raise ValueError("No plants to plot.")

    colors = plotly_colors.qualitative.Dark24
    fig = go.Figure()

    all_front_x = []
    all_front_y = []
    all_front_colors = []
    all_front_customdata = []
    all_front_payloads = []

    all_random_x = []
    all_random_y = []
    all_random_colors = []
    all_random_customdata = []
    all_random_payloads = []

    actual_x = []
    actual_y = []
    actual_labels = []
    actual_colors = []
    actual_payloads = []

    for index, row in enumerate(rows):
        color = colors[index % len(colors)]
        front_x = [point[0] for point in row["front"]]
        front_y = [point[1] for point in row["front"]]

        fig.add_trace(
            go.Scatter(
                x=front_x,
                y=front_y,
                mode="lines",
                name=row["label"],
                line=dict(color=color, width=1.5),
                legendgroup=row["label"],
                hoverinfo="skip",
            )
        )

        all_front_x.extend(front_x)
        all_front_y.extend(front_y)
        all_front_colors.extend([color] * len(front_x))
        all_front_customdata.extend(
            [[row["label"], alpha] for alpha in row["front_alphas"]]
        )
        all_front_payloads.extend(row["front_payloads"])

        random_x = [point[0] for point in row["random"]]
        random_y = [point[1] for point in row["random"]]
        all_random_x.extend(random_x)
        all_random_y.extend(random_y)
        all_random_colors.extend([color] * len(random_x))
        all_random_customdata.extend([row["label"]] * len(random_x))
        all_random_payloads.extend(row["random_payloads"])

        actual_x.append(row["actual"][0])
        actual_y.append(row["actual"][1])
        actual_labels.append(row["label"])
        actual_colors.append(color)
        actual_payloads.append(row["actual_payload"])

    fig.add_trace(
        go.Scatter(
            x=all_random_x,
            y=all_random_y,
            mode="markers",
            name="Random trees",
            marker=dict(
                color=all_random_colors,
                size=3.5,
                opacity=0.55,
            ),
            customdata=all_random_customdata,
            hovertemplate=(
                "%{customdata}<br>"
                "L/M: %{x:.3f}<br>"
                "D_avg/M: %{y:.3f}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=all_front_x,
            y=all_front_y,
            mode="markers",
            name="Pareto front",
            marker=dict(
                color=all_front_colors,
                size=5,
                line=dict(color="black", width=0.4),
            ),
            customdata=all_front_customdata,
            hovertemplate=(
                "%{customdata[0]}<br>"
                "L/M: %{x:.3f}<br>"
                "D_avg/M: %{y:.3f}<br>"
                "alpha: %{customdata[1]:.3f}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=actual_x,
            y=actual_y,
            mode="markers",
            name="Actual (normalized)",
            marker=dict(
                symbol="star",
                size=11,
                color=actual_colors,
                line=dict(color="black", width=0.5),
            ),
            customdata=actual_labels,
            hovertemplate=(
                "%{customdata}<br>"
                "L/M: %{x:.3f}<br>"
                "D_avg/M: %{y:.3f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template="plotly_white",
        title=(
            "Longest-path-normalized objective space "
            f"({len(rows)} plants, "
            f"{sum(len(row['random']) for row in rows)} random RSAs)"
        ),
        xaxis_title="Total length / actual longest path",
        yaxis_title="Average travel distance / actual longest path",
        hovermode="closest",
        dragmode="zoom",
        legend=dict(itemsizing="constant"),
        margin=dict(l=70, r=30, t=70, b=60),
        autosize=True,
    )

    post_script = visual_js.tree_hover_script(
        all_random_payloads,
        None,
        trees_trace_name="Random trees",
        actual_trace_name="Actual (normalized)",
        trees_title_prefix="Random RSA",
        actual_title="Actual RSA",
        front_trees=all_front_payloads,
        front_trace_name="Pareto front",
        front_title_prefix="Front RSA",
        actual_trees=actual_payloads,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
        post_script=post_script,
    )
    print(f"Saved normalized objective-space plot: {destination}")
    return fig


def alphas_with_extra_low_values():
    """Return the mainstream front alpha grid, including the small-alpha samples."""
    return [
        float(alpha) for alpha in pareto_functions.DEFAULT_FRONT_ALPHAS
    ]


def pareto_front_trees_with_extra_low_alphas(G):
    """Pareto front with extra low alphas, keeping each front RSA.

    Returns a dict keyed by alpha. Each value is a dict with ``tree`` (the
    NetworkX RSA) and ``costs`` (total length, average travel distance).
    """
    for u, v in G.edges():
        if "weight" not in G[u][v]:
            G[u][v]["weight"] = pareto_functions.point_dist(
                G.nodes[u]["pos"], G.nodes[v]["pos"]
            )

    critical_nodes = pareto_functions.get_critical_nodes(G)
    records = {}
    for alpha in alphas_with_extra_low_values():
        tree = pareto_functions.pareto_steiner_fast(G, float(alpha))
        if tree is None:
            continue
        costs = list(
            pareto_functions.graph_costs(
                tree, critical_nodes=critical_nodes
            )
        )
        records[float(alpha)] = {"tree": tree, "costs": costs}

    cost_front = {
        alpha: record["costs"] for alpha, record in records.items()
    }
    cleaned = pareto_functions.clean_pareto_front(cost_front)
    return {alpha: records[alpha] for alpha in cleaned}


def pareto_front_with_extra_low_alphas(G):
    """Pareto front with additional alpha values between 0.001 and 0.010."""
    front_trees = pareto_front_trees_with_extra_low_alphas(G)
    front = {
        alpha: record["costs"] for alpha, record in front_trees.items()
    }

    critical_nodes = pareto_functions.get_critical_nodes(G)
    straight = pareto_functions.straighten_tree(G)
    actual = pareto_functions.graph_costs(
        straight, critical_nodes=critical_nodes
    )
    return front, actual


def alpha_scaling_sampling(G, n_samples=3000, region_factor=1.0):
    """Compute alpha, scaling distance, and region sampling for one graph."""
    n_tips = len(pareto_functions.get_critical_nodes(G)) - 1

    front, actual = pareto_front_with_extra_low_alphas(G)
    alpha_global, scaling_distance = quantify.distance_from_front(
        front, actual
    )
    sampling = quantify.estimate_rounds_for_region(
        G,
        n_samples=n_samples,
        region_factor=region_factor,
        plot=False,
        show=False,
        verbose=False,
        front=front,
        actual=actual,
    )

    return {
        "label": graph_label(G),
        "file": G.graph.get("filename", graph_label(G)),
        "n_tips": n_tips,
        "alpha_global": float(alpha_global),
        "scaling_distance": float(scaling_distance),
        "local_mean_alpha": sampling.get("mean_alpha"),
        "local_alpha_ci_low": sampling.get("alpha_ci_low"),
        "local_alpha_ci_high": sampling.get("alpha_ci_high"),
        "mean_rounds_normalized": sampling.get("mean_rounds_normalized"),
        "rounds_ci_low_normalized": sampling.get("ci_low_normalized"),
        "rounds_ci_high_normalized": sampling.get("ci_high_normalized"),
        "n_inside": sampling.get("n_inside"),
        "n_eff": sampling.get("n_eff"),
    }


def collect_alpha_scaling_sampling(
    graph_list,
    n_samples=3000,
    region_factor=1.0,
    min_all_tips=MIN_WELL_DEVELOPED_TIPS,
):
    """Collect alpha/scaling/sampling for a list of graphs."""
    rows = []
    for G in graph_list:
        n_tips = len(pareto_functions.get_critical_nodes(G)) - 1
        if n_tips < min_all_tips:
            continue

        row = alpha_scaling_sampling(
            G,
            n_samples=n_samples,
            region_factor=region_factor,
        )
        rows.append(row)
        print(
            f"{row['label']}: alpha={row['alpha_global']:.4f}, "
            f"scaling={row['scaling_distance']:.4f}, "
            f"local alpha={row['local_mean_alpha']}, "
            f"inside={row['n_inside']}",
            flush=True,
        )

    rows.sort(key=lambda row: row["label"])
    return rows


def write_alpha_scaling_sampling_csv(rows, dest):
    """Write the per-plant alpha/scaling/sampling table to CSV."""
    if not rows:
        raise ValueError("No rows to write.")
    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved table: {destination}")


def _plot_alpha_scaling_sampling_boxplots_from_rows(
    rows, dest=None, n_samples=3000, region_factor=1.0
):
    """Boxplots from an already computed rows table."""
    if not rows:
        raise ValueError("No rows to plot.")

    labels = [row["label"] for row in rows]
    global_alpha = np.array([row["alpha_global"] for row in rows], dtype=float)
    local_alpha = np.array(
        [
            row["local_mean_alpha"]
            if row["local_mean_alpha"] is not None
            else np.nan
            for row in rows
        ],
        dtype=float,
    )
    scaling = np.array([row["scaling_distance"] for row in rows], dtype=float)
    rounds = np.array(
        [
            row["mean_rounds_normalized"]
            if row["mean_rounds_normalized"] is not None
            else np.nan
            for row in rows
        ],
        dtype=float,
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    # Alpha comparison with paired lines between the two estimates.
    ax = axes[0]
    ax.boxplot(
        [global_alpha, local_alpha],
        tick_labels=["global alpha", "local mean alpha"],
        widths=0.45,
        showfliers=False,
    )
    for index, (global_value, local_value) in enumerate(
        zip(global_alpha, local_alpha)
    ):
        offset = (index - len(rows) / 2) * 0.004
        ax.plot(
            [1 + offset, 2 + offset],
            [global_value, local_value],
            color="0.65",
            linewidth=0.8,
            alpha=0.7,
            zorder=1,
        )
        ax.scatter(
            [1 + offset, 2 + offset],
            [global_value, local_value],
            s=14,
            color="black",
            alpha=0.75,
            zorder=2,
        )
    ax.set_ylabel("alpha")
    ax.set_title("Global alpha vs region-sampled alpha")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, axis="y", color="0.9")

    # Scaling distance distribution.
    ax = axes[1]
    ax.boxplot(
        [scaling],
        tick_labels=["scaling distance"],
        widths=0.4,
        showfliers=True,
    )
    offsets = np.linspace(-0.08, 0.08, len(rows))
    ax.scatter(
        1 + offsets,
        scaling,
        s=18,
        color="black",
        alpha=0.75,
        zorder=2,
    )
    ax.set_ylabel("scaling distance to front")
    ax.set_title("Scaling distance to the 2D front")
    ax.grid(True, axis="y", color="0.9")

    # Sampling optimization level.
    ax = axes[2]
    ax.boxplot(
        [rounds],
        tick_labels=["mean rounds / max"],
        widths=0.4,
        showfliers=True,
    )
    ax.scatter(
        1 + offsets,
        rounds,
        s=18,
        color="black",
        alpha=0.75,
        zorder=2,
    )
    ax.set_ylabel("normalized optimization level")
    ax.set_title("Region-sampling optimization level")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, axis="y", color="0.9")

    fig.suptitle(
        "Alpha, scaling distance, and region sampling "
        f"({len(rows)} plants, {n_samples} samples, "
        f"region factor {region_factor:g})"
    )
    fig.tight_layout()

    if dest is not None:
        destination = Path(dest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {destination}")
    return fig


def _plot_individual_alpha_boxplots_from_rows(
    rows, dest_dir="output", n_samples=3000, region_factor=1.0
):
    """Save separate alpha boxplots from an already computed rows table."""
    if not rows:
        raise ValueError("No rows to plot.")

    destination = Path(dest_dir)
    destination.mkdir(parents=True, exist_ok=True)

    global_alpha = np.array([row["alpha_global"] for row in rows], dtype=float)
    local_alpha = np.array(
        [
            row["local_mean_alpha"]
            for row in rows
            if row["local_mean_alpha"] is not None
        ],
        dtype=float,
    )

    def draw_boxplot(values, title, ylabel, path):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.boxplot(
            [values],
            tick_labels=[title],
            widths=0.35,
            showfliers=True,
        )
        offsets = np.linspace(-0.08, 0.08, len(values))
        ax.scatter(
            1 + offsets,
            values,
            s=24,
            color="black",
            alpha=0.8,
            zorder=2,
        )
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"{title} ({len(values)} plants, {n_samples} samples, "
            f"region factor {region_factor:g})"
        )
        ax.grid(True, axis="y", color="0.9")
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figure: {path}")

    draw_boxplot(
        global_alpha,
        "Global alpha",
        "alpha",
        destination / "global_alpha_boxplot.png",
    )
    if local_alpha.size:
        draw_boxplot(
            local_alpha,
            "Local mean alpha",
            "local mean alpha",
            destination / "local_mean_alpha_boxplot.png",
        )
    else:
        print("No local alpha values available for a boxplot.")


def plot_alpha_scaling_sampling_boxplots(
    graph_list,
    dest=None,
    n_samples=3000,
    region_factor=1.0,
    min_all_tips=MIN_WELL_DEVELOPED_TIPS,
):
    """Compute sampling for a list of graphs and draw the combined boxplots."""
    rows = collect_alpha_scaling_sampling(
        graph_list,
        n_samples=n_samples,
        region_factor=region_factor,
        min_all_tips=min_all_tips,
    )
    return _plot_alpha_scaling_sampling_boxplots_from_rows(
        rows,
        dest=dest,
        n_samples=n_samples,
        region_factor=region_factor,
    )


def plot_individual_alpha_boxplots(
    graph_list,
    dest_dir="output",
    n_samples=3000,
    region_factor=1.0,
    min_all_tips=MIN_WELL_DEVELOPED_TIPS,
):
    """Compute sampling for a list of graphs and save the individual alpha plots."""
    rows = collect_alpha_scaling_sampling(
        graph_list,
        n_samples=n_samples,
        region_factor=region_factor,
        min_all_tips=min_all_tips,
    )
    return _plot_individual_alpha_boxplots_from_rows(
        rows,
        dest_dir=dest_dir,
        n_samples=n_samples,
        region_factor=region_factor,
    )


def plot_global_alpha_boxplot(
    graph_list,
    dest="output/global_alpha_only_boxplot.png",
    html_dest=None,
):
    """Plot only the global alpha values; no region sampling is run.

    When ``html_dest`` is provided, an interactive Plotly boxplot is also
    written; hovering an alpha point shows that plant's straightened RSA.
    """
    if not graph_list:
        raise ValueError("No graphs to plot.")

    labels = []
    values = []
    payloads = []
    for G in graph_list:
        front, actual = pareto_front_with_extra_low_alphas(G)
        alpha, _ = quantify.distance_from_front(front, actual)
        straight = pareto_functions.straighten_tree(G)
        labels.append(graph_label(G))
        values.append(float(alpha))
        payloads.append(quantify._tree_hover_payload(straight, None, None))

    values = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot(
        [values],
        tick_labels=["Global alpha"],
        widths=0.35,
        showfliers=True,
    )
    offsets = np.linspace(-0.08, 0.08, len(values))
    ax.scatter(
        1 + offsets,
        values,
        s=24,
        color="black",
        alpha=0.8,
        zorder=2,
    )

    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    for label, value, offset in zip(labels, values, offsets):
        if value < lower or value > upper:
            ax.annotate(
                label,
                (1 + offset, value),
                xytext=(7, 0),
                textcoords="offset points",
                fontsize=8,
                va="center",
            )

    ax.set_ylabel("global alpha")
    ax.set_title(f"Global alpha ({len(values)} plants)")
    ax.grid(True, axis="y", color="0.9")
    fig.tight_layout()

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Global alpha: min={values.min():.6f}, "
        f"median={np.median(values):.6f}, max={values.max():.6f}"
    )
    print(f"Saved figure: {destination}")

    if html_dest is not None:
        import plotly.graph_objects as go

        value_pad = max(0.15 * (values.max() - values.min()), 1e-6)
        html_figure = go.Figure()
        html_figure.add_trace(
            go.Box(
                x=[1.0] * len(values),
                y=values,
                name="Global alpha box",
                boxpoints=False,
                width=0.35,
                line=dict(color="black"),
                fillcolor="rgba(0, 0, 0, 0.06)",
                hoverinfo="skip",
            )
        )
        html_figure.add_trace(
            go.Scatter(
                x=1 + offsets,
                y=values,
                mode="markers",
                name="Global alpha",
                marker=dict(color="black", size=7),
                customdata=labels,
                hovertemplate=(
                    "%{customdata}<br>"
                    "global alpha: %{y:.6f}<extra></extra>"
                ),
            )
        )
        html_figure.update_layout(
            template="plotly_white",
            title=f"Global alpha ({len(values)} plants)",
            yaxis=dict(
                title="global alpha",
                range=[values.min() - value_pad, values.max() + value_pad],
            ),
            xaxis=dict(
                showticklabels=False,
                range=[0.75, 1.25],
                zeroline=False,
            ),
            showlegend=False,
            hovermode="closest",
            dragmode="zoom",
            margin=dict(l=70, r=30, t=60, b=40),
            autosize=True,
        )

        post_script = visual_js.tree_hover_script(
            payloads,
            None,
            trees_trace_name="Global alpha",
            actual_trace_name="Actual RSA",
            trees_title_prefix="RSA",
            actual_title="Actual RSA",
        )
        html_destination = Path(html_dest)
        html_destination.parent.mkdir(parents=True, exist_ok=True)
        html_figure.write_html(
            str(html_destination),
            include_plotlyjs="directory",
            full_html=True,
            config={
                "responsive": True,
                "displaylogo": False,
                "scrollZoom": True,
            },
            post_script=post_script,
        )
        print(f"Saved HTML figure: {html_destination}")

    return fig


def collect_alpha_epsilon(graph_list):
    """Return alpha, scaling distance, and RSA payload for each graph.

    Uses the extra low-alpha grid so interpolation between the two closest
    front RSAs resolves alpha near zero.
    """
    rows = []
    for G in graph_list:
        front, actual = pareto_front_with_extra_low_alphas(G)
        alpha, epsilon = quantify.distance_from_front(front, actual)
        straight = pareto_functions.straighten_tree(G)
        rows.append(
            {
                "label": graph_label(G),
                "alpha": float(alpha),
                "epsilon": float(epsilon),
                "payload": quantify._tree_hover_payload(
                    straight, None, None
                ),
            }
        )
    return rows


def _alpha_epsilon_delete_script(radius):
    """Return JavaScript that removes a plant on right-click and re-lays out angles."""
    script = r"""
(function () {
  const gd = document.getElementById("{plot_id}");
  if (!gd) return;

  const plantsTraceName = "Plants";
  const radiiTraceName = "Alpha radii";
  const radius = __RADIUS__;

  let lastPlantIndex = null;
  let lastPlantHoverAt = 0;

  gd.on("plotly_hover", function (event) {
    const point = event.points && event.points[0];
    if (point && point.data && point.data.name === plantsTraceName) {
      lastPlantIndex = point.pointNumber;
      lastPlantHoverAt = Date.now();
    }
  });

  function findTraceIndex(name) {
    return gd.data.findIndex(function (trace) {
      return trace.name === name;
    });
  }

  function formatAlpha(value) {
    return parseFloat(Number(value).toPrecision(6)).toString();
  }

  function plantIndexAtEvent(event) {
    const plantsIndex = findTraceIndex(plantsTraceName);
    const groups = gd.querySelectorAll(".scatterlayer .trace");
    if (plantsIndex >= 0 && groups[plantsIndex]) {
      const paths = groups[plantsIndex].querySelectorAll("path.point");
      for (let i = 0; i < paths.length; i++) {
        if (paths[i] === event.target) {
          return i;
        }
      }
    }

    const panel = document.getElementById("rsa-hover-tree");
    if (
      lastPlantIndex !== null &&
      Date.now() - lastPlantHoverAt < 5000 &&
      panel &&
      panel.style.display === "block"
    ) {
      return lastPlantIndex;
    }
    return null;
  }

  function recompute(xs, ys, custom, colors) {
    const plantsIndex = findTraceIndex(plantsTraceName);
    const radiiIndex = findTraceIndex(radiiTraceName);
    if (plantsIndex < 0 || radiiIndex < 0) return;

    const n = custom.length;
    let minAlpha = Infinity;
    let maxAlpha = -Infinity;
    for (let i = 0; i < n; i++) {
      const alpha = Number(custom[i][1]);
      if (alpha < minAlpha) minAlpha = alpha;
      if (alpha > maxAlpha) maxAlpha = alpha;
    }
    const span = n > 0 ? maxAlpha - minAlpha : 0.0;

    const lineX = [];
    const lineY = [];
    for (let i = 0; i < n; i++) {
      const alpha = Number(custom[i][1]);
      const epsilon = Number(custom[i][2]);
      const fraction = span > 0 ? (alpha - minAlpha) / span : 0.5;
      const theta = Math.PI + (1.0 - fraction) * Math.PI / 2.0;
      const rho = radius / epsilon;
      custom[i][4] = fraction;
      xs[i] = rho * Math.cos(theta);
      ys[i] = rho * Math.sin(theta);
      lineX.push(0, radius * Math.cos(theta), null);
      lineY.push(0, radius * Math.sin(theta), null);
    }

    Plotly.restyle(gd, {x: [lineX], y: [lineY]}, [radiiIndex]);
    Plotly.restyle(
      gd,
      {
        x: [xs],
        y: [ys],
        customdata: [custom],
        "marker.color": [colors],
      },
      [plantsIndex]
    );

    const annotations = (gd.layout.annotations || []).map(function (ann) {
      return Object.assign({}, ann);
    });
    let maxAnnotation = -1;
    let minAnnotation = -1;
    for (let i = 0; i < annotations.length; i++) {
      if (annotations[i].name === "alpha-max") maxAnnotation = i;
      if (annotations[i].name === "alpha-min") minAnnotation = i;
    }
    if (maxAnnotation < 0 && annotations.length >= 2) maxAnnotation = 0;
    if (minAnnotation < 0 && annotations.length >= 2) minAnnotation = 1;
    if (maxAnnotation >= 0) {
      annotations[maxAnnotation].text = n > 0
        ? "alpha = " + formatAlpha(maxAlpha) + "<br>(sample max)"
        : "alpha = -<br>(sample max)";
    }
    if (minAnnotation >= 0) {
      annotations[minAnnotation].text = n > 0
        ? "alpha = " + formatAlpha(minAlpha) + "<br>(sample min)"
        : "alpha = -<br>(sample min)";
    }
    Plotly.relayout(gd, {annotations: annotations});
  }

  gd.addEventListener("contextmenu", function (event) {
    const index = plantIndexAtEvent(event);
    if (index === null) return;

    const plantsIndex = findTraceIndex(plantsTraceName);
    if (plantsIndex < 0) return;
    const plants = gd.data[plantsIndex];
    if (!plants.x || index < 0 || index >= plants.x.length) return;

    event.preventDefault();
    event.stopPropagation();

    if (typeof gd.__rsaHoverRemovePoint === "function") {
      gd.__rsaHoverRemovePoint(plantsTraceName, index);
    }

    const xs = plants.x.slice();
    const ys = plants.y.slice();
    const custom = plants.customdata.map(function (row) {
      return row.slice();
    });
    const colors = plants.marker.color
      ? plants.marker.color.slice()
      : custom.map(function () { return "#1f77b4"; });
    xs.splice(index, 1);
    ys.splice(index, 1);
    custom.splice(index, 1);
    colors.splice(index, 1);

    lastPlantIndex = null;
    lastPlantHoverAt = 0;
    recompute(xs, ys, custom, colors);
  }, true);
})();
"""
    return script.replace("__RADIUS__", repr(float(radius)))


def _alpha_epsilon_square_initial_script():
    """Return JavaScript that gives the initial axes equal pixel scales."""
    return r"""
(function () {
  const gd = document.getElementById("{plot_id}");
  if (!gd) return;

  function squareInitialView() {
    const xaxis = gd._fullLayout && gd._fullLayout.xaxis;
    const yaxis = gd._fullLayout && gd._fullLayout.yaxis;
    const size = gd._fullLayout && gd._fullLayout._size;
    if (!xaxis || !yaxis || !size) return;
    const width = size.w;
    const height = size.h;
    if (!width || !height) return;

    const xRange = xaxis.range.slice();
    const yRange = yaxis.range.slice();
    const ySpan = yRange[1] - yRange[0];
    if (!(ySpan > 0)) return;

    const xSpan = ySpan * width / height;
    const xCenter = (xRange[0] + xRange[1]) / 2.0;
    const newXRange = [xCenter - xSpan / 2.0, xCenter + xSpan / 2.0];

    xaxis._rangeInitial0 = newXRange[0];
    xaxis._rangeInitial1 = newXRange[1];
    Plotly.relayout(gd, {"xaxis.range": newXRange});
  }

  squareInitialView();
})();
"""


def plot_alpha_epsilon_radial(
    graph_list,
    dest="output/alpha_epsilon_radial.png",
    html_dest=None,
    radius=1.0,
):
    """Plot alpha on a quarter-circle and radius rho = radius / epsilon.

    The observed alpha range is mapped linearly onto the quarter-circle:
    the sample maximum is at the left end and the sample minimum at the
    bottom end. Epsilon is not rescaled: the point radius is always r / epsilon.
    """
    if not graph_list:
        raise ValueError("No graphs to plot.")

    rows = collect_alpha_epsilon(graph_list)
    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(rows)))
    html_colors = [
        f"rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)})"
        for c in colors
    ]

    alpha_values = np.asarray([row["alpha"] for row in rows], dtype=float)
    alpha_min = float(alpha_values.min())
    alpha_max = float(alpha_values.max())
    alpha_span = alpha_max - alpha_min
    print(
        "Alpha angle scale (linear, sample min-max): "
        f"{alpha_min:.6g} (bottom) -> {alpha_max:.6g} (left)"
    )

    def alpha_fraction(value):
        if alpha_span <= 0.0:
            return 0.5
        return float((value - alpha_min) / alpha_span)

    points = []
    for row in rows:
        fraction = alpha_fraction(row["alpha"])
        theta = np.pi + (1.0 - fraction) * np.pi / 2
        rho = radius / row["epsilon"]
        points.append(
            {
                "row": row,
                "alpha_fraction": fraction,
                "theta": float(theta),
                "rho": float(rho),
                "x": float(rho * np.cos(theta)),
                "y": float(rho * np.sin(theta)),
                "arc_x": float(radius * np.cos(theta)),
                "arc_y": float(radius * np.sin(theta)),
            }
        )

    theta_arc = np.linspace(np.pi, 1.5 * np.pi, 300)
    arc_x = radius * np.cos(theta_arc)
    arc_y = radius * np.sin(theta_arc)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    ax.plot(arc_x, arc_y, color="black", linewidth=2)
    ax.scatter([0], [0], color="black", s=30, zorder=3)

    for point, color in zip(points, colors):
        ax.plot(
            [0, point["arc_x"]],
            [0, point["arc_y"]],
            linestyle="--",
            color="0.65",
            linewidth=0.8,
            alpha=0.6,
            zorder=1,
        )
        ax.scatter(
            [point["x"]],
            [point["y"]],
            color=[color],
            s=55,
            edgecolor="black",
            linewidth=0.5,
            label=point["row"]["label"],
            zorder=4,
        )

    ax.text(
        radius * 0.02,
        radius * 0.02,
        "center: nullness\n(epsilon -> infinity)",
        ha="left",
        va="bottom",
        fontsize=9,
        color="0.35",
    )
    ax.text(
        -radius * 0.55,
        -radius * 0.55,
        "arc: front\n(epsilon = 1)",
        ha="center",
        va="center",
        fontsize=9,
        color="0.35",
    )
    ax.text(
        -radius * 1.04,
        0.02 * radius,
        f"alpha = {alpha_max:.6g}\n(sample max)",
        ha="right",
        va="bottom",
        fontsize=10,
    )
    ax.text(
        0.02 * radius,
        -radius * 1.04,
        f"alpha = {alpha_min:.6g}\n(sample min)",
        ha="left",
        va="top",
        fontsize=10,
    )

    ax.set_xlim(-radius * 1.12, radius * 0.08)
    ax.set_ylim(-radius * 1.12, radius * 0.08)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "Alpha and scaling distance in radial coordinates\n"
        "alpha angle: sample min-max, linear; radius: r / epsilon"
    )
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout()

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {destination}")

    if html_dest is not None:
        import plotly.graph_objects as go

        html_figure = go.Figure()
        html_figure.add_trace(
            go.Scatter(
                x=arc_x,
                y=arc_y,
                mode="lines",
                line=dict(color="black", width=2),
                name="front boundary",
                hoverinfo="skip",
            )
        )
        radii_x = []
        radii_y = []
        for point in points:
            radii_x.extend([0, point["arc_x"], None])
            radii_y.extend([0, point["arc_y"], None])
        html_figure.add_trace(
            go.Scatter(
                x=radii_x,
                y=radii_y,
                mode="lines",
                line=dict(
                    color="rgba(80, 80, 80, 0.55)",
                    width=1,
                    dash="dot",
                ),
                name="Alpha radii",
                hoverinfo="skip",
                showlegend=False,
            )
        )

        html_figure.add_trace(
            go.Scatter(
                x=[point["x"] for point in points],
                y=[point["y"] for point in points],
                mode="markers",
                name="Plants",
                marker=dict(
                    size=10,
                    color=html_colors,
                    line=dict(color="black", width=0.6),
                ),
                customdata=[
                    [
                        point["row"]["label"],
                        point["row"]["alpha"],
                        point["row"]["epsilon"],
                        point["rho"],
                        point["alpha_fraction"],
                    ]
                    for point in points
                ],
                hovertemplate=(
                    "%{customdata[0]}<br>"
                    "alpha: %{customdata[1]:.6f}<br>"
                    "alpha angle: %{customdata[4]:.3f}<br>"
                    "epsilon: %{customdata[2]:.6f}<br>"
                    "rho: %{customdata[3]:.6f} = r / epsilon"
                    "<extra></extra>"
                ),
            )
        )
        html_figure.add_trace(
            go.Scatter(
                x=[0],
                y=[0],
                mode="markers",
                marker=dict(color="black", size=8),
                name="nullness center",
                hoverinfo="skip",
            )
        )
        html_figure.add_annotation(
            x=-radius * 1.04,
            y=0.02 * radius,
            text=f"alpha = {alpha_max:.6g}<br>(sample max)",
            name="alpha-max",
            showarrow=False,
            xanchor="right",
        )
        html_figure.add_annotation(
            x=0.02 * radius,
            y=-radius * 1.04,
            text=f"alpha = {alpha_min:.6g}<br>(sample min)",
            name="alpha-min",
            showarrow=False,
            xanchor="left",
        )
        html_figure.add_annotation(
            x=-radius * 0.55,
            y=-radius * 0.55,
            text="front / epsilon = 1",
            showarrow=False,
        )
        html_figure.add_annotation(
            x=0.02 * radius,
            y=0.02 * radius,
            text="nullness / epsilon -> infinity",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
        )
        html_figure.update_layout(
            template="plotly_white",
            title=(
                "Alpha and scaling distance in radial coordinates<br>"
                "<sup>alpha angle: sample min-max, linear; "
                "radius: r / epsilon; right-click a point to remove it</sup>"
            ),
            xaxis=dict(
                range=[-radius * 1.12, radius * 0.08],
                showgrid=False,
                zeroline=False,
                showticklabels=False,
            ),
            yaxis=dict(
                range=[-radius * 1.12, radius * 0.08],
                showgrid=False,
                zeroline=False,
                showticklabels=False,
            ),
            showlegend=False,
            hovermode="closest",
            dragmode="zoom",
            margin=dict(l=30, r=30, t=60, b=30),
            autosize=True,
        )

        post_script = [
            visual_js.tree_hover_script(
                [row["payload"] for row in rows],
                None,
                trees_trace_name="Plants",
                actual_trace_name="Actual RSA",
                trees_title_prefix="RSA",
                actual_title="Actual RSA",
            ),
            _alpha_epsilon_delete_script(radius),
            _alpha_epsilon_square_initial_script(),
        ]
        html_destination = Path(html_dest)
        html_destination.parent.mkdir(parents=True, exist_ok=True)
        html_figure.write_html(
            str(html_destination),
            include_plotlyjs="directory",
            full_html=True,
            config={
                "responsive": True,
                "displaylogo": False,
                "scrollZoom": True,
            },
            post_script=post_script,
        )
        print(f"Saved HTML figure: {html_destination}")

    return fig


def _tree_edge_length(tree, u, v):
    """Return an edge length from its weight or from node positions."""
    if "weight" in tree[u][v]:
        return float(tree[u][v]["weight"])
    return float(
        pareto_functions.point_dist(
            tree.nodes[u]["pos"], tree.nodes[v]["pos"]
        )
    )


def _tip_path_data(tree, base_node=0):
    """Return tips, base-to-tip paths, edge usage, and private segments.

    An edge belongs to a tip's private terminal segment when it is used by
    that tip and by no other tip. Walking from the tip toward the base, the
    private segment ends at the first edge shared with another tip.
    """
    tips = [
        node
        for node in tree.nodes()
        if tree.degree(node) == 1 and node != base_node
    ]
    paths = {}
    usage = {}
    for tip in tips:
        path = nx.shortest_path(tree, source=base_node, target=tip)
        paths[tip] = path
        for u, v in zip(path[:-1], path[1:]):
            key = (min(u, v), max(u, v))
            usage[key] = usage.get(key, 0) + 1

    private_segments = {}
    for tip, path in paths.items():
        segment = []
        for u, v in zip(reversed(path[:-1]), reversed(path[1:])):
            key = (min(u, v), max(u, v))
            if usage.get(key, 0) != 1:
                break
            segment.append((u, v))
        private_segments[tip] = segment
    return tips, paths, usage, private_segments


def tree_ramosity(tree, base_node=0, return_details=False):
    """Mean base-to-tip path length divided by private terminal length.

    For each tip ``i`` this is ``p_i / u_i``, where ``p_i`` is the geodesic
    base-to-tip path length and ``u_i`` is the length of the private,
    unbranched terminal segment of that path. The satellite tree has
    ramosity 1.
    """
    tips, paths, usage, private_segments = _tip_path_data(
        tree, base_node=base_node
    )
    if not tips:
        details = {
            "ramosity": float("nan"),
            "radiality": float("nan"),
            "refined_radiality": float("nan"),
            "tip_ratios": {},
            "private_fractions": {},
            "path_lengths": {},
            "private_lengths": {},
            "capacity_weighted_lengths": {},
            "tips": tips,
            "paths": paths,
            "usage": usage,
            "private_segments": private_segments,
        }
        return details if return_details else float("nan")

    tip_ratios = {}
    private_fractions = {}
    path_lengths = {}
    private_lengths = {}
    capacity_weighted_lengths = {}
    for tip in tips:
        path = paths[tip]
        path_length = sum(
            _tree_edge_length(tree, u, v)
            for u, v in zip(path[:-1], path[1:])
        )
        private_length = sum(
            _tree_edge_length(tree, u, v)
            for u, v in private_segments[tip]
        )
        capacity_weighted_length = sum(
            _tree_edge_length(tree, u, v)
            * usage.get((min(u, v), max(u, v)), 1)
            for u, v in zip(path[:-1], path[1:])
        )
        path_lengths[tip] = path_length
        private_lengths[tip] = private_length
        capacity_weighted_lengths[tip] = capacity_weighted_length
        tip_ratios[tip] = (
            path_length / private_length
            if private_length > 0
            else float("inf")
        )
        private_fractions[tip] = (
            private_length / path_length
            if path_length > 0
            else 0.0
        )

    ramosity = float(np.mean(list(tip_ratios.values())))
    radiality = float(np.mean(list(private_fractions.values())))
    refined_radiality = float(
        np.mean(
            [
                path_lengths[tip] / capacity_weighted_lengths[tip]
                if capacity_weighted_lengths[tip] > 0
                else 0.0
                for tip in tips
            ]
        )
    )
    details = {
        "ramosity": ramosity,
        "radiality": radiality,
        "refined_radiality": refined_radiality,
        "tip_ratios": tip_ratios,
        "private_fractions": private_fractions,
        "path_lengths": path_lengths,
        "private_lengths": private_lengths,
        "capacity_weighted_lengths": capacity_weighted_lengths,
        "tips": tips,
        "paths": paths,
        "usage": usage,
        "private_segments": private_segments,
    }
    return details if return_details else ramosity


def tree_radiality(tree, base_node=0):
    """Mean private terminal length divided by base-to-tip path length."""
    return tree_ramosity(
        tree, base_node=base_node, return_details=True
    )["radiality"]


def tree_refined_radiality(tree, base_node=0):
    """Mean path length divided by capacity-weighted path length."""
    return tree_ramosity(
        tree, base_node=base_node, return_details=True
    )["refined_radiality"]


def critical_node_mst_length(G, critical_nodes=None):
    """Euclidean MST length on the critical-node positions.

    This is a deterministic lower bound for any straight-edge spanning tree
    connecting the critical nodes. It is not the true root-constrained Steiner
    minimum, which can be shorter, but it does not require a greedy Pareto
    front.
    """
    if critical_nodes is None:
        critical_nodes = pareto_functions.get_critical_nodes(G)
    nodes = list(critical_nodes)
    if len(nodes) < 2:
        return 0.0

    complete = nx.Graph()
    for index, u in enumerate(nodes):
        for v in nodes[index + 1:]:
            distance = pareto_functions.point_dist(
                G.nodes[u]["pos"], G.nodes[v]["pos"]
            )
            complete.add_edge(u, v, weight=float(distance))

    mst = nx.minimum_spanning_tree(complete, weight="weight")
    return float(
        sum(data["weight"] for _, _, data in mst.edges(data=True))
    )


def satellite_average_travel(G, critical_nodes=None):
    """Mean direct base-to-tip distance of the satellite tree."""
    if critical_nodes is None:
        critical_nodes = pareto_functions.get_critical_nodes(G)
    base_node = 0
    tips = [
        node
        for node in critical_nodes
        if node != base_node and G.degree(node) == 1
    ]
    if not tips:
        return float("nan")
    distances = [
        pareto_functions.point_dist(
            G.nodes[base_node]["pos"], G.nodes[tip]["pos"]
        )
        for tip in tips
    ]
    return float(np.mean(distances))


def excess_best_normalization(G, critical_nodes=None):
    """Return L_best, D_sat, and their ratio for excess-over-best scaling."""
    if critical_nodes is None:
        critical_nodes = pareto_functions.get_critical_nodes(G)
    l_best = critical_node_mst_length(G, critical_nodes=critical_nodes)
    d_sat = satellite_average_travel(G, critical_nodes=critical_nodes)
    ratio = l_best / d_sat if d_sat > 0 else float("nan")
    n_tips = len(
        [
            node
            for node in critical_nodes
            if node != 0 and G.degree(node) == 1
        ]
    )
    return {
        "L_best": l_best,
        "D_sat": d_sat,
        "ratio": ratio,
        "n_tips": n_tips,
    }


def excess_best_normalized_alpha(alpha, ratio):
    """Map an original alpha to its excess-over-best equivalent weight."""
    if not np.isfinite(ratio) or ratio <= 0:
        return float("nan")
    if alpha <= 0:
        return 0.0
    if alpha >= 1:
        return 1.0
    odds = ratio * alpha / (1.0 - alpha)
    return float(odds / (1.0 + odds))


def pareto_steiner_fast_excess_best(G, alpha, l_best, d_sat):
    """Generate the greedy tree for excess-over-best normalized costs.

    The generated tree minimizes
    ``alpha * L / L_best + (1 - alpha) * D_avg / D_sat``.
    """
    return pareto_functions.pareto_steiner_fast_excess_best(
        G, alpha, l_best, d_sat
    )


def pareto_front_trees_normalized(G, l_best, d_sat):
    """Re-optimize the front using excess-over-best normalized objectives.

    For each normalized alpha, the generator minimizes
    ``alpha * L / L_best + (1 - alpha) * D_avg / D_sat``. The returned costs
    are ``L / L_best`` and ``D / D_sat``.
    """
    for u, v in G.edges():
        if "weight" not in G[u][v]:
            G[u][v]["weight"] = pareto_functions.point_dist(
                G.nodes[u]["pos"], G.nodes[v]["pos"]
            )

    critical_nodes = pareto_functions.get_critical_nodes(G)
    records = {}
    for alpha in alphas_with_extra_low_values():
        tree = pareto_steiner_fast_excess_best(
            G, float(alpha), l_best, d_sat
        )
        if tree is None:
            continue
        costs_raw = list(
            pareto_functions.graph_costs(
                tree, critical_nodes=critical_nodes
            )
        )
        costs_norm = [
            costs_raw[0] / l_best,
            costs_raw[1] / d_sat,
        ]
        records[float(alpha)] = {
            "tree": tree,
            "costs_raw": costs_raw,
            "costs_norm": costs_norm,
        }

    cost_front = {
        alpha: record["costs_norm"]
        for alpha, record in records.items()
    }
    cleaned = pareto_functions.clean_pareto_front(cost_front)
    return {alpha: records[alpha] for alpha in cleaned}


def _draw_tree_with_private_segments(ax, tree, title, base_node=0):
    """Draw a tree, highlighting its private terminal segments."""
    details = tree_ramosity(tree, base_node=base_node, return_details=True)
    positions = {
        node: tree.nodes[node]["pos"] for node in tree.nodes()
    }

    for u, v in tree.edges():
        ax.plot(
            [positions[u][0], positions[v][0]],
            [positions[u][1], positions[v][1]],
            color="#3D2B1F",
            linewidth=0.7,
            alpha=0.35,
            zorder=1,
        )

    colors = plt.cm.tab20(
        np.linspace(0.0, 1.0, max(len(details["tips"]), 1))
    )
    for color, tip in zip(colors, details["tips"]):
        for u, v in details["private_segments"][tip]:
            ax.plot(
                [positions[u][0], positions[v][0]],
                [positions[u][1], positions[v][1]],
                color=color,
                linewidth=2.2,
                alpha=0.95,
                zorder=2,
            )

    base_pos = positions[base_node]
    ax.scatter(
        base_pos[0],
        base_pos[1],
        c="#2E8B57",
        s=60,
        zorder=4,
        edgecolors="black",
        linewidth=0.5,
    )
    tip_x = [positions[tip][0] for tip in details["tips"]]
    tip_y = [positions[tip][1] for tip in details["tips"]]
    ax.scatter(
        tip_x,
        tip_y,
        c="#FF0000",
        s=18,
        zorder=4,
        edgecolors="black",
        linewidth=0.3,
    )
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    ax.text(
        0.01,
        0.01,
        "colored = private terminal segments",
        transform=ax.transAxes,
        fontsize=8,
        color="0.35",
        ha="left",
        va="bottom",
    )


def _plot_ramosity_counterexample(result, dest_dir="output"):
    """Save tree and ramosity-vs-alpha plots for one counterexample."""
    first = result["first"]
    second = result["second"]
    records = result["records"]
    label = str(result["plant"]).replace(" ", "_")

    fig = plt.figure(figsize=(18, 6.5))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25])
    ax_left = fig.add_subplot(grid[0, 0])
    ax_right = fig.add_subplot(grid[0, 1])
    ax_curve = fig.add_subplot(grid[0, 2])

    _draw_tree_with_private_segments(
        ax_left,
        first["tree"],
        (
            f"alpha = {first['alpha']:.6g}\n"
            f"ramosity = {first['ramosity']:.4f}"
        ),
    )
    _draw_tree_with_private_segments(
        ax_right,
        second["tree"],
        (
            f"alpha = {second['alpha']:.6g}\n"
            f"ramosity = {second['ramosity']:.4f}"
        ),
    )

    all_x = []
    all_y = []
    for record in (first, second):
        for _, data in record["tree"].nodes(data=True):
            all_x.append(data["pos"][0])
            all_y.append(data["pos"][1])
    pad_x = 0.05 * ((max(all_x) - min(all_x)) or 1.0)
    pad_y = 0.05 * ((max(all_y) - min(all_y)) or 1.0)
    for ax in (ax_left, ax_right):
        ax.set_xlim(min(all_x) - pad_x, max(all_x) + pad_x)
        ax.set_ylim(max(all_y) + pad_y, min(all_y) - pad_y)

    alphas = [record["alpha"] for record in records]
    ramosities = [record["ramosity"] for record in records]
    ax_curve.plot(
        alphas,
        ramosities,
        color="0.35",
        linewidth=1.0,
        marker="o",
        markersize=3,
    )
    ax_curve.scatter(
        [first["alpha"], second["alpha"]],
        [first["ramosity"], second["ramosity"]],
        s=80,
        color="#D62728",
        zorder=3,
        edgecolors="black",
        linewidth=0.5,
    )
    ax_curve.annotate(
        "",
        xy=(second["alpha"], second["ramosity"]),
        xytext=(first["alpha"], first["ramosity"]),
        arrowprops=dict(arrowstyle="->", color="#D62728", lw=1.2),
    )
    ax_curve.set_xlabel("alpha")
    ax_curve.set_ylabel("ramosity")
    ax_curve.set_title("Front ramosity vs alpha")
    ax_curve.grid(True, color="0.9")

    fig.suptitle(
        f"Plant {result['plant']}: alpha increases but ramosity does not\n"
        f"alpha {first['alpha']:.6g} -> {second['alpha']:.6g}; "
        f"ramosity {first['ramosity']:.4f} -> "
        f"{second['ramosity']:.4f}",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    destination = (
        Path(dest_dir) / f"ramosity_counterexample_{label}.png"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return destination


def find_ramosity_counterexample(front_trees, plant_label):
    """Check whether ramosity is strictly increasing with alpha."""
    records = []
    for alpha in sorted(front_trees):
        record = front_trees[alpha]
        records.append(
            {
                "alpha": float(alpha),
                "tree": record["tree"],
                "costs": record["costs"],
                "ramosity": tree_ramosity(record["tree"]),
            }
        )

    for lower, higher in zip(records, records[1:]):
        if higher["ramosity"] <= lower["ramosity"]:
            return {
                "plant": plant_label,
                "records": records,
                "first": lower,
                "second": higher,
            }
    return {
        "plant": plant_label,
        "records": records,
        "first": None,
        "second": None,
    }


def test_ramosity_monotonicity(
    graph_list, dest_dir="output", stop_on_counterexample=True
):
    """Test plant by plant whether ramosity increases strictly with alpha."""
    results = []
    for G in graph_list:
        label = graph_label(G)
        print(f"\n[{label}] generating front trees ...")
        front_trees = pareto_front_trees_with_extra_low_alphas(G)
        result = find_ramosity_counterexample(front_trees, label)
        records = result["records"]
        alphas = np.array(
            [record["alpha"] for record in records], dtype=float
        )
        ramosities = np.array(
            [record["ramosity"] for record in records], dtype=float
        )
        correlation = spearmanr(alphas, ramosities)
        print(f"  front points: {len(records)}")
        print(f"  alpha: {alphas.min():.6g} .. {alphas.max():.6g}")
        print(
            f"  ramosity: {ramosities.min():.6g} .. "
            f"{ramosities.max():.6g}"
        )
        print(
            "  Spearman(alpha, ramosity): "
            f"{correlation.statistic:.6f} "
            f"(p={correlation.pvalue:.3g})"
        )

        if result["first"] is not None:
            lower = result["first"]
            higher = result["second"]
            print("  COUNTEREXAMPLE FOUND")
            print(
                f"    alpha: {lower['alpha']:.6g} -> "
                f"{higher['alpha']:.6g}"
            )
            print(
                f"    ramosity: {lower['ramosity']:.6f} -> "
                f"{higher['ramosity']:.6f}"
            )
            destination = _plot_ramosity_counterexample(
                result, dest_dir=dest_dir
            )
            print(f"    saved: {destination}")
            results.append(result)
            if stop_on_counterexample:
                return results
        else:
            print("  no counterexample in this front")
        results.append(result)
    return results


def collect_front_ramosity(graph_list):
    """Collect ramosity, radiality, refined radiality, costs, and payload."""
    rows = []
    for G in graph_list:
        label = graph_label(G)
        print(f"[{label}] generating front trees ...")
        front_trees = pareto_front_trees_with_extra_low_alphas(G)
        alphas = sorted(front_trees)
        plant_ramosities = []
        plant_radialities = []
        plant_refined_radialities = []
        for alpha in alphas:
            record = front_trees[alpha]
            details = tree_ramosity(record["tree"], return_details=True)
            ramosity = details["ramosity"]
            radiality = details["radiality"]
            refined_radiality = details["refined_radiality"]
            total_length, travel = record["costs"]
            n_tips = len(details["tips"])
            cumulative_travel = float(n_tips * travel)
            length_travel_ratio = (
                float(total_length / cumulative_travel)
                if cumulative_travel > 0
                else float("nan")
            )
            plant_ramosities.append(ramosity)
            plant_radialities.append(radiality)
            plant_refined_radialities.append(refined_radiality)
            rows.append(
                {
                    "plant": label,
                    "alpha": float(alpha),
                    "ramosity": float(ramosity),
                    "radiality": float(radiality),
                    "refined_radiality": float(refined_radiality),
                    "n_tips": int(n_tips),
                    "total_length": float(total_length),
                    "travel": float(travel),
                    "cumulative_travel": cumulative_travel,
                    "length_travel_ratio": length_travel_ratio,
                    "payload": quantify._tree_hover_payload(
                        record["tree"], None, None
                    ),
                }
            )
        print(
            f"  {len(alphas)} points; ramosity "
            f"{min(plant_ramosities):.4f} .. "
            f"{max(plant_ramosities):.4f}; radiality "
            f"{min(plant_radialities):.4f} .. "
            f"{max(plant_radialities):.4f}; refined radiality "
            f"{min(plant_refined_radialities):.4f} .. "
            f"{max(plant_refined_radialities):.4f}"
        )
        ramosity_corr = spearmanr(alphas, plant_ramosities)
        radiality_corr = spearmanr(alphas, plant_radialities)
        refined_corr = spearmanr(alphas, plant_refined_radialities)
        print(
            "  Spearman(alpha, ramosity) = "
            f"{ramosity_corr.statistic:.6f}; "
            "Spearman(alpha, radiality) = "
            f"{radiality_corr.statistic:.6f}; "
            "Spearman(alpha, refined radiality) = "
            f"{refined_corr.statistic:.6f}"
        )
    return rows


def _plot_front_metric_rows_html(
    rows,
    metric_key,
    metric_label,
    dest,
    log_scale=True,
):
    """Write a combined front-metric HTML from precomputed rows."""
    import plotly.graph_objects as go

    if not rows:
        raise ValueError(f"No front {metric_label} rows to plot.")

    plants = []
    for row in rows:
        if row["plant"] not in plants:
            plants.append(row["plant"])

    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(plants)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]
    color_by_plant = dict(zip(plants, html_colors))

    ordered_rows = []
    for plant in plants:
        ordered_rows.extend(
            sorted(
                [row for row in rows if row["plant"] == plant],
                key=lambda row: row["alpha"],
            )
        )

    figure = go.Figure()
    for plant in plants:
        plant_rows = [
            row for row in ordered_rows if row["plant"] == plant
        ]
        figure.add_trace(
            go.Scatter(
                x=[row["alpha"] for row in plant_rows],
                y=[row[metric_key] for row in plant_rows],
                mode="lines",
                name=plant,
                line=dict(
                    color=color_by_plant[plant],
                    width=1.5,
                ),
                hoverinfo="skip",
                legendgroup=plant,
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[row["alpha"] for row in ordered_rows],
            y=[row[metric_key] for row in ordered_rows],
            mode="markers",
            name="Front RSA",
            marker=dict(
                size=6,
                color=[
                    color_by_plant[row["plant"]]
                    for row in ordered_rows
                ],
                line=dict(
                    color="rgba(0, 0, 0, 0.45)",
                    width=0.4,
                ),
            ),
            customdata=[
                [
                    row["plant"],
                    row["alpha"],
                    row["ramosity"],
                    row["radiality"],
                    row["refined_radiality"],
                    row["total_length"],
                    row["travel"],
                ]
                for row in ordered_rows
            ],
            hovertemplate=(
                "%{customdata[0]}<br>"
                "alpha: %{customdata[1]:.6g}<br>"
                "ramosity: %{customdata[2]:.4f}<br>"
                "radiality: %{customdata[3]:.4f}<br>"
                "refined radiality: %{customdata[4]:.4f}<br>"
                "total length: %{customdata[5]:.4g}<br>"
                "travel: %{customdata[6]:.4g}"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    updatemenus = []
    if log_scale:
        updatemenus.append(
            dict(
                type="buttons",
                direction="right",
                x=1.0,
                y=1.13,
                xanchor="right",
                yanchor="top",
                showactive=True,
                buttons=[
                    dict(
                        label="linear",
                        method="relayout",
                        args=[{"yaxis.type": "linear"}],
                    ),
                    dict(
                        label="log",
                        method="relayout",
                        args=[
                            {
                                "yaxis.type": "log",
                                "yaxis.autorange": True,
                            }
                        ],
                    ),
                ],
            )
        )

    figure.update_layout(
        template="plotly_white",
        title=(
            f"Front {metric_label} vs alpha for all plants<br>"
            "<sup>each marker is one front RSA; hover to draw it; "
            "hold left click to magnify</sup>"
        ),
        xaxis=dict(title="alpha", range=[-0.02, 1.02]),
        yaxis=dict(title=metric_label, type="linear"),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=70, r=30, t=90, b=55),
        legend=dict(title="Plant", itemsizing="constant"),
        updatemenus=updatemenus,
        autosize=True,
    )

    tree_titles = [
        f"{row['plant']}  alpha={row['alpha']:.6g}"
        for row in ordered_rows
    ]
    post_script = visual_js.tree_hover_script(
        [row["payload"] for row in ordered_rows],
        None,
        trees_trace_name="Front RSA",
        actual_trace_name="Actual RSA",
        trees_title_prefix="Front RSA",
        actual_title="Actual RSA",
        trees_titles=tree_titles,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
        post_script=post_script,
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def _plot_front_ramosity_rows_html(
    rows, dest="output/front_ramosity_all_plants.html"
):
    """Write the combined front-ramosity HTML from precomputed rows."""
    return _plot_front_metric_rows_html(
        rows,
        metric_key="ramosity",
        metric_label="ramosity",
        dest=dest,
    )


def _plot_front_radiality_rows_html(
    rows, dest="output/front_radiality_all_plants.html"
):
    """Write the combined front-radiality HTML from precomputed rows."""
    return _plot_front_metric_rows_html(
        rows,
        metric_key="radiality",
        metric_label="radiality",
        dest=dest,
    )


def _plot_front_refined_radiality_rows_html(
    rows, dest="output/front_refined_radiality_all_plants.html"
):
    """Write the combined refined-radiality HTML from precomputed rows."""
    return _plot_front_metric_rows_html(
        rows,
        metric_key="refined_radiality",
        metric_label="refined radiality",
        dest=dest,
    )


def plot_front_ramosity_html(
    graph_list, dest="output/front_ramosity_all_plants.html"
):
    """Collect all front ramosities and write the combined HTML plot."""
    rows = collect_front_ramosity(graph_list)
    return _plot_front_ramosity_rows_html(rows, dest=dest)


def plot_front_radiality_html(
    graph_list, dest="output/front_radiality_all_plants.html"
):
    """Collect all front radialities and write the combined HTML plot."""
    rows = collect_front_ramosity(graph_list)
    return _plot_front_radiality_rows_html(rows, dest=dest)


def plot_front_refined_radiality_html(
    graph_list, dest="output/front_refined_radiality_all_plants.html"
):
    """Collect all refined radialities and write the combined HTML plot."""
    rows = collect_front_ramosity(graph_list)
    return _plot_front_refined_radiality_rows_html(rows, dest=dest)


def centered_radiality(tree, base_node=0, return_details=False):
    """Length-weighted mean capacity per unit length; 1 for a satellite tree."""
    tips, paths, usage, _ = _tip_path_data(
        tree, base_node=base_node
    )
    total_length = sum(
        _tree_edge_length(tree, u, v) for u, v in tree.edges()
    )
    weighted_capacity = sum(
        _tree_edge_length(tree, u, v)
        * usage.get((min(u, v), max(u, v)), 0)
        for u, v in tree.edges()
    )
    value = (
        weighted_capacity / total_length
        if total_length > 0
        else float("nan")
    )
    details = {
        "centered_radiality": value,
        "total_length": total_length,
        "weighted_capacity": weighted_capacity,
        "cumulative_travel": weighted_capacity,
        "tips": tips,
        "paths": paths,
        "usage": usage,
    }
    return details if return_details else value


def collect_radiality_vs_centered(graph_list):
    """Collect current radiality and centered radiality for actual RSAs."""
    rows = []
    for G in graph_list:
        straight = pareto_functions.straighten_tree(G)
        details = centered_radiality(
            straight, return_details=True
        )
        value = 1.0 - quantify.ramosity(straight)
        total_length = float(details["total_length"])
        cumulative_travel = float(
            details["cumulative_travel"]
        )
        inverse_centered = (
            total_length / cumulative_travel
            if cumulative_travel > 0
            else float("nan")
        )
        row = {
            "plant": graph_label(G),
            "n_tips": len(details["tips"]),
            "radiality": float(value),
            "centered_radiality": float(
                details["centered_radiality"]
            ),
            "inverse_centered_radiality": inverse_centered,
            "total_length": total_length,
            "cumulative_travel": cumulative_travel,
            "payload": quantify._tree_hover_payload(
                straight, None, None
            ),
        }
        rows.append(row)
        print(
            f"{row['plant']}: tips={row['n_tips']}, "
            f"radiality={row['radiality']:.5f}, "
            f"centered={row['centered_radiality']:.5f}, "
            f"inverse={row['inverse_centered_radiality']:.5f}"
        )
    return rows


def _plot_radiality_vs_centered_html(
    rows,
    dest="output/radiality_vs_centered.html",
    metric_key="centered_radiality",
    metric_label="centered radiality",
    metric_formula=(
        "centered radiality = cumulative travel / total length"
    ),
):
    """Scatter current radiality against a centered radiality variant."""
    import plotly.graph_objects as go

    if not rows:
        raise ValueError("No radiality rows to plot.")

    plants = [row["plant"] for row in rows]
    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(rows)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]
    x_values = np.array(
        [row["radiality"] for row in rows], dtype=float
    )
    y_values = np.array(
        [row[metric_key] for row in rows], dtype=float
    )
    correlation = spearmanr(x_values, y_values)
    customdata = [
        [
            row["plant"],
            row["n_tips"],
            row["radiality"],
            row["centered_radiality"],
            row["inverse_centered_radiality"],
            row["total_length"],
            row["cumulative_travel"],
        ]
        for row in rows
    ]

    figure = go.Figure()
    if len(rows) > 1 and np.isfinite(correlation.statistic):
        slope, intercept = np.polyfit(x_values, y_values, 1)
        line_x = np.linspace(x_values.min(), x_values.max(), 200)
        figure.add_trace(
            go.Scatter(
                x=line_x,
                y=slope * line_x + intercept,
                mode="lines",
                name="linear fit",
                line=dict(
                    color="rgba(100, 100, 100, 0.75)",
                    width=1.4,
                    dash="dash",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[1.0],
            y=[1.0],
            mode="markers",
            name="satellite baseline",
            marker=dict(
                symbol="x",
                size=11,
                color="black",
                line=dict(color="black", width=1),
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="markers+text",
            text=plants,
            textposition="top center",
            textfont=dict(size=8, color="#333333"),
            name="Actual RSA",
            marker=dict(
                size=9,
                color=html_colors,
                line=dict(
                    color="rgba(0, 0, 0, 0.55)",
                    width=0.6,
                ),
            ),
            customdata=customdata,
            hovertemplate=(
                "%{customdata[0]}<br>"
                "tips: %{customdata[1]}<br>"
                "radiality: %{customdata[2]:.5f}<br>"
                "centered radiality: %{customdata[3]:.5f}<br>"
                "inverse centered radiality: "
                "%{customdata[4]:.5f}<br>"
                "total length: %{customdata[5]:.4g}<br>"
                "cumulative travel: %{customdata[6]:.4g}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_hline(
        y=1.0,
        line_dash="dot",
        line_color="rgba(100, 100, 100, 0.6)",
        annotation_text="satellite baseline",
        annotation_position="bottom right",
        annotation_font_size=9,
    )

    figure.update_layout(
        template="plotly_white",
        title=(
            f"Radiality vs {metric_label}<br>"
            f"<sup>{metric_formula}; "
            f"overall Spearman = {correlation.statistic:.4f}</sup>"
        ),
        xaxis=dict(title="radiality"),
        yaxis=dict(title=metric_label),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=70, r=30, t=90, b=55),
        showlegend=False,
        autosize=True,
    )

    post_script = visual_js.tree_hover_script(
        [row["payload"] for row in rows],
        None,
        trees_trace_name="Actual RSA",
        actual_trace_name="Actual RSA",
        trees_title_prefix="Actual RSA",
        actual_title="Actual RSA",
        trees_titles=[
            f"{row['plant']}  actual RSA" for row in rows
        ],
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
        post_script=post_script,
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def plot_radiality_vs_centered_html(
    graph_list, dest="output/radiality_vs_centered.html"
):
    """Collect actual RSAs and plot radiality vs centered radiality."""
    rows = collect_radiality_vs_centered(graph_list)
    return _plot_radiality_vs_centered_html(rows, dest=dest)


def plot_radiality_vs_inverse_centered_html(
    graph_list, dest="output/radiality_vs_inverse_centered.html"
):
    """Collect actual RSAs and plot radiality vs inverse centered radiality."""
    rows = collect_radiality_vs_centered(graph_list)
    return _plot_radiality_vs_centered_html(
        rows,
        dest=dest,
        metric_key="inverse_centered_radiality",
        metric_label="inverse centered radiality",
        metric_formula=(
            "inverse centered radiality = "
            "total length / cumulative travel"
        ),
    )


def _nonmonotonic_refined_plants(rows):
    """Return plants whose refined radiality is not strictly decreasing."""
    plants = []
    violations_by_plant = {}
    plant_labels = []
    for row in rows:
        if row["plant"] not in plant_labels:
            plant_labels.append(row["plant"])

    for plant in plant_labels:
        plant_rows = sorted(
            [row for row in rows if row["plant"] == plant],
            key=lambda row: row["alpha"],
        )
        violations = []
        for previous, current in zip(plant_rows, plant_rows[1:]):
            if (
                current["refined_radiality"]
                >= previous["refined_radiality"]
            ):
                violations.append((previous, current))
        if violations:
            plants.append(plant)
            violations_by_plant[plant] = violations
    return plants, violations_by_plant


def _plot_radiality_refined_nonmonotonic_rows_html(
    rows, dest="output/radiality_refined_nonmonotonic.html"
):
    """Plot radiality and refined radiality for non-monotonic plants."""
    import plotly.graph_objects as go

    plants, violations_by_plant = _nonmonotonic_refined_plants(rows)
    if not plants:
        raise ValueError(
            "No plant has a non-monotonic refined radiality."
        )

    print("Non-monotonic refined radiality plants:")
    for plant in plants:
        violations = violations_by_plant[plant]
        first_previous, first_current = violations[0]
        print(
            f"  {plant}: {len(violations)} violation(s); "
            f"first alpha {first_previous['alpha']:.6g} -> "
            f"{first_current['alpha']:.6g}, refined radiality "
            f"{first_previous['refined_radiality']:.6f} -> "
            f"{first_current['refined_radiality']:.6f}"
        )

    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(plants)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]
    color_by_plant = dict(zip(plants, html_colors))

    figure = go.Figure()
    for plant in plants:
        plant_rows = sorted(
            [row for row in rows if row["plant"] == plant],
            key=lambda row: row["alpha"],
        )
        alpha = [row["alpha"] for row in plant_rows]
        radiality = [row["radiality"] for row in plant_rows]
        refined = [row["refined_radiality"] for row in plant_rows]
        customdata = [
            [
                row["plant"],
                row["alpha"],
                row["radiality"],
                row["refined_radiality"],
            ]
            for row in plant_rows
        ]
        hover_template = (
            "%{customdata[0]}<br>"
            "alpha: %{customdata[1]:.6g}<br>"
            "radiality: %{customdata[2]:.4f}<br>"
            "refined radiality: %{customdata[3]:.4f}"
            "<extra></extra>"
        )

        figure.add_trace(
            go.Scatter(
                x=alpha,
                y=radiality,
                mode="lines",
                name=plant,
                line=dict(
                    color=color_by_plant[plant],
                    width=1.5,
                ),
                legendgroup=plant,
                hoverinfo="skip",
                customdata=customdata,
                hovertemplate=hover_template,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=alpha,
                y=refined,
                mode="lines+markers",
                name=f"{plant} refined radiality",
                line=dict(
                    color=color_by_plant[plant],
                    width=1.2,
                    dash="dash",
                ),
                marker=dict(
                    color=color_by_plant[plant],
                    size=3.5,
                ),
                legendgroup=plant,
                hoverinfo="skip",
                showlegend=False,
                customdata=customdata,
                hovertemplate=hover_template,
            )
        )

    marker_x = []
    marker_y = []
    marker_colors = []
    marker_symbols = []
    marker_customdata = []
    marker_payloads = []
    marker_titles = []

    for plant in plants:
        plant_rows = sorted(
            [row for row in rows if row["plant"] == plant],
            key=lambda row: row["alpha"],
        )
        for row in plant_rows:
            for metric, value, symbol in (
                ("radiality", row["radiality"], "circle"),
                (
                    "refined radiality",
                    row["refined_radiality"],
                    "diamond",
                ),
            ):
                marker_x.append(row["alpha"])
                marker_y.append(value)
                marker_colors.append(color_by_plant[plant])
                marker_symbols.append(symbol)
                marker_customdata.append(
                    [
                        row["plant"],
                        metric,
                        row["alpha"],
                        row["radiality"],
                        row["refined_radiality"],
                    ]
                )
                marker_payloads.append(row["payload"])
                marker_titles.append(
                    f"{row['plant']}  alpha={row['alpha']:.6g}  "
                    f"({metric})"
                )

    figure.add_trace(
        go.Scatter(
            x=marker_x,
            y=marker_y,
            mode="markers",
            name="Front RSA",
            marker=dict(
                size=5,
                color=marker_colors,
                symbol=marker_symbols,
                opacity=0.85,
                line=dict(
                    color="rgba(0, 0, 0, 0.45)",
                    width=0.3,
                ),
            ),
            customdata=marker_customdata,
            hovertemplate=(
                "%{customdata[0]}<br>"
                "%{customdata[1]}<br>"
                "alpha: %{customdata[2]:.6g}<br>"
                "radiality: %{customdata[3]:.4f}<br>"
                "refined radiality: %{customdata[4]:.4f}"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="solid: radiality",
            line=dict(color="#666666", width=1.8),
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="dashed: refined radiality",
            line=dict(color="#666666", width=1.8, dash="dash"),
            hoverinfo="skip",
        )
    )

    figure.update_layout(
        template="plotly_white",
        title=(
            "Radiality and refined radiality vs alpha<br>"
            f"<sup>{len(plants)} plants with non-monotonic refined "
            "radiality; solid = radiality, dashed = refined radiality</sup>"
        ),
        xaxis=dict(title="alpha", range=[-0.02, 1.02]),
        yaxis=dict(
            title="radiality / refined radiality",
            range=[0.0, 1.0],
        ),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=70, r=30, t=90, b=55),
        legend=dict(
            title="Plant / line style",
            itemsizing="constant",
            font=dict(size=9),
        ),
        autosize=True,
    )

    post_script = visual_js.tree_hover_script(
        marker_payloads,
        None,
        trees_trace_name="Front RSA",
        actual_trace_name="Actual RSA",
        trees_title_prefix="Front RSA",
        actual_title="Actual RSA",
        trees_titles=marker_titles,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
        post_script=post_script,
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def plot_radiality_refined_nonmonotonic_html(
    graph_list, dest="output/radiality_refined_nonmonotonic.html"
):
    """Collect fronts and plot the non-monotonic refined-radiality plants."""
    rows = collect_front_ramosity(graph_list)
    return _plot_radiality_refined_nonmonotonic_rows_html(
        rows, dest=dest
    )


def _plot_refined_radiality_vs_length_travel_rows_html(
    rows, dest="output/refined_radiality_vs_length_travel.html"
):
    """Scatter refined radiality against total length / cumulative travel."""
    import plotly.graph_objects as go

    plot_rows = [
        row
        for row in rows
        if np.isfinite(row["length_travel_ratio"])
        and np.isfinite(row["refined_radiality"])
    ]
    if not plot_rows:
        raise ValueError("No finite rows to plot.")

    plants = []
    for row in plot_rows:
        if row["plant"] not in plants:
            plants.append(row["plant"])

    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(plants)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]
    color_by_plant = dict(zip(plants, html_colors))

    figure = go.Figure()
    for plant in plants:
        plant_rows = sorted(
            [row for row in plot_rows if row["plant"] == plant],
            key=lambda row: row["alpha"],
        )
        figure.add_trace(
            go.Scatter(
                x=[
                    row["length_travel_ratio"]
                    for row in plant_rows
                ],
                y=[
                    row["refined_radiality"]
                    for row in plant_rows
                ],
                mode="markers",
                name=plant,
                marker=dict(
                    size=5.5,
                    color=color_by_plant[plant],
                    opacity=0.8,
                    line=dict(
                        color="rgba(0, 0, 0, 0.45)",
                        width=0.4,
                    ),
                ),
                customdata=[
                    [
                        row["plant"],
                        row["alpha"],
                        row["refined_radiality"],
                        row["length_travel_ratio"],
                        row["ramosity"],
                        row["radiality"],
                        row["total_length"],
                        row["cumulative_travel"],
                    ]
                    for row in plant_rows
                ],
                hovertemplate=(
                    "%{customdata[0]}<br>"
                    "alpha: %{customdata[1]:.6g}<br>"
                    "refined radiality: %{customdata[2]:.4f}<br>"
                    "L / T_cum: %{customdata[3]:.4f}<br>"
                    "ramosity: %{customdata[4]:.4f}<br>"
                    "radiality: %{customdata[5]:.4f}<br>"
                    "total length: %{customdata[6]:.4g}<br>"
                    "cumulative travel: %{customdata[7]:.4g}"
                    "<extra></extra>"
                ),
            )
        )

    x_values = np.array(
        [row["length_travel_ratio"] for row in plot_rows],
        dtype=float,
    )
    y_values = np.array(
        [row["refined_radiality"] for row in plot_rows],
        dtype=float,
    )
    slope, intercept = np.polyfit(x_values, y_values, 1)
    x_line = np.linspace(x_values.min(), x_values.max(), 200)
    figure.add_trace(
        go.Scatter(
            x=x_line,
            y=slope * x_line + intercept,
            mode="lines",
            name="overall linear fit",
            line=dict(
                color="rgba(70, 70, 70, 0.8)",
                width=1.5,
                dash="dash",
            ),
            hoverinfo="skip",
        )
    )

    overall = spearmanr(x_values, y_values)
    print("Per-plant Spearman(refined radiality, L / T_cum):")
    for plant in plants:
        plant_rows = [
            row for row in plot_rows if row["plant"] == plant
        ]
        plant_x = np.array(
            [row["length_travel_ratio"] for row in plant_rows],
            dtype=float,
        )
        plant_y = np.array(
            [row["refined_radiality"] for row in plant_rows],
            dtype=float,
        )
        if len(plant_x) > 1:
            correlation = spearmanr(plant_x, plant_y)
            print(
                f"  {plant}: {correlation.statistic:.6f} "
                f"(n={len(plant_x)})"
            )
        else:
            print(f"  {plant}: n={len(plant_x)}")

    figure.update_layout(
        template="plotly_white",
        title=(
            "Refined radiality vs total length / cumulative travel<br>"
            "<sup>each marker is one front RSA; overall Spearman = "
            f"{overall.statistic:.4f}</sup>"
        ),
        xaxis=dict(title="total length / cumulative travel"),
        yaxis=dict(title="refined radiality"),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=70, r=30, t=90, b=55),
        legend=dict(
            title="Plant",
            itemsizing="constant",
            font=dict(size=9),
        ),
        autosize=True,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def plot_refined_radiality_vs_length_travel_html(
    graph_list, dest="output/refined_radiality_vs_length_travel.html"
):
    """Collect fronts and scatter refined radiality against L / T_cum."""
    rows = collect_front_ramosity(graph_list)
    return _plot_refined_radiality_vs_length_travel_rows_html(
        rows, dest=dest
    )


def collect_excess_best_alpha_rows(graph_list):
    """Collect original and excess-over-best normalized alphas along fronts."""
    rows = []
    summaries = []
    for G in graph_list:
        label = graph_label(G)
        print(f"[{label}] computing excess-over-best normalization ...")

        for u, v in G.edges():
            if "weight" not in G[u][v]:
                G[u][v]["weight"] = pareto_functions.point_dist(
                    G.nodes[u]["pos"], G.nodes[v]["pos"]
                )

        critical_nodes = pareto_functions.get_critical_nodes(G)
        normalization = excess_best_normalization(
            G, critical_nodes=critical_nodes
        )
        l_best = normalization["L_best"]
        d_sat = normalization["D_sat"]
        ratio = normalization["ratio"]
        n_tips = normalization["n_tips"]

        if (
            not np.isfinite(ratio)
            or ratio <= 0
            or l_best <= 0
            or d_sat <= 0
        ):
            print("  skipped: non-positive normalization scale")
            continue

        front_trees = pareto_front_trees_with_extra_low_alphas(G)
        front_costs = {
            alpha: record["costs"]
            for alpha, record in front_trees.items()
        }
        front_min_length = min(
            costs[0] for costs in front_costs.values()
        )
        front_min_travel = min(
            costs[1] for costs in front_costs.values()
        )
        if l_best > front_min_length + 1e-9:
            print(
                f"  warning: L_best={l_best:.4f} exceeds the "
                f"front minimum length={front_min_length:.4f}"
            )
        if d_sat > front_min_travel + 1e-9:
            print(
                f"  warning: D_sat={d_sat:.4f} exceeds the "
                f"front minimum travel={front_min_travel:.4f}"
            )

        straight = pareto_functions.straighten_tree(G)
        actual = pareto_functions.graph_costs(
            straight, critical_nodes=critical_nodes
        )
        alpha_raw, epsilon_raw = quantify.distance_from_front(
            front_costs, actual
        )

        normalized_front = {
            alpha: [
                costs[0] / l_best,
                costs[1] / d_sat,
            ]
            for alpha, costs in front_costs.items()
        }
        normalized_actual = [
            actual[0] / l_best,
            actual[1] / d_sat,
        ]
        alpha_norm_distance, epsilon_norm = quantify.distance_from_front(
            normalized_front, normalized_actual
        )
        alpha_norm_shift = excess_best_normalized_alpha(
            alpha_raw, ratio
        )
        alpha_norm = alpha_norm_shift

        summaries.append(
            {
                "plant": label,
                "n_tips": int(n_tips),
                "L_best": float(l_best),
                "D_sat": float(d_sat),
                "ratio": float(ratio),
                "alpha_raw": float(alpha_raw),
                "alpha_norm": float(alpha_norm),
                "alpha_norm_shift": float(alpha_norm_shift),
                "alpha_norm_distance": float(alpha_norm_distance),
                "epsilon_raw": float(epsilon_raw),
                "epsilon_norm": float(epsilon_norm),
            }
        )
        print(
            f"  L_best={l_best:.4f}, D_sat={d_sat:.4f}, "
            f"ratio={ratio:.4f}; alpha raw={alpha_raw:.6f}, "
            f"normalized={alpha_norm:.6f} "
            f"(distance-based={alpha_norm_distance:.6f})"
        )

        for alpha in sorted(front_trees):
            record = front_trees[alpha]
            details = tree_ramosity(
                record["tree"], return_details=True
            )
            total_length, travel = record["costs"]
            rows.append(
                {
                    "plant": label,
                    "alpha": float(alpha),
                    "normalized_alpha": excess_best_normalized_alpha(
                        float(alpha), ratio
                    ),
                    "refined_radiality": float(
                        details["refined_radiality"]
                    ),
                    "radiality": float(details["radiality"]),
                    "ramosity": float(details["ramosity"]),
                    "total_length": float(total_length),
                    "travel": float(travel),
                    "L_best": float(l_best),
                    "D_sat": float(d_sat),
                    "ratio": float(ratio),
                    "n_tips": int(n_tips),
                }
            )
    return rows, summaries


def _plot_excess_best_alpha_rows_html(
    rows, dest="output/excess_best_alpha_vs_refined_radiality.html"
):
    """Plot refined radiality against original and normalized alpha."""
    import plotly.graph_objects as go

    if not rows:
        raise ValueError("No excess-over-best alpha rows to plot.")

    plants = []
    for row in rows:
        if row["plant"] not in plants:
            plants.append(row["plant"])

    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(plants)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]
    color_by_plant = dict(zip(plants, html_colors))

    figure = go.Figure()
    for plant in plants:
        plant_rows = sorted(
            [row for row in rows if row["plant"] == plant],
            key=lambda row: row["alpha"],
        )
        alpha = [row["alpha"] for row in plant_rows]
        normalized_alpha = [
            row["normalized_alpha"] for row in plant_rows
        ]
        refined = [
            row["refined_radiality"] for row in plant_rows
        ]
        customdata = [
            [
                row["plant"],
                row["alpha"],
                row["normalized_alpha"],
                row["refined_radiality"],
                row["radiality"],
                row["ramosity"],
                row["total_length"],
                row["travel"],
                row["L_best"],
                row["D_sat"],
                row["ratio"],
            ]
            for row in plant_rows
        ]
        hover_template = (
            "%{customdata[0]}<br>"
            "original alpha: %{customdata[1]:.6f}<br>"
            "normalized alpha: %{customdata[2]:.6f}<br>"
            "refined radiality: %{customdata[3]:.4f}<br>"
            "radiality: %{customdata[4]:.4f}<br>"
            "ramosity: %{customdata[5]:.4f}<br>"
            "total length: %{customdata[6]:.4g}<br>"
            "travel: %{customdata[7]:.4g}<br>"
            "L_best: %{customdata[8]:.4g}<br>"
            "D_sat: %{customdata[9]:.4g}<br>"
            "L_best / D_sat: %{customdata[10]:.4f}"
            "<extra></extra>"
        )

        figure.add_trace(
            go.Scatter(
                x=alpha,
                y=refined,
                mode="lines",
                name=plant,
                line=dict(
                    color=color_by_plant[plant],
                    width=1.5,
                ),
                legendgroup=plant,
                customdata=customdata,
                hovertemplate=hover_template,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=normalized_alpha,
                y=refined,
                mode="lines",
                name=f"{plant} normalized alpha",
                line=dict(
                    color=color_by_plant[plant],
                    width=1.2,
                    dash="dash",
                ),
                legendgroup=plant,
                showlegend=False,
                customdata=customdata,
                hovertemplate=hover_template,
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="solid: original alpha",
            line=dict(color="#666666", width=1.8),
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="dashed: normalized alpha",
            line=dict(color="#666666", width=1.8, dash="dash"),
            hoverinfo="skip",
        )
    )

    figure.update_layout(
        template="plotly_white",
        title=(
            "Refined radiality vs original and normalized alpha<br>"
            "<sup>solid = original alpha; dashed = excess-over-best "
            "normalized alpha; L' = L / L_best, D' = D / D_sat</sup>"
        ),
        xaxis=dict(
            title="alpha (original or normalized)",
            range=[-0.02, 1.02],
        ),
        yaxis=dict(title="refined radiality"),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=70, r=30, t=90, b=55),
        legend=dict(
            title="Plant / line style",
            itemsizing="constant",
            font=dict(size=9),
        ),
        autosize=True,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def plot_excess_best_alpha_vs_refined_radiality_html(
    graph_list, dest="output/excess_best_alpha_vs_refined_radiality.html"
):
    """Collect fronts and plot refined radiality vs original/normalized alpha."""
    rows, summaries = collect_excess_best_alpha_rows(graph_list)
    figure = _plot_excess_best_alpha_rows_html(rows, dest=dest)
    return figure, summaries


def collect_excess_best_reoptimized_rows(graph_list):
    """Collect original and re-optimized excess-over-best front alphas."""
    rows = []
    summaries = []
    for G in graph_list:
        label = graph_label(G)
        print(f"[{label}] re-optimizing excess-over-best front ...")

        for u, v in G.edges():
            if "weight" not in G[u][v]:
                G[u][v]["weight"] = pareto_functions.point_dist(
                    G.nodes[u]["pos"], G.nodes[v]["pos"]
                )

        critical_nodes = pareto_functions.get_critical_nodes(G)
        normalization = excess_best_normalization(
            G, critical_nodes=critical_nodes
        )
        l_best = normalization["L_best"]
        d_sat = normalization["D_sat"]
        ratio = normalization["ratio"]
        n_tips = normalization["n_tips"]

        if (
            not np.isfinite(ratio)
            or ratio <= 0
            or l_best <= 0
            or d_sat <= 0
        ):
            print("  skipped: non-positive normalization scale")
            continue

        raw_front = pareto_front_trees_with_extra_low_alphas(G)
        normalized_front = pareto_front_trees_normalized(
            G, l_best, d_sat
        )

        straight = pareto_functions.straighten_tree(G)
        actual = pareto_functions.graph_costs(
            straight, critical_nodes=critical_nodes
        )
        raw_front_costs = {
            alpha: record["costs"]
            for alpha, record in raw_front.items()
        }
        normalized_front_costs = {
            alpha: record["costs_norm"]
            for alpha, record in normalized_front.items()
        }

        alpha_raw, epsilon_raw = quantify.distance_from_front(
            raw_front_costs, actual
        )
        actual_normalized = [
            actual[0] / l_best,
            actual[1] / d_sat,
        ]
        alpha_norm, epsilon_norm = quantify.distance_from_front(
            normalized_front_costs, actual_normalized
        )
        actual_payload = quantify._tree_hover_payload(
            straight, None, None
        )
        actual_details = tree_ramosity(
            straight, return_details=True
        )
        actual_centered = 1.0 - quantify.centered_ramosity(straight)

        summaries.append(
            {
                "plant": label,
                "n_tips": int(n_tips),
                "L_best": float(l_best),
                "D_sat": float(d_sat),
                "ratio": float(ratio),
                "n_raw_front": len(raw_front),
                "n_normalized_front": len(normalized_front),
                "alpha_raw": float(alpha_raw),
                "alpha_norm": float(alpha_norm),
                "epsilon_raw": float(epsilon_raw),
                "epsilon_norm": float(epsilon_norm),
                "actual_L": float(actual[0]),
                "actual_D": float(actual[1]),
                "actual_L_norm": float(actual_normalized[0]),
                "actual_D_norm": float(actual_normalized[1]),
                "actual_payload": actual_payload,
                "actual_refined_radiality": float(
                    actual_details["refined_radiality"]
                ),
                "actual_ramosity": float(
                    actual_details["ramosity"]
                ),
                "actual_centered_radiality": float(
                    actual_centered
                ),
            }
        )
        print(
            f"  raw points={len(raw_front)}, "
            f"normalized points={len(normalized_front)}; "
            f"L_best={l_best:.4f}, D_sat={d_sat:.4f}, "
            f"ratio={ratio:.4f}; alpha raw={alpha_raw:.6f}, "
            f"normalized={alpha_norm:.6f}"
        )

        for alpha in sorted(raw_front):
            record = raw_front[alpha]
            details = tree_ramosity(
                record["tree"], return_details=True
            )
            raw_length, raw_travel = record["costs"]
            rows.append(
                {
                    "plant": label,
                    "line": "original",
                    "alpha": float(alpha),
                    "refined_radiality": float(
                        details["refined_radiality"]
                    ),
                    "radiality": float(details["radiality"]),
                    "ramosity": float(details["ramosity"]),
                    "L_raw": float(raw_length),
                    "D_raw": float(raw_travel),
                    "L_norm": float(raw_length / l_best),
                    "D_norm": float(raw_travel / d_sat),
                    "L_best": float(l_best),
                    "D_sat": float(d_sat),
                    "ratio": float(ratio),
                    "payload": quantify._tree_hover_payload(
                        record["tree"], None, None
                    ),
                }
            )

        for alpha in sorted(normalized_front):
            record = normalized_front[alpha]
            details = tree_ramosity(
                record["tree"], return_details=True
            )
            raw_length, raw_travel = record["costs_raw"]
            norm_length, norm_travel = record["costs_norm"]
            rows.append(
                {
                    "plant": label,
                    "line": "normalized",
                    "alpha": float(alpha),
                    "refined_radiality": float(
                        details["refined_radiality"]
                    ),
                    "radiality": float(details["radiality"]),
                    "ramosity": float(details["ramosity"]),
                    "L_raw": float(raw_length),
                    "D_raw": float(raw_travel),
                    "L_norm": float(norm_length),
                    "D_norm": float(norm_travel),
                    "L_best": float(l_best),
                    "D_sat": float(d_sat),
                    "ratio": float(ratio),
                    "payload": quantify._tree_hover_payload(
                        record["tree"], None, None
                    ),
                }
            )
    return rows, summaries


def _plot_excess_best_reoptimized_rows_html(
    rows,
    dest="output/excess_best_reoptimized_alpha_vs_refined_radiality.html",
):
    """Plot refined radiality against original and re-optimized alpha."""
    import plotly.graph_objects as go

    if not rows:
        raise ValueError("No re-optimized excess-over-best rows to plot.")

    plants = []
    for row in rows:
        if row["plant"] not in plants:
            plants.append(row["plant"])

    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(plants)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]
    color_by_plant = dict(zip(plants, html_colors))

    figure = go.Figure()
    for plant in plants:
        for line_name, dash, showlegend in (
            ("original", None, True),
            ("normalized", "dash", False),
        ):
            line_rows = sorted(
                [
                    row
                    for row in rows
                    if row["plant"] == plant
                    and row["line"] == line_name
                ],
                key=lambda row: row["alpha"],
            )
            if not line_rows:
                continue
            customdata = [
                [
                    row["plant"],
                    row["line"],
                    row["alpha"],
                    row["refined_radiality"],
                    row["radiality"],
                    row["ramosity"],
                    row["L_raw"],
                    row["D_raw"],
                    row["L_norm"],
                    row["D_norm"],
                    row["L_best"],
                    row["D_sat"],
                    row["ratio"],
                ]
                for row in line_rows
            ]
            figure.add_trace(
                go.Scatter(
                    x=[row["alpha"] for row in line_rows],
                    y=[
                        row["refined_radiality"]
                        for row in line_rows
                    ],
                    mode="lines",
                    name=(
                        plant
                        if line_name == "original"
                        else f"{plant} normalized alpha"
                    ),
                    line=dict(
                        color=color_by_plant[plant],
                        width=1.5,
                        dash=dash,
                    ),
                    legendgroup=plant,
                    showlegend=showlegend,
                    hoverinfo="skip",
                    customdata=customdata,
                    hovertemplate=(
                        "%{customdata[0]}<br>"
                        "line: %{customdata[1]}<br>"
                        "alpha: %{customdata[2]:.6f}<br>"
                        "refined radiality: "
                        "%{customdata[3]:.4f}<br>"
                        "radiality: %{customdata[4]:.4f}<br>"
                        "ramosity: %{customdata[5]:.4f}<br>"
                        "raw length: %{customdata[6]:.4g}<br>"
                        "raw travel: %{customdata[7]:.4g}<br>"
                        "normalized length: "
                        "%{customdata[8]:.4g}<br>"
                        "normalized travel: "
                        "%{customdata[9]:.4g}<br>"
                        "L_best: %{customdata[10]:.4g}<br>"
                        "D_sat: %{customdata[11]:.4g}<br>"
                        "L_best / D_sat: %{customdata[12]:.4f}"
                        "<extra></extra>"
                    ),
                )
            )

    trees_by_trace = {}
    trees_titles_by_trace = {}

    for plant in plants:
        marker_x = []
        marker_y = []
        marker_symbols = []
        marker_customdata = []
        marker_payloads = []
        marker_titles = []

        for line_name, symbol in (
            ("original", "circle"),
            ("normalized", "diamond"),
        ):
            line_rows = sorted(
                [
                    row
                    for row in rows
                    if row["plant"] == plant
                    and row["line"] == line_name
                ],
                key=lambda row: row["alpha"],
            )
            for row in line_rows:
                marker_x.append(row["alpha"])
                marker_y.append(row["refined_radiality"])
                marker_symbols.append(symbol)
                marker_customdata.append(
                    [
                        row["plant"],
                        row["line"],
                        row["alpha"],
                        row["refined_radiality"],
                        row["radiality"],
                        row["ramosity"],
                        row["L_raw"],
                        row["D_raw"],
                        row["L_norm"],
                        row["D_norm"],
                        row["L_best"],
                        row["D_sat"],
                        row["ratio"],
                    ]
                )
                marker_payloads.append(row["payload"])
                marker_titles.append(
                    f"{row['plant']}  alpha={row['alpha']:.6g}  "
                    f"({line_name})"
                )

        trace_name = f"{plant} front RSA"
        trees_by_trace[trace_name] = marker_payloads
        trees_titles_by_trace[trace_name] = marker_titles

        figure.add_trace(
            go.Scatter(
                x=marker_x,
                y=marker_y,
                mode="markers",
                name=trace_name,
                legendgroup=plant,
                showlegend=False,
                marker=dict(
                    size=5,
                    color=color_by_plant[plant],
                    symbol=marker_symbols,
                    opacity=0.85,
                    line=dict(
                        color="rgba(0, 0, 0, 0.45)",
                        width=0.3,
                    ),
                ),
                customdata=marker_customdata,
                hovertemplate=(
                    "%{customdata[0]}<br>"
                    "line: %{customdata[1]}<br>"
                    "alpha: %{customdata[2]:.6f}<br>"
                    "refined radiality: %{customdata[3]:.4f}<br>"
                    "radiality: %{customdata[4]:.4f}<br>"
                    "ramosity: %{customdata[5]:.4f}<br>"
                    "raw length: %{customdata[6]:.4g}<br>"
                    "raw travel: %{customdata[7]:.4g}<br>"
                    "normalized length: %{customdata[8]:.4g}<br>"
                    "normalized travel: %{customdata[9]:.4g}<br>"
                    "L_best: %{customdata[10]:.4g}<br>"
                    "D_sat: %{customdata[11]:.4g}<br>"
                    "L_best / D_sat: %{customdata[12]:.4f}"
                    "<extra></extra>"
                ),
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="solid: original front",
            line=dict(color="#666666", width=1.8),
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="dashed: re-optimized normalized front",
            line=dict(color="#666666", width=1.8, dash="dash"),
            hoverinfo="skip",
        )
    )

    figure.update_layout(
        template="plotly_white",
        title=(
            "Refined radiality vs original and re-optimized "
            "excess-over-best alpha<br>"
            "<sup>solid = original front; dashed = front re-optimized "
            "with normalized objectives</sup>"
        ),
        xaxis=dict(title="alpha", range=[-0.02, 1.02]),
        yaxis=dict(title="refined radiality"),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=70, r=30, t=90, b=55),
        legend=dict(
            title="Plant / line style",
            itemsizing="constant",
            font=dict(size=9),
            groupclick="togglegroup",
        ),
        autosize=True,
    )

    post_script = visual_js.tree_hover_script(
        [],
        None,
        trees_trace_name="Front RSA",
        actual_trace_name="Actual RSA",
        trees_title_prefix="Front RSA",
        actual_title="Actual RSA",
        trees_by_trace=trees_by_trace,
        trees_titles_by_trace=trees_titles_by_trace,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
        post_script=post_script,
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def plot_excess_best_reoptimized_alpha_vs_refined_radiality_html(
    graph_list,
    dest=(
        "output/"
        "excess_best_reoptimized_alpha_vs_refined_radiality.html"
    ),
):
    """Re-optimize the normalized front and plot alpha vs refined radiality."""
    rows, summaries = collect_excess_best_reoptimized_rows(graph_list)
    figure = _plot_excess_best_reoptimized_rows_html(
        rows, dest=dest
    )
    return figure, summaries


def _plot_actual_alpha_scatter_html(
    summaries,
    dest="output/actual_alpha_raw_vs_excess_best_reoptimized.html",
):
    """Scatter raw alpha against re-optimized normalized alpha for actual RSAs."""
    import plotly.graph_objects as go

    if not summaries:
        raise ValueError("No actual alpha summaries to plot.")

    plants = [summary["plant"] for summary in summaries]
    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(summaries)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]

    customdata = [
        [
            summary["plant"],
            summary["alpha_raw"],
            summary["alpha_norm"],
            summary["ratio"],
            summary["L_best"],
            summary["D_sat"],
            summary["epsilon_raw"],
            summary["epsilon_norm"],
            summary["n_tips"],
            summary["actual_refined_radiality"],
            summary["actual_ramosity"],
        ]
        for summary in summaries
    ]
    payloads = [
        summary["actual_payload"] for summary in summaries
    ]
    titles = [
        f"{summary['plant']}  actual RSA"
        for summary in summaries
    ]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[summary["alpha_raw"] for summary in summaries],
            y=[summary["alpha_norm"] for summary in summaries],
            mode="markers+text",
            text=plants,
            textposition="top center",
            textfont=dict(size=8, color="#333333"),
            name="Actual RSA",
            marker=dict(
                size=9,
                color=html_colors,
                line=dict(
                    color="rgba(0, 0, 0, 0.55)",
                    width=0.6,
                ),
            ),
            customdata=customdata,
            hovertemplate=(
                "%{customdata[0]}<br>"
                "raw alpha: %{customdata[1]:.6f}<br>"
                "re-optimized alpha: %{customdata[2]:.6f}<br>"
                "L_best / D_sat: %{customdata[3]:.4f}<br>"
                "L_best: %{customdata[4]:.4g}<br>"
                "D_sat: %{customdata[5]:.4g}<br>"
                "epsilon raw: %{customdata[6]:.6f}<br>"
                "epsilon normalized: %{customdata[7]:.6f}<br>"
                "tips: %{customdata[8]}<br>"
                "refined radiality: %{customdata[9]:.4f}<br>"
                "ramosity: %{customdata[10]:.4f}"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    max_alpha = max(
        max(summary["alpha_raw"] for summary in summaries),
        max(summary["alpha_norm"] for summary in summaries),
    )
    figure.add_trace(
        go.Scatter(
            x=[0.0, max_alpha],
            y=[0.0, max_alpha],
            mode="lines",
            name="identity",
            line=dict(
                color="rgba(120, 120, 120, 0.8)",
                width=1.4,
                dash="dot",
            ),
            hoverinfo="skip",
        )
    )

    figure.update_layout(
        template="plotly_white",
        title=(
            "Actual RSA: raw alpha vs re-optimized excess-over-best "
            "alpha<br>"
            "<sup>hover a plant to draw its straightened RSA; hold left "
            "click to magnify</sup>"
        ),
        xaxis=dict(title="raw alpha"),
        yaxis=dict(title="re-optimized excess-over-best alpha"),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=70, r=30, t=90, b=55),
        showlegend=False,
        autosize=True,
    )

    post_script = visual_js.tree_hover_script(
        payloads,
        None,
        trees_trace_name="Actual RSA",
        actual_trace_name="Actual RSA",
        trees_title_prefix="Actual RSA",
        actual_title="Actual RSA",
        trees_titles=titles,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
        post_script=post_script,
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def _plot_excess_best_fronts_html(
    rows,
    summaries,
    dest="output/excess_best_fronts_all_plants.html",
):
    """Plot every plant's Pareto front in excess-over-best space."""
    import plotly.graph_objects as go

    front_rows = [
        row for row in rows if row["line"] == "normalized"
    ]
    if not front_rows:
        raise ValueError("No normalized front rows to plot.")

    plants = []
    for row in front_rows:
        if row["plant"] not in plants:
            plants.append(row["plant"])

    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(plants)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]
    color_by_plant = dict(zip(plants, html_colors))
    summary_by_plant = {
        summary["plant"]: summary for summary in summaries
    }

    trees_by_trace = {}
    trees_titles_by_trace = {}
    figure = go.Figure()

    for plant in plants:
        plant_rows = sorted(
            [
                row
                for row in front_rows
                if row["plant"] == plant
            ],
            key=lambda row: row["alpha"],
        )
        line_x = [row["L_norm"] for row in plant_rows]
        line_y = [row["D_norm"] for row in plant_rows]

        figure.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                name=plant,
                legendgroup=plant,
                line=dict(
                    color=color_by_plant[plant],
                    width=1.6,
                ),
                hoverinfo="skip",
            )
        )

        front_customdata = [
            [
                row["plant"],
                row["alpha"],
                row["L_norm"],
                row["D_norm"],
                row["L_raw"],
                row["D_raw"],
                row["refined_radiality"],
                row["ramosity"],
                row["L_best"],
                row["D_sat"],
                row["ratio"],
            ]
            for row in plant_rows
        ]
        front_trace_name = f"{plant} front RSA"
        trees_by_trace[front_trace_name] = [
            row["payload"] for row in plant_rows
        ]
        trees_titles_by_trace[front_trace_name] = [
            f"{plant}  alpha={row['alpha']:.6g}  (front)"
            for row in plant_rows
        ]

        figure.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="markers",
                name=front_trace_name,
                legendgroup=plant,
                showlegend=False,
                marker=dict(
                    size=4.5,
                    color=color_by_plant[plant],
                    symbol="circle",
                    opacity=0.85,
                    line=dict(
                        color="rgba(0, 0, 0, 0.4)",
                        width=0.3,
                    ),
                ),
                customdata=front_customdata,
                hovertemplate=(
                    "%{customdata[0]}<br>"
                    "type: front RSA<br>"
                    "alpha: %{customdata[1]:.6f}<br>"
                    "L / L_best: %{customdata[2]:.4f}<br>"
                    "D / D_sat: %{customdata[3]:.4f}<br>"
                    "raw length: %{customdata[4]:.4g}<br>"
                    "raw travel: %{customdata[5]:.4g}<br>"
                    "refined radiality: %{customdata[6]:.4f}<br>"
                    "ramosity: %{customdata[7]:.4f}<br>"
                    "L_best: %{customdata[8]:.4g}<br>"
                    "D_sat: %{customdata[9]:.4g}<br>"
                    "L_best / D_sat: %{customdata[10]:.4f}"
                    "<extra></extra>"
                ),
            )
        )

        summary = summary_by_plant[plant]
        actual_trace_name = f"{plant} actual RSA"
        trees_by_trace[actual_trace_name] = [
            summary["actual_payload"]
        ]
        trees_titles_by_trace[actual_trace_name] = [
            f"{plant}  actual RSA"
        ]
        figure.add_trace(
            go.Scatter(
                x=[summary["actual_L_norm"]],
                y=[summary["actual_D_norm"]],
                mode="markers",
                name=actual_trace_name,
                legendgroup=plant,
                showlegend=False,
                marker=dict(
                    size=12,
                    color=color_by_plant[plant],
                    symbol="star",
                    line=dict(
                        color="black",
                        width=0.7,
                    ),
                ),
                customdata=[
                    [
                        summary["plant"],
                        summary["alpha_raw"],
                        summary["alpha_norm"],
                        summary["actual_L_norm"],
                        summary["actual_D_norm"],
                        summary["actual_L"],
                        summary["actual_D"],
                        summary["actual_refined_radiality"],
                        summary["actual_ramosity"],
                        summary["L_best"],
                        summary["D_sat"],
                        summary["ratio"],
                    ]
                ],
                hovertemplate=(
                    "%{customdata[0]}<br>"
                    "type: actual RSA<br>"
                    "raw alpha: %{customdata[1]:.6f}<br>"
                    "normalized alpha: %{customdata[2]:.6f}<br>"
                    "L / L_best: %{customdata[3]:.4f}<br>"
                    "D / D_sat: %{customdata[4]:.4f}<br>"
                    "raw length: %{customdata[5]:.4g}<br>"
                    "raw travel: %{customdata[6]:.4g}<br>"
                    "refined radiality: %{customdata[7]:.4f}<br>"
                    "ramosity: %{customdata[8]:.4f}<br>"
                    "L_best: %{customdata[9]:.4g}<br>"
                    "D_sat: %{customdata[10]:.4g}<br>"
                    "L_best / D_sat: %{customdata[11]:.4f}"
                    "<extra></extra>"
                ),
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[1.0],
            y=[1.0],
            mode="markers",
            name="excess = 1 (lower bound)",
            marker=dict(
                symbol="x",
                size=11,
                color="black",
                line=dict(color="black", width=1),
            ),
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            name="circle: front RSA",
            marker=dict(
                symbol="circle",
                size=7,
                color="#666666",
            ),
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            name="star: actual RSA",
            marker=dict(
                symbol="star",
                size=11,
                color="#666666",
            ),
            hoverinfo="skip",
        )
    )

    figure.update_layout(
        template="plotly_white",
        title=(
            "Pareto fronts in excess-over-best space<br>"
            "<sup>x = L / L_best; y = D / D_sat; "
            "circles = front RSAs; stars = actual RSAs. "
            "Click a plant to hide its line and points.</sup>"
        ),
        xaxis=dict(
            title="normalized total length  L / L_best",
            zeroline=False,
        ),
        yaxis=dict(
            title="normalized average travel  D / D_sat",
            zeroline=False,
        ),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=75, r=30, t=95, b=60),
        legend=dict(
            title="Plant / marker",
            itemsizing="constant",
            font=dict(size=9),
            groupclick="togglegroup",
        ),
        autosize=True,
    )

    post_script = visual_js.tree_hover_script(
        [],
        None,
        trees_trace_name="Front RSA",
        actual_trace_name="Actual RSA",
        trees_title_prefix="Front RSA",
        actual_title="Actual RSA",
        trees_by_trace=trees_by_trace,
        trees_titles_by_trace=trees_titles_by_trace,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
        post_script=post_script,
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def plot_excess_best_fronts_html(
    graph_list, dest="output/excess_best_fronts_all_plants.html"
):
    """Collect fronts and plot all plants in excess-over-best space."""
    rows, summaries = collect_excess_best_reoptimized_rows(graph_list)
    return _plot_excess_best_fronts_html(
        rows, summaries, dest=dest
    )


def _plot_centered_radiality_vs_alphas_html(
    summaries, dest="output/centered_radiality_vs_alphas.html"
):
    """Plot centered radiality against raw and re-optimized alpha."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if not summaries:
        raise ValueError("No centered radiality summaries to plot.")

    plants = [summary["plant"] for summary in summaries]
    colors = plt.cm.tab20(np.linspace(0.0, 1.0, len(summaries)))
    html_colors = [
        f"rgb({int(color[0] * 255)},{int(color[1] * 255)},"
        f"{int(color[2] * 255)})"
        for color in colors
    ]

    x_raw = np.array(
        [summary["alpha_raw"] for summary in summaries],
        dtype=float,
    )
    x_norm = np.array(
        [summary["alpha_norm"] for summary in summaries],
        dtype=float,
    )
    y_values = np.array(
        [
            summary["actual_centered_radiality"]
            for summary in summaries
        ],
        dtype=float,
    )
    correlation_raw = spearmanr(x_raw, y_values)
    correlation_norm = spearmanr(x_norm, y_values)

    customdata = [
        [
            summary["plant"],
            summary["alpha_raw"],
            summary["alpha_norm"],
            summary["actual_centered_radiality"],
            summary["n_tips"],
            summary["actual_L"],
            summary["actual_D"],
            summary["actual_L_norm"],
            summary["actual_D_norm"],
        ]
        for summary in summaries
    ]

    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.09,
        subplot_titles=(
            "Raw alpha<br>"
            f"<sup>Spearman = {correlation_raw.statistic:.3f}</sup>",
            "Re-optimized normalized alpha<br>"
            f"<sup>Spearman = {correlation_norm.statistic:.3f}</sup>",
        ),
    )

    for column, x_values in ((1, x_raw), (2, x_norm)):
        if len(x_values) > 1:
            slope, intercept = np.polyfit(x_values, y_values, 1)
            line_x = np.linspace(
                x_values.min(), x_values.max(), 100
            )
            figure.add_trace(
                go.Scatter(
                    x=line_x,
                    y=slope * line_x + intercept,
                    mode="lines",
                    line=dict(
                        color="rgba(100, 100, 100, 0.7)",
                        width=1.3,
                        dash="dash",
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=column,
            )

    hover_template = (
        "%{customdata[0]}<br>"
        "raw alpha: %{customdata[1]:.6f}<br>"
        "normalized alpha: %{customdata[2]:.6f}<br>"
        "centered radiality: %{customdata[3]:.5f}<br>"
        "tips: %{customdata[4]}<br>"
        "raw length: %{customdata[5]:.4g}<br>"
        "raw travel: %{customdata[6]:.4g}<br>"
        "normalized length: %{customdata[7]:.4g}<br>"
        "normalized travel: %{customdata[8]:.4g}"
        "<extra></extra>"
    )

    for column, x_values, trace_name in (
        (1, x_raw, "Raw alpha"),
        (2, x_norm, "Normalized alpha"),
    ):
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="markers+text",
                text=plants,
                textposition="top center",
                textfont=dict(size=8, color="#333333"),
                name=trace_name,
                marker=dict(
                    size=9,
                    color=html_colors,
                    line=dict(
                        color="rgba(0, 0, 0, 0.55)",
                        width=0.6,
                    ),
                ),
                customdata=customdata,
                hovertemplate=hover_template,
            ),
            row=1,
            col=column,
        )

    figure.update_xaxes(
        title_text="raw alpha", tickformat=".4f", row=1, col=1
    )
    figure.update_xaxes(
        title_text="re-optimized normalized alpha",
        tickformat=".4f",
        row=1,
        col=2,
    )
    figure.update_yaxes(
        title_text="centered radiality", row=1, col=1
    )
    figure.update_layout(
        template="plotly_white",
        title=(
            "Centered radiality vs alpha<br>"
            "<sup>centered radiality = total length / cumulative travel; "
            "1 at the satellite tree</sup>"
        ),
        hovermode="closest",
        dragmode="zoom",
        margin=dict(l=70, r=30, t=100, b=60),
        showlegend=False,
        autosize=True,
    )

    payloads = [
        summary["actual_payload"] for summary in summaries
    ]
    trees_by_trace = {
        "Raw alpha": payloads,
        "Normalized alpha": payloads,
    }
    trees_titles_by_trace = {
        "Raw alpha": [
            f"{summary['plant']}  actual RSA  (raw alpha)"
            for summary in summaries
        ],
        "Normalized alpha": [
            f"{summary['plant']}  actual RSA  "
            "(normalized alpha)"
            for summary in summaries
        ],
    }
    post_script = visual_js.tree_hover_script(
        [],
        None,
        trees_trace_name="Actual RSA",
        actual_trace_name="Actual RSA",
        trees_title_prefix="Actual RSA",
        actual_title="Actual RSA",
        trees_by_trace=trees_by_trace,
        trees_titles_by_trace=trees_titles_by_trace,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
        post_script=post_script,
    )
    print(f"Saved HTML figure: {destination}")
    return figure


def plot_centered_radiality_vs_alphas_html(
    graph_list, dest="output/centered_radiality_vs_alphas.html"
):
    """Collect re-optimized alphas and plot centered radiality vs both."""
    _, summaries = collect_excess_best_reoptimized_rows(graph_list)
    return _plot_centered_radiality_vs_alphas_html(
        summaries, dest=dest
    )


def plot_excess_best_reoptimized_alpha_bundle(
    graph_list,
    front_dest=(
        "output/"
        "excess_best_reoptimized_alpha_vs_refined_radiality.html"
    ),
    scatter_dest=(
        "output/"
        "actual_alpha_raw_vs_excess_best_reoptimized.html"
    ),
    fronts_dest="output/excess_best_fronts_all_plants.html",
    centered_dest="output/centered_radiality_vs_alphas.html",
):
    """Write the front comparison, actual-alpha scatter, and common fronts."""
    rows, summaries = collect_excess_best_reoptimized_rows(graph_list)
    _plot_excess_best_reoptimized_rows_html(
        rows, dest=front_dest
    )
    _plot_actual_alpha_scatter_html(
        summaries, dest=scatter_dest
    )
    _plot_excess_best_fronts_html(
        rows, summaries, dest=fronts_dest
    )
    _plot_centered_radiality_vs_alphas_html(
        summaries, dest=centered_dest
    )
    return summaries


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


def clustering_3d_ramosity_rows(graph_list):
    """Collect (L/L_best, D_avg/D_sat, ramosity) for well-developed RSAs."""
    rows = []
    for G in graph_list:
        critical_nodes = pareto_functions.get_critical_nodes(G)
        n_tips = len(critical_nodes) - 1
        if n_tips < MIN_WELL_DEVELOPED_TIPS:
            continue
        straight = pareto_functions.straighten_tree(G)
        length, travel = pareto_functions.graph_costs(
            straight, critical_nodes=critical_nodes
        )
        l_best = critical_node_mst_length(G, critical_nodes)
        d_sat = satellite_average_travel(G, critical_nodes)
        ramosity = quantify.ramosity(straight)
        centered = quantify.centered_ramosity(straight)
        if (
            not np.isfinite(length)
            or not np.isfinite(travel)
            or not np.isfinite(l_best)
            or not np.isfinite(d_sat)
            or l_best <= 0
            or d_sat <= 0
            or not np.isfinite(ramosity)
        ):
            continue
        label = graph_label(G)
        rows.append(
            {
                "label": label,
                "n_tips": n_tips,
                "L_norm": float(length / l_best),
                "D_norm": float(travel / d_sat),
                "ramosity": float(ramosity),
                "centered_ramosity": (
                    float(centered)
                    if np.isfinite(centered)
                    else float("nan")
                ),
                "payload": quantify._tree_hover_payload(
                    straight, None, None
                ),
            }
        )
    return rows


def _clip_convex_polygon_halfspace(polygon, a, b):
    """Clip a convex 2-D polygon to ``a[0] * x + a[1] * y <= b``."""
    if len(polygon) < 3:
        return []

    result = []
    previous = polygon[-1]
    previous_value = a[0] * previous[0] + a[1] * previous[1] - b
    for current in polygon:
        current_value = a[0] * current[0] + a[1] * current[1] - b
        if current_value <= 1e-12:
            if previous_value > 1e-12:
                fraction = previous_value / (previous_value - current_value)
                result.append(
                    (
                        previous[0] + fraction * (current[0] - previous[0]),
                        previous[1] + fraction * (current[1] - previous[1]),
                    )
                )
            result.append(current)
        elif previous_value <= 1e-12:
            fraction = previous_value / (previous_value - current_value)
            result.append(
                (
                    previous[0] + fraction * (current[0] - previous[0]),
                    previous[1] + fraction * (current[1] - previous[1]),
                )
            )
        previous = current
        previous_value = current_value

    cleaned = []
    for point in result:
        if not cleaned or (
            abs(point[0] - cleaned[-1][0]) > 1e-12
            or abs(point[1] - cleaned[-1][1]) > 1e-12
        ):
            cleaned.append(point)
    if len(cleaned) > 1 and (
        abs(cleaned[0][0] - cleaned[-1][0]) <= 1e-12
        and abs(cleaned[0][1] - cleaned[-1][1]) <= 1e-12
    ):
        cleaned.pop()
    return cleaned


def _clustering_bisector_patch(
    centroid_a, centroid_b, other_centroids, lower, upper
):
    """Return the bisector face between two centroids inside a 3-D box.

    The full bisector plane is first clipped to the data box.  It is then
    clipped by every other centroid's half-space so that the displayed sheet
    is the actual Voronoi face rather than an overlapping cross-section.
    The result is an ordered convex polygon.
    """
    centroid_a = np.asarray(centroid_a, dtype=float)
    centroid_b = np.asarray(centroid_b, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    normal = centroid_b - centroid_a
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        return None
    normal = normal / norm
    center = 0.5 * (centroid_a + centroid_b)

    # The twelve box edges, each obtained by holding two coordinates fixed
    # and walking the third from its lower to its upper bound.
    intersections = []
    for axis in range(3):
        other_axes = [index for index in range(3) if index != axis]
        for mask in range(4):
            start = lower.copy()
            end = lower.copy()
            for bit, other in enumerate(other_axes):
                value = upper[other] if (mask >> bit) & 1 else lower[other]
                start[other] = value
                end[other] = value
            start[axis] = lower[axis]
            end[axis] = upper[axis]

            d_start = float(normal @ (start - center))
            d_end = float(normal @ (end - center))
            if abs(d_end - d_start) < 1e-15:
                continue
            fraction = -d_start / (d_end - d_start)
            if -1e-9 <= fraction <= 1.0 + 1e-9:
                point = start + fraction * (end - start)
                if not any(
                    np.allclose(point, existing, atol=1e-9, rtol=0.0)
                    for existing in intersections
                ):
                    intersections.append(point)

    if len(intersections) < 3:
        return None

    points = np.vstack(intersections)
    polygon_center = points.mean(axis=0)
    reference = (
        np.array([1.0, 0.0, 0.0])
        if abs(normal[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(normal, reference)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-12:
        return None
    u = u / u_norm
    v = np.cross(normal, u)
    angles = np.arctan2(
        (points - polygon_center) @ v,
        (points - polygon_center) @ u,
    )
    points = points[np.argsort(angles)]

    # Work in the plane's local 2-D coordinates while clipping by the
    # remaining bisector half-spaces.
    coords = np.column_stack(
        ((points - polygon_center) @ u, (points - polygon_center) @ v)
    )
    for other in other_centroids:
        other = np.asarray(other, dtype=float)
        direction = other - centroid_a
        offset = 0.5 * (
            float(other @ other) - float(centroid_a @ centroid_a)
        )
        clipped = _clip_convex_polygon_halfspace(
            [tuple(point) for point in coords],
            (float(direction @ u), float(direction @ v)),
            offset - float(direction @ polygon_center),
        )
        if len(clipped) < 3:
            return None
        coords = np.asarray(clipped, dtype=float)

    return (
        polygon_center
        + coords[:, 0, None] * u
        + coords[:, 1, None] * v
    )


def plot_clustering_3d_ramosity_html(
    graph_list,
    dest="output/clustering_3d_ramosity.html",
    n_clusters=None,
    k_range=(2, 8),
):
    """Write a 3-D Ward clustering view with Ramosity as the z axis.

    The Voronoi cell boundaries are represented as finite,
    semi-transparent 2-D patches of the bisector planes between adjacent
    cluster centroids.  The clustering itself uses raw Euclidean distance
    in (L/L_best, D_avg/D_sat, Ramosity).
    """
    import plotly.graph_objects as go
    from scipy.spatial import Voronoi

    rows = clustering_3d_ramosity_rows(graph_list)
    if len(rows) < 2:
        raise ValueError("Need at least two valid RSAs for clustering.")

    features = np.array(
        [[row["L_norm"], row["D_norm"], row["ramosity"]] for row in rows],
        dtype=float,
    )
    result = quantify_cos.ward_cluster(
        features,
        n_clusters=n_clusters,
        k_range=k_range,
        standardize=False,
    )

    palette = visual_js.cluster_palette(max(result.n_clusters, 1))
    if len(palette) < result.n_clusters:
        palette = (palette * result.n_clusters)[: result.n_clusters]

    figure = go.Figure()

    # 2-D Voronoi faces in 3-D: bisector planes clipped to the data box.
    centroids = np.asarray(result.centroids, dtype=float)
    feature_min = features.min(axis=0)
    feature_max = features.max(axis=0)
    spans = feature_max - feature_min
    padding = np.where(spans > 0, spans * 0.08, 1e-3)
    lower = feature_min - padding
    upper = feature_max + padding
    # Ramosity is bounded in [0, 1]; keep the displayed box inside that range.
    lower[2] = max(0.0, lower[2])
    upper[2] = min(1.0, upper[2])

    if result.n_clusters > 1:
        try:
            pairs = {
                tuple(sorted(pair))
                for pair in Voronoi(centroids).ridge_points
            }
        except Exception:
            pairs = set()
        if not pairs:
            pairs = {
                (i, j)
                for i in range(result.n_clusters)
                for j in range(i + 1, result.n_clusters)
            }
        first_plane = True
        for i, j in sorted(pairs):
            other_centroids = [
                centroids[index]
                for index in range(result.n_clusters)
                if index not in (i, j)
            ]
            vertices = _clustering_bisector_patch(
                centroids[i],
                centroids[j],
                other_centroids,
                lower,
                upper,
            )
            if vertices is None:
                continue
            count = len(vertices)
            figure.add_trace(
                go.Mesh3d(
                    x=vertices[:, 0],
                    y=vertices[:, 1],
                    z=vertices[:, 2],
                    i=[0] * (count - 2),
                    j=list(range(1, count - 1)),
                    k=list(range(2, count)),
                    color="#6f7f8f",
                    opacity=0.20,
                    flatshading=True,
                    lighting=dict(
                        ambient=1.0,
                        diffuse=0.0,
                        specular=0.0,
                    ),
                    name="Voronoi bisector planes",
                    showlegend=first_plane,
                    legendgroup="planes",
                    hoverinfo="skip",
                )
            )
            first_plane = False

    trees_by_trace = {}
    titles_by_trace = {}
    for cluster in range(result.n_clusters):
        indices = np.where(result.labels == cluster)[0]
        if len(indices) == 0:
            continue
        color = palette[cluster % len(palette)]
        subset = [rows[index] for index in indices]
        cluster_name = f"Cluster {cluster + 1}"
        customdata = [
            [
                row["label"],
                cluster + 1,
                row["L_norm"],
                row["D_norm"],
                row["ramosity"],
                row["centered_ramosity"],
                row["n_tips"],
            ]
            for row in subset
        ]
        figure.add_trace(
            go.Scatter3d(
                x=[row["L_norm"] for row in subset],
                y=[row["D_norm"] for row in subset],
                z=[row["ramosity"] for row in subset],
                mode="markers",
                name=cluster_name,
                marker=dict(
                    color=color,
                    size=6,
                    opacity=0.95,
                    line=dict(width=0),
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "cluster: %{customdata[1]}<br>"
                    "L / L_best: %{customdata[2]:.4f}<br>"
                    "(D/N) / D_sat: %{customdata[3]:.4f}<br>"
                    "Ramosity: %{customdata[4]:.4f}<br>"
                    "Centered Ramosity: %{customdata[5]:.4f}<br>"
                    "tips: %{customdata[6]}<extra></extra>"
                ),
            )
        )
        trees_by_trace[cluster_name] = [
            row["payload"] for row in subset
        ]
        titles_by_trace[cluster_name] = [
            f"{row['label']} · R={row['ramosity']:.3f}"
            for row in subset
        ]

    figure.add_trace(
        go.Scatter3d(
            x=centroids[:, 0],
            y=centroids[:, 1],
            z=centroids[:, 2],
            mode="markers",
            name="Centroids",
            marker=dict(
                symbol="x",
                size=7,
                color="#111111",
                line=dict(width=0),
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    sizes = np.bincount(result.labels, minlength=result.n_clusters)
    size_text = ", ".join(
        f"C{i + 1}:{int(size)}" for i, size in enumerate(sizes)
    )
    silhouette = (
        f"{result.silhouette:.3f}"
        if result.silhouette is not None
        and np.isfinite(result.silhouette)
        else "NA"
    )
    figure.update_layout(
        template="plotly_white",
        title=dict(
            text=(
                "3-D Ward clustering of RSAs"
                "<br><sup>"
                f"x = L / L_best; y = (D/N) / D_sat; z = Ramosity; "
                f"raw Euclidean distance; k = {result.n_clusters}; "
                f"silhouette = {silhouette}; sizes: {size_text}; "
                "axes span the observed ranges; gray sheets are 2-D "
                "bisector planes clipped to the data box; "
                "hover for RSA; hold left click for 3×"
                "</sup>"
            ),
            x=0.5,
            xanchor="center",
        ),
        scene=dict(
            xaxis=dict(
                title="L / L_best",
                range=[float(lower[0]), float(upper[0])],
            ),
            yaxis=dict(
                title="(D/N) / D_sat",
                range=[float(lower[1]), float(upper[1])],
            ),
            zaxis=dict(
                title="Ramosity",
                range=[float(lower[2]), float(upper[2])],
            ),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        ),
        legend=dict(
            title="cluster",
            font=dict(size=10),
            x=1.0,
            y=1.0,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(l=40, r=180, t=100, b=20),
        height=820,
        autosize=True,
    )

    post_script = visual_js.tree_hover_script(
        [],
        None,
        trees_trace_name="",
        actual_trace_name="",
        trees_title_prefix="",
        actual_title="",
        trees_by_trace=trees_by_trace,
        trees_titles_by_trace=titles_by_trace,
    )
    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    plotly_js = destination.parent / "plotly.min.js"
    if not plotly_js.exists():
        from plotly.offline import get_plotlyjs

        plotly_js.write_text(get_plotlyjs(), encoding="utf-8")
    figure.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
        post_script=post_script,
    )
    print(
        f"wrote {destination} · k={result.n_clusters} · "
        f"silhouette={silhouette}",
        flush=True,
    )
    return destination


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
        "--normalization-example",
        action="store_true",
        help="Show two four-tip RSAs whose length ordering inverts under normalization.",
    )
    parser.add_argument(
        "--normalized-objective-space",
        action="store_true",
        help=(
            "Plot all well-developed plants' fronts and random RSAs in "
            "longest-path-normalized objective space."
        ),
    )
    parser.add_argument(
        "--alpha-scaling-boxplots",
        action="store_true",
        help=(
            "Compute alpha, scaling distance, and region sampling for each "
            "plant, then draw boxplots."
        ),
    )
    parser.add_argument(
        "--global-alpha-boxplot",
        action="store_true",
        help="Draw only the global alpha boxplot, without region sampling.",
    )
    parser.add_argument(
        "--global-alpha-html",
        action="store_true",
        help="Also write an interactive HTML global-alpha boxplot.",
    )
    parser.add_argument(
        "--alpha-epsilon-radial",
        action="store_true",
        help=(
            "Plot alpha as an angle on a quarter-circle and scaling distance "
            "as the radius r / epsilon."
        ),
    )
    parser.add_argument(
        "--alpha-epsilon-html",
        action="store_true",
        help="Also write an interactive HTML alpha/epsilon radial plot.",
    )
    parser.add_argument(
        "--ramosity-front-test",
        action="store_true",
        help=(
            "Generate each plant's front and test whether ramosity is "
            "strictly increasing with alpha."
        ),
    )
    parser.add_argument(
        "--front-ramosity-html",
        action="store_true",
        help=(
            "Write the combined interactive front-ramosity-vs-alpha HTML "
            "for all plants."
        ),
    )
    parser.add_argument(
        "--front-radiality-html",
        action="store_true",
        help=(
            "Write the combined interactive front-radiality-vs-alpha HTML "
            "for all plants."
        ),
    )
    parser.add_argument(
        "--front-refined-radiality-html",
        action="store_true",
        help=(
            "Write the combined interactive refined-radiality-vs-alpha "
            "HTML for all plants."
        ),
    )
    parser.add_argument(
        "--radiality-refined-nonmonotonic-html",
        action="store_true",
        help=(
            "Write an HTML comparing radiality and refined radiality for "
            "plants whose refined radiality is non-monotonic."
        ),
    )
    parser.add_argument(
        "--refined-radiality-vs-length-travel-html",
        action="store_true",
        help=(
            "Write a scatter plot of refined radiality against total "
            "length / cumulative travel for all front points."
        ),
    )
    parser.add_argument(
        "--excess-best-alpha-html",
        action="store_true",
        help=(
            "Write refined radiality vs original and excess-over-best "
            "normalized alpha for all plants."
        ),
    )
    parser.add_argument(
        "--excess-best-reoptimized-alpha-html",
        action="store_true",
        help=(
            "Re-optimize the front with excess-over-best objectives and "
            "plot original vs normalized alpha against refined radiality."
        ),
    )
    parser.add_argument(
        "--excess-best-alpha-bundle",
        action="store_true",
        help=(
            "Re-optimize the excess-over-best front once and write both "
            "the front comparison and the actual-alpha scatter HTMLs."
        ),
    )
    parser.add_argument(
        "--excess-best-fronts-html",
        action="store_true",
        help=(
            "Write all plants' Pareto fronts in excess-over-best space."
        ),
    )
    parser.add_argument(
        "--radiality-vs-centered-html",
        action="store_true",
        help=(
            "Scatter actual RSA radiality against centered radiality."
        ),
    )
    parser.add_argument(
        "--radiality-vs-inverse-centered-html",
        action="store_true",
        help=(
            "Scatter actual RSA radiality against inverse centered "
            "radiality."
        ),
    )
    parser.add_argument(
        "--centered-radiality-vs-alpha-html",
        action="store_true",
        help=(
            "Scatter centered radiality against raw alpha and "
            "re-optimized normalized alpha."
        ),
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=3000,
        help="Number of region-classification samples per plant.",
    )
    parser.add_argument(
        "--region-factor",
        type=float,
        default=1.0,
        help="Region-classification ellipse factor.",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help="Output path for the scatterplot.",
    )
    parser.add_argument(
        "--clustering-3d",
        action="store_true",
        help=(
            "Write a 3-D Ward clustering page using Ramosity as the z "
            "axis and 2-D Voronoi bisector planes."
        ),
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=0,
        help="Fixed number of clusters for --clustering-3d (0 = auto).",
    )
    args = parser.parse_args()

    if args.clustering_3d:
        dest = args.dest or "output/clustering_3d_ramosity.html"
        plot_clustering_3d_ramosity_html(
            graphs,
            dest=dest,
            n_clusters=args.clusters or None,
        )
        return

    if args.front_ramosity_html:
        dest = args.dest or "output/front_ramosity_all_plants.html"
        plot_front_ramosity_html(graphs, dest=dest)
        return

    if args.front_radiality_html:
        dest = args.dest or "output/front_radiality_all_plants.html"
        plot_front_radiality_html(graphs, dest=dest)
        return

    if args.front_refined_radiality_html:
        dest = (
            args.dest
            or "output/front_refined_radiality_all_plants.html"
        )
        plot_front_refined_radiality_html(graphs, dest=dest)
        return

    if args.radiality_refined_nonmonotonic_html:
        dest = (
            args.dest
            or "output/radiality_refined_nonmonotonic.html"
        )
        plot_radiality_refined_nonmonotonic_html(graphs, dest=dest)
        return

    if args.refined_radiality_vs_length_travel_html:
        dest = (
            args.dest
            or "output/refined_radiality_vs_length_travel.html"
        )
        plot_refined_radiality_vs_length_travel_html(
            graphs, dest=dest
        )
        return

    if args.excess_best_alpha_html:
        dest = (
            args.dest
            or "output/excess_best_alpha_vs_refined_radiality.html"
        )
        plot_excess_best_alpha_vs_refined_radiality_html(
            graphs, dest=dest
        )
        return

    if args.excess_best_reoptimized_alpha_html:
        dest = (
            args.dest
            or (
                "output/"
                "excess_best_reoptimized_alpha_vs_refined_radiality.html"
            )
        )
        plot_excess_best_reoptimized_alpha_vs_refined_radiality_html(
            graphs, dest=dest
        )
        return

    if args.excess_best_alpha_bundle:
        plot_excess_best_reoptimized_alpha_bundle(graphs)
        return

    if args.excess_best_fronts_html:
        dest = (
            args.dest
            or "output/excess_best_fronts_all_plants.html"
        )
        plot_excess_best_fronts_html(graphs, dest=dest)
        return

    if args.radiality_vs_centered_html:
        dest = args.dest or "output/radiality_vs_centered.html"
        plot_radiality_vs_centered_html(graphs, dest=dest)
        return

    if args.radiality_vs_inverse_centered_html:
        dest = (
            args.dest
            or "output/radiality_vs_inverse_centered.html"
        )
        plot_radiality_vs_inverse_centered_html(graphs, dest=dest)
        return

    if args.centered_radiality_vs_alpha_html:
        dest = (
            args.dest
            or "output/centered_radiality_vs_alphas.html"
        )
        plot_centered_radiality_vs_alphas_html(
            graphs, dest=dest
        )
        return

    if args.ramosity_front_test:
        dest_dir = args.dest or "output"
        test_ramosity_monotonicity(graphs, dest_dir=dest_dir)
        return

    if args.alpha_epsilon_radial:
        dest = args.dest or "output/alpha_epsilon_radial.png"
        html_dest = (
            "output/alpha_epsilon_radial.html"
            if args.alpha_epsilon_html
            else None
        )
        plot_alpha_epsilon_radial(
            graphs,
            dest=dest,
            html_dest=html_dest,
        )
        return

    if args.global_alpha_boxplot:
        dest = args.dest or "output/global_alpha_only_boxplot.png"
        html_dest = (
            "output/global_alpha_only_boxplot.html"
            if args.global_alpha_html
            else None
        )
        plot_global_alpha_boxplot(
            graphs,
            dest=dest,
            html_dest=html_dest,
        )
        return

    if args.alpha_scaling_boxplots:
        rows = collect_alpha_scaling_sampling(
            graphs,
            n_samples=args.n_samples,
            region_factor=args.region_factor,
            min_all_tips=args.min_tips,
        )
        write_alpha_scaling_sampling_csv(
            rows, "output/alpha_scaling_sampling.csv"
        )
        dest = args.dest or "output/alpha_scaling_sampling_boxplots.png"
        _plot_alpha_scaling_sampling_boxplots_from_rows(
            rows,
            dest=dest,
            n_samples=args.n_samples,
            region_factor=args.region_factor,
        )
        _plot_individual_alpha_boxplots_from_rows(
            rows,
            dest_dir=Path(dest).parent,
            n_samples=args.n_samples,
            region_factor=args.region_factor,
        )
        return

    if args.normalized_objective_space:
        n_random = args.n_random or 200
        rows = collect_normalized_objective_spaces(
            graphs,
            min_all_tips=args.min_tips,
            n_random=n_random,
        )
        dest = args.dest or "output/normalized_objective_space.html"
        plot_normalized_objective_spaces_html(rows, dest=dest)
        return

    if args.normalization_example:
        dest = args.dest or "output/normalized_length_example.png"
        example_length_normalization_inversion(dest=dest)
        return

    if args.normalized_scaling:
        rows = collect_normalized_scaling_comparison(
            graphs,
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
            graphs,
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
