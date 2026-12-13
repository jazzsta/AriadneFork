"""Analysis workflows for Ariadne RSAs.

This module is the orchestration layer for both pipelines:

- the single-RSA pipeline combines measurements from
  :mod:`ariadne_roots.quantify` with Pareto fronts and random baselines from
  :mod:`ariadne_roots.pareto_functions`;
- the multi-RSA pipeline calls the statistical layer in
  :mod:`ariadne_roots.quantify_cos` and renders reports with
  :mod:`ariadne_roots.visual_js`.

Individual measurements remain in ``quantify``, common-objective-space
statistics remain in ``quantify_cos``, and Plotly/HTML/JavaScript construction
remains in ``visual_js``.
"""

from __future__ import annotations

import copy
import csv
import logging
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np
from scipy.spatial import ConvexHull

from ariadne_roots import quantify, visual_js
from ariadne_roots.pareto_functions import (
    DEFAULT_FRONT_ALPHAS,
    _tree_hover_payload,
    common_space_references,
    get_critical_nodes,
    graph_costs,
    pareto_front_3d_path_tortuosity,
    pareto_front_excess_best,
    point_dist,
    random_steiner_wrapper_analytical,
    random_tree_3d_path_tortuosity,
    straighten_tree,
)
from ariadne_roots.quantify import (
    DEFAULT_N_RANDOM,
    calc_len_LRs,
    calc_len_LRs_with_distances,
    calc_len_PR,
    calc_zones,
    calculate_distance,
    calculate_tradeoff,
    centered_ramosity,
    distance_from_front,
    distance_from_front_3d,
    estimate_rounds_for_region,
    find_lowermost_node_of_primary_root,
    ramosity,
)
from ariadne_roots.visual_js import save_sampling_html


REGION_CLASSIFICATION_FIELDS = (
    "mean_rounds_normalized",
    "ci_low_normalized",
    "ci_high_normalized",
    "local_mean_alpha",
    "local_alpha_ci_low",
    "local_alpha_ci_high",
)

# Measurements derived directly from the digitized graph. These are written to
# report_rsa_*.csv and do not use the straightened RSA or the Pareto front.
RSA_MEASUREMENT_FIELDS = (
    "Total root length (digitized)",
    "Number of tips",
    "Travel distance (digitized)",
    "PR length",
    "PR_minimal_length",
    "Basal Zone length",
    "Branched Zone length",
    "Apical Zone length",
    "Mean LR lengths",
    "Mean LR minimal lengths",
    "Median LR lengths",
    "Median LR minimal lengths",
    "sum LR minimal lengths",
    "Mean LR angles",
    "Median LR angles",
    "LR count",
    "LR density",
    "Branched Zone density",
    "LR lengths",
    "LR angles",
    "LR minimal lengths",
    "Barycenter x displacement",
    "Barycenter y displacement",
    "Total minimal Distance",
    "Tortuosity",
    "Convex Hull Area",
    "Ramosity",
    "Centered Ramosity",
)

# Measurements derived from the straightened RSA, the Pareto front, and the
# random baselines. These are written to report_pareto_*.csv.
PARETO_ANALYSIS_FIELDS = (
    "Total root length",
    "Number of tips",
    "Travel distance",
    "alpha",
    "scaling distance to front",
    "Total root length (random)",
    "Travel distance (random)",
    "alpha (random)",
    "scaling (random)",
    "Tradeoff",
    "L_mst",
    "D_sat",
    "L_steiner",
    "D_frontsat",
    "Steiner_length",
    "Steiner_distance",
    "Satellite_length",
    "Satellite_distance",
    "Length_ratio",
    "Distance_ratio",
    "Ramosity (straightened)",
    "Centered Ramosity (straightened)",
) + REGION_CLASSIFICATION_FIELDS

# Internal result keys use the unambiguous "(digitized)" / straightened names.
# The CSV reports use the shorter public names shown here.
_RSA_OUTPUT_NAMES = {
    "Total root length (digitized)": "Total root length",
    "Travel distance (digitized)": "Average travel distance",
}
_PARETO_OUTPUT_NAMES = {
    "Total root length": "Total root length (straightened)",
    "Travel distance": "Average travel distance (straightened)",
    "Travel distance (random)": "Average travel distance (random)",
}


def split_analysis_results(results):
    """Split analyze() output into digitized-RSA and Pareto result dictionaries.

    ``filename`` is not included; the caller should add it to both returned
    dictionaries. 3D results are handled as a separate report by the caller.
    """
    rsa_results = {}
    for field in RSA_MEASUREMENT_FIELDS:
        if field in results:
            rsa_results[_RSA_OUTPUT_NAMES.get(field, field)] = results[field]

    pareto_results = {}
    for field in PARETO_ANALYSIS_FIELDS:
        if field in results:
            pareto_results[_PARETO_OUTPUT_NAMES.get(field, field)] = results[field]

    return rsa_results, pareto_results


def pareto_calcs(
    H,
    n_random=DEFAULT_N_RANDOM,
    tree_payloads=None,
    min_length=None,
    multiple_base_connections=False,
    front_progress_callback=None,
):
    """Perform Pareto-related calculations.

    The analytical tip-preserving Steiner front is computed with the rigid
    greedy generator. Travel distance is the average base-to-tip path length.
    The analytical randomized Steiner baseline requires an undirected graph.
    A converted copy is used so the caller's graph is not modified.

    Args:
        H: NetworkX graph representing the root system (directed or undirected).
        n_random: Number of analytical random trees used for the baseline.
        tree_payloads: Optional mutable dict. When provided, it is filled with
            compact ``"front"``, ``"actual"``, and ``"randoms"`` tree payloads
            for HTML hover panels. It does not affect the CSV results.
        multiple_base_connections: If True, add direct base-to-tip
            attachments as candidates at every step. The number of base
            children is not fixed; non-base attachments remain binary.
        front_progress_callback: Optional callable(done, total, label) passed
            to the 2D front generator.

    Returns:
        results, front, randoms
    """
    H_pareto = H.to_undirected()

    front_tree_payloads = {} if tree_payloads is not None else None

    front, actual = pareto_front_excess_best(
        H_pareto,
        tree_payloads=front_tree_payloads,
        min_length=min_length,
        multiple_base_connections=multiple_base_connections,
        progress_callback=front_progress_callback,
    )

    if tree_payloads is not None:
        ordered_keys = sorted(front, key=lambda alpha: front[alpha][0])
        tree_payloads["front"] = [
            front_tree_payloads[alpha]
            for alpha in ordered_keys
            if alpha in front_tree_payloads
        ]
    mactual, sactual = actual
    critical_nodes = get_critical_nodes(H_pareto)
    n_tips = len(critical_nodes) - 1
    l_mst, d_sat = common_space_references(H_pareto, critical_nodes)

    # calculate_tradeoff uses only the greedy front corners. L_mst and D_sat
    # remain the common-space references for plots, sampling, and infimums.
    tradeoff_info = calculate_tradeoff(front, actual)

    plant_alpha, plant_scaling = distance_from_front(front, actual)

    randoms, random_trees = random_steiner_wrapper_analytical(
        H_pareto,
        n_random,
        optimization_rounds=0,
        min_length=min_length,
        multiple_base_connections=multiple_base_connections,
        l_mst=l_mst,
        d_sat=d_sat,
    )

    straight = straighten_tree(H_pareto)
    if tree_payloads is not None:
        tree_payloads["actual"] = _tree_hover_payload(
            straight, None, None
        )
        tree_payloads["randoms"] = [
            _tree_hover_payload(tree, None, None)
            for tree in random_trees
        ]

    # centroid of randoms
    if randoms:
        mrand = float(np.mean([x[0] for x in randoms]))
        srand = float(np.mean([x[1] for x in randoms]))
        rand_alpha, rand_scaling = distance_from_front(front, (mrand, srand))
    else:
        mrand = float("nan")
        srand = float("nan")
        rand_alpha = float("nan")
        rand_scaling = float("nan")

    # assemble dict for export
    results = {
        "Total root length": float(mactual),
        "Number of tips": int(n_tips),
        "Travel distance": float(sactual),
        "alpha": float(plant_alpha),
        "scaling distance to front": float(plant_scaling),
        "Total root length (random)": mrand,
        "Travel distance (random)": srand,
        "alpha (random)": float(rand_alpha),
        "scaling (random)": float(rand_scaling),
        "L_mst": float(l_mst),
        "D_sat": float(d_sat),
        "Ramosity (straightened)": float(
            ramosity(straight)
        ),
        "Centered Ramosity (straightened)": float(
            centered_ramosity(straight)
        ),
    }

    # Merge tradeoff metrics into results
    results.update(tradeoff_info)

    return results, front, randoms


def pareto_calcs_3d_path_tortuosity(H, progress_callback=None):
    """Perform Pareto-related calculations using 3D Pareto Front with path tortuosity.

    Uses the multiplicative ε-indicator to measure distance from the Pareto front.
    Returns interpolated (α, β, γ) parameters and epsilon components.

    Args:
        H (nx.Graph): NetworkX graph representing the root system.
        progress_callback: Optional callable(done, total, label) passed to the
            3D front generator.

    Returns:
        tuple: (results_dict, front, randoms) where results_dict contains:
            - Total root length, Travel distance, Path tortuosity (actual tree)
            - alpha_3d, beta_3d, gamma_3d (interpolated Pareto weights)
            - epsilon_3d (multiplicative ε-indicator)
            - epsilon_3d_material/transport/coverage (ratio components)
            - Same fields for random trees with "(random)" suffix
            - Corner costs: Steiner_*_3d, Satellite_*_3d, Coverage_*_3d
    """
    # Calculate the Pareto front using the 3D path tortuosity
    front, actual = pareto_front_3d_path_tortuosity(
        H, progress_callback=progress_callback
    )
    # Extract the actual tree values
    # mactual is the total root length, sactual is the total travel distance, and pactual is the path tortuosity
    mactual, sactual, pactual = actual

    # Calculate the epsilon indicator and interpolated (alpha, beta, gamma)
    plant_result = distance_from_front_3d(front, actual)

    # Generate random trees
    randoms = random_tree_3d_path_tortuosity(H)

    # Calculate the mean costs of the random trees
    mrand = float(np.mean([x[0] for x in randoms]))
    srand = float(np.mean([x[1] for x in randoms]))
    prand = float(np.mean([x[2] for x in randoms]))

    # Calculate epsilon indicator for the random tree centroid
    rand_result = distance_from_front_3d(front, (mrand, srand, prand))

    # Extract corner costs from plant_result (same for both calls)
    corner_costs = plant_result["corner_costs"]

    # Assemble the results dictionary with _3d suffix for 3D-specific fields
    results = {
        # Actual tree measurements (same names as 2D for shared fields)
        "Total root length": float(mactual),
        "Travel distance": float(sactual),
        "Path tortuosity": float(pactual),
        # Interpolated Pareto parameters
        "alpha_3d": plant_result["alpha"],
        "beta_3d": plant_result["beta"],
        "gamma_3d": plant_result["gamma"],
        # Epsilon indicator (distance from front)
        "epsilon_3d": plant_result["epsilon"],
        # Epsilon components (which dimension drives epsilon)
        "epsilon_3d_material": plant_result["epsilon_components"]["material"],
        "epsilon_3d_transport": plant_result["epsilon_components"]["transport"],
        "epsilon_3d_coverage": plant_result["epsilon_components"]["coverage"],
        # Random tree measurements
        "Total root length (random)": mrand,
        "Travel distance (random)": srand,
        "Path tortuosity (random)": prand,
        # Random tree Pareto parameters
        "alpha_3d (random)": rand_result["alpha"],
        "beta_3d (random)": rand_result["beta"],
        "gamma_3d (random)": rand_result["gamma"],
        "epsilon_3d (random)": rand_result["epsilon"],
        # Random tree epsilon components
        "epsilon_3d_material (random)": rand_result["epsilon_components"]["material"],
        "epsilon_3d_transport (random)": rand_result["epsilon_components"]["transport"],
        "epsilon_3d_coverage (random)": rand_result["epsilon_components"]["coverage"],
        # Corner architecture reference costs
        "Steiner_length_3d": corner_costs["steiner"][0],
        "Steiner_distance_3d": corner_costs["steiner"][1],
        "Steiner_tortuosity_3d": corner_costs["steiner"][2],
        "Satellite_length_3d": corner_costs["satellite"][0],
        "Satellite_distance_3d": corner_costs["satellite"][1],
        "Satellite_tortuosity_3d": corner_costs["satellite"][2],
        "Coverage_length_3d": corner_costs["coverage"][0],
        "Coverage_distance_3d": corner_costs["coverage"][1],
        "Coverage_tortuosity_3d": corner_costs["coverage"][2],
    }

    return results, front, randoms


def analyze(
    G,
    enable_3d=True,
    n_random=DEFAULT_N_RANDOM,
    tree_payloads=None,
    min_length=None,
    multiple_base_connections=False,
    front_progress_callback=None,
):
    """Report basic root metrics for a given graph.

    Args:
        G: NetworkX graph representing the root system.
        enable_3d: If True, compute 3D Pareto analysis (slower).
                   If False, return empty 3D results.
        n_random: Number of analytical random trees used for the 2D
                  random baseline.
        tree_payloads: Optional mutable dict filled with compact actual/random
                  tree payloads for the interactive Pareto HTML hover panel.
        multiple_base_connections: If True, allow multiple connections to
                  the root base in the analytical front, random baseline,
                  and region-classification sampler. The 3D
                  path-tortuosity pipeline is skipped because it does not
                  support that structure.
        front_progress_callback: Optional callable(done, total, label) invoked
                  during 2D and 3D front generation.

    Returns:
        Tuple of (results, front, randoms, results_3d, front_3d, randoms_3d).
        When enable_3d=False, results_3d, front_3d, randoms_3d are empty.
    """
    # check that graph is indeed a tree (acyclic, undirected, connected)
    assert nx.is_tree(G)

    # independent deep copy of G, with LRs below threshold excluded
    H = copy.deepcopy(G)

    # find top ("root") node
    for node in H.nodes(data="pos"):
        if node[1] == [0, 0]:
            root_node = node[0]
    # the pareto functions are hardcoded to assume node 0 is the top.

    assert root_node == 0

    # Digitized costs for report_rsa_*.csv. These use every traced segment and
    # are not based on the straightened network. Set the weights explicitly so
    # these values match the 3D actual-tree costs, which use the same graph.
    for u, v in H.edges():
        H[u][v]["weight"] = point_dist(
            H.nodes[u]["pos"], H.nodes[v]["pos"]
        )
    digitized_root_length, digitized_average_travel_distance = graph_costs(
        H, critical_nodes=get_critical_nodes(H)
    )
    digitized_ramosity = ramosity(H)
    digitized_centered_ramosity = centered_ramosity(H)

    # PR len
    len_PR = calc_len_PR(H, root_node)
    # print('PR length is:', len_PR)

    # LR len/number
    LR_info = calc_len_LRs(H)
    num_LRs = len(LR_info)
    lens_LRs = [x[0] for x in LR_info.values()]
    angles_LRs = [x[1] for x in LR_info.values()]
    # print('LR lengths are:', lens_LRs)
    # print('Set point angles are:', angles_LRs)

    # primary LR density
    density_LRs = num_LRs / len_PR
    # print('LR density is:', num_LRs/len_PR)

    # Calculate the Euclidean distance between the uppermost node and the lowermost node of the primary root
    uppermost_node_pos = H.nodes[root_node]["pos"]
    lowermost_node_pos = find_lowermost_node_of_primary_root(H, root_node)
    distance_root = calculate_distance(uppermost_node_pos, lowermost_node_pos)

    results, front, randoms = pareto_calcs(
        H,
        n_random=n_random,
        tree_payloads=tree_payloads,
        min_length=min_length,
        multiple_base_connections=multiple_base_connections,
        front_progress_callback=front_progress_callback,
    )
    results["Total root length (digitized)"] = float(digitized_root_length)
    results["Travel distance (digitized)"] = float(
        digitized_average_travel_distance
    )
    results["Ramosity"] = float(digitized_ramosity)
    results["Centered Ramosity"] = float(digitized_centered_ramosity)

    # 3D Pareto analysis is optional (slower: 10,201 iterations vs 101 for 2D)
    if enable_3d and multiple_base_connections:
        logging.warning(
            "Skipping 3D path-tortuosity analysis for a graph with "
            "multiple connections to the root base: the 3D generator "
            "does not support that structure."
        )
        results_3d, front_3d, randoms_3d = {}, {}, []
    elif enable_3d:
        results_3d, front_3d, randoms_3d = pareto_calcs_3d_path_tortuosity(
            H, progress_callback=front_progress_callback
        )
    else:
        results_3d, front_3d, randoms_3d = {}, {}, []

    # Calculate lateral root distances with lengths and first-to-last distances
    lateral_root_info = calc_len_LRs_with_distances(H)
    num_LRs = len(lateral_root_info)

    # Extract lengths and distances
    lens_LRs = [info[0] for info in lateral_root_info.values()]
    distances_LRs = [info[1] for info in lateral_root_info.values()]

    # Convex Hull calculations
    points = np.array([H.nodes[node]["pos"] for node in H.nodes()])
    hull = ConvexHull(points)

    # Barycenter (centroid) of the Convex Hull
    # Centroid formula: (mean x, mean y) of the vertices of the convex hull
    hull_points = points[hull.vertices]
    barycenter_x = np.mean(hull_points[:, 0])
    barycenter_y = np.mean(hull_points[:, 1])
    barycenter = (barycenter_x, barycenter_y)

    # Find the uppermost node (node with the minimum y-coordinate)
    uppermost_node = min(H.nodes(data="pos"), key=lambda node: node[1][1])
    uppermost_node_pos = uppermost_node[1]

    # Build quadrilateral (barycenter and uppermost node form the quadrilateral)
    barycenter_y_displacement = abs(
        barycenter_y - uppermost_node_pos[1]
    )  # Displacement in y-direction
    barycenter_x_displacement = abs(
        barycenter_x - uppermost_node_pos[0]
    )  # Displacement in x-direction

    # Calculate Branched, Basal, and Apical Zones
    zone_lengths = calc_zones(H, root_node)
    branched_zone_length = zone_lengths["branched_zone_length"]
    basal_zone_length = zone_lengths["basal_zone_length"]
    apical_zone_length = zone_lengths["apical_zone_length"]

    # Ensure basal zone length is 0 if it equals the primary root length
    if basal_zone_length == len_PR:
        basal_zone_length = 0

    # Branched Zone density

    branched_zone_density = (
        num_LRs / branched_zone_length if branched_zone_length != 0 else 0
    )

    # Calculate mean and median (convert to Python floats for clean CSV serialization)
    mean_LR_lengths = float(np.mean(lens_LRs))
    median_LR_lengths = float(np.median(lens_LRs))
    median_LR_angles = float(np.median(angles_LRs))
    mean_LR_angles = float(np.mean(angles_LRs))
    mean_LR_distances = float(np.mean(distances_LRs))
    median_LR_distances = float(np.median(distances_LRs))
    sum_LR_distances = float(np.sum(distances_LRs))

    # Calculate the total distance (sum of LR distances and PR minimal distance)
    total_distance = sum_LR_distances + distance_root

    # Add lateral root lengths and distances to the results dictionary
    results["PR length"] = len_PR
    results["PR_minimal_length"] = distance_root
    results["Basal Zone length"] = basal_zone_length
    results["Branched Zone length"] = branched_zone_length
    results["Apical Zone length"] = apical_zone_length
    results["Mean LR lengths"] = mean_LR_lengths
    results["Mean LR minimal lengths"] = mean_LR_distances
    results["Median LR lengths"] = median_LR_lengths
    results["Median LR minimal lengths"] = median_LR_distances
    results["sum LR minimal lengths"] = sum_LR_distances
    results["Mean LR angles"] = mean_LR_angles
    results["Median LR angles"] = median_LR_angles
    results["LR count"] = num_LRs
    results["LR density"] = density_LRs
    results["Branched Zone density"] = branched_zone_density
    # Convert list elements to Python floats for clean CSV serialization
    results["LR lengths"] = [float(x) for x in lens_LRs]
    results["LR angles"] = [float(x) for x in angles_LRs]
    results["LR minimal lengths"] = [float(x) for x in distances_LRs]
    results["Barycenter x displacement"] = float(barycenter_x_displacement)
    results["Barycenter y displacement"] = float(barycenter_y_displacement)
    results["Total minimal Distance"] = (
        total_distance  # Add the total distance to the results
    )

    # Calculate the material cost (total root length)
    Total_root_length = len_PR + sum(lens_LRs)

    # Calculate the ratio of the material cost with the Total minimal Distance
    material_distance_ratio = Total_root_length / total_distance

    results["Tortuosity"] = material_distance_ratio

    # Calculating convex hull area
    points = np.array([H.nodes[node]["pos"] for node in H.nodes()])
    hull = ConvexHull(points)
    convex_hull_area = hull.volume  # Convex hull area in 2D is the same as its volume

    results["Convex Hull Area"] = float(convex_hull_area)

    return results, front, randoms, results_3d, front_3d, randoms_3d


def classify_region(
    H,
    front,
    actual,
    n_samples=2000,
    region_factor=1.0,
    save_path=None,
    save_html_path=None,
    scale_factor=1.0,
    unit="",
    progress_callback=None,
    verbose=False,
    min_length=None,
    multiple_base_connections=False,
    normalized_cost=True,
):
    """Classify a root by its local optimization level and trade-off direction.

    Thin UI-oriented wrapper around
    ``exploration.estimate_rounds_for_region``. It reuses the Pareto front and
    straightened-tree reference already computed by
    :func:`ariadne_roots.analyze.pareto_calcs`, optionally saves the sampling
    plot, and returns only the dimensionless fields that belong in the Pareto
    CSV report.

    Args:
        H: NetworkX graph representing the root system.
        front: Pareto front dict from
            :func:`ariadne_roots.analyze.pareto_calcs`.
        actual: Straightened-tree (wiring, travel) reference from
            :func:`ariadne_roots.analyze.pareto_calcs`.
        n_samples: Number of semi-random architectures to sample.
        region_factor: Ellipse semi-axis scale as a fraction of the actual
            tree's scaling distance to the front. Default 1.0.
        save_path: Optional path for the static Matplotlib sampling plot.
        save_html_path: Optional path for the interactive Plotly sampling plot.
        scale_factor: Length scale factor used only for plot axes.
        unit: Length unit label used in the interactive plot.
        progress_callback: Optional callable(done, total, n_inside) invoked
            during semi-random tree generation.
        verbose: Print progress from the sampling routine.
        multiple_base_connections: If True, sample the variant for
            multiple connections to the root base.
        normalized_cost: If True, use the common excess-over-best cost for
            semi-random attachments. Research comparisons pass False.

    Returns:
        dict with the six region-classification CSV fields.
    """
    H_undirected = H.to_undirected()
    l_mst, d_sat = common_space_references(H_undirected)
    sampling = estimate_rounds_for_region(
        H_undirected,
        n_samples=n_samples,
        region_factor=region_factor,
        plot=save_path is not None,
        show=False,
        save_path=save_path,
        front=front,
        actual=actual,
        scale_factor=scale_factor,
        progress_callback=progress_callback,
        verbose=verbose,
        collect_trees=save_html_path is not None,
        min_length=min_length,
        multiple_base_connections=multiple_base_connections,
        normalized_cost=normalized_cost,
        l_mst=l_mst,
        d_sat=d_sat,
    )

    if save_html_path is not None:
        save_sampling_html(
            sampling,
            save_html_path,
            scale_factor=scale_factor,
            region_factor=region_factor,
            unit=unit,
        )

    def as_float(value):
        return None if value is None else float(value)

    return {
        "mean_rounds_normalized": as_float(sampling["mean_rounds_normalized"]),
        "ci_low_normalized": as_float(sampling["ci_low_normalized"]),
        "ci_high_normalized": as_float(sampling["ci_high_normalized"]),
        "local_mean_alpha": as_float(sampling["mean_alpha"]),
        "local_alpha_ci_low": as_float(sampling["alpha_ci_low"]),
        "local_alpha_ci_high": as_float(sampling["alpha_ci_high"]),
    }


def write_clustering_html(
    result: Any,
    path: str | Path,
    *,
    tree_payloads: Sequence[Any],
    tree_titles: Sequence[Any] | None = None,
    sample_labels: Sequence[Any] | None = None,
    group_labels: Sequence[Any] | None = None,
    alpha_labels: Sequence[Any] | None = None,
    x_label: str = "x",
    y_label: str = "y",
    title: str = "Ward clusters",
    subtitle: str = "",
    include_plotlyjs: str = "directory",
    infimum_front: Any | None = None,
    front_alphas: Sequence[Any] | None = None,
) -> Path:
    if front_alphas is None:
        front_alphas = DEFAULT_FRONT_ALPHAS
    n = len(result.points)
    payloads = visual_js.checked_tree_payloads(tree_payloads, n)
    titles = visual_js.checked_tree_titles(tree_titles, sample_labels, n)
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

    figure = visual_js.clustering_figure(
        result,
        sample_labels=sample_labels,
        group_labels=group_labels,
        alpha_labels=alpha_labels,
        x_label=x_label,
        y_label=y_label,
        title=title,
        subtitle=subtitle,
        infimum_front=infimum_front,
        front_alphas=front_alphas,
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
    plot_html = visual_js.append_tree_hover_script(
        plot_html,
        trees_by_trace,
        titles_by_trace,
        div_id,
    )
    extra_script = visual_js.cluster_k_script(
        result,
        sample_labels=sample_labels_list,
        group_labels=group_labels_list,
        alpha_labels=alpha_labels,
        x_label=x_label,
        y_label=y_label,
        div_id=div_id,
        infimum_front=infimum_front,
        front_alphas=front_alphas,
    )
    page = visual_js.html_page(
        page_title=title,
        subtitle=subtitle,
        plot_html=plot_html,
        panel_html=visual_js.cluster_panel(result),
        extra_script=extra_script,
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if include_plotlyjs == "directory":
        visual_js.ensure_plotly_runtime(output.parent)
    output.write_text(page, encoding="utf-8")
    return output


def write_permanova_html(
    result: Mapping[str, Any],
    path: str | Path,
    *,
    tree_payloads: Sequence[Any],
    tree_titles: Sequence[Any] | None = None,
    sample_labels: Sequence[Any] | None = None,
    title: str = "PERMANOVA and PERMDISP",
    subtitle: str = "",
    x_label: str = "L / L_mst",
    y_label: str = "(D/N) / D_sat",
    group_colors: Mapping[str, str] | None = None,
    include_plotlyjs: str = "directory",
    infimum_front: Any | None = None,
    common_fronts: Mapping[str, Any] | None = None,
    front_alphas: Sequence[Any] | None = None,
) -> Path:
    if front_alphas is None:
        front_alphas = DEFAULT_FRONT_ALPHAS
    points = result.get("points")
    if points is None or np.asarray(points).ndim != 2 or np.asarray(points).shape[1] != 2:
        raise ValueError(
            "write_permanova_html needs the two common objective-space "
            "coordinates; pass features=[L/L_mst, (D/N)/D_sat] and "
            "standardize=False. No PCA/PCoA is applied to the plot."
        )
    n = len(result["groups"])
    payloads = visual_js.checked_tree_payloads(tree_payloads, n)
    titles = visual_js.checked_tree_titles(
        tree_titles,
        sample_labels if sample_labels is not None else result["ids"],
        n,
    )
    trees_by_trace, titles_by_trace = visual_js.group_tree_maps(
        result["groups"], payloads, titles
    )

    figure = visual_js.objective_space_figure(
        points,
        result["groups"],
        ids=result["ids"],
        sample_labels=sample_labels,
        x_label=x_label,
        y_label=y_label,
        title=title,
        subtitle=subtitle,
        group_colors=group_colors,
        infimum_front=infimum_front,
        common_fronts=common_fronts,
        front_alphas=front_alphas,
    )
    visual_js.add_test_stats_annotation(figure, result)
    group_values = visual_js.group_order(result["groups"])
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
    plot_html = visual_js.append_tree_hover_script(
        plot_html,
        trees_by_trace,
        titles_by_trace,
        div_id,
    )
    extra_script = visual_js.group_interaction_script(
        result["groups"], group_trace_indices, div_id
    )
    page = visual_js.html_page(
        page_title=title,
        subtitle=subtitle,
        plot_html=plot_html,
        panel_html=visual_js.test_panel(result, group_colors),
        extra_script=extra_script,
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if include_plotlyjs == "directory":
        visual_js.ensure_plotly_runtime(output.parent)
    output.write_text(page, encoding="utf-8")
    return output


def write_pareto_outputs(
    front,
    actual,
    randoms,
    mrand,
    srand,
    dest,
    hover_trees=None,
    *,
    l_mst,
    d_sat,
):
    """Write the static and interactive 2D Pareto outputs."""
    quantify.plot_all(
        front,
        actual,
        randoms,
        mrand,
        srand,
        dest,
        hover_trees=hover_trees,
        l_mst=l_mst,
        d_sat=d_sat,
    )
    html_dest = Path(dest).with_suffix(".html")
    visual_js.save_pareto_html(
        front,
        actual,
        randoms,
        mrand,
        srand,
        html_dest,
        hover_trees=hover_trees,
        l_mst=l_mst,
        d_sat=d_sat,
    )
    return html_dest


def write_infimum_csv(
    overall_front: Sequence[Any],
    batch_fronts: Mapping[str, Sequence[Any]] | None,
    path: str | Path,
    *,
    alphas: Sequence[float] | None = None,
) -> Path:
    """Write the synthetic infimum/common fronts as a wide CSV.

    The file has one column per alpha value. The first pair of rows is the
    overall infimum front (length ratios, then travel ratios). When several
    batches are supplied, each batch-wide common front follows as another
    pair of rows in batch order. A single batch therefore writes two rows;
    three batches write eight rows.
    """
    alpha_values = np.asarray(
        DEFAULT_FRONT_ALPHAS if alphas is None else alphas, dtype=float
    )
    if alpha_values.ndim != 1 or alpha_values.size == 0:
        raise ValueError("alphas must be a non-empty one-dimensional sequence")

    rows: list[list[float]] = []

    def append_front(front: Sequence[Any], label: str) -> None:
        points = np.asarray(front, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(
                f"{label} must contain (length_ratio, travel_ratio) pairs"
            )
        if points.shape[0] != alpha_values.size:
            raise ValueError(
                f"{label} must contain one point per alpha "
                f"({alpha_values.size} expected, got {points.shape[0]})"
            )
        if not np.all(np.isfinite(points)):
            raise ValueError(f"{label} contains non-finite coordinates")
        rows.append(points[:, 0].tolist())
        rows.append(points[:, 1].tolist())

    append_front(overall_front, "overall infimum front")
    for batch_name, front in (batch_fronts or {}).items():
        append_front(front, f"'{batch_name}' common front")

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(rows)
    return output


def run_clustering_analysis(
    points,
    batch_name,
    output_dir,
    timestamp,
    *,
    n_clusters=None,
    k_range=None,
    standardize=False,
    infimum_front=None,
    alpha_labels=None,
    front_alphas=None,
):
    """Run the single-batch clustering workflow and write its HTML report."""
    from ariadne_roots import quantify_cos

    if alpha_labels is None:
        alpha_labels = [point.get("alpha") for point in points]

    if len(points) < 3:
        return (
            "Clustering skipped: fewer than 3 valid common-objective "
            "points."
        )
    features = [
        [point["L_norm"], point["D_norm"]] for point in points
    ]
    if k_range is None:
        k_range = (2, min(8, len(points) - 1))
    result = quantify_cos.ward_cluster(
        features,
        n_clusters=n_clusters,
        k_range=k_range,
        standardize=standardize,
    )
    safe_batch = re.sub(r"[^A-Za-z0-9._-]+", "_", batch_name)
    destination = (
        Path(output_dir) / f"clustering_{safe_batch}_{timestamp}.html"
    )
    write_clustering_html(
        result,
        destination,
        tree_payloads=[point["payload"] for point in points],
        tree_titles=[
            f"{point['sample']} · {point['batch']}"
            for point in points
        ],
        sample_labels=[point["sample"] for point in points],
        group_labels=[point["batch"] for point in points],
        alpha_labels=alpha_labels,
        x_label="L / L_mst",
        y_label="(D/N) / D_sat",
        title=f"Clustering — {batch_name}",
        subtitle=(
            "Ward clustering in the raw excess-over-best objective "
            "space. Click a cluster to toggle it; double-click to "
            "isolate. Click the infimum legend entry to toggle the "
            "synthetic front. Hover any point for α. RSA hover; hold "
            "left click for 3×."
        ),
        infimum_front=infimum_front,
        front_alphas=front_alphas,
    )
    return f"Clustering output: {destination.name}"


def run_permanova_analysis(
    points,
    output_dir,
    timestamp,
    *,
    permutations=999,
    seed=42,
    alpha=0.05,
    pairwise=True,
    infimum_front=None,
    common_fronts=None,
):
    """Run the multi-batch PERMANOVA/PERMDISP workflow and write its report."""
    from ariadne_roots import quantify_cos

    groups = [point["batch"] for point in points]
    if common_fronts:
        present_groups = set(groups)
        common_fronts = {
            str(name): front
            for name, front in common_fronts.items()
            if str(name) in present_groups
        }
    if len(set(groups)) < 2:
        return (
            "PERMANOVA/PERMDISP skipped: fewer than two valid batches."
        )
    group_counts = {}
    for group in groups:
        group_counts[group] = group_counts.get(group, 0) + 1
    if min(group_counts.values()) < 2:
        return (
            "PERMANOVA/PERMDISP skipped: each batch needs at least "
            "two valid points."
        )
    features = [
        [point["L_norm"], point["D_norm"]] for point in points
    ]
    sample_ids = [
        f"{point['batch']} · {point['sample']}" for point in points
    ]
    result = quantify_cos.run_permanova_permdisp(
        features,
        groups,
        ids=sample_ids,
        metric="euclidean",
        permutations=permutations,
        seed=seed,
        alpha=alpha,
        standardize=False,
        pairwise=pairwise,
    )
    destination = Path(output_dir) / f"permanova_{timestamp}.html"
    write_permanova_html(
        result,
        destination,
        tree_payloads=[point["payload"] for point in points],
        tree_titles=[
            f"{point['sample']} · {point['batch']}"
            for point in points
        ],
        sample_labels=sample_ids,
        title="PERMANOVA / PERMDISP — batches in the common objective space",
        subtitle=(
            "Euclidean distances on L/L_mst and (D/N)/D_sat; "
            "PERMANOVA uses them directly, PERMDISP uses internal PCoA. "
            "Click a batch to toggle it; double-click "
            "to isolate. RSA hover; hold left click for 3×."
        ),
        infimum_front=infimum_front,
        common_fronts=common_fronts,
    )
    return f"PERMANOVA/PERMDISP output: {destination.name}"


def run_multivariate_analysis(
    points,
    batch_names,
    output_dir,
    timestamp,
    *,
    run_clustering=True,
    infimum_front=None,
    common_fronts=None,
):
    """Choose and run the clustering or PERMANOVA workflow."""
    if not points:
        return (
            "No valid common-objective points were available for "
            "clustering or PERMANOVA/PERMDISP."
        )
    if len(batch_names) == 1:
        if not run_clustering:
            return "Single batch: clustering analysis skipped."
        batch_name = batch_names[0].strip() or "Batch 1"
        return run_clustering_analysis(
            points,
            batch_name,
            output_dir,
            timestamp,
            infimum_front=infimum_front,
        )
    return run_permanova_analysis(
        points,
        output_dir,
        timestamp,
        infimum_front=infimum_front,
        common_fronts=common_fronts,
    )
