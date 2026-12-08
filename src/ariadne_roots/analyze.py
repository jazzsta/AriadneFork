"""Single-RSA analysis pipeline for Ariadne RSAs.

This module combines per-RSA measurements from :mod:`ariadne_roots.quantify`
with Pareto fronts and random baselines from
:mod:`ariadne_roots.pareto_functions`. It is the pipeline layer used by the
GUI and report writers; individual measurements remain in ``quantify`` and
the common-objective-space analyses live in ``quantify_cos``.
"""

from __future__ import annotations

import copy
import logging

import networkx as nx
import numpy as np
from scipy.spatial import ConvexHull

from ariadne_roots.pareto_functions import (
    _tree_hover_payload,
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
    REGION_CLASSIFICATION_FIELDS,
    calc_len_LRs,
    calc_len_LRs_with_distances,
    calc_len_PR,
    calc_zones,
    calculate_distance,
    calculate_tradeoff,
    centered_ramosity,
    distance_from_front,
    distance_from_front_3d,
    find_lowermost_node_of_primary_root,
    ramosity,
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
    )

    if tree_payloads is not None:
        ordered_keys = sorted(front, key=lambda alpha: front[alpha][0])
        tree_payloads["front"] = [
            front_tree_payloads[alpha]
            for alpha in ordered_keys
            if alpha in front_tree_payloads
        ]
    mactual, sactual = actual
    n_tips = len(get_critical_nodes(H_pareto)) - 1

    # Calculate tradeoff metrics
    tradeoff_info = calculate_tradeoff(front, actual)

    plant_alpha, plant_scaling = distance_from_front(front, actual)

    randoms, random_trees = random_steiner_wrapper_analytical(
        H_pareto,
        n_random,
        optimization_rounds=0,
        min_length=min_length,
        multiple_base_connections=multiple_base_connections,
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


def pareto_calcs_3d_path_tortuosity(H):
    """Perform Pareto-related calculations using 3D Pareto Front with path tortuosity.

    Uses the multiplicative ε-indicator to measure distance from the Pareto front.
    Returns interpolated (α, β, γ) parameters and epsilon components.

    Args:
        H (nx.Graph): NetworkX graph representing the root system.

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
    front, actual = pareto_front_3d_path_tortuosity(H)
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
        results_3d, front_3d, randoms_3d = pareto_calcs_3d_path_tortuosity(H)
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
