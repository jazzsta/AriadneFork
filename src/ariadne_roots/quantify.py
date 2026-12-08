"""Parse graphs in custom .xyz format, and measure traits.
Points are stored in a tree using an undirected NetworkX graph.
Each node has a unique numerical identifier (node_num), and an attribute "pos": an (x,y) coordinate pair corresponding to its position in 2D space.
Each edge has an attribute "length": the Euclidean distance between the nodes it connects.
TO-DO:
Trait measurement
Time series
"""

import matplotlib.pyplot as plt
import json
import numpy as np
import copy
import networkx as nx
import math
import logging

from matplotlib.colors import hsv_to_rgb, LinearSegmentedColormap
from matplotlib.patches import Rectangle
from networkx.readwrite import json_graph

from ariadne_roots.pareto_functions import (
    pareto_front,
    pareto_front_excess_best,
    pareto_steiner_fast_analytical_preserve_tips_semi_random,
    excess_over_best_cost_factory,
    get_critical_nodes,
    straighten_tree,
    graph_costs,
    point_dist,
    _tree_hover_payload,
)
from ariadne_roots.visual_js import (
    calculate_plot_buffer,
    front_ratio_normalizers,
    tree_hover_script,
)
from ariadne_roots import config

# Compatibility alias for scripts that used the old private helper before the
# rendering layer moved to visual_js. New code should use
# ``visual_js.tree_hover_script``.
_tree_hover_script = tree_hover_script


# parser = argparse.ArgumentParser(description='select file')
# parser.add_argument('-i', '--input', help='Full path to input file', required=True)
# args = parser.parse_args()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)












def get_graph_from_json(json_file):
    """Load a JSON file and convert it to a NetworkX graph.

    Args:
        json_file (str or Path): Path to the JSON file.

    Returns:
        nx.Graph: A NetworkX graph object, converted to undirected if needed.
    """
    with open(json_file, mode="r", encoding="utf-8") as handle:
        data = json.load(handle)
        graph = json_graph.adjacency_graph(data)

    if graph.is_directed():
        graph = graph.to_undirected()

    return graph


def calc_len_PR(G, root_node):
    """For a given graph and the uppermost node, calculate the PR length."""
    bfs_paths = dict(nx.bfs_successors(G, root_node))

    PRs = []  # list of PR nodes in order of increasing depth

    for node, children in bfs_paths.items():
        if G.nodes[node]["LR_index"] is None:
            PRs.append(node)
            for child_node in children:
                if G.nodes[child_node]["LR_index"] is None:
                    # catch the last node in the PR, which won't appear in the iterator since it has no children
                    final = child_node

    PRs.append(final)

    # calculate pairwise Euclidean distances and sum
    return calc_root_len(G, PRs)


def calc_root_len(G, nodes):
    """Return the pairwise Euclidean distance along a list of consecutive nodes."""
    dist = 0

    # order matters! assumes consecutive, increasing depth
    for prev, current_node in zip(nodes, nodes[1:]):
        segment = distance(G.nodes[prev]["pos"], G.nodes[current_node]["pos"])
        dist += segment
        # might as well annotate the edges while I'm here
        G.edges[prev, current_node]["weight"] = segment

    return dist


def calc_len_LRs(H):
    """Find the total length of each LR type in the graph."""
    # minimum length (px) for LR to be considered part of the network
    # based on root hair emergence times
    # threshold = 117
    threshold = 0

    # dict of node ids : LR index, for each LR node
    idxs = nx.get_node_attributes(H, "LR_index")
    idxs = {k: v for k, v in idxs.items() if v is not None}  # drop empty (PR) nodes

    num_LRs = max(idxs.values()) + 1
    # CPL : Add a minimum LR_index. Main root is None
    min_num_LRs = min(idxs.values())  # should be 1
    results = {}

    for i in range(min_num_LRs, num_LRs):
        # gather nodes corresponding to the current LR index
        selected = []

        for node in H.nodes(data="LR_index"):
            if node[1] == i:
                selected.append(node[0])
                # make note of the root degree (should be the same for all nodes in loop)
                current_degree = H.nodes[node[0]]["root_deg"]

        # to find the shallowest node in LR, we iterate through them
        # until we find the one whose parent_node has a lesser root degree
        sub = H.subgraph(selected)
        for node in sub.nodes():
            parent_node = list(H.predecessors(node))
            # print(node, parent_node)
            assert len(parent_node) == 1  # should be a tree
            if H.nodes[parent_node[0]]["root_deg"] < current_degree:
                sub_top = node

        # now we can DFS to order all nodes by increasing depth
        ordered = list(nx.dfs_tree(sub, sub_top).nodes())

        # also include the parent_node of the shallowest node in the LR (the 'branch point')
        parent_node = list(H.predecessors(ordered[0]))
        assert len(parent_node) == 1

        nodes_list = parent_node + ordered

        length = calc_root_len(H, nodes_list)

        if length < threshold:
            H.remove_nodes_from(ordered)
        else:
            # now we can calculate the gravitropic set point angle
            # branch coordinates
            p2 = np.array(H.nodes[parent_node[0]]["pos"])
            # LR coordinates
            p3 = np.array(H.nodes[ordered[0]]["pos"])

            # recall: in our coordinate system, the top node is (0,0)
            # x increases to the right; y increases downwards
            # unit vector of gravity
            g = np.array([0, 1])
            # normalized vector of LR emergence
            lr = p3 - p2
            norm_lr = np.linalg.norm(lr)
            assert norm_lr > 0
            lr = lr / norm_lr

            # angle between LR emergence and the vector of gravity:
            # this will be symmetric, whichever side of the PR the LR is on
            theta = np.rad2deg(math.acos(np.dot(lr, g)))

            # print(f'The ordered list of nodes that make up LR #{i} is:', nodes_list)
            results[i] = [length, theta]

    assert nx.is_tree(H)
    return results
    # add LR_index awareness: all, 1 deg, 2 deg, n deg




def plot_all(
    front, actual, randoms, mrand, srand, dest, hover_trees=None
):  # pragma: no cover
    """Plot the Pareto front as excess-over-best ratios.

    The axes are ``L / L_best`` and ``(D/N) / D_sat``. ``hover_trees`` is
    retained for API compatibility; HTML rendering lives in ``visual_js``.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111)

    l_best, d_sat = front_ratio_normalizers(front)

    def normalize_length(value):
        return value / l_best

    def normalize_travel(value):
        return value / d_sat

    front_x = [normalize_length(costs[0]) for costs in front.values()]
    front_y = [normalize_travel(costs[1]) for costs in front.values()]

    actual_x = normalize_length(actual[0])
    actual_y = normalize_travel(actual[1])

    random_x = [normalize_length(costs[0]) for costs in randoms]
    random_y = [normalize_travel(costs[1]) for costs in randoms]

    front_x_max = max(front_x)
    front_y_max = max(front_y)
    mrand_x = (
        normalize_length(mrand)
        if np.isfinite(mrand)
        else front_x_max
    )
    srand_y = (
        normalize_travel(srand)
        if np.isfinite(srand)
        else front_y_max
    )

    # Plot normalized data
    for x, y in zip(random_x, random_y):
        plt.plot(
            x,
            y,
            marker="+",
            color="green",
            markersize=2.5,
            zorder=0.5,
            markeredgewidth=0.5,
        )

    plt.plot(
        front_x,
        front_y,
        marker="s",
        linestyle="-",
        markeredgecolor="black",
    )
    plt.plot(
        actual_x,
        actual_y,
        marker="x",
        markersize=12,
        zorder=3,
        markeredgewidth=1.5,
    )
    plt.plot(
        mrand_x,
        srand_y,
        marker="+",
        color="red",
        markersize=12,
        zorder=3,
        markeredgewidth=1.5,
    )

    ax.set_xlabel("L / L_best", fontsize=15)
    ax.set_ylabel("(D/N) / D_sat", fontsize=15)

    # Set limits to focus on the relevant area (Pareto front centered)
    front_x_min = min(front_x)
    front_x_max = max(front_x)
    front_y_min = min(front_y)
    front_y_max = max(front_y)

    # Create a bounding box that includes Pareto front and random centroid
    base_x_min = min(front_x_min, mrand_x)
    base_x_max = max(front_x_max, mrand_x)
    base_y_min = min(front_y_min, srand_y)
    base_y_max = max(front_y_max, srand_y)

    # Calculate axis limits with a small buffer for dimensionless ratios.
    x_min, x_max = calculate_plot_buffer(
        base_x_min, base_x_max, min_buffer=0.02
    )
    y_min, y_max = calculate_plot_buffer(
        base_y_min, base_y_max, min_buffer=0.02
    )

    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)

    # Save as PNG
    plt.savefig(dest, bbox_inches="tight", dpi=300)

    # Also save as SVG for better quality
    svg_dest = dest.with_suffix(".svg")
    plt.savefig(svg_dest, bbox_inches="tight", format="svg")

    plt.close(fig)


def plot_all_3d(
    front_3d, actual_3d, randoms_3d, mrand, srand, prand, save_path
):  # pragma: no cover
    """Plot the 3D Pareto front as a surface with actual plant and random trees.

    Creates a 3D visualization of the Pareto front using triangulated surface
    interpolation. The surface is colored by path coverage (z-axis) to show
    the gradient across the front.

    Data is scaled internally using config.length_scale_factor, matching the
    2D plot_all() behavior. Length (x) and distance (y) are scaled, while
    path coverage (z) is dimensionless and not scaled.

    Args:
        front_3d (dict): A dictionary of total root lengths, total distances to the base and
            path_coverages for each (alpha, beta) value on the front
        actual_3d (tuple): The actual total_root_length, total_travel_distance, and
            total_path_coverage of the original plant
        randoms_3d (list): A list of random tree costs
        mrand (float): The mean total root length of the random trees
        srand (float): The mean total travel distance of the random trees
        prand (float): The mean path coverage of the random trees
        save_path (str): The file path to save the plot
    """
    from matplotlib.tri import Triangulation
    from scipy.spatial import Delaunay

    def scale_data(data):
        """Scale data by user-configured factor."""
        return data * config.length_scale_factor

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    # Set labels and title with units from config
    ax.set_xlabel(
        f"Total Root Length ({config.length_scale_unit})", fontsize=12, labelpad=10
    )
    ax.set_ylabel(
        f"Travel Distance ({config.length_scale_unit})", fontsize=12, labelpad=10
    )
    ax.set_zlabel("Path Coverage (ratio)", fontsize=12, labelpad=10)
    ax.set_title("3D Pareto Front: Root Architecture Trade-offs", fontsize=15, pad=20)

    logging.debug(f"Front 3D: {len(front_3d)} points")

    # Extract and scale x, y values; z (path coverage) is dimensionless, not scaled
    x_values = np.array([scale_data(x[0]) for x in front_3d.values()])
    y_values = np.array([scale_data(x[1]) for x in front_3d.values()])
    z_values = np.array([x[2] for x in front_3d.values()])

    # Try to create a triangulated surface plot
    surface_plotted = False
    if len(x_values) >= 3:
        try:
            # Create 2D Delaunay triangulation on (x, y) coordinates
            points_2d = np.column_stack((x_values, y_values))
            tri = Delaunay(points_2d)

            # Create matplotlib Triangulation from Delaunay result
            triangulation = Triangulation(x_values, y_values, tri.simplices)

            # Plot the triangulated surface colored by path coverage
            surf = ax.plot_trisurf(
                triangulation,
                z_values,
                cmap="viridis",
                alpha=0.7,
                edgecolor="none",
                linewidth=0,
            )

            # Add colorbar for path coverage
            cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)
            cbar.set_label("Path Coverage", fontsize=10)

            surface_plotted = True
            logging.debug("Successfully created triangulated surface plot")

        except Exception as e:
            # Triangulation failed (e.g., collinear points)
            logging.warning(f"Triangulation failed, falling back to scatter plot: {e}")

    # Fallback: scatter plot for Pareto front if surface failed or too few points
    if not surface_plotted:
        ax.scatter(
            x_values,
            y_values,
            z_values,
            c=z_values,
            cmap="viridis",
            marker="o",
            s=50,
            alpha=0.8,
            label="Pareto Front",
        )
        logging.info("Using scatter plot for Pareto front (triangulation not possible)")

    # Plot the actual plant (orange X marker) - scale x,y but not z (dimensionless)
    ax.scatter(
        [scale_data(actual_3d[0])],
        [scale_data(actual_3d[1])],
        [actual_3d[2]],
        color="orange",
        marker="X",
        s=150,
        edgecolors="black",
        linewidths=0.5,
        label="Actual Plant",
        zorder=5,
    )

    # Plot the random tree costs (green + markers) - scale x,y but not z
    if len(randoms_3d) > 0:
        randoms_3d_array = np.array(randoms_3d)
        ax.scatter(
            randoms_3d_array[:, 0] * config.length_scale_factor,
            randoms_3d_array[:, 1] * config.length_scale_factor,
            randoms_3d_array[:, 2],
            color="green",
            marker="+",
            s=50,
            alpha=0.6,
            linewidths=1,
            label="Random Trees",
        )

    # Plot the centroid of random trees (red diamond) - scale x,y but not z
    ax.scatter(
        [scale_data(mrand)],
        [scale_data(srand)],
        [prand],
        color="red",
        marker="D",
        s=100,
        edgecolors="black",
        linewidths=0.5,
        label="Random Centroid",
        zorder=5,
    )

    # Add legend
    ax.legend(loc="upper left", fontsize=9)

    # Enable grid
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)

    # Save as PNG
    plt.savefig(save_path, bbox_inches="tight", dpi=300)

    # Also save as SVG for better quality
    svg_dest = save_path.with_suffix(".svg")
    plt.savefig(svg_dest, bbox_inches="tight", format="svg")

    plt.close(fig)


def distance_from_front(front, actual_tree):
    """Return the interpolated alpha for the actual tree, and its distance to the front.

    Interpolates between the two closest discrete alpha values on the Pareto front
    for higher precision (based on Matt Platre's implementation).

    Args:
        actual_tree: Tuple of (total_root_length, average_travel_distance)
        front: Dict of form {alpha: [total_root_length, average_travel_distance]}

    Returns:
        Tuple of (interpolated_alpha, scaling_distance) as Python floats
    """
    # For each alpha value, find distance to the actual tree
    distances = {}

    for alpha_value, alpha_tree in front.items():
        # Guard against division by zero (unlikely with real root data)
        if alpha_tree[0] == 0 or alpha_tree[1] == 0:
            continue
        material_ratio = actual_tree[0] / alpha_tree[0]
        transport_ratio = actual_tree[1] / alpha_tree[1]
        distances[alpha_value] = max(material_ratio, transport_ratio)

    # Find the two closest alpha values
    sorted_alphas = sorted(distances.items(), key=lambda x: x[1])
    closest = sorted_alphas[0]
    second_closest = sorted_alphas[1] if len(sorted_alphas) > 1 else closest

    alpha1, dist1 = closest
    alpha2, dist2 = second_closest

    # Linear interpolation between the two closest alphas
    # Closer distance gets higher weight
    if math.isclose(dist1, dist2, rel_tol=1e-9):
        interpolated_alpha = float(alpha1)
    else:
        total_dist = dist1 + dist2
        weight1 = dist2 / total_dist  # Inverse weighting: closer = higher weight
        weight2 = dist1 / total_dist
        interpolated_alpha = float(alpha1 * weight1 + alpha2 * weight2)

    return interpolated_alpha, float(dist1)


def _tree_path_capacities(tree, base_node=0):
    """Return tip paths, edge capacities, and total length/travel costs."""
    if tree.is_directed():
        tree = tree.to_undirected()
    if not nx.is_tree(tree):
        raise ValueError("tree metric requires a tree")
    if base_node not in tree:
        raise ValueError("base_node is not in the tree")

    tips = [
        node
        for node in tree.nodes()
        if node != base_node and tree.degree(node) == 1
    ]

    def edge_length(u, v):
        data = tree[u][v]
        if "weight" in data:
            return float(data["weight"])
        if "pos" in tree.nodes[u] and "pos" in tree.nodes[v]:
            return float(
                point_dist(tree.nodes[u]["pos"], tree.nodes[v]["pos"])
            )
        raise ValueError(
            "each edge needs a weight or both nodes need positions"
        )

    edge_lengths = {}
    for u, v in tree.edges():
        key = (min(u, v), max(u, v))
        edge_lengths[key] = edge_length(u, v)

    paths = {}
    capacities = {}
    for tip in tips:
        path = nx.shortest_path(tree, source=base_node, target=tip)
        paths[tip] = path
        for u, v in zip(path[:-1], path[1:]):
            key = (min(u, v), max(u, v))
            capacities[key] = capacities.get(key, 0) + 1

    total_length = float(sum(edge_lengths.values()))
    weighted_capacity = float(
        sum(
            length * capacities.get(key, 0)
            for key, length in edge_lengths.items()
        )
    )
    return (
        tips,
        paths,
        capacities,
        edge_lengths,
        total_length,
        weighted_capacity,
    )


def ramosity(tree, base_node=0, return_details=False):
    """Compute Ramosity of a rooted RSA.

    For each tip ``i``, let ``P_i`` be the edges on the base-to-tip path,
    ``p_i`` their total length, ``c_e`` (capacity) the number of tip paths that use
     edge ``e``, and

        q_i = sum_{e in P_i} c_e * length_e.

    Ramosity is the tip-equalized mean relative sharing overhead:

        R = (1 / N) * sum_i (q_i - p_i) / q_i
          = 1 - (1 / N) * sum_i p_i / q_i.

    A satellite tree has every capacity equal to 1, so ``q_i = p_i`` and
    ``R = 0``. Shared branching increases Ramosity.
    """
    (
        tips,
        paths,
        capacities,
        edge_lengths,
        total_length,
        cumulative_travel,
    ) = _tree_path_capacities(tree, base_node=base_node)

    tip_terms = {}
    path_lengths = {}
    capacity_weighted_lengths = {}
    terms = []
    for tip, path in paths.items():
        physical_length = 0.0
        weighted_length = 0.0
        for u, v in zip(path[:-1], path[1:]):
            key = (min(u, v), max(u, v))
            length = edge_lengths[key]
            physical_length += length
            weighted_length += length * capacities.get(key, 1)
        path_lengths[tip] = physical_length
        capacity_weighted_lengths[tip] = weighted_length
        if weighted_length > 0:
            term = float(
                (weighted_length - physical_length) / weighted_length
            )
        else:
            term = float("nan")
        tip_terms[tip] = term
        terms.append(term)

    value = float(np.mean(terms)) if terms else float("nan")
    if not np.isfinite(value):
        value = float("nan")

    details = {
        "ramosity": value,
        "tip_terms": tip_terms,
        "path_lengths": path_lengths,
        "capacity_weighted_lengths": capacity_weighted_lengths,
        "capacities": capacities,
        "edge_lengths": edge_lengths,
        "tips": tips,
        "paths": paths,
        "total_length": total_length,
        "cumulative_travel": cumulative_travel,
    }
    return details if return_details else value


def centered_ramosity(tree, base_node=0, return_details=False):
    """Compute Centered Ramosity of a rooted RSA.

    With total root length ``L_total`` and cumulative base-to-tip travel
    ``T_total = sum_i p_i``:

        R_c = (T_total - L_total) / T_total
            = 1 - L_total / T_total.

    A satellite tree has ``L_total = T_total``, so ``R_c = 0``. Shared
    branching increases ``R_c``.
    """
    (
        tips,
        paths,
        capacities,
        edge_lengths,
        total_length,
        cumulative_travel,
    ) = _tree_path_capacities(tree, base_node=base_node)
    value = (
        (cumulative_travel - total_length) / cumulative_travel
        if cumulative_travel > 0
        else float("nan")
    )
    if not np.isfinite(value):
        value = float("nan")

    details = {
        "centered_ramosity": value,
        "total_length": total_length,
        "cumulative_travel": cumulative_travel,
        "capacities": capacities,
        "edge_lengths": edge_lengths,
        "tips": tips,
        "paths": paths,
    }
    return details if return_details else value




def calculate_tradeoff(front, actual_tree):
    """Calculate a tradeoff metric comparing the actual root to optimal architectures.

    Conn et al., 2019 (https://doi.org/10.1371/journal.pcbi.1007325) describe
    a tradeoff feature in which:

        "The numerator quantifies the excess length of the plant compared to the
        optimal minimum length of the Steiner tree. Similarly, the denominator
        quantifies the excess travel distance of the plant compared to the optimal
        minimum travel distance of the Satellite tree. A high value of this feature
        (i.e., a large numerator and small denominator) indicates that the plant
        prioritizes minimizing travel distance; a low trade-off value indicates
        the plant prioritizes minimizing total length."

    That description corresponds to the ratio-based metric used here:
        (actual_length / steiner_length) / (actual_distance / satellite_distance)

    This quantifies the prioritization between minimizing total root length
    (material cost) and minimizing average travel distance (transport
    efficiency), complementary to the alpha value on the Pareto front.

    Centered Ramosity interpretation:  If the actual tree has total length
    ``L_A``, average travel distance ``D_A``, and ``N`` tips, its centered
    ramosity is

        R_c,A = 1 - L_A / (N * D_A) = (N * D_A - L_A) / (N * D_A).

    Define the front-corner reference

        R_c,ref = 1 - L_S / (N * D_T),

    where ``L_S`` is the Steiner (minimum-len gth) front length and ``D_T`` is
    the Satellite (minimum-average-travel) front distance. Then

        Tradeoff = (1 - R_c,A) / (1 - R_c,ref).

    Thus the tradeoff metric is the complement of centered ramosity,
    normalized by the front's own corner ratio. It is a relative position
    metric, not an absolute geometric sharing measure.

    - Steiner architecture: Minimizes total root length (material cost)
    - Satellite architecture: Minimizes average travel distance

    Args:
        front: Dict of {alpha: [total_length, average_travel_distance]}
        actual_tree: Tuple of (total_root_length, average_travel_distance)

    Returns:
        Dict with Tradeoff metric and component values:
        - Tradeoff: Length_ratio / Distance_ratio
        - Steiner_length: Min total root length on Pareto front
        - Steiner_distance: Average travel distance of the Steiner architecture
        - Satellite_length: Total root length of the Satellite architecture
        - Satellite_distance: Average travel distance of the Satellite architecture
        - Length_ratio: actual_length / steiner_length
        - Distance_ratio: actual_distance / satellite_distance
    """
    # Extract Pareto front values
    front_points = list(front.values())  # List of [total_length, travel_distance] pairs

    if len(front_points) < 1:
        print("Warning: Pareto front is empty, cannot calculate Tradeoff")
        return {
            "Tradeoff": None,
            "Steiner_length": None,
            "Steiner_distance": None,
            "Satellite_length": None,
            "Satellite_distance": None,
            "Length_ratio": None,
            "Distance_ratio": None,
        }

    # Find Steiner architecture (minimizes total root length)
    steiner_point = min(front_points, key=lambda x: x[0])
    steiner_length, steiner_distance = steiner_point

    # Find Satellite architecture (minimizes average travel distance)
    satellite_point = min(front_points, key=lambda x: x[1])
    satellite_length, satellite_distance = satellite_point

    # Actual tree values
    actual_length, actual_distance = actual_tree

    # Calculate ratios - handle division by zero
    if steiner_length == 0:
        length_ratio = None
        print("Warning: Steiner length is 0, length_ratio set to None")
    else:
        length_ratio = float(actual_length / steiner_length)

    if satellite_distance == 0:
        distance_ratio = None
        print(
            "Warning: Satellite average travel distance is 0, "
            "distance_ratio set to None"
        )
    else:
        distance_ratio = float(actual_distance / satellite_distance)

    # Calculate tradeoff
    if (
        length_ratio is None
        or length_ratio == 0
        or distance_ratio is None
        or distance_ratio == 0
    ):
        tradeoff = None
        print("Warning: Could not calculate tradeoff due to invalid ratios")
    else:
        tradeoff = float(length_ratio / distance_ratio)

    return {
        "Tradeoff": tradeoff,
        "Steiner_length": float(steiner_length),
        "Steiner_distance": float(steiner_distance),
        "Satellite_length": float(satellite_length),
        "Satellite_distance": float(satellite_distance),
        "Length_ratio": length_ratio,
        "Distance_ratio": distance_ratio,
    }


def distance_from_front_3d(front, actual_tree):
    """Compute the epsilon indicator distance from a tree to the 3D Pareto front.

    Uses the multiplicative ε-indicator, a standard metric in multi-objective
    optimization (Zitzler et al., 2003). The epsilon value represents the
    minimum scaling factor needed to make a Pareto-optimal tree dominate the
    actual tree in all objectives.

    Implements barycentric interpolation with the 3 nearest (α, β) points for
    higher precision, matching the 2D distance_from_front() approach.

    Formula: ε = min_{r ∈ Front} max_i (actual_i / front_i)

    Interpretation:
        - ε = 1.0: Tree is on the Pareto front
        - ε > 1.0: Tree is suboptimal; ε is the scaling factor
        - ε < 1.0: Tree dominates the front (should not happen)

    References:
        Zitzler et al. (2003), IEEE Trans. Evol. Comput. 7(2), 117-132
        Chandrasekhar & Navlakha (2019), Proc. Royal Society B, Supplementary Eq. 2

    Args:
        front: Dict mapping (alpha, beta) tuples to [length, distance, tortuosity] lists
        actual_tree: Tuple of (total_root_length, total_travel_distance, path_tortuosity)

    Returns:
        Dict with keys:
            - epsilon: float - multiplicative ε-indicator (scaling factor)
            - alpha: float - interpolated alpha parameter
            - beta: float - interpolated beta parameter
            - gamma: float - computed as 1 - alpha - beta
            - epsilon_components: dict with material/transport/coverage ratios
            - corner_costs: dict with steiner/satellite/coverage corner values
    """
    # For each (alpha, beta) value, find distance to the actual tree
    distances = {}
    ratios = {}  # Store component ratios for each point

    for alpha_beta_value, alpha_beta_tree in front.items():
        # Division-by-zero guard: skip points with any zero cost dimension
        if any(v == 0 for v in alpha_beta_tree):
            continue

        material_ratio = actual_tree[0] / alpha_beta_tree[0]
        transport_ratio = actual_tree[1] / alpha_beta_tree[1]
        path_coverage_ratio = actual_tree[2] / alpha_beta_tree[2]

        epsilon = max(material_ratio, transport_ratio, path_coverage_ratio)
        distances[alpha_beta_value] = epsilon
        ratios[alpha_beta_value] = (
            material_ratio,
            transport_ratio,
            path_coverage_ratio,
        )

    # Handle edge case: no valid points
    if not distances:
        # Fall back to returning default values if all points have zeros
        return {
            "epsilon": float("inf"),
            "alpha": 0.0,
            "beta": 0.0,
            "gamma": 1.0,
            "epsilon_components": {
                "material": float("inf"),
                "transport": float("inf"),
                "coverage": float("inf"),
            },
            "corner_costs": {
                "steiner": (0.0, 0.0, 0.0),
                "satellite": (0.0, 0.0, 0.0),
                "coverage": (0.0, 0.0, 0.0),
            },
        }

    # Find the 3 nearest (alpha, beta) points by epsilon distance
    sorted_points = sorted(distances.items(), key=lambda x: x[1])

    # Get up to 3 closest points
    n_points = min(3, len(sorted_points))
    closest_points = sorted_points[:n_points]

    # Extract closest point's epsilon and ratios for the result
    closest_ab, closest_epsilon = closest_points[0]
    closest_ratios = ratios[closest_ab]

    # Barycentric interpolation using inverse-distance weighting
    if n_points == 1:
        # Single point: use directly
        alpha = float(closest_ab[0])
        beta = float(closest_ab[1])
    else:
        # Inverse distance weighting for 2 or 3 points
        # Add small epsilon to avoid division by zero when distance is exactly 0
        eps_guard = 1e-10

        weights = []
        for ab, dist in closest_points:
            weights.append(1.0 / (dist + eps_guard))

        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]

        # Interpolate alpha and beta
        alpha = sum(w * ab[0] for w, (ab, _) in zip(normalized_weights, closest_points))
        beta = sum(w * ab[1] for w, (ab, _) in zip(normalized_weights, closest_points))

        # Clamp to valid range (α ≥ 0, β ≥ 0, α + β ≤ 1)
        alpha = max(0.0, min(1.0, alpha))
        beta = max(0.0, min(1.0 - alpha, beta))

    # Compute gamma
    gamma = 1.0 - alpha - beta

    # Look up corner costs from the front
    # Steiner: α=1, β=0, γ=0 (minimizes length)
    # Satellite: α=0, β=1, γ=0 (minimizes distance)
    # Coverage: α=0, β=0, γ=1 (minimizes tortuosity)
    steiner_key = (1.0, 0.0)
    satellite_key = (0.0, 1.0)
    coverage_key = (0.0, 0.0)

    steiner_costs = front.get(steiner_key, [0.0, 0.0, 0.0])
    satellite_costs = front.get(satellite_key, [0.0, 0.0, 0.0])
    coverage_costs = front.get(coverage_key, [0.0, 0.0, 0.0])

    return {
        "epsilon": float(closest_epsilon),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "epsilon_components": {
            "material": float(closest_ratios[0]),
            "transport": float(closest_ratios[1]),
            "coverage": float(closest_ratios[2]),
        },
        "corner_costs": {
            "steiner": tuple(float(v) for v in steiner_costs),
            "satellite": tuple(float(v) for v in satellite_costs),
            "coverage": tuple(float(v) for v in coverage_costs),
        },
    }


DEFAULT_N_RANDOM = 100

def distance(pos1, pos2):
    """Calculate the Euclidean distance between two positions."""
    return math.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)


def calc_zones(G, root_node):
    """Calculate the Branched Zone, Basal Zone, and Apical Zone lengths along the primary root."""
    # Perform BFS to find nodes along the primary root
    bfs_paths = dict(nx.bfs_successors(G, root_node))

    # Collect primary root nodes
    PR_nodes = []
    for node, children in bfs_paths.items():
        if G.nodes[node].get("LR_index") is None:  # Primary root node
            PR_nodes.append(node)
            for child in children:
                if G.nodes[child].get("LR_index") is None:
                    PR_nodes.append(child)

    # Ensure PR_nodes are in order along the root path
    PR_nodes = list(dict.fromkeys(PR_nodes))

    # Identify the first and last lateral root insertion points
    first_lr_insertion_point = None
    last_lr_insertion_point = None

    for node in PR_nodes:
        neighbors = list(G.neighbors(node))
        if any(G.nodes[neighbor].get("LR_index") is not None for neighbor in neighbors):
            if first_lr_insertion_point is None:
                first_lr_insertion_point = node
            last_lr_insertion_point = node

    # Calculate zone lengths. A segment belongs to the zone it ends in:
    # segments up to the first insertion are basal, segments up to the last
    # insertion are branched, and the remaining segments are apical.
    branched_zone_length = 0
    basal_zone_length = 0
    apical_zone_length = 0

    pr_index = {node: index for index, node in enumerate(PR_nodes)}
    first_index = (
        pr_index[first_lr_insertion_point]
        if first_lr_insertion_point is not None
        else None
    )
    last_index = (
        pr_index[last_lr_insertion_point]
        if last_lr_insertion_point is not None
        else None
    )

    for index, (prev, current) in enumerate(
        zip(PR_nodes, PR_nodes[1:]), start=1
    ):
        segment_length = distance(G.nodes[prev]["pos"], G.nodes[current]["pos"])

        if first_index is None or index <= first_index:
            basal_zone_length += segment_length
        elif index <= last_index:
            branched_zone_length += segment_length
        else:
            apical_zone_length += segment_length

    return {
        "branched_zone_length": branched_zone_length,
        "basal_zone_length": basal_zone_length,
        "apical_zone_length": apical_zone_length,
    }


def calc_len_LRs_with_distances(H):
    """Calculate the 2D Euclidean distance for each lateral root from the first node to the last node, excluding intermediate nodes, and return the total length of each LR type in the graph."""
    # minimum length (px) for LR to be considered part of the network

    threshold = 0

    # dict of node ids : LR index, for each LR node
    idxs = nx.get_node_attributes(H, "LR_index")
    idxs = {k: v for k, v in idxs.items() if v is not None}  # drop empty (PR) nodes

    num_LRs = max(idxs.values()) + 1
    min_num_LRs = min(idxs.values())  # should be 1

    results = {}

    for i in range(min_num_LRs, num_LRs):
        # gather nodes corresponding to the current LR index
        selected = []

        for node in H.nodes(data="LR_index"):
            if node[1] == i:
                selected.append(node[0])
                # make note of the root degree (should be the same for all nodes in loop)
                current_degree = H.nodes[node[0]]["root_deg"]

        # to find the shallowest node in LR, we iterate through them
        # until we find the one whose parent_node has a lesser root degree
        sub = H.subgraph(selected)
        for node in sub.nodes():
            parent_node = list(H.predecessors(node))
            # print(node, parent_node)
            assert len(parent_node) == 1  # should be a tree
            if H.nodes[parent_node[0]]["root_deg"] < current_degree:
                sub_top = node

        # now we can DFS to order all nodes by increasing depth
        ordered = list(nx.dfs_tree(sub, sub_top).nodes())

        # also include the parent_node of the shallowest node in the LR (the 'branch point')
        parent_node = list(H.predecessors(ordered[0]))
        assert len(parent_node) == 1

        nodes_list = parent_node + ordered

        # Calculate the distance for the LR
        length = calc_root_len(H, nodes_list)

        # Exclude intermediate nodes
        if length < threshold:
            H.remove_nodes_from(ordered)
        else:
            # Now we can calculate the Euclidean distance from the first node to the last node
            # excluding intermediate nodes
            first_node_pos = H.nodes[nodes_list[0]]["pos"]
            last_node_pos = H.nodes[nodes_list[-1]]["pos"]
            distance_lr = distance(first_node_pos, last_node_pos)

            results[i] = [length, distance_lr]

    assert nx.is_tree(H)
    return results


def find_lowermost_node_of_primary_root(G, root_node):
    """Find the lowermost node of the primary root.

    Primary-root nodes are identified by ``LR_index is None``. The function
    works for both directed and undirected graphs. If the graph has no
    ``LR_index`` annotations at all, it falls back to the deepest node in the
    graph (the legacy behaviour, useful for synthetic test graphs).
    """
    has_lr_index = any(
        "LR_index" in data for _, data in G.nodes(data=True)
    )

    if has_lr_index:
        primary_nodes = [
            node
            for node, data in G.nodes(data=True)
            if data.get("LR_index") is None
        ]
        if not primary_nodes:
            raise ValueError(
                "Graph has LR_index annotations but no primary-root nodes "
                "(LR_index is None)."
            )
    else:
        primary_nodes = list(G.nodes())

    # The primary-root tip is the terminal primary node, not the base.
    tips = [
        node
        for node in primary_nodes
        if node != root_node and G.degree(node) == 1
    ]
    candidates = tips if tips else primary_nodes

    lowermost_node = max(
        candidates, key=lambda node: G.nodes[node]["pos"][1]
    )  # Find the primary-root node with the maximum y-coordinate
    return G.nodes[lowermost_node]["pos"]


def calculate_distance(p1, p2):
    """Compute 2D Euclidean distance between two (x,y) points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def region_weight(d_norm):
    """Return the quartic region-sampling weight for a normalized distance."""
    return max(0.0, 1.0 - float(d_norm) ** 2) ** 2


def estimate_rounds_for_region(G, n_samples=2000, region_factor=1.0,
                                confidence=0.95, plot=True, verbose=True,
                                show=True, save_path=None, front=None,
                                actual=None, scale_factor=1.0,
                                progress_callback=None, collect_trees=False,
                                min_length=None, multiple_base_connections=False,
                                normalized_cost=True):
    """
    Sample semi-random RSAs and estimate the number of optimization rounds
    needed to reach an elliptical region around the actual (straightened) tree.

    The region is an ellipse centered at the actual tree's (wiring, travel)
    coordinates, with semi-axes proportional to the actual tree's scaling
    distance to the front.

    Inside points are weighted by proximity to the actual tree using a
    quartic (Epanechnikov-like) kernel, weight 1 at the center and 0 at the
    boundary. Weighted statistics are computed for both the optimization
    rounds and the alpha values.

    The Pareto front returned and plotted is refined with every sampled
    architecture that is not dominated by the current front. The target
    ellipse itself remains fixed, based on the original front and actual tree.

    Args:
        G: Input graph.
        n_samples: Number of semi-random trees to generate.
        region_factor: Semi-axis scale as a fraction of the actual's scaling
                       distance. Default 1.0.
        confidence: Confidence level for the interval.
        plot: Create the sampling plot if True. A plot is also created when
              save_path is provided, even if plot is False.
        verbose: Print progress.
        show: Display the plot with plt.show() if True.
        save_path: Optional path for saving the plot (format inferred from
                   the extension, e.g. .svg).
        front: Optional Pareto front already computed for G. Reused to avoid
               recomputing it.
        actual: Optional straightened-tree reference already computed for G.
        scale_factor: Retained for API compatibility; ratio plots are
                       dimensionless and do not apply a length scale.
        progress_callback: Optional callable(done, total, n_inside) invoked
            periodically during semi-random tree generation.
        collect_trees: Store a compact geometry payload for every sampled tree
            in ``result['trees']`` and the straightened tree in
            ``result['actual_tree']``. Used by the interactive HTML hover panel.
        multiple_base_connections: If True, sample the variant for
            multiple connections to the root base.
        normalized_cost: If True, evaluate semi-random attachments in the
            common excess-over-best objective space. Set to False for the
            research comparison pipeline, which uses raw costs.

    Returns:
        dict with weighted stats for rounds and alpha, plus raw data.
    """
    H = copy.deepcopy(G)
    for u, v in H.edges():
        if 'weight' not in H[u][v]:
            pos_u = H.nodes[u]['pos']
            pos_v = H.nodes[v]['pos']
            H[u][v]['weight'] = point_dist(np.array(pos_u), np.array(pos_v))

    critical_nodes = get_critical_nodes(H)

    if front is None or actual is None:
        if verbose:
            print("Computing Pareto front...")
        front, actual = pareto_front_excess_best(
            H, min_length=min_length, multiple_base_connections=multiple_base_connections
        )

    l_best, d_sat = front_ratio_normalizers(front)

    from ariadne_roots.quantify import distance_from_front
    _, scaling_distance = distance_from_front(front, actual)

    # The greedy front is only an approximation. Keep a local copy that will
    # be refined with any non-dominated sampled architecture.
    updated_front = {
        float(alpha): [float(costs[0]), float(costs[1])]
        for alpha, costs in front.items()
    }

    actual_tree = (
        _tree_hover_payload(straighten_tree(H), None, None)
        if collect_trees
        else None
    )

    scaling_excess = max(0.0, (scaling_distance - 1) / scaling_distance)
    if scaling_excess > 0:
        radius_w = region_factor * scaling_excess * actual[0]
        radius_t = region_factor * scaling_excess * actual[1]
    else:
        # Degenerate ellipse if the actual tree lies on the front; use a tiny
        # non-zero radius so the normalized distance remains defined.
        radius_w = max(abs(actual[0]) * 1e-6, 1e-9)
        radius_t = max(abs(actual[1]) * 1e-6, 1e-9)
        if verbose:
            print("Warning: actual tree lies on the front; using a tiny region.")

    if verbose:
        print(f"Actual tree: wiring={actual[0]:.1f}, travel={actual[1]:.1f}")
        print(f"Scaling distance to front: {scaling_distance:.4f}")
        print(f"Ellipse radii: ({radius_w:.4f}, {radius_t:.4f})")

    max_rounds = len(critical_nodes) - 1

    if verbose:
        print(f"Max rounds: {max_rounds}")
        print(f"Generating {n_samples} semi-random trees...")

    all_points = []
    inside_data = []  # (rounds, alpha, weight)
    trees = []

    report_every = max(1, n_samples // 100)
    cost_function_factory = (
        excess_over_best_cost_factory(l_best, d_sat)
        if normalized_cost
        else None
    )
    for i in range(n_samples):
        alpha = np.random.uniform(0, 1)
        rounds = np.random.randint(0, max_rounds + 1)

        tree = pareto_steiner_fast_analytical_preserve_tips_semi_random(
            H,
            alpha=alpha,
            optimization_rounds=rounds,
            min_length=min_length,
            multiple_base_connections=multiple_base_connections,
            cost_function_factory=cost_function_factory,
        )

        if tree is not None:
            w, t = graph_costs(tree, critical_nodes=critical_nodes)

            # Incorporate non-dominated samples into the plotted front.
            is_dominated = any(
                fw <= w and ft <= t and (fw < w or ft < t)
                for fw, ft in updated_front.values()
            )
            if not is_dominated:
                dominated_keys = [
                    key
                    for key, (fw, ft) in updated_front.items()
                    if w <= fw and t <= ft and (w < fw or t < ft)
                ]
                for key in dominated_keys:
                    del updated_front[key]

                is_duplicate = any(
                    fw == w and ft == t
                    for fw, ft in updated_front.values()
                )
                if not is_duplicate:
                    key = float(alpha)
                    while key in updated_front:
                        key += 1e-12
                    updated_front[key] = [float(w), float(t)]

            d_norm = np.sqrt(((w - actual[0]) / radius_w) ** 2 +
                             ((t - actual[1]) / radius_t) ** 2)
            inside = d_norm <= 1
            # Quartic (Epanechnikov-like) kernel: smooth at the center and
            # at the boundary, with more weight close to the actual tree.
            weight = region_weight(d_norm)

            all_points.append((w, t, rounds, alpha, inside))

            if collect_trees:
                trees.append(_tree_hover_payload(tree, rounds, alpha))

            if inside:
                inside_data.append((rounds, alpha, weight))

        if progress_callback is not None and (
            (i + 1) % report_every == 0 or i + 1 == n_samples
        ):
            progress_callback(i + 1, n_samples, len(inside_data))

        if verbose and (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n_samples}, inside: {len(inside_data)}")

    if verbose:
        print(f"\nTotal inside region: {len(inside_data)}")

    if len(inside_data) == 0:
        result = {
            'n_inside': 0,
            'mean_rounds': None, 'ci_low': None, 'ci_high': None,
            'mean_rounds_normalized': None,
            'ci_low_normalized': None, 'ci_high_normalized': None,
            'mean_alpha': None, 'alpha_ci_low': None, 'alpha_ci_high': None,
            'all_points': all_points, 'actual': actual, 'front': updated_front,
            'scaling_distance': scaling_distance,
            'radius': (radius_w, radius_t),
            'l_best': float(l_best),
            'd_sat': float(d_sat),
            'normalized_cost': bool(normalized_cost),
            'max_rounds': max_rounds,
            'trees': trees,
            'actual_tree': actual_tree,
        }
    else:
        from scipy import stats

        rounds_arr = np.array([d[0] for d in inside_data])
        alphas_arr = np.array([d[1] for d in inside_data])
        weights_arr = np.array([d[2] for d in inside_data])

        total_weight = np.sum(weights_arr)
        # Effective sample size (Kish's formula)
        n_eff = total_weight ** 2 / np.sum(weights_arr ** 2)

        # Weighted mean helper
        def weighted_mean(values):
            return np.sum(weights_arr * values) / total_weight

        # Weighted std (reliability weights)
        def weighted_std(values, mean_val):
            var = np.sum(weights_arr * (values - mean_val) ** 2) / total_weight
            return np.sqrt(var)

        # Weighted CI helper
        def weighted_ci(values):
            mean_val = weighted_mean(values)
            std_val = weighted_std(values, mean_val)
            if n_eff > 1:
                sem = std_val / np.sqrt(n_eff)
                t_crit = stats.t.ppf((1 + confidence) / 2, df=n_eff - 1)
                return mean_val, mean_val - t_crit * sem, mean_val + t_crit * sem
            else:
                return mean_val, mean_val, mean_val

        mean_rounds, ci_low, ci_high = weighted_ci(rounds_arr)
        mean_alpha, alpha_ci_low, alpha_ci_high = weighted_ci(alphas_arr)

        result = {
            'n_inside': len(inside_data),
            'n_eff': n_eff,
            'mean_rounds': mean_rounds,
            'ci_low': ci_low,
            'ci_high': ci_high,
            'mean_rounds_normalized': mean_rounds / max_rounds,
            'ci_low_normalized': ci_low / max_rounds,
            'ci_high_normalized': ci_high / max_rounds,
            'mean_alpha': mean_alpha,
            'alpha_ci_low': alpha_ci_low,
            'alpha_ci_high': alpha_ci_high,
            'all_points': all_points,
            'actual': actual,
            'front': updated_front,
            'scaling_distance': scaling_distance,
            'radius': (radius_w, radius_t),
            'l_best': float(l_best),
            'd_sat': float(d_sat),
            'normalized_cost': bool(normalized_cost),
            'max_rounds': max_rounds,
            'trees': trees,
            'actual_tree': actual_tree,
        }

        if verbose:
            print(f"\nWeighted results (n_inside={len(inside_data)}, "
                  f"n_eff={n_eff:.1f}):")
            print(f"  Mean rounds: {mean_rounds:.2f} "
                  f"(normalized: {mean_rounds / max_rounds:.3f})")
            print(f"  {confidence*100:.0f}% CI: [{ci_low:.2f}, {ci_high:.2f}] "
                  f"(normalized: [{ci_low / max_rounds:.3f}, "
                  f"{ci_high / max_rounds:.3f}])")
            print(f"  Mean alpha: {mean_alpha:.3f}")
            print(f"  {confidence*100:.0f}% CI: [{alpha_ci_low:.3f}, "
                  f"{alpha_ci_high:.3f}]")

    if plot or save_path is not None:
        fig, ax = plt.subplots(figsize=(12, 9))

        # Display excess-over-best ratios; raw costs stay in the result.
        front_points = sorted(updated_front.values(), key=lambda p: p[0])
        fx = [p[0] / l_best for p in front_points]
        fy = [p[1] / d_sat for p in front_points]
        ax.plot(fx, fy, '-', color='black', linewidth=2,
                label='Pareto Front', zorder=3)

        # Ellipse around actual tree
        theta = np.linspace(0, 2 * np.pi, 200)
        cx = (actual[0] + radius_w * np.cos(theta)) / l_best
        cy = (actual[1] + radius_t * np.sin(theta)) / d_sat
        ax.plot(cx, cy, '--', color='red', linewidth=2,
                label='Target region', zorder=2)

        # Actual tree
        ax.scatter(actual[0] / l_best, actual[1] / d_sat,
                   marker='*', color='black', s=250,
                   zorder=6, label='Actual (straightened)', edgecolors='white')

        # All points, colored by optimization level, sized by alpha
        if all_points:
            pts_rounds = np.array([p[2] for p in all_points])
            pts_alphas = np.array([p[3] for p in all_points])
            pts_x = [p[0] / l_best for p in all_points]
            pts_y = [p[1] / d_sat for p in all_points]

            norm_rounds = pts_rounds / max(max_rounds, 1)
            hue = 0.67 * norm_rounds
            saturation = np.ones_like(hue) * 0.8
            value = np.ones_like(hue) * 0.9
            colors_hsv = np.stack([hue, saturation, value], axis=1)
            colors_rgb = hsv_to_rgb(colors_hsv)
            point_sizes = 10 + 70 * pts_alphas

            ax.scatter(pts_x, pts_y, c=colors_rgb, s=point_sizes, zorder=1,
                       edgecolors='none', alpha=0.7, label='Samples')

        ax.set_xlabel("L / L_best", fontsize=13)
        ax.set_ylabel("(D/N) / D_sat", fontsize=13)
        ax.set_title(f"Sampling for rounds estimation "
                     f"(radius={region_factor})", fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Vector colorbar for optimization level. Drawing the gradient as
        # rectangles keeps the saved SVG fully vector (no embedded PNG).
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.3])
        n_colors = 256
        hue_values = np.linspace(0, 0.67, n_colors)
        sat_values = np.ones(n_colors) * 0.8
        val_values = np.ones(n_colors) * 0.9
        hsv_cmap = np.stack([hue_values, sat_values, val_values], axis=1)
        rgb_cmap = hsv_to_rgb(hsv_cmap)
        cmap = LinearSegmentedColormap.from_list('rand_cmap', rgb_cmap)

        n_steps = 256
        for i in range(n_steps):
            cbar_ax.add_patch(
                Rectangle(
                    (0, i / n_steps),
                    1,
                    1 / n_steps,
                    facecolor=cmap(i / (n_steps - 1)),
                    edgecolor='none',
                    linewidth=0,
                )
            )
        cbar_ax.set_xlim(0, 1)
        cbar_ax.set_ylim(0, 1)
        cbar_ax.set_xticks([])
        cbar_ax.set_yticks([])
        for spine in cbar_ax.spines.values():
            spine.set_visible(False)
        cbar_ax.yaxis.set_label_position('right')
        cbar_ax.set_ylabel(
            'Optimization level\n(0 = fully random)',
            fontsize=9,
            rotation=90,
            labelpad=8,
        )

        # Horizontal bar at mean optimization level
        if len(inside_data) > 0:
            mean_pct = result['mean_rounds'] / max_rounds
            cbar_ax.axhline(
                y=mean_pct, color='black', linewidth=2.5, xmin=0, xmax=1
            )

        # Size legend note
        ax.text(0.02, 0.98, 'Point size: α value\n(small = low α, large = high α)',
                transform=ax.transAxes, fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Statistics text box
        if len(inside_data) > 0:
            stats_text = (
                f"Mean opt. level: {result['mean_rounds_normalized']:.3f} "
                f"(CI: [{result['ci_low_normalized']:.3f}, "
                f"{result['ci_high_normalized']:.3f}])\n"
                f"Mean α: {result['mean_alpha']:.3f} "
                f"(CI: [{result['alpha_ci_low']:.3f}, "
                f"{result['alpha_ci_high']:.3f}])\n"
                f"n inside: {result['n_inside']} "
                f"(n_eff: {result['n_eff']:.1f})"
            )
        else:
            stats_text = "No points inside region"

        ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85,
                          edgecolor='gray'))

        if save_path is not None:
            fig.savefig(save_path, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

    return result
