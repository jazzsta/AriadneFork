import networkx as nx
import numpy as np
import random

from bisect import insort
from functools import partial

STEINER_MIDPOINTS=10

DEFAULT_ALPHAS = np.arange(0, 1.01, 0.01)
DEFAULT_BETAS = np.arange(0, 1.01, 0.01)

# Extra resolution at the transport-dominated end of the 2D front.
# 20 values from 0.0005 through 0.0100; 0.01 is already in DEFAULT_ALPHAS.
SMALL_ALPHAS = np.linspace(0.0005, 0.01, 20)
DEFAULT_FRONT_ALPHAS = np.unique(
    np.concatenate([DEFAULT_ALPHAS, SMALL_ALPHAS])
)


def get_critical_nodes(G):
    """Given a graph G, return a list of its critical nodes (the main root base, which is the first node
    with index 0; and all root tips, which are nodes with degree 1).
    """
    critical_nodes = []
    for i in G.nodes():
        if i == 0 or G.degree(i) == 1:  # assumes root base node is 0
            critical_nodes.append(i)

    return critical_nodes


def straighten_tree(G):
    """
    Convert a digitized RSA to an abstract version with straight edges.

    Preserves the topology (parent-child relationships) and the positions of
    all branching nodes, tips, and the root base. Intermediate nodes along
    paths between branch points are removed. All edges become straight lines
    with Euclidean distances as weights.

    Args:
        G: NetworkX graph (directed or undirected) representing the digitized RSA

    Returns:
        H: NetworkX graph with same type, same branching nodes/tips/base,
           but straight edges between them
    """
    if G.is_directed():
        H = nx.DiGraph()
    else:
        H = nx.Graph()

    # Identify nodes to keep: base (0), tips (degree 1), and branch points (degree >= 3)
    nodes_to_keep = set()
    for node in G.nodes():
        deg = G.degree(node)
        if node == 0 or deg == 1 or deg >= 3:
            nodes_to_keep.add(node)

    # Copy kept nodes with their attributes
    for node in nodes_to_keep:
        H.add_node(node, **G.nodes[node])

    # Find paths between kept nodes in the original tree and add straight edges
    for u in nodes_to_keep:
        for v in nodes_to_keep:
            if u >= v:
                continue
            try:
                path = nx.shortest_path(G, source=u, target=v)
                # Only connect if no other kept nodes are in between
                interior = set(path[1:-1])
                if not interior.intersection(nodes_to_keep):
                    # Direct connection with Euclidean distance
                    pos_u = G.nodes[u]['pos']
                    pos_v = G.nodes[v]['pos']
                    weight = point_dist(pos_u, pos_v)
                    H.add_edge(u, v, weight=weight)
            except (nx.NetworkXNoPath, KeyError):
                continue

    # Copy graph-level attributes
    H.graph.update(G.graph)

    return H

def graph_costs(G, critical_nodes=None):
    """Use breadth-first search to compute wiring cost and average travel distance of a graph G.

    Args:
        G (nx.Graph): The graph to compute the costs for
        critical_nodes (list): The list of critical nodes to consider. If None, all
            nodes are considered.

    Returns:
        total_root_length (float): The wiring cost of the graph. Wiring cost is the
            total length of the edges in the network.
        average_travel_distance (float): The mean distance from the root base to
            the measured nodes. By default, all non-base nodes contribute;
            when critical nodes are specified, only those nodes contribute. With
            tip-preserving trees this is the mean base-to-tip path length.
    """
    # initialize costs
    total_root_length = 0
    average_travel_distance = 0

    # dictionary that stores each node's distance to the base_node
    distance_to_base = {}
    # this method assumes node 0 is the base_node
    base_node = 0
    # node 1 has distance 0 from the base_node
    distance_to_base[base_node] = 0

    # dictionary that stores each node's parent_node in the bfs
    # this way we avoid visiting the same node twice
    parent_node = {}
    parent_node[base_node] = None

    # nodes_to_visit: nodes that have been discovered but not yet visited
    nodes_to_visit = [base_node]
    visited_nodes = set()

    # lists that store the edge lengths and the distances from the nodes to each base_node
    edge_lengths = []
    travel_distances_to_base = []
    while len(nodes_to_visit) > 0:
        # visit the next discovered but not visited node
        current_node = nodes_to_visit.pop(0)

        # if we are trying to  visit an already-visited node, => we have a cycle
        if current_node in visited_nodes:
            return float("inf"), float("inf")

        # we've visited current_node
        visited_nodes.add(current_node)

        # go through current_node's children and add the unvisited nodes to the nodes_to_visit
        for child_node in G.neighbors(current_node):
            # ignore current_node's parent_node, this was already visited in the bfs
            if child_node != parent_node[current_node]:
                edge_length = G[current_node][child_node]["weight"]
                edge_lengths.append(edge_length)

                # to get to the base_node, the child_node must go to current_node and then to the base_node
                # thus, child_node's distance_to_base = distance from child_node to current_node + distance from current_node to base
                child_distance_to_base = edge_length + distance_to_base[current_node]
                distance_to_base[child_node] = child_distance_to_base

                # if we have specified a set of critical nodes, only those nodes contribute to conduction delay
                if critical_nodes == None or child_node in critical_nodes:
                    travel_distances_to_base.append(child_distance_to_base)
                parent_node[child_node] = current_node
                nodes_to_visit.append(child_node)

    # if not every node was visited, => graph is not connected
    assert len(visited_nodes) == G.number_of_nodes()

    total_root_length = sum(edge_lengths)
    if travel_distances_to_base:
        average_travel_distance = (
            sum(travel_distances_to_base) / len(travel_distances_to_base)
        )

    return total_root_length, average_travel_distance


def graph_costs_3d_path_tortuosity(G, critical_nodes=None):
    """Use BFS to compute the wiring cost, conduction delay and total path coverage of a graph G.

    Args:
        G (nx.Graph): The graph to compute the costs for
        critical_nodes (list): The list of critical nodes to consider. If None, all
            nodes are considered.

    Returns:
        total_root_length (float): The wiring cost of the graph. Wiring cost is the total length of
            the edges in the network.
        total_travel_distance (float): The conduction delay of the graph. Conduction delay is the sum of
            the distances from each point to the base node. By default, computes conduction
            delay for all nodes. If you specify a set of critical nodes, then only those
            nodes are used for computing conduction delay.
        total_path_coverage: the sum of the tortuosity of all the root paths. The tortuosity per
            path is defined as the ratio of the actual path length to the shortest path
            length between the base node and the root tip. The total path coverage is the sum of
            the tortuosity of all the root paths.
    """
    # initialize costs
    total_root_length = 0
    total_travel_distance = 0
    total_path_coverage = 0

    # dictionary that stores each node's distance to the base_node
    distance_to_base = {}
    # this method assumes node 0 is the base_node
    base_node = 0
    # base node has distance 0 from the base_node
    distance_to_base[base_node] = 0
    # position of the base node
    base_pos = G.nodes[base_node]["pos"]

    # dictionary that stores each node's parent_node in the bfs
    # this way we avoid visiting the same node twice
    parent_node = {}
    parent_node[base_node] = None

    # nodes_to_visit: nodes that have been discovered but not yet visited
    nodes_to_visit = [base_node]
    visited_nodes = set()

    # lists that store the edge lengths, the distances from the nodes to each base_node,
    # and the straight distances from the nodes to the base_node
    edge_lengths = []
    travel_distances_to_base = []
    straight_distances_to_base = []
    while len(nodes_to_visit) > 0:
        # visit the next discovered but not visited node
        current_node = nodes_to_visit.pop(0)

        # if we are trying to  visit an already-visited node, => we have a cycle
        if current_node in visited_nodes:
            return float("inf"), float("inf"), float("inf")

        # we've visited current_node
        visited_nodes.add(current_node)

        # go through current_node's children and add the unvisited nodes to the nodes_to_visit
        for child_node in G.neighbors(current_node):
            # ignore current_node's parent_node, this was already visited in the bfs
            if child_node != parent_node[current_node]:
                edge_length = G[current_node][child_node]["weight"]
                edge_lengths.append(edge_length)

                # to get to the base_node, the child_node must go to current_node and then to the base_node
                # thus, child_node's distance_to_base = distance from child_node to current_node + distance from current_node to base
                child_distance_to_base = edge_length + distance_to_base[current_node]
                distance_to_base[child_node] = child_distance_to_base

                # if we have specified a set of critical nodes, only those nodes contribute to conduction delay
                if critical_nodes == None or child_node in critical_nodes:
                    travel_distances_to_base.append(child_distance_to_base)
                    # position of the critical node
                    child_pos = G.nodes[child_node]["pos"]
                    # straight distance from the critical node to the base node
                    straight_distance_to_base = point_dist(base_pos, child_pos)
                    straight_distances_to_base.append(straight_distance_to_base)
                parent_node[child_node] = current_node
                nodes_to_visit.append(child_node)

    # if not every node was visited, => graph is not connected
    assert len(visited_nodes) == G.number_of_nodes()

    # compute the total path coverage
    for i in range(len(travel_distances_to_base)):
        # Handle coincident nodes: if straight distance is 0, tortuosity ratio is 1.0
        # This occurs when a critical node is at the same position as the base node
        if straight_distances_to_base[i] == 0:
            total_path_coverage += 1.0
        else:
            total_path_coverage += (
                travel_distances_to_base[i] / straight_distances_to_base[i]
            )

    total_root_length = sum(sorted(edge_lengths))
    total_travel_distance = sum(sorted(travel_distances_to_base))

    return total_root_length, total_travel_distance, total_path_coverage


def slope_vector(p1, p2):
    """Return the displacement vector from ``p1`` to ``p2``.

    In this module "slope" means the affine direction vector ``m`` such that
    ``p2 = p1 + 1 * m``. For ``0 <= t <= 1``, ``p1 + m * t`` is a point on
    the line segment from ``p1`` to ``p2``.

    This is a componentwise displacement, not the scalar Cartesian slope
    ``dy / dx``. It is computed as ``m = p2 - p1``.
    """
    # points must have the same dimension
    assert len(p1) == len(p2)

    slope_vec = []
    for i in range(len(p1)):
        slope_vec.append(p2[i] - p1[i])
    return slope_vec


def delta_point(p1, slope, t):
    """Return ``p1 + t * slope`` for an n-dimensional point.

    Here ``slope`` is the affine direction vector produced by
    :func:`slope_vector`, not the scalar Cartesian slope. For
    ``0 <= t <= 1``, the result lies on the line segment from ``p1`` toward
    ``p1 + slope``.

    Works for any dimension.
    """
    point = []
    assert len(p1) == len(slope)
    for i in range(len(p1)):
        point.append(p1[i] + t * slope[i])
    return point


def steiner_points(p1, p2, npoints=10):
    """Given two points p1 and p2, this method divides the p1-p2 line segment into several
    line segments.

    This method returns all of the intermediate points along the p1-p2 line

    npoints specifies how many intermediate points to create; the bigger this is, the
    more finely we divide the line segment
    """
    # get the slope such that p2 = p1 + m*t
    # for 0 <= t <= 1 this gives us a point along the p1-p2 line segment
    slope = slope_vector(p1, p2)

    # the more points, the smaller the gap between points
    delta = 1.0 / (npoints + 1)

    # we will vary t between 0 and 1 to get different points along the line segment
    t = delta
    midpoints = []
    while t < 1:
        p3 = delta_point(p1, slope, t)
        midpoints.append(tuple(p3))
        t += delta

    return midpoints


def _pareto_cost_excess_over_best(
    total_root_length,
    total_travel_distance,
    alpha,
    *,
    l_mst=1.0,
    d_sat=1.0,
    n_tips=1,
):
    """Internal weighted cost with each objective normalized by its reference.

    Minimizes ``alpha * L / L_mst + (1 - alpha) * D_avg / D_sat``, where
    ``D_avg = total_travel_distance / n_tips``, ``L_mst`` is the critical-node
    MST length, and ``D_sat`` is the mean direct base-to-tip distance of the
    satellite tree.

    This callback is used by the analytical tip-preserving generator
    (``pareto_steiner_fast_analytical_preserve_tips_semi_random``). The
    generator calls it with the candidate attachment's incremental wiring
    length and the new tip's cumulative base-to-tip travel length, not the
    final tree-average travel. Both the average and cumulative passes provide
    the same kind of candidate-tip cumulative travel; they differ only in
    ``n_tips``. Dividing that travel by ``n_tips`` expresses the candidate
    tip's contribution to the average; dividing by ``d_sat`` then normalizes
    it to the satellite reference. ``n_tips`` is the active divisor: the
    number of tips attached so far for the average strategy, or the final
    number of tips for the cumulative strategy.

    The default normalizers are all 1.0, so the unparameterized function is
    also the raw cumulative cost ``alpha * L + (1 - alpha) * T``.
    """
    assert 0 <= alpha <= 1
    assert l_mst > 0
    assert d_sat > 0
    assert n_tips > 0

    normalized_length = total_root_length / l_mst
    normalized_travel = total_travel_distance / (n_tips * d_sat)
    cost = alpha * normalized_length + (1 - alpha) * normalized_travel
    return cost


def pareto_cost_3d_path_tortuosity(
    total_root_length, total_travel_distance, total_path_coverage, alpha, beta
):
    """Computes the pareto cost.

    alpha * total_root_length + beta * total_travel_distance - gamma * total_path_coverage

    alpha + beta + gamma = 1

    When alpha = beta = 0, gamma = 1 => cost = -total_path_coverage will be minimized =>
        total_path_coverage will be maximized
    When alpha = gamma = 0, beta = 1 => cost = total_travel_distance will be minimized
    When beta = gamma = 0, alpha = 1 => cost = total_root_length will be minimized

    total_root_length: the sum of the lengths of the edges in the root network
        (a.k.a. material cost, wiring cost)
    total_travel_distance: the sum of the lengths of the shortest paths from every
        lateral root tip to the base node of the network. (a.k.a. the satellite cost,
        conduction delay)
    total_path_coverage: the sum of the tortuosity of all the root paths. The tortuosity per
        path is defined as the ratio of the actual path length to the shortest path
        length between the root and the root tip. The total path coverage is the sum of
        the tortuosity of all the root paths.
    """
    assert 0 <= alpha <= 1
    assert 0 <= beta <= 1
    assert alpha + beta <= 1, "alpha + beta must be <= 1 (gamma cannot be negative)"

    gamma = 1 - alpha - beta
    cost = (
        alpha * total_root_length
        + beta * total_travel_distance
        - gamma * total_path_coverage
    )

    return cost


def point_dist(p1, p2):
    """Euclidean distance between two different points (of any dimension)"""
    assert len(p1) == len(p2)
    sq_dist = 0
    for i in range(len(p1)):
        x1, x2 = p1[i], p2[i]
        sq_dist += (x1 - x2) ** 2
    return sq_dist**0.5


def node_dist(G, u, v):
    """Gets the euclidean distance between two different nodes in a graph

    Assumes each node has an attribute 'pos' corresponding to its coordinate
    """
    p1 = G.nodes[u]["pos"]
    p2 = G.nodes[v]["pos"]
    return point_dist(p1, p2)


def k_nearest_neighbors(G, u, k=None, candidate_nodes=None):
    """Given a graph G and a node u, this method gets u's closest neighbors in G

    The closest neighbors are determined using the euclidean distance between the nodes

    if candidate_nodes is given, the method only considers the closest neighbor out of the candida
    """
    if candidate_nodes == None:
        candidate_nodes = list(G.nodes())

    if u in candidate_nodes:
        candidate_nodes.remove(u)

    nearest_neighbors = sorted(candidate_nodes, key=lambda v: node_dist(G, u, v))
    if k != None:
        assert type(k) == int
        nearest_neighbors = nearest_neighbors[:k]
    return nearest_neighbors


def satellite_tree(G):
    """Constructs the satellite tree out of G; this is a graph in which every node is connected
    to the root base by a direct line
    """
    # assume the _node is node 0
    base_node = 0

    H = nx.Graph()

    H.add_node(base_node)
    H.nodes[base_node]["distance_to_base"] = 0
    base_pos = G.nodes[base_node]["pos"]
    H.nodes[base_node]["pos"] = base_pos

    critical_nodes = get_critical_nodes(G)

    # connect every critical node to the base_node with a direct edge
    for u in critical_nodes:
        if u == base_node:
            continue
        H.add_edge(base_node, u)
        H.nodes[u]["pos"] = G.nodes[u]["pos"]
        H[base_node][u]["weight"] = node_dist(G, base_node, u)

    return H





def get_min_lateral_length(G, factor=0.5):
    base_node = 0
    nude_lengths = []

    for node in G.nodes():
        if node == base_node:
            continue
        if G.degree(node) == 1:
            total_length = 0
            current = node
            prev = None

            while current != base_node:
                # Find the edge incident to current that doesn't go to prev
                next_node = None
                for u, v in G.edges(current):
                    neighbor = v if u == current else u
                    if neighbor != prev:
                        next_node = neighbor
                        break

                if next_node is None:
                    break

                # Get edge weight
                if 'weight' in G[current][next_node]:
                    total_length += G[current][next_node]['weight']
                else:
                    pos_current = np.array(G.nodes[current]['pos'])
                    pos_next = np.array(G.nodes[next_node]['pos'])
                    total_length += point_dist(pos_current, pos_next)

                if G.degree(next_node) > 2:
                    break

                prev = current
                current = next_node

            nude_lengths.append(total_length)

    if not nude_lengths:
        return 0.0

    return min(nude_lengths) * factor




def sample_random_attachment(
    G,
    H,
    out_nodes,
    min_length,
    allow_base=False,
    base_min_length=None,
    base_node=0,
):
    """
    Sample a random valid attachment.

    Returns ``(u, v, tip, point, attach_type)`` or ``None``. The normal
    attachment type is ``"edge"``. When ``allow_base`` is True, a direct
    ``base -> tip`` action is also a candidate and is returned as
    ``attach_type == "base"``. The number of base children is not fixed.

    Respects the min_length and nude-zone constraints for edge attachments.
    Direct base edges use ``base_min_length`` (default: ``min_length``).
    """
    if not out_nodes:
        return None
    if base_min_length is None:
        base_min_length = min_length

    base_pos = H.nodes[base_node]["pos"]
    base_tips = []
    if allow_base:
        base_tips = [
            tip
            for tip in out_nodes
            if point_dist(base_pos, G.nodes[tip]["pos"])
            >= base_min_length
        ]

    segments = []
    cumulative = 0.0

    for a, b in H.edges():
        da = H.nodes[a].get("distance_to_base", 0)
        db = H.nodes[b].get("distance_to_base", 0)
        u, v = (a, b) if da <= db else (b, a)

        p_u = np.asarray(H.nodes[u]["pos"])
        p_v = np.asarray(H.nodes[v]["pos"])
        L = point_dist(p_u, p_v)
        if L < 2 * min_length:
            continue

        # The valid interval on the edge is [min_length, L - min_length].
        # This directly enforces the nude zone against the endpoints. With
        # min_length == 0 the interval is the full edge, so the sampled point
        # may coincide with an endpoint; the caller still adds a new internal
        # node, leaving the topology binary but allowing zero-length edges.
        s_lo = min_length
        s_hi = L - min_length

        segments.append((cumulative, u, v, L, s_lo, s_hi))
        cumulative += s_hi - s_lo

    if base_tips and (
        cumulative <= 0
        or np.random.random()
        < len(base_tips) / (len(base_tips) + len(segments))
    ):
        tip = base_tips[np.random.randint(len(base_tips))]
        return base_node, base_node, tip, base_pos, "base"

    if cumulative > 0:
        r = np.random.uniform(0.0, cumulative)
        lo, hi = 0, len(segments) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if segments[mid][0] <= r:
                lo = mid
            else:
                hi = mid - 1

        cum_start, u, v, L, s_lo, s_hi = segments[lo]
        s = float(np.clip(s_lo + (r - cum_start), s_lo, s_hi))

        p_u = np.asarray(H.nodes[u]["pos"])
        p_v = np.asarray(H.nodes[v]["pos"])
        point = p_u + (s / L) * (p_v - p_u)

        # Pick a random tip that is far enough from the sampled point
        valid_tips = []
        for tip in out_nodes:
            if point_dist(point, G.nodes[tip]['pos']) >= min_length:
                valid_tips.append(tip)

        if valid_tips:
            tip = valid_tips[np.random.randint(len(valid_tips))]
            return u, v, tip, point, "edge"

    return None


def best_small_edge_attachment(
    G,
    H,
    out_nodes,
    alpha,
    min_length,
    cost_function=_pareto_cost_excess_over_best,
):
    """Return the best deterministic short-edge fallback attachment.

    This mirrors the greedy algorithm's ``small_edge`` fallback and is used by
    the randomized generator when no normally constrained attachment exists.
    """
    best_cost = float("inf")
    best_action = None

    for u, v in H.edges():
        if (
            H.nodes[u].get("distance_to_base", float("inf"))
            > H.nodes[v].get("distance_to_base", float("inf"))
        ):
            u, v = v, u

        p_u = np.array(H.nodes[u]["pos"])
        p_v = np.array(H.nodes[v]["pos"])
        for tip in out_nodes:
            cost, point, attach_type = find_optimal_t_on_analytical(
                p_u=p_u,
                p_v=p_v,
                p_tip=G.nodes[tip]["pos"],
                dist_to_base_u=H.nodes[u]["distance_to_base"],
                alpha=alpha,
                min_length=min_length,
                cost_function=cost_function,
            )
            if attach_type != "small_edge" or point is None:
                continue
            if cost < best_cost:
                best_cost = cost
                best_action = (u, v, tip, point)

    return best_action


def excess_over_best_cost_factory(l_mst, d_sat):
    """Return a per-step cost factory for the common objective space.

    The returned factory accepts the active travel divisor and produces a
    callable evaluating
    ``alpha * L / L_mst + (1 - alpha) * (T / divisor) / D_sat``.
    """
    def factory(divisor):
        return partial(
            _pareto_cost_excess_over_best,
            l_mst=l_mst,
            d_sat=d_sat,
            n_tips=divisor,
        )

    return factory


def pareto_steiner_fast_analytical_preserve_tips_semi_random(
        G, alpha=None, min_length_factor=0.5,
        optimization_rounds=0, verbose=False, record=False,
        strategy="average", cost_function=None,
        cost_function_factory=None, multiple_base_connections=False,
        min_length=None, base_min_length=None):
    """
    Continuous (analytical) Pareto Steiner tree with tip preservation.

    Enforces the nude zone constraint:
    a new branch point must be at least min_length away from the endpoints of
    the edge it splits, and at least min_length away from the new tip.

    ``optimization_rounds`` counts greedy decisions, including the basal
    connection.  With ``optimization_rounds=0`` every connection, the basal one
    included, is drawn at random; with ``optimization_rounds=r`` the first ``r``
    connections follow the Pareto-greedy rule and the rest are random.

    ``alpha`` is the raw trade-off weight in
    ``alpha * L + (1 - alpha) * T / d``. The strategy chooses the travel
    divisor ``d``:

    - ``strategy="average"``: ``d = m``, the number of tips attached so far;
    - ``strategy="cumulative"``: ``d = N``, the final number of tips, fixed.

    The greedy geometry always receives cumulative travel distance ``T``. No
    transformation of alpha is applied. Supplying ``cost_function`` overrides
    the two built-in strategies; the callable then receives
    ``(total_root_length, total_travel_distance, alpha)`` and owns its
    normalization. If ``cost_function`` is None, ``cost_function_factory`` may
    be supplied instead: it is called once per step with the active travel
    divisor and must return a callable with the same signature as
    ``cost_function``. An explicit ``min_length`` overrides the value derived
    from ``min_length_factor``.

    ``multiple_base_connections`` adds a direct base-to-tip attachment as a
    candidate at every step. The number of base children is not fixed, and tips
    are not assigned to pre-existing basal subtrees: the base simply becomes
    another possible attachment point. Every non-base attachment still adds a
    binary internal node.

    ``base_min_length`` overrides the nude-zone threshold for direct edges to
    the base. It defaults to 0 when ``multiple_base_connections`` is True
    (basal roots are exempt), otherwise to ``min_length``.

    If the construction cannot connect every tip, the partial tree is rejected:
    the function returns ``None`` (or ``(None, frames)`` when ``record=True``).
    """
    if alpha is None:
        alpha = np.random.uniform(0, 1)
    assert 0 <= alpha <= 1
    if strategy not in ("average", "cumulative"):
        raise ValueError("strategy must be 'average' or 'cumulative'")

    base_node = 0
    critical_nodes = get_critical_nodes(G)
    n_tips = sum(1 for node in critical_nodes if node != 0)
    if min_length is None:
        min_length = get_min_lateral_length(G, min_length_factor)
    else:
        min_length = float(min_length)
    if base_min_length is None:
        # Direct base edges represent roots leaving the base, so they are
        # exempt from the branch nude-zone constraint when multiple base
        # connections are enabled. Callers can still override this.
        base_min_length = (
            0.0 if multiple_base_connections else min_length
        )
    else:
        base_min_length = float(base_min_length)

    H = nx.Graph()
    H.add_node(base_node)
    H.nodes[base_node]["distance_to_base"] = 0
    H.nodes[base_node]["pos"] = G.nodes[base_node]["pos"]
    H.nodes[base_node]["is_base"] = True

    out_nodes = set(critical_nodes)
    out_nodes.remove(base_node)

    node_index = max(critical_nodes) + 1

    frames = []
    if record:
        frames.append(H.copy())

    # Step 1: connect the base to a first tip.
    #
    # If the optimization budget still allows a greedy round, use the greedy
    # rule (closest tip).  Otherwise draw uniformly among the tips that are far
    # enough away, so that the null model randomizes the basal connection too.
    base_pos = H.nodes[base_node]["pos"]
    valid_first_tips = [
        t for t in out_nodes
        if point_dist(G.nodes[t]['pos'], base_pos) >= base_min_length
    ]
    if not valid_first_tips:
        # Basal-tip fallback: the base must connect to some tip even when the
        # straight-line distance is below the nude-zone threshold.
        valid_first_tips = list(out_nodes)
    if not valid_first_tips:
        if record:
            return None, frames
        return None

    if optimization_rounds > 0:
        first_tip = min(valid_first_tips,
                        key=lambda t: point_dist(G.nodes[t]['pos'], base_pos))
    else:
        first_tip = valid_first_tips[np.random.randint(len(valid_first_tips))]

    tip_pos = G.nodes[first_tip]['pos']
    dist = point_dist(base_pos, tip_pos)

    H.add_node(first_tip)
    H.nodes[first_tip]["pos"] = tip_pos
    H.nodes[first_tip]["is_tip"] = True
    H.add_edge(base_node, first_tip, weight=dist)
    H.nodes[first_tip]["distance_to_base"] = dist
    out_nodes.remove(first_tip)

    if record:
        frames.append(H.copy())

    # min_length == 0 is permitted for exploratory fronts. Edge attachments
    # still add one internal node and one tip; direct base attachments add
    # only a tip. The non-base topology therefore remains binary, but
    # attachments can coincide with existing nodes/tips, producing zero-length
    # edges and overlapping coordinates.
    iteration = 2
    while out_nodes:
        use_random = (iteration - 1) >= optimization_rounds
        tips_after_this_step = n_tips - len(out_nodes) + 1
        if cost_function is None:
            divisor = (
                tips_after_this_step
                if strategy == "average"
                else n_tips
            )
            if cost_function_factory is not None:
                step_cost_function = cost_function_factory(divisor)
            else:
                step_cost_function = partial(
                    _pareto_cost_excess_over_best,
                    l_mst=1.0,
                    d_sat=1.0,
                    n_tips=divisor,
                )
        else:
            step_cost_function = cost_function

        if not use_random:
            # --- GREEDY MODE (Analytical) ---
            best_cost = float('inf')
            best_action = None
            best_cost_small = float('inf')
            best_action_small = None

            if multiple_base_connections:
                # The base is an extra possible attachment point at every
                # step. Direct base edges are not forced into a fixed number
                # of subtrees and do not reserve any tips for a particular
                # basal root.
                base_pos = H.nodes[base_node]["pos"]
                for tip in out_nodes:
                    dist = point_dist(
                        base_pos, G.nodes[tip]["pos"]
                    )
                    if dist < base_min_length:
                        continue
                    cost = step_cost_function(dist, dist, alpha)
                    if cost < best_cost:
                        best_cost = cost
                        best_action = (
                            base_node,
                            base_node,
                            tip,
                            base_pos,
                            "base",
                        )

            for u, v in H.edges():
                if H.nodes[u].get("distance_to_base", float('inf')) > H.nodes[v].get("distance_to_base", float('inf')):
                    u, v = v, u

                p_u = np.array(H.nodes[u]['pos'])
                p_v = np.array(H.nodes[v]['pos'])
                for tip in out_nodes:
                    cost, point, attach_type = find_optimal_t_on_analytical(
                        p_u=p_u, p_v=p_v, p_tip=G.nodes[tip]['pos'],
                        dist_to_base_u=H.nodes[u]['distance_to_base'],
                        alpha=alpha, min_length=min_length,
                        cost_function=step_cost_function,
                    )
                    if point is None:
                        continue

                    if attach_type == 'edge':
                        if cost < best_cost:
                            best_cost = cost
                            best_action = (
                                u, v, tip, point, "edge"
                            )
                    elif attach_type == 'small_edge':
                        if cost < best_cost_small:
                            best_cost_small = cost
                            best_action_small = (
                                u, v, tip, point, "edge"
                            )

            if best_action is not None:
                u, v, tip, best_point, attach_type = best_action
            elif best_action_small is not None:
                u, v, tip, best_point, attach_type = (
                    best_action_small
                )
            else:
                break
        else:
            # --- RANDOM MODE ---
            chosen = sample_random_attachment(
                G,
                H,
                out_nodes,
                min_length,
                allow_base=multiple_base_connections,
                base_min_length=base_min_length,
            )
            if chosen is None:
                fallback = best_small_edge_attachment(
                    G, H, out_nodes, alpha, min_length,
                    cost_function=step_cost_function,
                )
                if fallback is None:
                    break
                u, v, tip, best_point = fallback
                attach_type = "edge"
            else:
                u, v, tip, best_point, attach_type = chosen

        # --- APPLY ACTION ---
        if attach_type == "base":
            # Direct root-base connection: no new internal node is added.
            # The base degree can therefore grow beyond one, while every
            # non-base attachment remains binary.
            tip_pos = G.nodes[tip]["pos"]
            dist = point_dist(H.nodes[base_node]["pos"], tip_pos)
            H.add_node(tip, pos=tip_pos, is_tip=True)
            H.add_edge(base_node, tip, weight=dist)
            H.nodes[tip]["distance_to_base"] = dist
            out_nodes.remove(tip)
            iteration += 1
            if record:
                frames.append(H.copy())
            continue

        new_node = node_index
        node_index += 1
        H.add_node(new_node, pos=tuple(best_point), is_internal=True)
        H.remove_edge(u, v)

        dist_u_new = point_dist(H.nodes[u]['pos'], best_point)
        dist_new_v = point_dist(H.nodes[v]['pos'], best_point)
        dist_new_tip = point_dist(best_point, G.nodes[tip]['pos'])

        H.add_edge(u, new_node, weight=dist_u_new)
        H.add_edge(new_node, v, weight=dist_new_v)

        H.add_node(tip)
        H.nodes[tip]["pos"] = G.nodes[tip]["pos"]
        H.nodes[tip]["is_tip"] = True
        H.add_edge(new_node, tip, weight=dist_new_tip)

        # Distances to base
        dist_to_base_u = H.nodes[u].get('distance_to_base', 0)
        H.nodes[new_node]["distance_to_base"] = dist_to_base_u + dist_u_new
        H.nodes[tip]["distance_to_base"] = H.nodes[new_node]["distance_to_base"] + dist_new_tip

        update_distances_downstream(H, v, H.nodes[new_node]["distance_to_base"] + dist_new_v)

        out_nodes.remove(tip)
        iteration += 1

        if record:
            frames.append(H.copy())

    if out_nodes:
        # A tree that does not contain every original tip would have missing
        # wiring and travel contributions, making its costs artificially low.
        if record:
            return None, frames
        return None

    if record:
        return H, frames
    return H


def pareto_steiner_fast_excess_best(
    G, alpha, l_mst, d_sat, multiple_base_connections=False,
    strategy="cumulative", **kwargs
):
    """Greedy generator for the excess-over-best normalized objective.

    It minimizes ``alpha * L / L_mst + (1 - alpha) * D_avg / D_sat`` with the
    raw input alpha. ``L_mst`` is the critical-node MST length and ``D_sat``
    is the satellite tree's mean direct base-to-tip distance. The normalization constants
    are supplied by the caller and no alpha transformation is used. With
    ``multiple_base_connections=True``, the base is available as an extra
    attachment point at every step. The number of base children is not fixed,
    and each non-base attachment remains binary.

    ``strategy="average"`` divides the candidate tip's cumulative travel by the
    number of tips attached so far. ``strategy="cumulative"`` divides it by the
    final number of tips (the previous default).
    """
    if (
        not np.isfinite(l_mst)
        or not np.isfinite(d_sat)
        or l_mst <= 0
        or d_sat <= 0
    ):
        return None
    critical_nodes = get_critical_nodes(G)

    return pareto_steiner_fast_analytical_preserve_tips_semi_random(
        G,
        alpha,
        optimization_rounds=len(critical_nodes),
        strategy=strategy,
        cost_function_factory=excess_over_best_cost_factory(l_mst, d_sat),
        multiple_base_connections=multiple_base_connections,
        **kwargs,
    )


def _cost_function_weights(cost_function, alpha):
    """Return the wiring and travel coefficients of a linear Pareto cost.

    Both supported costs are positive linear combinations of the incremental
    wiring length and the new tip's cumulative travel distance. Evaluating each
    unit contribution recovers the coefficients the analytical solver needs.
    """
    wiring_weight = cost_function(1.0, 0.0, alpha)
    travel_weight = cost_function(0.0, 1.0, alpha)
    return float(wiring_weight), float(travel_weight)


def find_optimal_t_on_analytical(
    p_u,
    p_v,
    p_tip,
    dist_to_base_u,
    alpha,
    min_length,
    cost_function=_pareto_cost_excess_over_best,
):
    """
    Find optimal attachment point along the line from p_u to p_v for tip at p_tip.

    Args:
        p_u, p_v: Endpoints of the direction line (p_u is in tree, p_v is toward tip)
        p_tip: Position of the tip to attach
        dist_to_base_u: Distance from base to u
        alpha: Pareto weight
        min_length: Minimum edge length
        cost_function: Weighted cost over the incremental wiring and the new
            tip's cumulative travel distance. Defaults to
            ``_pareto_cost_excess_over_best``, the cost used by the main
            excess-over-best front. When its identity normalizers are used,
            this is the raw cumulative cost.

    Returns:
        (cost, best_point, attach_type)
    """
    p_u = np.array(p_u)
    p_v = np.array(p_v)
    p_tip = np.array(p_tip)

    e_vec = p_v - p_u
    L = np.linalg.norm(e_vec)

    if L < 1e-6:
        return (float('inf'), None, 'edge')

    e_hat = e_vec / L

    # Edge too short for valid attachment
    if L < 2 * min_length:
        midpoint = p_u + 0.5 * e_vec
        dist_to_tip = np.linalg.norm(p_tip - midpoint)
        wiring = dist_to_tip
        travel = dist_to_tip + dist_to_base_u + 0.5 * L
        cost = cost_function(wiring, travel, alpha)
        return (cost, tuple(midpoint), 'small_edge')

    # min_length == 0 is allowed for exploratory fronts. In that case
    # t_min = 0 and t_max = 1, so the attachment point can coincide with an
    # existing endpoint. The caller still inserts a new internal node, so the
    # topology remains binary; zero-length edges and coincident nodes may
    # appear.
    t_min = min_length / L
    t_max = 1.0 - t_min

    w_vec = p_tip - p_u
    w_dot_e = np.dot(w_vec, e_vec)
    w_norm_sq = np.dot(w_vec, w_vec)

    def cost_at(t):
        point = p_u + t * e_vec
        d = np.linalg.norm(p_tip - point)
        wiring = d
        travel = d + dist_to_base_u + t * L
        return cost_function(wiring, travel, alpha), d

    candidates = [t_min, t_max]

    # The analytical candidate roots depend only on the relative weight of
    # wiring and travel, not on the absolute scale of the cost function.
    wiring_weight, travel_weight = _cost_function_weights(
        cost_function, alpha
    )
    total_weight = wiring_weight + travel_weight
    if total_weight <= 0:
        return (float('inf'), None, 'edge')
    wiring_fraction = wiring_weight / total_weight
    travel_fraction = travel_weight / total_weight

    if wiring_fraction == 1.0:
        t_perp = w_dot_e / (L * L)
        t_perp = np.clip(t_perp, t_min, t_max)
        candidates.append(t_perp)
    elif wiring_fraction > 0.0:
        k = 2 * wiring_fraction - wiring_fraction * wiring_fraction
        a = L * L
        b = -2.0 * w_dot_e
        c = (
            w_dot_e * w_dot_e
            - travel_fraction * travel_fraction * L * L * w_norm_sq
        ) / (k * L * L)
        disc = b * b - 4.0 * a * c

        if disc >= 0:
            sqrt_disc = np.sqrt(disc)
            for root in [(-b + sqrt_disc) / (2.0 * a), (-b - sqrt_disc) / (2.0 * a)]:
                if t_min <= root <= t_max:
                    point = p_u + root * e_vec
                    d_root = np.linalg.norm(p_tip - point)
                    if d_root > 1e-12:
                        lhs = (L * L * root - w_dot_e) / d_root
                        rhs = -travel_fraction * L
                        if abs(lhs - rhs) < 1e-8 or lhs < 0:
                            candidates.append(root)

    best_cost = float('inf')
    best_t = None
    for t in candidates:
        t = np.clip(t, t_min, t_max)
        cost, d = cost_at(t)
        if d < min_length:
            continue
        if cost < best_cost:
            best_cost = cost
            best_t = t

    if best_t is None:
        return (float('inf'), None, 'edge')

    best_point = p_u + best_t * e_vec
    return (best_cost, tuple(best_point), 'edge')







def pareto_steiner_fast_3d_path_tortuosity(G, alpha, beta):
    """Given a graph G and a value 0 <= {alpha, beta} <= 1, compute the Pareto-optimal tree
    connecting the base node to all of the lateral root tips of G.

    cost = alpha * total_root_length + beta * total_travel_distance - gamma * total_path_coverage

    alpha + beta + gamma = 1

    When alpha = beta = 0, gamma = 1 => cost = -total_path_coverage will be minimized =>
        total_path_coverage will be maximized
    When alpha = gamma = 0, beta = 1 => cost = total_travel_distance will be minimized =>
        Satellite tree will be constructed
    When beta = gamma = 0, alpha = 1 => cost = total_root_length will be minimized =>
        Steiner tree will be constructed

    total_root_length: the sum of the lengths of the edges in the root network
        (a.k.a. material cost, wiring cost)
    total_travel_distance: the sum of the lengths of the shortest paths from every
        lateral root tip to the base node of the network. (a.k.a. the satellite cost,
        conduction delay)
    total_path_coverage: the sum of the tortuosity of all the root paths. The tortuosity per
        path is defined as the ratio of the actual path length to the shortest path
        length between the base node and the root tip. The total path coverage is the sum of
        the tortuosity of all the root paths.

    The algorithm uses a greedy approach: always take the edge that will reduce the
    pareto cost of the tree by the smallest amount
    """
    assert 0 <= alpha <= 1
    assert 0 <= beta <= 1

    # assume the base_node is node 0
    base_node = 0

    H = nx.Graph()

    H.add_node(base_node)
    # every node will keep track of its distance to the base
    H.nodes[base_node]["distance_to_base"] = 0
    base_pos = G.nodes[base_node]["pos"]
    H.nodes[base_node]["pos"] = base_pos
    added_nodes = 1

    # every node will keep track of the shortest path to the base_node
    H.nodes[base_node]["straight_distance_to_base"] = 0

    critical_nodes = get_critical_nodes(G)

    # critical nodes that have currently been added to the tree
    in_nodes = set([base_node])

    # critical nodes that have not yet been added to the tree
    out_nodes = set(critical_nodes)
    out_nodes.remove(base_node)

    graph_total_root_length = 0
    graph_total_travel_distance = 0

    """
    closest_neighbors is a dictionary. The keys are nodes that are currently in the tree.
    The value associated with each node u is list of nodes that need to  be added to the
    tree, sorted in order of how close each node is to u.
    """
    closest_neighbors = {}
    for u in critical_nodes:
        closest_neighbors[u] = k_nearest_neighbors(
            G, u, k=None, candidate_nodes=critical_nodes[:]
        )

    """
    unpaired_nodes contains the set of nodes for which we need to (re)-compute the closest
    node that has not been added to the tree.
    """
    unpaired_nodes = set([base_node])

    # keeps track of what the id of the next node added to the tree should be.
    node_index = max(critical_nodes) + 1

    steps = 0

    """
    The optimization this algorithm performs is that we don't need to consider every
    combination (u, v) where u is in the tree and v is not in the tree. We only need to
    consider combinations where u is in the tree, and v is the closest node to u that has
    not been added to the  tree. This is because any other combination would never be the
    optimal greedy choice.

    best_edges stores all of these potentially optimal edges to add
    """
    best_edges = []

    while added_nodes < len(critical_nodes):
        assert len(out_nodes) > 0
        best_edge = None
        best_total_root_length = None
        best_total_travel_distance = None
        best_cost = float("inf")

        best_choice = None
        best_midpoint = None

        # go through nodes for which we need to (re)-compute its closest neighbor outside the tree
        for u in unpaired_nodes:
            assert H.has_node(u)
            assert "distance_to_base" in H.nodes[u]

            invalid_neighbors = []
            closest_neighbor = None
            """
            Go through u's closest neighbors and find the closest one that has not been
            added to the tree
            """
            for i in range(len(closest_neighbors[u])):
                v = closest_neighbors[u][i]
                if H.has_node(v):
                    invalid_neighbors.append(v)
                else:
                    # once we find the closest neighbor not in the tree,
                    closest_neighbor = v
                    break

            """
            if any of the closest neighbors are no longer valid partners, remove them from
            the list of closest neighbors
            """
            for invalid_neighbor in invalid_neighbors:
                closest_neighbors[u].remove(invalid_neighbor)

            assert closest_neighbor != None
            assert not H.has_node(closest_neighbor)

            p1 = H.nodes[u]["pos"]
            p2 = G.nodes[closest_neighbor]["pos"]

            # compute hypothetical cost of connecting u to its closest neighbor
            edge_length = point_dist(p1, p2)
            total_root_length = edge_length
            total_travel_distance = edge_length + H.nodes[u]["distance_to_base"]
            total_path_coverage = total_travel_distance / point_dist(base_pos, p2)
            cost = pareto_cost_3d_path_tortuosity(
                total_root_length=total_root_length,
                total_travel_distance=total_travel_distance,
                total_path_coverage=total_path_coverage,
                alpha=alpha,
                beta=beta,
            )

            # add this candidate edge to the list of best edges
            # insort maintains the list in sorted order based on cost
            insort(best_edges, (cost, u, closest_neighbor))

        # We will add the candidate edge with the smallest cost
        # because we maintained these edges in sorted order, it's O(1) to get the next edge to add
        cost, u, v = best_edges.pop(0)

        # go through all the candidate edges and see which ones are no longer valid
        best_edges2 = []
        # u and v are now unpaired, we need to find their respective closest neighbors outside of the tree
        unpaired_nodes = set([u, v])
        for cost, x, y in best_edges:
            # if another node had v as its closet neighbor, we need to find its next-closest neighbor going forward
            if y == v:
                unpaired_nodes.add(x)
            else:
                best_edges2.append((cost, x, y))
        best_edges = best_edges2

        assert H.has_node(u)
        assert not H.has_node(v)
        H.add_node(v)
        H.nodes[v]["pos"] = G.nodes[v]["pos"]
        # v is now in the tree, not outside the tree
        in_nodes.add(v)
        out_nodes.remove(v)

        # connect u to v, adding several midpoints along the way
        p1 = H.nodes[u]["pos"]
        p2 = H.nodes[v]["pos"]
        midpoints = steiner_points(p1, p2, npoints=STEINER_MIDPOINTS)
        midpoint_nodes = []

        # add a new node for every midpoint being added along the u-v line segment
        for midpoint in midpoints:
            midpoint_node = node_index
            node_index += 1
            H.add_node(midpoint_node)
            H.nodes[midpoint_node]["pos"] = midpoint

            # get the distance from the midpoint  to all nodes that need to be added to t he tree
            neighbors = []
            for out_node in out_nodes:
                out_coord = G.nodes[out_node]["pos"]
                dist = point_dist(midpoint, out_coord)
                neighbors.append((dist, out_node))

            # add the newly-added midpoint node to closest_neighbors
            neighbors = sorted(neighbors)
            closest_neighbors[midpoint_node] = []
            for dist, neighbor in neighbors:
                closest_neighbors[midpoint_node].append(neighbor)

            midpoint_nodes.append(midpoint_node)

            # midpoint_node is unpaired, we need to add it to the candidate edges in the next iteration
            unpaired_nodes.add(midpoint_node)

        # connect all of the points in the line segment: u, v, and all the nodes in between
        line_nodes = [v] + list(reversed(midpoint_nodes)) + [u]
        for i in range(-1, -len(line_nodes), -1):
            n1 = line_nodes[i]
            n2 = line_nodes[i - 1]
            H.add_edge(n1, n2)
            H[n1][n2]["weight"] = node_dist(H, n1, n2)
            assert "distance_to_base" in H.nodes[n1]
            H.nodes[n2]["distance_to_base"] = (
                node_dist(H, n2, u) + H.nodes[u]["distance_to_base"]
            )
            H.nodes[n2]["straight_distance_to_base"] = H.nodes[n2][
                "distance_to_base"
            ] / node_dist(H, n2, base_node)

        added_nodes += 1
    return H


def update_distances_downstream(H, start_node, new_dist_to_base):
    """
    Update distance_to_base for start_node and all its descendants.
    """
    old_dist = H.nodes[start_node].get('distance_to_base', 0)
    delta = new_dist_to_base - old_dist

    if abs(delta) < 1e-6:
        return

    # BFS from start_node to update all downstream nodes
    queue = [(start_node, None)]  # (node, parent)
    visited = set()

    while queue:
        node, parent = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)

        H.nodes[node]["distance_to_base"] += delta

        for neighbor in H.neighbors(node):
            if neighbor != parent:
                queue.append((neighbor, node))




def pareto_front_3d_path_tortuosity(G, progress_callback=None):
    """
    Given a graph G, compute the Pareto front of optimal solutions for the 3D path tortuosity

    This allows to compare how G was connected and how G could have been connected had it
    been trying to optimize wiring cost, conduction delay, and path tortuosity

    Args:
        G (nx.Graph): The graph to compute the Pareto front for
        progress_callback: Optional callable(done, total, label) invoked after
            each valid (alpha, beta) combination.
    Returns:
        front (dict): A dictionary of edge_lengths, travel_distances_to_base, and
            path_coverages for (each alpha, beta) value on the front
        actual (tuple): The actual total_root_length, total_travel_distance, and
            total_path_coverage of the original plant
    """
    critical_nodes = get_critical_nodes(G)

    # test: compute the actual total_root_length, total_travel_distance, and
    # total_path_coverage for the original plant
    mactual, sactual, pactual = graph_costs_3d_path_tortuosity(
        G, critical_nodes=critical_nodes
    )
    actual = (mactual, sactual, pactual)

    # dictionary of edge_lengths, travel_distances_to_base, and path_coverages for each
    # alpha, beta value on the front
    front = {}
    combinations = [
        (alpha, beta)
        for alpha in DEFAULT_ALPHAS
        for beta in DEFAULT_BETAS
        if alpha + beta <= 1
    ]
    total_combinations = len(combinations)

    for combination_index, (alpha, beta) in enumerate(
        combinations, start=1
    ):
        H = None
        # if alpha = 0 and beta = 1 compute the satellite tree in linear time
        if alpha == 0 and beta == 1:
            H = satellite_tree(G)
        else:
            H = pareto_steiner_fast_3d_path_tortuosity(G, alpha, beta)

        # compute the wiring cost, conduction delay and path coverage
        # only the original critical nodes contribute to conduction delay
        total_root_length, total_travel_distance, total_path_coverage = (
            graph_costs_3d_path_tortuosity(H, critical_nodes=critical_nodes)
        )
        front[(alpha, beta)] = [
            total_root_length,
            total_travel_distance,
            total_path_coverage,
        ]
        if progress_callback is not None:
            progress_callback(
                combination_index,
                total_combinations,
                (
                    f"3D front, α = {float(alpha):.2f}, "
                    f"β = {float(beta):.2f}"
                ),
            )

    return front, actual




def random_tree_3d_path_tortuosity(G):
    """
    Given a graph G, compute 1000 random spanning trees as in Conn et al. 2017.
    Only consider the critical nodes (and root node) of G.

    Args:
        G (nx.Graph): The graph to compute the random trees for
    Returns:
        costs (list): A list of (mactual, sactual, pactual) tuples for each random tree which
            represent the wiring cost, conduction delay, and path coverage of the tree.
    """
    random.seed(a=None)
    random_trees = []  # list of 1000 random trees
    costs = []

    for i in range(1000):  # 1000 random trees
        # instantiate random tree
        R = nx.Graph()
        G_critical_nodes = get_critical_nodes(G)

        while len(G_critical_nodes) > 0:
            # randomly draw 1 node from G's critical nodes
            index = random.randrange(len(G_critical_nodes))
            g = G_critical_nodes[index]

            if len(R.nodes) > 0:  # if R is not empty
                # add the new point AND a random edge
                r_index = random.randrange(len(R.nodes))  # get a random node from R
                r = list(R.nodes)[r_index]
                R.add_node(g, pos=G.nodes.data()[g]["pos"])
                R.add_edge(r, g, weight=node_dist(R, r, g))

            else:  # if R is empty
                # add the new point
                R.add_node(g, pos=G.nodes.data()[g]["pos"])

            # remove added node from candidate list and repeat
            del G_critical_nodes[index]

        random_trees.append(R)

    for R in random_trees:
        # compute costs for each R, to compare with G
        mactual, sactual, pactual = graph_costs_3d_path_tortuosity(R)
        costs.append((mactual, sactual, pactual))

    return costs


def critical_node_mst_length(G, critical_nodes):
    """Euclidean MST length spanning the critical nodes."""
    nodes = list(critical_nodes)
    if len(nodes) < 2:
        return float("nan")
    complete = nx.Graph()
    for index, u in enumerate(nodes):
        for v in nodes[index + 1:]:
            complete.add_edge(
                u,
                v,
                weight=float(
                    point_dist(G.nodes[u]["pos"], G.nodes[v]["pos"])
                ),
            )
    mst = nx.minimum_spanning_tree(complete, weight="weight")
    return float(
        sum(data["weight"] for _, _, data in mst.edges(data=True))
    )


def common_space_mst_length(G, critical_nodes=None):
    """Return ``L_mst``: the critical-node MST length."""
    if critical_nodes is None:
        critical_nodes = get_critical_nodes(G)
    return critical_node_mst_length(G, critical_nodes)


def satellite_total_travel(G, critical_nodes=None):
    """Return the satellite tree's total direct base-to-tip distance.

    The satellite tree connects every tip directly to the base, so its total
    travel distance is the sum of the straight-line base-to-tip distances.
    """
    if critical_nodes is None:
        critical_nodes = get_critical_nodes(G)
    tips = [
        node
        for node in critical_nodes
        if node != 0 and G.degree(node) == 1
    ]
    if not tips:
        return float("nan")
    return float(
        sum(
            point_dist(G.nodes[0]["pos"], G.nodes[tip]["pos"])
            for tip in tips
        )
    )


def satellite_average_travel(G, critical_nodes=None):
    """Return ``D_sat``: the satellite tree's mean direct base-to-tip distance."""
    if critical_nodes is None:
        critical_nodes = get_critical_nodes(G)
    tips = [
        node
        for node in critical_nodes
        if node != 0 and G.degree(node) == 1
    ]
    if not tips:
        return float("nan")
    return satellite_total_travel(G, tips) / len(tips)


def common_space_references(G, critical_nodes=None):
    """Return ``(L_mst, D_sat)`` for the common objective space."""
    if critical_nodes is None:
        critical_nodes = get_critical_nodes(G)
    return (
        common_space_mst_length(G, critical_nodes),
        satellite_average_travel(G, critical_nodes),
    )


def _cost_dominates(left, right):
    """Return True when ``left`` Pareto-dominates ``right``."""
    return (
        left[0] <= right[0]
        and left[1] <= right[1]
        and (left[0] < right[0] or left[1] < right[1])
    )


def pareto_front_excess_best(
    G,
    tree_payloads=None,
    min_length=None,
    multiple_base_connections=False,
    progress_callback=None,
):
    """Excess-over-best Pareto front for wiring and average travel.

    For each alpha, two analytical generators are run: one with the
    current-average travel divisor and one with the cumulative-average divisor
    over all tips. If one result is dominated by the other, only the
    non-dominated result is kept. If neither dominates, both are retained under
    the alpha key and a tiny ``alpha + 1e-9`` key.

    ``min_length=0`` is allowed. The generated trees remain binary but may
    contain zero-length edges and coincident nodes.

    ``progress_callback``, when provided, is called as
    ``progress_callback(done, total, label)`` after each alpha value.
    """
    for u, v in G.edges():
        if "weight" not in G[u][v]:
            G[u][v]["weight"] = point_dist(
                G.nodes[u]["pos"], G.nodes[v]["pos"]
            )

    critical_nodes = get_critical_nodes(G)
    straight = straighten_tree(G)
    actual = graph_costs(straight, critical_nodes=critical_nodes)
    l_mst, d_sat = common_space_references(G)

    # min_length == 0 can leave zero-length edges and coincident nodes in the
    # generated trees. Only (L, D_avg) is used below, and graph_costs sums
    # edge lengths, so those degeneracies do not change the front costs.
    front = {}
    total_alphas = len(DEFAULT_FRONT_ALPHAS)
    for alpha_index, alpha in enumerate(DEFAULT_FRONT_ALPHAS, start=1):
        candidates = []
        for strategy in ("average", "cumulative"):
            tree = pareto_steiner_fast_excess_best(
                G,
                alpha,
                l_mst,
                d_sat,
                min_length=min_length,
                multiple_base_connections=multiple_base_connections,
                strategy=strategy,
            )
            if tree is None:
                continue
            costs = graph_costs(tree, critical_nodes=critical_nodes)
            candidates.append((strategy, tree, costs))

        if not candidates:
            if progress_callback is not None:
                progress_callback(
                    alpha_index,
                    total_alphas,
                    f"2D front, α = {float(alpha):.2f}",
                )
            continue

        kept = []
        for strategy, tree, costs in candidates:
            if any(
                _cost_dominates(other_costs, costs)
                for _, _, other_costs in candidates
            ):
                continue
            if any(
                np.allclose(
                    costs,
                    other_costs,
                    rtol=1e-12,
                    atol=1e-12,
                )
                for _, _, other_costs in kept
            ):
                continue
            kept.append((strategy, tree, costs))

        for index, (strategy, tree, costs) in enumerate(kept):
            key = alpha if index == 0 else alpha + 1e-9 * index
            front[key] = [costs[0], costs[1]]
            if tree_payloads is not None:
                tree_payloads[key] = _tree_hover_payload(
                    tree, None, alpha
                )
        if progress_callback is not None:
            progress_callback(
                alpha_index,
                total_alphas,
                f"2D front, α = {float(alpha):.2f}",
            )
    return clean_pareto_front(front), actual


def _front_alpha_index(alpha, alpha_values):
    """Return the closest alpha-grid index, or None if outside tolerance."""
    distances = np.abs(alpha_values - float(alpha))
    index = int(np.argmin(distances))
    if distances[index] <= 1e-6:
        return index
    return None


def normalize_pareto_front(front, l_mst, d_sat):
    """Convert absolute 2D costs into common-space ratios.

    ``front`` maps an alpha value to ``(L, D/N)``. ``l_mst`` is the
    critical-node MST length and ``d_sat`` is the satellite tree's mean direct
    base-to-tip distance. Both must be finite and positive.

    Returns a new dictionary with ``(L / L_mst, (D/N) / D_sat)`` pairs. An
    empty dictionary is returned when no front point can be normalized.
    """
    if not front:
        return {}

    l_mst = float(l_mst)
    d_sat = float(d_sat)
    if not np.isfinite(l_mst) or l_mst <= 0:
        raise ValueError("L_mst must be finite and positive")
    if not np.isfinite(d_sat) or d_sat <= 0:
        raise ValueError("D_sat must be finite and positive")

    normalized = {}
    for alpha, costs in front.items():
        if costs is None or len(costs) < 2:
            continue
        length = float(costs[0])
        travel = float(costs[1])
        if not np.isfinite(length) or not np.isfinite(travel):
            continue
        normalized[alpha] = [length / l_mst, travel / d_sat]
    return normalized


def infimum_pareto_front(fronts, alphas=None, normalizers=None):
    """Compute the alpha-wise componentwise infimum of several fronts.

    Each input front maps an alpha value to 2D costs. When ``normalizers`` is
    supplied, it must contain one ``(L_mst, D_sat)`` pair per front and each
    front is normalized with ``normalize_pareto_front``. When ``normalizers``
    is omitted, the fronts are assumed to contain already-normalized
    ``(L / L_mst, (D/N) / D_sat)`` coordinates.

    For every alpha in ``alphas``, the infimum uses the minimum length and
    minimum travel among all supplied points generated at that alpha. If no
    front contains that alpha, the previous non-empty alpha point is carried
    forward. Leading alpha values without a point are filled with the first
    available point.

    Returns a list of ``(length_ratio, travel_ratio)`` tuples aligned with
    ``alphas``. It contains one point per requested alpha whenever at least one
    front supplies a finite point, and is empty when no usable point exists.
    """
    front_list = list(fronts)
    if not front_list:
        return []

    if normalizers is None:
        normalized_fronts = front_list
    else:
        normalizer_list = list(normalizers)
        if len(normalizer_list) != len(front_list):
            raise ValueError(
                "normalizers must contain one (L_mst, D_sat) pair per front"
            )
        normalized_fronts = [
            normalize_pareto_front(front, l_mst, d_sat)
            for front, (l_mst, d_sat) in zip(front_list, normalizer_list)
        ]

    alpha_values = np.asarray(
        DEFAULT_FRONT_ALPHAS if alphas is None else alphas, dtype=float
    )
    if alpha_values.ndim != 1 or alpha_values.size == 0:
        raise ValueError("alphas must be a non-empty one-dimensional sequence")

    buckets = [[] for _ in range(alpha_values.size)]
    for normalized in normalized_fronts:
        for alpha, costs in normalized.items():
            if not np.isfinite(costs[0]) or not np.isfinite(costs[1]):
                continue
            index = _front_alpha_index(alpha, alpha_values)
            if index is not None:
                buckets[index].append(costs)

    result = [None] * alpha_values.size
    previous = None
    for index, bucket in enumerate(buckets):
        if bucket:
            previous = (
                min(float(costs[0]) for costs in bucket),
                min(float(costs[1]) for costs in bucket),
            )
        result[index] = previous

    first = next((point for point in result if point is not None), None)
    if first is None:
        return []
    return [first if point is None else point for point in result]


def clean_pareto_front(front):
    """
    Remove dominated points from a Pareto front.
    A point is dominated if there exists another point with both lower
    wiring AND lower travel.
    """
    points = [(alpha, w, t) for alpha, (w, t) in front.items()]
    # Sort by wiring ascending
    points.sort(key=lambda x: (x[1], x[2]))

    cleaned = {}
    best_travel = float('inf')

    for alpha, w, t in points:
        if t < best_travel:
            best_travel = t
            cleaned[alpha] = [w, t]

    return cleaned

def _tree_hover_payload(tree, rounds, alpha):
    """Serialize a sampled tree for the interactive HTML hover panel.

    Positions and edges are stored as compact numeric arrays so thousands of
    trees can be embedded without carrying NetworkX objects or Matplotlib
    figures into the report.
    """
    nodes = list(tree.nodes())
    node_index = {node: i for i, node in enumerate(nodes)}
    positions = []
    for node in nodes:
        pos = tree.nodes[node]["pos"]
        positions.append([round(float(pos[0]), 2), round(float(pos[1]), 2)])
    edges = [
        [node_index[u], node_index[v]]
        for u, v in tree.edges()
    ]
    return {
        "p": positions,
        "e": edges,
        "b": node_index.get(0, 0),
        "a": None if alpha is None else round(float(alpha), 4),
        "r": None if rounds is None else int(rounds),
    }


def random_steiner_wrapper_analytical(
    G,
    n,
    optimization_rounds=0,
    min_length=None,
    multiple_base_connections=False,
    l_mst=None,
    d_sat=None,
):
    """Random baseline using the analytical tip-preserving Steiner generator.

    This is the UI baseline: it uses the same continuous (analytical)
    attachment rule as the optimal front, with ``optimization_rounds=0`` so
    every connection is drawn randomly. Travel distance is reported as the
    average base-to-tip path length. With ``multiple_base_connections=True``,
    direct base-to-tip attachments are available at every step.

    When ``l_mst`` and ``d_sat`` are supplied, the semi-random generator
    evaluates candidates in the normalized common objective space.
    """
    cost_function_factory = None
    if (
        l_mst is not None
        and d_sat is not None
        and np.isfinite(l_mst)
        and np.isfinite(d_sat)
        and l_mst > 0
        and d_sat > 0
    ):
        cost_function_factory = excess_over_best_cost_factory(
            l_mst, d_sat
        )

    costs, trees = [], []
    for _ in range(n):
        alpha = np.random.uniform(0, 1)
        tree = pareto_steiner_fast_analytical_preserve_tips_semi_random(
            G,
            alpha=alpha,
            optimization_rounds=optimization_rounds,
            min_length=min_length,
            multiple_base_connections=multiple_base_connections,
            cost_function_factory=cost_function_factory,
        )
        if tree is not None:
            m, s = graph_costs(tree, get_critical_nodes(tree))
            costs.append((m, s))
            trees.append(tree)
    return costs, trees
