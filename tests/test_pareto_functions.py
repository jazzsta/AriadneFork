"""Comprehensive tests for the Pareto analysis modules.

Tests cover:
- get_critical_nodes() - identifying root base and tips
- graph_costs() - wiring cost and conduction delay computation
- pareto_cost() - legacy Pareto cost calculation
- pareto_cost_3d_path_tortuosity() - 3D Pareto cost with tortuosity
- point_dist() - Euclidean distance
- node_dist() - distance between graph nodes
- k_nearest_neighbors() - nearest neighbor finding
- satellite_tree() - satellite tree construction
- pareto_front() - raw research Pareto front computation
- pareto_front_generic() - greedy and semi-random Pareto front computation
- random_tree() - random tree generation
- Helper functions (slope_vector, delta_point, steiner_points)
"""

import pytest
import math
import networkx as nx

from ariadne_roots.pareto_functions import (
    DEFAULT_FRONT_ALPHAS,
    get_critical_nodes,
    graph_costs,
    infimum_pareto_front,
    normalize_pareto_front,
    pareto_cost_3d_path_tortuosity,
    point_dist,
    node_dist,
    k_nearest_neighbors,
    satellite_tree,
    slope_vector,
    delta_point,
    steiner_points,
    pareto_steiner_fast_3d_path_tortuosity,
    pareto_front_excess_best,
    excess_over_best_cost_factory,
    random_steiner_wrapper_analytical,
)
from ariadne_roots.legacy import pareto_cost
from ariadne_roots.research import (
    pareto_front,
    pareto_steiner_fast,
    pareto_steiner_fast_analytical_preserve_tips,
    random_tree_costs as random_tree,
)
from ariadne_roots import pareto_functions


# ========== Test get_critical_nodes() ==========


def test_get_critical_nodes_linear(simple_linear_graph):
    """Test critical nodes identification on linear graph."""
    critical = get_critical_nodes(simple_linear_graph)
    # Node 0 (root) and node 2 (tip with degree 1) should be critical
    assert 0 in critical, "Root node 0 should be critical"
    assert 2 in critical, "Tip node 2 should be critical"
    assert 1 not in critical, "Middle node 1 should not be critical"
    assert len(critical) == 2, "Should have exactly 2 critical nodes"


def test_get_critical_nodes_branching(simple_branching_graph):
    """Test critical nodes on branching graph."""
    critical = get_critical_nodes(simple_branching_graph)
    # Node 0 (root), node 2 (tip), node 3 (tip)
    assert 0 in critical
    assert 2 in critical
    assert 3 in critical
    assert len(critical) == 3


def test_get_critical_nodes_single_node(edge_case_single_node):
    """Test critical nodes on single-node graph."""
    critical = get_critical_nodes(edge_case_single_node)
    # Single node is both root and has degree 0, so it's critical as root
    assert 0 in critical
    assert len(critical) == 1


# ========== Test graph_costs() ==========


def test_graph_costs_linear(simple_linear_graph):
    """Test wiring cost and average travel distance on linear graph."""
    wiring, delay = graph_costs(simple_linear_graph)

    # Wiring cost: sum of all edge lengths = 10 + 10 = 20
    assert math.isclose(
        wiring, 20.0, rel_tol=1e-8
    ), f"Expected wiring 20.0, got {wiring}"

    # Average travel distance: nodes 1 and 2 have distances 10 and 20
    assert math.isclose(delay, 15.0, rel_tol=1e-8), f"Expected delay 15.0, got {delay}"


def test_graph_costs_linear_critical_nodes_only(simple_linear_graph):
    """Test conduction delay with only critical nodes."""
    critical = get_critical_nodes(simple_linear_graph)
    wiring, delay = graph_costs(simple_linear_graph, critical_nodes=critical)

    # Wiring cost unchanged
    assert math.isclose(wiring, 20.0, rel_tol=1e-8)

    # Conduction delay: only critical nodes (0, 2)
    # Node 0 distance: 0 (not counted as child), Node 2 distance: 20
    assert math.isclose(delay, 20.0, rel_tol=1e-8), f"Expected delay 20.0, got {delay}"


def test_graph_costs_branching(simple_branching_graph):
    """Test costs on branching graph."""
    wiring, delay = graph_costs(simple_branching_graph)

    # Wiring: 10 + 10 + 10 = 30
    assert math.isclose(wiring, 30.0, rel_tol=1e-8)

    # Average travel distance: nodes 1,2,3 have distances 10,20,20
    assert math.isclose(delay, 50.0 / 3.0, rel_tol=1e-8)


def test_graph_costs_single_node(edge_case_single_node):
    """Test costs on single-node graph."""
    wiring, delay = graph_costs(edge_case_single_node)

    # No edges, no delay
    assert math.isclose(wiring, 0.0, rel_tol=1e-8)
    assert math.isclose(delay, 0.0, rel_tol=1e-8)


def test_graph_costs_disconnected_graph(edge_case_disconnected):
    """Test that disconnected graph raises assertion or returns inf."""
    # Graph with nodes but no edges should fail connectivity check
    with pytest.raises(AssertionError):
        graph_costs(edge_case_disconnected)


def test_graph_costs_cyclic_graph():
    """Test that cyclic graph returns infinite costs."""
    # Create a simple cycle: 0 -- 1 -- 2 -- 0
    G = nx.Graph()
    G.add_node(0, pos=(0, 0), LR_index=None, root_deg=0)
    G.add_node(1, pos=(10, 0), LR_index=None, root_deg=0)
    G.add_node(2, pos=(5, 10), LR_index=None, root_deg=0)
    G.add_edge(0, 1, weight=10.0)
    G.add_edge(1, 2, weight=10.0)
    G.add_edge(2, 0, weight=10.0)

    wiring, delay = graph_costs(G)
    assert wiring == float("inf"), "Cyclic graph should return infinite wiring cost"
    assert delay == float("inf"), "Cyclic graph should return infinite delay"


# ========== Test pareto_cost() ==========


def test_pareto_cost_alpha_zero():
    """Test Pareto cost when alpha=0 (only conduction delay matters)."""
    cost = pareto_cost(100, 50, alpha=0.0)
    # Cost = 0*100 + 1*50 = 50
    assert math.isclose(cost, 50.0, rel_tol=1e-8)


def test_pareto_cost_alpha_one():
    """Test Pareto cost when alpha=1 (only wiring cost matters)."""
    cost = pareto_cost(100, 50, alpha=1.0)
    # Cost = 1*100 + 0*50 = 100
    assert math.isclose(cost, 100.0, rel_tol=1e-8)


def test_pareto_cost_alpha_half():
    """Test Pareto cost when alpha=0.5 (equal weighting)."""
    cost = pareto_cost(100, 50, alpha=0.5)
    # Cost = 0.5*100 + 0.5*50 = 50 + 25 = 75
    assert math.isclose(cost, 75.0, rel_tol=1e-8)


def test_satellite_average_travel_is_direct_base_to_tip_mean(
    simple_branching_graph,
):
    """D_sat is the true satellite tree, not the greedy front endpoint."""
    G = simple_branching_graph
    critical = get_critical_nodes(G)

    expected = (
        point_dist(G.nodes[0]["pos"], G.nodes[2]["pos"])
        + point_dist(G.nodes[0]["pos"], G.nodes[3]["pos"])
    ) / 2.0

    assert pareto_functions.satellite_average_travel(
        G, critical
    ) == pytest.approx(expected)


def test_satellite_total_travel_average_wrapper(simple_branching_graph):
    """The average D_sat wrapper divides the total satellite travel."""
    G = simple_branching_graph
    critical = get_critical_nodes(G)
    total = pareto_functions.satellite_total_travel(G, critical)
    average = pareto_functions.satellite_average_travel(G, critical)

    expected_total = (
        point_dist(G.nodes[0]["pos"], G.nodes[2]["pos"])
        + point_dist(G.nodes[0]["pos"], G.nodes[3]["pos"])
    )
    assert total == pytest.approx(expected_total)
    assert average == pytest.approx(total / 2.0)


def test_common_space_references_share_l_mst_and_d_sat(
    simple_branching_graph,
):
    """L_mst and D_sat are computed from the same critical-node set."""
    G = simple_branching_graph
    critical = get_critical_nodes(G)
    l_mst, d_sat = pareto_functions.common_space_references(G)

    assert l_mst == pytest.approx(
        pareto_functions.common_space_mst_length(G, critical)
    )
    assert d_sat == pytest.approx(
        pareto_functions.satellite_average_travel(G, critical)
    )


def test_excess_over_best_cost_factory_normalizes_both_terms():
    """The shared factory evaluates the common objective-space cost."""
    cost_function = excess_over_best_cost_factory(
        l_mst=10.0, d_sat=20.0
    )(5)

    assert math.isclose(
        cost_function(10.0, 20.0, 0.0), 0.2, rel_tol=1e-12
    )
    assert math.isclose(
        cost_function(10.0, 20.0, 1.0), 1.0, rel_tol=1e-12
    )
    assert math.isclose(
        cost_function(10.0, 20.0, 0.4), 0.52, rel_tol=1e-12
    )


def test_pareto_cost_invalid_alpha():
    """Test that invalid alpha values raise assertion."""
    with pytest.raises(AssertionError):
        pareto_cost(100, 50, alpha=-0.1)

    with pytest.raises(AssertionError):
        pareto_cost(100, 50, alpha=1.1)


# ========== Test pareto_cost_3d_path_tortuosity() ==========


def test_pareto_cost_3d_alpha_one_beta_zero():
    """Test 3D Pareto cost with only wiring cost (alpha=1, beta=0)."""
    cost = pareto_cost_3d_path_tortuosity(100, 50, 2.0, alpha=1.0, beta=0.0)
    # gamma = 0, cost = 1*100 + 0*50 - 0*2.0 = 100
    assert math.isclose(cost, 100.0, rel_tol=1e-8)


def test_pareto_cost_3d_alpha_zero_beta_one():
    """Test 3D Pareto cost with only conduction delay (alpha=0, beta=1)."""
    cost = pareto_cost_3d_path_tortuosity(100, 50, 2.0, alpha=0.0, beta=1.0)
    # gamma = 0, cost = 0*100 + 1*50 - 0*2.0 = 50
    assert math.isclose(cost, 50.0, rel_tol=1e-8)


def test_pareto_cost_3d_alpha_zero_beta_zero():
    """Test 3D Pareto cost with only tortuosity (alpha=0, beta=0)."""
    cost = pareto_cost_3d_path_tortuosity(100, 50, 2.0, alpha=0.0, beta=0.0)
    # gamma = 1, cost = 0*100 + 0*50 - 1*2.0 = -2.0
    assert math.isclose(cost, -2.0, rel_tol=1e-8)


def test_pareto_cost_3d_balanced():
    """Test 3D Pareto cost with balanced alpha and beta."""
    cost = pareto_cost_3d_path_tortuosity(100, 50, 3.0, alpha=0.4, beta=0.3)
    # gamma = 0.3, cost = 0.4*100 + 0.3*50 - 0.3*3.0 = 40 + 15 - 0.9 = 54.1
    assert math.isclose(cost, 54.1, rel_tol=1e-8)


# ========== Test point_dist() ==========


def test_point_dist_2d():
    """Test Euclidean distance in 2D."""
    p1 = (0, 0)
    p2 = (3, 4)
    dist = point_dist(p1, p2)
    # sqrt(3^2 + 4^2) = sqrt(9 + 16) = 5
    assert math.isclose(dist, 5.0, rel_tol=1e-8)


def test_point_dist_same_point():
    """Test distance between identical points."""
    p1 = (5, 10)
    p2 = (5, 10)
    dist = point_dist(p1, p2)
    assert math.isclose(dist, 0.0, rel_tol=1e-8)


def test_point_dist_3d():
    """Test Euclidean distance in 3D."""
    p1 = (0, 0, 0)
    p2 = (1, 2, 2)
    dist = point_dist(p1, p2)
    # sqrt(1 + 4 + 4) = sqrt(9) = 3
    assert math.isclose(dist, 3.0, rel_tol=1e-8)


# ========== Test node_dist() ==========


def test_node_dist_linear_graph(simple_linear_graph):
    """Test distance between nodes in graph."""
    dist = node_dist(simple_linear_graph, 0, 1)
    assert math.isclose(dist, 10.0, rel_tol=1e-8)

    dist = node_dist(simple_linear_graph, 0, 2)
    assert math.isclose(dist, 20.0, rel_tol=1e-8)


def test_node_dist_branching_graph(simple_branching_graph):
    """Test distance in branching graph."""
    # Node 1 to node 3: distance from (10,0) to (10,10) = 10
    dist = node_dist(simple_branching_graph, 1, 3)
    assert math.isclose(dist, 10.0, rel_tol=1e-8)


# ========== Test k_nearest_neighbors() ==========


def test_k_nearest_neighbors_simple(simple_branching_graph):
    """Test k-nearest neighbors on branching graph."""
    # From node 0, nodes 1 and 2 are at distance 10 and 20, node 3 at sqrt(200)
    neighbors = k_nearest_neighbors(simple_branching_graph, 0, k=2)
    assert len(neighbors) == 2
    assert neighbors[0] == 1, "Node 1 should be closest"


def test_k_nearest_neighbors_no_k(simple_branching_graph):
    """Test getting all nearest neighbors (no k limit)."""
    neighbors = k_nearest_neighbors(simple_branching_graph, 0, k=None)
    # Should return all nodes except node 0 itself, sorted by distance
    assert len(neighbors) == 3
    assert 0 not in neighbors


def test_k_nearest_neighbors_candidate_nodes(simple_branching_graph):
    """Test k-nearest neighbors with candidate node restriction."""
    # Only consider nodes 2 and 3 as candidates
    neighbors = k_nearest_neighbors(
        simple_branching_graph, 1, k=None, candidate_nodes=[2, 3]
    )
    assert len(neighbors) == 2
    assert 0 not in neighbors
    assert 1 not in neighbors


# ========== Test slope_vector() ==========


def test_slope_vector_2d():
    """Test slope vector calculation in 2D."""
    p1 = (0, 0)
    p2 = (10, 5)
    slope = slope_vector(p1, p2)
    assert slope == [10, 5]


def test_slope_vector_negative():
    """Test slope vector with negative components."""
    p1 = (5, 10)
    p2 = (3, 4)
    slope = slope_vector(p1, p2)
    assert slope == [-2, -6]


# ========== Test delta_point() ==========


def test_delta_point_halfway():
    """Test delta_point at t=0.5 (midpoint)."""
    p1 = (0, 0)
    slope = [10, 20]
    p2 = delta_point(p1, slope, 0.5)
    assert p2 == [5, 10]


def test_delta_point_full():
    """Test delta_point at t=1 (endpoint)."""
    p1 = (0, 0)
    slope = [10, 20]
    p2 = delta_point(p1, slope, 1.0)
    assert p2 == [10, 20]


# ========== Test steiner_points() ==========


def test_steiner_points_count():
    """Test that steiner_points generates correct number of points."""
    p1 = (0, 0)
    p2 = (10, 0)
    midpoints = steiner_points(p1, p2, npoints=10)
    # Should generate exactly 10 intermediate points
    assert len(midpoints) == 10


def test_steiner_points_spacing():
    """Test that steiner_points are evenly spaced."""
    p1 = (0, 0)
    p2 = (10, 0)
    midpoints = steiner_points(p1, p2, npoints=4)

    # With 4 midpoints, delta = 1/5 = 0.2
    # Points at t = 0.2, 0.4, 0.6, 0.8
    expected = [(2.0, 0.0), (4.0, 0.0), (6.0, 0.0), (8.0, 0.0)]
    for i, (mx, my) in enumerate(midpoints):
        ex, ey = expected[i]
        assert math.isclose(mx, ex, rel_tol=1e-8)
        assert math.isclose(my, ey, rel_tol=1e-8)


# ========== Test satellite_tree() ==========


def test_satellite_tree_structure(simple_branching_graph):
    """Test satellite tree construction."""
    sat_tree = satellite_tree(simple_branching_graph)

    # Satellite tree connects all critical nodes directly to base (node 0)
    assert sat_tree.has_node(0)
    assert sat_tree.has_node(2)
    assert sat_tree.has_node(3)

    # Node 0 should be connected to nodes 2 and 3
    assert sat_tree.has_edge(0, 2)
    assert sat_tree.has_edge(0, 3)

    # Should NOT have edge between non-base critical nodes
    assert not sat_tree.has_edge(2, 3)


def test_satellite_tree_distances(simple_branching_graph):
    """Test satellite tree edge weights."""
    sat_tree = satellite_tree(simple_branching_graph)

    # Direct distance from node 0 to node 2 is 20
    assert math.isclose(sat_tree[0][2]["weight"], 20.0, rel_tol=1e-8)

    # Direct distance from node 0 to node 3 is sqrt(100 + 100) = 14.14...
    expected_dist = math.sqrt(100 + 100)
    assert math.isclose(sat_tree[0][3]["weight"], expected_dist, rel_tol=1e-8)


# ========== Test pareto_steiner_fast() ==========


def test_pareto_steiner_fast_alpha_zero(simple_branching_graph):
    """Test pareto_steiner_fast with alpha=0 (satellite tree)."""
    # Alpha=0 should produce satellite tree
    tree = pareto_steiner_fast(simple_branching_graph, alpha=0.0)

    # Tree should connect critical nodes
    assert tree.has_node(0)
    assert tree.has_node(2)
    assert tree.has_node(3)


def test_pareto_steiner_fast_alpha_one(simple_branching_graph):
    """Test pareto_steiner_fast with alpha=1 (minimum spanning tree)."""
    tree = pareto_steiner_fast(simple_branching_graph, alpha=1.0)

    # Should create some tree connecting critical nodes
    critical = get_critical_nodes(simple_branching_graph)
    for node in critical:
        assert tree.has_node(node)


# ========== Test pareto_front() ==========


def test_pareto_front_returns_dict(simple_linear_graph):
    """Test that pareto_front returns a dictionary."""
    front, actual = pareto_front(simple_linear_graph)

    assert isinstance(front, dict)
    assert isinstance(actual, tuple)
    assert len(actual) == 2  # (wiring, delay)


def test_pareto_front_alpha_range(simple_linear_graph):
    """Test that pareto_front covers alpha range [0, 1]."""
    front, actual = pareto_front(simple_linear_graph)

    # The linear graph has a single nondominated cost point; only one alpha
    # key survives clean_pareto_front().
    assert 0.0 in front
    assert len(front) >= 1


def test_pareto_front_actual_costs(simple_linear_graph):
    """Test that actual costs are computed correctly."""
    front, actual = pareto_front(simple_linear_graph)

    critical = get_critical_nodes(simple_linear_graph)
    expected_wiring, expected_delay = graph_costs(
        simple_linear_graph, critical_nodes=critical
    )

    assert math.isclose(actual[0], expected_wiring, rel_tol=1e-8)
    assert math.isclose(actual[1], expected_delay, rel_tol=1e-8)


def test_pareto_front_excess_best_reports_progress(simple_linear_graph):
    """The excess-best front reports completion for every alpha value."""
    calls = []

    pareto_front_excess_best(
        simple_linear_graph,
        progress_callback=lambda *values: calls.append(values),
    )

    assert calls
    done, total, label = calls[-1]
    assert done == total
    assert total > 1
    assert label.startswith("2D front")


# ========== Test random_tree() ==========


def test_random_tree_count(simple_branching_graph):
    """Test that random_tree generates 1000 trees."""
    costs = random_tree(simple_branching_graph)

    assert len(costs) == 1000


def test_random_tree_cost_structure(simple_branching_graph):
    """Test that random_tree returns tuples of (wiring, delay)."""
    costs = random_tree(simple_branching_graph)

    for cost_tuple in costs:
        assert isinstance(cost_tuple, tuple)
        assert len(cost_tuple) == 2
        assert isinstance(cost_tuple[0], (int, float))
        assert isinstance(cost_tuple[1], (int, float))


def test_random_tree_positive_costs(simple_branching_graph):
    """Test that random tree costs are positive."""
    costs = random_tree(simple_branching_graph)

    for wiring, delay in costs:
        assert wiring >= 0
        assert delay >= 0


# ========== Test random_steiner_wrapper_analytical() ==========


def test_random_steiner_wrapper_analytical_preserves_tips_and_reports_costs(
    simple_branching_graph,
):
    """Analytical random baseline keeps every tip and reports the tree's costs.

    The 0.3 baseline must use the same tip-preserving analytical generator as
    the front, with random connections. Each returned cost must therefore match
    the costs recomputed from the corresponding returned tree, every original
    tip must still be present, and repeated draws must not collapse onto a
    single deterministic architecture.
    """
    G = simple_branching_graph
    original_tips = set(get_critical_nodes(G)) - {0}
    n = 10

    costs, trees = random_steiner_wrapper_analytical(G, n=n)

    assert len(trees) == n
    assert len(costs) == n

    for tree, (wiring, delay) in zip(trees, costs):
        assert nx.is_tree(tree)
        assert 0 in tree

        tree_tips = set(get_critical_nodes(tree)) - {0}
        assert original_tips <= tree_tips, "Original tips must be preserved"

        expected_wiring, expected_delay = graph_costs(
            tree, critical_nodes=get_critical_nodes(tree)
        )
        assert math.isclose(wiring, expected_wiring, rel_tol=1e-8)
        assert math.isclose(delay, expected_delay, rel_tol=1e-8)
        assert wiring > 0
        assert delay > 0

    assert len(set(costs)) > 1, "optimization_rounds=0 must produce random trees"


# ========== Test pareto_cost_3d invalid inputs ==========


def test_pareto_cost_3d_invalid_alpha():
    """Test 3D Pareto cost with invalid alpha."""
    with pytest.raises(AssertionError):
        pareto_cost_3d_path_tortuosity(100, 50, 2.0, alpha=-0.1, beta=0.5)

    with pytest.raises(AssertionError):
        pareto_cost_3d_path_tortuosity(100, 50, 2.0, alpha=1.5, beta=0.5)


def test_pareto_cost_3d_invalid_beta():
    """Test 3D Pareto cost with invalid beta."""
    with pytest.raises(AssertionError):
        pareto_cost_3d_path_tortuosity(100, 50, 2.0, alpha=0.5, beta=-0.1)

    with pytest.raises(AssertionError):
        pareto_cost_3d_path_tortuosity(100, 50, 2.0, alpha=0.5, beta=1.5)


# ========== Test slope_vector edge cases ==========


def test_slope_vector_different_dimensions():
    """Test slope_vector fails with different dimensions."""
    p1 = (0, 0)
    p2 = (1, 1, 1)  # 3D point
    with pytest.raises(AssertionError):
        slope_vector(p1, p2)


# ========== Test delta_point edge cases ==========


def test_delta_point_different_dimensions():
    """Test delta_point fails with mismatched dimensions."""
    p1 = (0, 0)
    slope = [1, 1, 1]  # 3D slope
    with pytest.raises(AssertionError):
        delta_point(p1, slope, 0.5)


def test_delta_point_zero():
    """Test delta_point at t=0 returns original point."""
    p1 = (5, 10)
    slope = [3, 4]
    p2 = delta_point(p1, slope, 0.0)
    assert p2 == [5, 10]


# ========== Test pareto_steiner_fast_3d_path_tortuosity() ==========


def test_pareto_steiner_3d_simple(simple_branching_graph):
    """Test 3D Pareto Steiner tree construction on simple branching graph."""
    # Add edge weights
    for u, v in simple_branching_graph.edges():
        if "weight" not in simple_branching_graph[u][v]:
            dist = node_dist(simple_branching_graph, u, v)
            simple_branching_graph[u][v]["weight"] = dist

    # Build Steiner tree with balanced parameters
    steiner = pareto_steiner_fast_3d_path_tortuosity(
        simple_branching_graph, alpha=0.5, beta=0.5
    )

    # Verify tree was constructed
    assert steiner.number_of_nodes() > 0
    assert steiner.has_node(0)  # Base node should be present

    # Verify all critical nodes are connected
    critical = get_critical_nodes(simple_branching_graph)
    for node in critical:
        assert steiner.has_node(node), f"Critical node {node} should be in Steiner tree"


def test_pareto_steiner_3d_alpha_extremes(simple_lateral_root_graph):
    """Test 3D Pareto Steiner tree with extreme alpha values."""
    # Add edge weights
    for u, v in simple_lateral_root_graph.edges():
        if "weight" not in simple_lateral_root_graph[u][v]:
            dist = node_dist(simple_lateral_root_graph, u, v)
            simple_lateral_root_graph[u][v]["weight"] = dist

    # Alpha = 0 (minimize travel distance only)
    steiner_alpha0 = pareto_steiner_fast_3d_path_tortuosity(
        simple_lateral_root_graph, alpha=0.0, beta=1.0
    )
    assert steiner_alpha0.has_node(0)

    # Alpha = 1 (minimize root length only)
    steiner_alpha1 = pareto_steiner_fast_3d_path_tortuosity(
        simple_lateral_root_graph, alpha=1.0, beta=0.0
    )
    assert steiner_alpha1.has_node(0)


def test_pareto_steiner_3d_beta_extremes(simple_lateral_root_graph):
    """Test 3D Pareto Steiner tree with extreme beta values."""
    # Add edge weights
    for u, v in simple_lateral_root_graph.edges():
        if "weight" not in simple_lateral_root_graph[u][v]:
            dist = node_dist(simple_lateral_root_graph, u, v)
            simple_lateral_root_graph[u][v]["weight"] = dist

    # Beta = 0 (no travel distance consideration)
    steiner_beta0 = pareto_steiner_fast_3d_path_tortuosity(
        simple_lateral_root_graph, alpha=0.5, beta=0.0
    )
    assert steiner_beta0.has_node(0)

    # Beta = 1 (maximize travel distance consideration)
    steiner_beta1 = pareto_steiner_fast_3d_path_tortuosity(
        simple_lateral_root_graph, alpha=0.0, beta=1.0
    )
    assert steiner_beta1.has_node(0)


def test_pareto_steiner_3d_node_attributes(simple_branching_graph):
    """Test that 3D Pareto Steiner tree has proper node attributes."""
    # Add edge weights
    for u, v in simple_branching_graph.edges():
        if "weight" not in simple_branching_graph[u][v]:
            dist = node_dist(simple_branching_graph, u, v)
            simple_branching_graph[u][v]["weight"] = dist

    steiner = pareto_steiner_fast_3d_path_tortuosity(
        simple_branching_graph, alpha=0.5, beta=0.5
    )

    # Base node should have distance_to_base = 0
    assert steiner.nodes[0]["distance_to_base"] == 0
    assert steiner.nodes[0]["straight_distance_to_base"] == 0
    assert "pos" in steiner.nodes[0]

    # All nodes should have required attributes
    for node in steiner.nodes():
        assert "pos" in steiner.nodes[node]
        assert "distance_to_base" in steiner.nodes[node]


def test_pareto_steiner_3d_edges_have_weights(simple_lateral_root_graph):
    """Test that 3D Pareto Steiner tree edges have weight attributes."""
    # Add edge weights to input graph
    for u, v in simple_lateral_root_graph.edges():
        if "weight" not in simple_lateral_root_graph[u][v]:
            dist = node_dist(simple_lateral_root_graph, u, v)
            simple_lateral_root_graph[u][v]["weight"] = dist

    steiner = pareto_steiner_fast_3d_path_tortuosity(
        simple_lateral_root_graph, alpha=0.5, beta=0.5
    )

    # All edges should have weights
    for u, v in steiner.edges():
        assert "weight" in steiner[u][v]
        assert steiner[u][v]["weight"] > 0


# ========== Integration Tests ==========


def test_full_workflow_with_lateral_roots(simple_lateral_root_graph):
    """Test complete workflow on graph with lateral roots."""
    # Get critical nodes
    critical = get_critical_nodes(simple_lateral_root_graph)
    assert len(critical) >= 2  # At least root and one tip

    # Compute costs
    wiring, delay = graph_costs(simple_lateral_root_graph, critical_nodes=critical)
    assert wiring > 0
    assert delay > 0

    # Compute Pareto cost
    cost = pareto_cost(wiring, delay, alpha=0.5)
    assert cost > 0

    # Build satellite tree
    sat = satellite_tree(simple_lateral_root_graph)
    assert sat.has_node(0)

    # Compute Pareto front
    front, actual = pareto_front(simple_lateral_root_graph)
    assert len(front) > 0


def test_real_data_workflow(plantB_day11_json):
    """Test workflow on real Arabidopsis root system data."""
    import json
    from networkx.readwrite import json_graph

    # Load real fixture
    with open(plantB_day11_json) as f:
        data = json.load(f)
        graph = json_graph.adjacency_graph(data)

    # Add edge weights (Euclidean distances) if not present
    for u, v in graph.edges():
        if "weight" not in graph[u][v]:
            dist = node_dist(graph, u, v)
            graph[u][v]["weight"] = dist

    # Get critical nodes
    critical = get_critical_nodes(graph)
    assert len(critical) > 0
    assert 0 in critical  # Root base should be critical

    # Compute costs
    wiring, delay = graph_costs(graph, critical_nodes=critical)
    assert wiring > 0, "Real graph should have positive wiring cost"
    assert delay > 0, "Real graph should have positive conduction delay"

    # Test is finite (not cyclic)
    assert wiring != float("inf")
    assert delay != float("inf")


# ========== Test pareto_front() default behavior ==========


def test_semi_random_rejects_incomplete_tree(simple_branching_graph, monkeypatch):
    """A partial semi-random tree is rejected rather than returned."""
    monkeypatch.setattr(
        pareto_functions,
        "sample_random_attachment",
        lambda *args, **kwargs: None,
    )

    tree = pareto_functions.pareto_steiner_fast_analytical_preserve_tips_semi_random(
        simple_branching_graph, alpha=0.5, optimization_rounds=0
    )

    assert tree is None


def test_deterministic_generator_falls_back_to_valid_basal_tip():
    """The basal connection skips the closest tip when it violates min_length."""
    G = nx.Graph()
    G.add_node(0, pos=(0, 0))
    G.add_node(1, pos=(0, 100))
    G.add_node(2, pos=(2, 2))
    G.add_node(3, pos=(100, 100))
    G.add_edge(0, 1, weight=100)
    G.add_edge(1, 2, weight=98.0)
    G.add_edge(1, 3, weight=100)

    tree = pareto_steiner_fast_analytical_preserve_tips(G, alpha=0.5)

    assert tree is not None
    assert {0, 2, 3}.issubset(tree.nodes)
    assert tree.degree(0) == 1


def test_excess_best_generator_allows_multiple_base_connections():
    """Direct base-to-tip attachments can produce base degree greater than one."""
    G = nx.Graph()
    for node, pos in [
        (0, (0, 0)),
        (1, (0, 10)),
        (2, (5, 10)),
        (3, (-5, 10)),
    ]:
        G.add_node(node, pos=pos)
    for node in (1, 2, 3):
        G.add_edge(0, node, weight=10)

    critical = pareto_functions.get_critical_nodes(G)
    l_mst = pareto_functions.critical_node_mst_length(G, critical)
    d_sat = pareto_functions.satellite_average_travel(G, critical)

    tree = pareto_functions.pareto_steiner_fast_excess_best(
        G,
        0.0,
        l_mst,
        d_sat,
        multiple_base_connections=True,
    )

    assert tree is not None
    assert tree.degree(0) > 1


def test_best_small_edge_attachment_returns_a_fallback():
    """The randomized generator can fall back to a short-edge midpoint."""
    G = nx.Graph()
    G.add_node(0, pos=(0, 0))
    G.add_node(1, pos=(0, 4))
    G.add_node(2, pos=(0, 10))
    G.add_edge(0, 1, weight=4)
    G.add_edge(1, 2, weight=6)

    H = nx.Graph()
    H.add_node(0, pos=(0, 0), distance_to_base=0)
    H.add_node(1, pos=(0, 4), distance_to_base=4)
    H.add_edge(0, 1, weight=4)

    action = pareto_functions.best_small_edge_attachment(
        G, H, {2}, alpha=0.5, min_length=3
    )

    assert action is not None
    u, v, tip, point = action
    assert {u, v} == {0, 1}
    assert tip == 2
    assert point == (0.0, 2.0)


# ========== Test common-space infimum fronts ==========


def test_normalize_pareto_front_uses_l_mst_and_d_sat():
    """Normalization uses the MST length and satellite travel references."""
    front = {0.0: [2.0, 4.0], 0.5: [1.0, 8.0], 1.0: [4.0, 4.0]}

    normalized = normalize_pareto_front(front, 2.0, 4.0)

    assert normalized[0.0] == pytest.approx([1.0, 1.0])
    assert normalized[0.5] == pytest.approx([0.5, 2.0])
    assert normalized[1.0] == pytest.approx([2.0, 1.0])


def test_normalize_pareto_front_rejects_invalid_references():
    """L_mst and D_sat must be finite and positive."""
    with pytest.raises(ValueError):
        normalize_pareto_front({0.0: [1.0, 1.0]}, 0.0, 1.0)
    with pytest.raises(ValueError):
        normalize_pareto_front(
            {0.0: [1.0, 1.0]}, 1.0, float("nan")
        )


def test_infimum_front_is_componentwise_minimum_at_each_alpha():
    """The infimum mixes the shortest length and shortest travel per alpha."""
    fronts = [
        {0.0: [1.0, 1.5], 0.5: [1.5, 1.2], 1.0: [2.0, 1.0]},
        {0.0: [1.2, 1.0], 0.5: [1.2, 1.5], 1.0: [1.0, 2.0]},
    ]

    points = infimum_pareto_front(fronts, alphas=[0.0, 0.5, 1.0])

    assert points == [(1.0, 1.0), (1.2, 1.2), (1.0, 1.0)]


def test_infimum_front_accepts_raw_absolute_costs():
    """Raw (L, D/N) fronts are normalized before the minima are taken."""
    fronts = [
        {0.0: [10.0, 15.0], 0.5: [15.0, 12.0], 1.0: [20.0, 10.0]},
        {0.0: [12.0, 10.0], 0.5: [12.0, 15.0], 1.0: [10.0, 20.0]},
    ]

    points = infimum_pareto_front(
        fronts,
        alphas=[0.0, 0.5, 1.0],
        normalizers=[(10.0, 10.0), (10.0, 10.0)],
    )

    assert points == [(1.0, 1.0), (1.2, 1.2), (1.0, 1.0)]


def test_infimum_front_uses_explicit_normalizers():
    """Callers can supply the Steiner and Satellite corners per front."""
    points = infimum_pareto_front(
        [{0.0: [10.0, 20.0]}],
        alphas=[0.0],
        normalizers=[(10.0, 20.0)],
    )

    assert points == [(1.0, 1.0)]


def test_infimum_front_carries_previous_alpha_and_fills_leading_gap():
    """Missing alphas inherit the previous point; leading gaps use the first."""
    fronts = [{0.5: [4.0, 3.0], 1.0: [1.0, 1.0]}]

    points = infimum_pareto_front(fronts, alphas=[0.0, 0.5, 0.75, 1.0])

    assert points == [
        (4.0, 3.0),
        (4.0, 3.0),
        (4.0, 3.0),
        (1.0, 1.0),
    ]


def test_infimum_front_has_one_point_for_every_default_alpha():
    """The default alpha grid produces exactly 120 common-space points."""
    fronts = [
        {alpha: [1.0 + alpha, 2.0 - alpha] for alpha in DEFAULT_FRONT_ALPHAS},
        {
            alpha: [1.0 + 0.5 * alpha, 1.5 - 0.5 * alpha]
            for alpha in DEFAULT_FRONT_ALPHAS
        },
    ]

    points = infimum_pareto_front(fronts)

    assert len(DEFAULT_FRONT_ALPHAS) == 120
    assert len(points) == 120
    assert all(len(point) == 2 for point in points)


def test_infimum_front_merges_tiny_alpha_offsets_from_both_strategies():
    """The ``alpha + 1e-9`` companion key belongs to the same alpha bucket."""
    fronts = [
        {
            0.5: [2.0, 3.0],
            0.5 + 1e-9: [1.0, 4.0],
            1.0: [1.0, 1.0],
        },
    ]

    points = infimum_pareto_front(fronts, alphas=[0.5])

    assert points == [(1.0, 3.0)]


def test_infimum_front_returns_empty_without_usable_points():
    """Empty inputs and empty fronts do not invent a synthetic point."""
    assert infimum_pareto_front([]) == []
    assert infimum_pareto_front([{}]) == []
    assert infimum_pareto_front([{0.0: [float("nan"), 1.0]}]) == []
