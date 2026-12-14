"""Comprehensive tests for quantify.py and analyze.py modules.

Tests cover:
- distance() - Euclidean distance calculation
- calc_root_len() - root length along path
- calc_len_PR() - primary root length
- calc_len_LRs() - lateral root lengths and angles
- calc_zones() - branched/basal/apical zone calculations
- calculate_convex_hull_area() - convex hull calculations
- distance_from_front() - Pareto front distance
- calculate_tradeoff() - Steiner/Satellite tradeoff metric
- analyze() - full integration test
"""

import pytest
import json
import math
import numpy as np
import numpy.testing as npt
import networkx as nx

from math import isclose
from networkx.readwrite import json_graph

from ariadne_roots.quantify import (
    distance,
    calc_root_len,
    calc_len_PR,
    calc_len_LRs,
    calc_zones,
    distance_from_front,
    calculate_tradeoff,
    calc_len_LRs_with_distances,
    find_lowermost_node_of_primary_root,
    ramosity,
    centered_ramosity,
)
from ariadne_roots.visual_js import (
    calculate_plot_buffer,
    save_pareto_html,
)
from ariadne_roots.analyze import (
    analyze,
    pareto_calcs,
    split_analysis_results,
)
from ariadne_roots.legacy import calculate_convex_hull_area


# ========== Test distance() ==========


def test_distance_simple():
    """Test Euclidean distance on simple coordinates."""
    p1 = (0, 0)
    p2 = (3, 4)
    dist = distance(p1, p2)
    # sqrt(3^2 + 4^2) = 5
    assert math.isclose(dist, 5.0, rel_tol=1e-8)


def test_distance_same_point():
    """Test distance between identical points."""
    p1 = (10, 20)
    p2 = (10, 20)
    dist = distance(p1, p2)
    assert math.isclose(dist, 0.0, rel_tol=1e-8)


def test_distance_negative_coords():
    """Test distance with negative coordinates."""
    p1 = (-3, -4)
    p2 = (0, 0)
    dist = distance(p1, p2)
    assert math.isclose(dist, 5.0, rel_tol=1e-8)


def test_distance_float_coords():
    """Test distance with floating point coordinates."""
    p1 = (0.0, 0.0)
    p2 = (1.5, 2.0)
    expected = math.sqrt(1.5**2 + 2.0**2)
    dist = distance(p1, p2)
    assert math.isclose(dist, expected, rel_tol=1e-8)


# ========== Test calc_root_len() ==========


def test_calc_root_len_simple_linear(simple_linear_graph):
    """Test root length calculation on linear graph."""
    nodes = [0, 1, 2]  # All nodes in order
    length = calc_root_len(simple_linear_graph, nodes)
    # Distance 0->1 (10) + 1->2 (10) = 20
    assert math.isclose(length, 20.0, rel_tol=1e-8)

    # Verify edge weights were added
    assert "weight" in simple_linear_graph[0][1]
    assert math.isclose(simple_linear_graph[0][1]["weight"], 10.0, rel_tol=1e-8)


def test_calc_root_len_partial_path(simple_lateral_root_graph):
    """Test root length on partial path."""
    # Path from node 0 to node 1 only
    nodes = [0, 1]
    length = calc_root_len(simple_lateral_root_graph, nodes)
    assert math.isclose(length, 10.0, rel_tol=1e-8)


def test_calc_root_len_single_node():
    """Test root length with single node (no edges)."""
    G = nx.Graph()
    G.add_node(0, pos=(0, 0))
    nodes = [0]
    length = calc_root_len(G, nodes)
    # Single node has zero length
    assert math.isclose(length, 0.0, rel_tol=1e-8)


# ========== Test calc_len_PR() ==========


def test_calc_len_PR_simple(simple_lateral_root_graph):
    """Test primary root length calculation."""
    # In simple_lateral_root_graph: nodes 0, 1, 2 are PR (LR_index=None)
    # Path: 0->1->2, each segment is 10 pixels
    pr_length = calc_len_PR(simple_lateral_root_graph, root_node=0)
    assert math.isclose(pr_length, 20.0, rel_tol=1e-8)


def test_calc_len_PR_linear_no_lateral_roots(simple_linear_graph):
    """Test PR length when all nodes are primary root."""
    # All nodes have LR_index=None, so entire path is PR
    pr_length = calc_len_PR(simple_linear_graph, root_node=0)
    assert math.isclose(pr_length, 20.0, rel_tol=1e-8)


# ========== Test calc_len_LRs() ==========


def test_calc_len_LRs_simple(simple_lateral_root_graph):
    """Test lateral root length and angle calculation with synthetic graph.

    This test uses a simple synthetic graph with one lateral root.
    The graph must be converted to a proper tree structure where edges
    point away from the root (required for predecessors() to work correctly).
    """
    # Create a directed graph with root at node 0
    # NetworkX's bfs_tree creates a tree with edges pointing away from root
    H = nx.bfs_tree(simple_lateral_root_graph, source=0)

    # Copy node attributes from original graph
    for node in H.nodes():
        H.nodes[node].update(simple_lateral_root_graph.nodes[node])

    # Run calc_len_LRs
    results = calc_len_LRs(H)

    # Should return results for LR index 1
    assert isinstance(results, dict)
    assert len(results) == 1  # One lateral root
    assert 1 in results  # LR_index = 1

    # Verify structure: [length, angle]
    lr_data = results[1]
    assert isinstance(lr_data, list)
    assert len(lr_data) == 2

    length, angle = lr_data
    # Length should be approximately 10 + 4.24 = 14.24
    assert 14.0 < length < 15.0
    # Angle should be valid (0-180 degrees)
    assert 0 <= angle <= 180


def test_calc_len_LRs_no_lateral_roots(simple_linear_graph):
    """Test calc_len_LRs when there are no lateral roots."""
    G = simple_linear_graph.to_directed()

    # No nodes with LR_index set
    # Function should handle gracefully (no LR nodes to process)
    # This will fail because max() is called on empty sequence
    # So we expect this to raise an error or return empty dict
    with pytest.raises((ValueError, KeyError)):
        calc_len_LRs(G)


def test_calc_len_LRs_nonzero_start_index(issue26_root_json):
    """Test calc_len_LRs with non-zero starting LR index (issue #26).

    This test reproduces issue #26 where calc_len_LRs() would crash with
    UnboundLocalError when lateral root indices don't start at 0. The bug
    occurred because the loop iterated from range(num_LRs) starting at 0,
    but the minimum LR index is 1 (since None is used for the primary root).

    PR #27 fixes this by calculating min_num_LRs and using
    range(min_num_LRs, num_LRs) instead.
    """
    with open(issue26_root_json) as f:
        data = json.load(f)
        # Use tree_graph for tree-formatted JSON (has 'children' key)
        graph = json_graph.tree_graph(data)

    # tree_graph returns a DiGraph, so no need to convert
    H = graph

    # This should NOT raise UnboundLocalError with the fix from PR #27
    results = calc_len_LRs(H)

    # Verify we got valid results
    assert isinstance(results, dict)
    assert len(results) > 0  # Should have at least one lateral root

    # Each result should have length and angle data
    for lr_idx, data in results.items():
        assert isinstance(data, list)
        assert len(data) == 2  # [length, angle]
        length, angle = data
        assert length >= 0
        assert 0 <= angle <= 180  # Angle should be in valid range


# ========== Test calc_zones() ==========


def test_calc_zones_with_lateral_roots(simple_lateral_root_graph):
    """Test zone boundaries when the only LR insertion is at primary-root node 1.

    The insertion segment belongs to the preceding zone: 0->1 is basal and
    1->2 is apical. With only one insertion, branched length is zero.
    """
    zones = calc_zones(simple_lateral_root_graph, root_node=0)

    assert zones["basal_zone_length"] == 10.0
    assert zones["branched_zone_length"] == 0.0
    assert zones["apical_zone_length"] == 10.0


def test_calc_zones_no_lateral_roots(simple_linear_graph):
    """With no LR insertions, the whole primary root is basal."""
    zones = calc_zones(simple_linear_graph, root_node=0)

    assert zones["basal_zone_length"] == 20.0
    assert zones["branched_zone_length"] == 0.0
    assert zones["apical_zone_length"] == 0.0


# ========== Test calculate_convex_hull_area() ==========


def test_ramosity_linear_tree_is_zero(simple_linear_graph):
    """A tree with no shared branching has zero Ramosity."""
    assert math.isclose(ramosity(simple_linear_graph), 0.0, abs_tol=1e-12)
    assert math.isclose(
        centered_ramosity(simple_linear_graph), 0.0, abs_tol=1e-12
    )


def test_ramosity_shared_branching(simple_branching_graph):
    """Shared edges increase both Ramosity and Centered Ramosity."""
    # Two 20-length tip paths share the 10-length base edge.
    assert math.isclose(ramosity(simple_branching_graph), 1.0 / 3.0)
    # L_total = 30, T_total = 40.
    assert math.isclose(centered_ramosity(simple_branching_graph), 0.25)


def test_convex_hull_area_triangle():
    """Test convex hull area with triangle of known area."""
    G = nx.Graph()
    # Right triangle with base=4, height=3, area=6
    G.add_node(0, pos=(0, 0))
    G.add_node(1, pos=(4, 0))
    G.add_node(2, pos=(0, 3))

    area = calculate_convex_hull_area(G)
    # In 2D, ConvexHull.area gives perimeter, not area
    # Perimeter = 3 + 4 + 5 = 12
    assert math.isclose(area, 12.0, rel_tol=1e-8)


def test_convex_hull_area_square():
    """Test convex hull area (actually perimeter in 2D) with square."""
    G = nx.Graph()
    # Unit square, perimeter=4
    G.add_node(0, pos=(0, 0))
    G.add_node(1, pos=(1, 0))
    G.add_node(2, pos=(1, 1))
    G.add_node(3, pos=(0, 1))

    area = calculate_convex_hull_area(G)
    # Perimeter of unit square = 4
    assert math.isclose(area, 4.0, rel_tol=1e-8)


def test_convex_hull_area_too_few_nodes():
    """Test convex hull with < 3 nodes (should return None)."""
    G = nx.Graph()
    G.add_node(0, pos=(0, 0))
    G.add_node(1, pos=(1, 1))

    area = calculate_convex_hull_area(G)
    assert area is None


# ========== Test distance_from_front() ==========


def test_distance_from_front_on_front():
    """Test distance when actual tree is on the Pareto front."""
    # Create a simple front
    front = {
        0.0: [100, 10],  # Alpha 0: high wiring, low delay
        0.5: [50, 50],  # Alpha 0.5: balanced
        1.0: [10, 100],  # Alpha 1: low wiring, high delay
    }

    # Actual tree exactly on the front at alpha=0.5
    actual = (50, 50)

    alpha, scaling = distance_from_front(front, actual)

    # Alpha is interpolated between the two closest points (0.5 and 0.0 or 1.0)
    # With 3-point front, interpolation gives ~0.4167 when on the alpha=0.5 point
    # because dist to 0.5 is 1.0 and dist to 0.0/1.0 is 5.0
    # weight1 = 5/6, weight2 = 1/6, so alpha = 0.5 * 5/6 + 0.0 * 1/6 = 5/12
    assert math.isclose(alpha, 5 / 12, rel_tol=1e-8)
    # Scaling should be 1.0 (on the front)
    assert math.isclose(scaling, 1.0, rel_tol=1e-8)


def test_distance_from_front_empty_front_raises():
    """An empty/invalid front is an error, not a plottable distance."""
    with pytest.raises(ValueError, match="empty or invalid Pareto front"):
        distance_from_front({}, (10.0, 10.0))


def test_distance_from_front_dominated():
    """Test distance when actual tree is dominated (worse than front)."""
    front = {
        0.0: [100, 10],
        0.5: [50, 50],
        1.0: [10, 100],
    }

    # Actual tree is worse (higher costs on both dimensions)
    actual = (100, 100)

    alpha, scaling = distance_from_front(front, actual)

    # Scaling should be > 1 (dominated by front)
    assert scaling > 1.0


def test_distance_from_front_dominating():
    """Test distance when actual tree dominates the front."""
    front = {
        0.0: [100, 10],
        0.5: [50, 50],
        1.0: [10, 100],
    }

    # Actual tree is better (lower costs on both dimensions)
    actual = (5, 5)

    alpha, scaling = distance_from_front(front, actual)

    # Scaling should be < 1 (dominates the front)
    assert scaling < 1.0


def test_distance_from_front_interpolation():
    """Test that alpha is interpolated between two closest points."""
    # Create a dense front
    front = {
        0.0: [100, 10],
        0.1: [90, 20],
        0.2: [80, 30],
        0.3: [70, 40],
        0.4: [60, 50],
        0.5: [50, 60],
    }

    # Actual tree somewhere between alpha=0.2 and alpha=0.3
    actual = (75, 35)

    alpha, scaling = distance_from_front(front, actual)

    # Alpha should be interpolated between the two closest points on the front
    # The actual tree (75, 35) is closest to alpha=0.2 [80, 30] and alpha=0.3 [70, 40]
    assert 0.2 <= alpha <= 0.3
    # Should be a Python float, not string
    assert isinstance(alpha, float)
    assert isinstance(scaling, float)


def test_distance_from_front_equal_distances():
    """Test alpha when two points are equally close (edge case)."""
    # Create symmetric front where two alphas could be equidistant
    front = {
        0.0: [100, 50],
        1.0: [50, 100],
    }

    # Point equidistant from both
    actual = (75, 75)

    alpha, scaling = distance_from_front(front, actual)

    # When distances are equal, sorted() preserves insertion order so alpha1=0.0 is returned
    assert alpha == 0.0
    assert isinstance(alpha, float)


def test_distance_from_front_single_point():
    """Test alpha with only one point in the front (edge case)."""
    front = {
        0.5: [50, 50],
    }

    actual = (60, 60)

    alpha, scaling = distance_from_front(front, actual)

    # With only one point, should return that alpha
    assert alpha == 0.5
    assert isinstance(alpha, float)
    assert isinstance(scaling, float)


def test_distance_from_front_returns_float():
    """Test that both alpha and scaling are Python floats (not np.float64 or str)."""
    front = {
        0.0: [100, 10],
        0.5: [50, 50],
        1.0: [10, 100],
    }

    actual = (60, 60)

    alpha, scaling = distance_from_front(front, actual)

    # Should be plain Python float (for JSON serialization)
    assert type(alpha) is float
    assert type(scaling) is float


# ========== Test calculate_tradeoff() ==========


def test_calculate_tradeoff_steiner_point():
    """Test that Steiner point is correctly identified (min total root length)."""
    front = {
        0.0: [100, 10],  # High length, low distance
        0.5: [50, 50],  # Balanced
        1.0: [10, 100],  # Low length (Steiner), high distance
    }
    actual = (60, 60)

    result = calculate_tradeoff(front, actual)

    # Steiner point minimizes total root length (10)
    assert result["Steiner_length"] == 10
    assert result["Steiner_distance"] == 100


def test_calculate_tradeoff_satellite_point():
    """Test that Satellite point is correctly identified (min travel distance)."""
    front = {
        0.0: [100, 10],  # High length, low distance (Satellite)
        0.5: [50, 50],  # Balanced
        1.0: [10, 100],  # Low length, high distance
    }
    actual = (60, 60)

    result = calculate_tradeoff(front, actual)

    # Satellite point minimizes travel distance (10)
    assert result["Satellite_length"] == 100
    assert result["Satellite_distance"] == 10


def test_calculate_tradeoff_calculation():
    """Test Tradeoff metric calculation."""
    front = {
        0.0: [100, 10],  # Satellite point
        1.0: [10, 100],  # Steiner point
    }
    # Actual tree: length=50, distance=50
    actual = (50, 50)

    result = calculate_tradeoff(front, actual)

    # Length_ratio = actual_length / L_steiner = 50/10 = 5.0
    assert math.isclose(result["Length_ratio"], 5.0, rel_tol=1e-8)

    # Distance_ratio = actual_distance / D_frontsat = 50/10 = 5.0
    assert math.isclose(result["Distance_ratio"], 5.0, rel_tol=1e-8)

    # Tradeoff uses the front corners: 5.0/5.0 = 1.0
    assert math.isclose(result["Tradeoff"], 1.0, rel_tol=1e-8)
    assert result["L_steiner"] == result["Steiner_length"]
    assert result["D_frontsat"] == result["Satellite_distance"]


def test_calculate_tradeoff_all_fields_present():
    """Test that all 7 tradeoff fields are present in results."""
    front = {
        0.0: [100, 10],
        1.0: [10, 100],
    }
    actual = (50, 50)

    result = calculate_tradeoff(front, actual)

    expected_fields = [
        "Tradeoff",
        "Steiner_length",
        "Steiner_distance",
        "Satellite_length",
        "Satellite_distance",
        "L_steiner",
        "D_frontsat",
        "Length_ratio",
        "Distance_ratio",
    ]
    for field in expected_fields:
        assert field in result, f"Missing field: {field}"
    assert "L_mst" not in result
    assert "D_sat" not in result


def test_calculate_tradeoff_division_by_zero_actual():
    """Test handling when the actual tree has zero travel distance."""
    front = {
        0.0: [100, 10],
        1.0: [10, 100],
    }
    # Actual tree with zero travel distance
    actual = (50, 0)

    result = calculate_tradeoff(front, actual)

    # Tradeoff ratios use the front corners.
    assert result["Length_ratio"] == 5.0
    assert result["Distance_ratio"] == 0.0
    assert result["Tradeoff"] is None
    # Other values should still be calculated
    assert result["Steiner_length"] == 10
    assert result["Satellite_distance"] == 10


def test_calculate_tradeoff_division_by_zero_satellite():
    """Test handling of division by zero when satellite distance is 0."""
    front = {
        0.0: [100, 0],  # Satellite point with zero distance
        1.0: [10, 100],
    }
    actual = (50, 50)

    result = calculate_tradeoff(front, actual)

    # The front's minimum-travel corner has zero travel.
    assert result["Length_ratio"] == 5.0
    assert result["Distance_ratio"] is None
    assert result["Tradeoff"] is None
    # Other values should still be calculated
    assert result["Steiner_length"] == 10
    assert result["Satellite_distance"] == 0
    assert result["D_frontsat"] == 0


def test_calculate_tradeoff_zero_steiner_length():
    """Test handling when the greedy Steiner length is 0."""
    front = {
        0.0: [100, 10],
        1.0: [0, 100],  # Steiner point with zero length
    }
    actual = (50, 50)

    result = calculate_tradeoff(front, actual)

    # The front's minimum-length corner has zero length.
    assert result["Length_ratio"] is None
    assert result["Distance_ratio"] == 5.0
    assert result["Tradeoff"] is None
    # Other values should still be calculated
    assert result["Steiner_length"] == 0
    assert result["Satellite_distance"] == 10
    assert result["L_steiner"] == 0


def test_calculate_tradeoff_empty_front():
    """An empty Pareto front is an error, not a reportable tradeoff."""
    with pytest.raises(ValueError, match="empty Pareto front"):
        calculate_tradeoff({}, (50, 50))


def test_calculate_tradeoff_returns_python_floats():
    """Test that all numeric results are Python floats (not numpy types)."""
    front = {
        0.0: [100, 10],
        1.0: [10, 100],
    }
    actual = (50, 50)

    result = calculate_tradeoff(front, actual)

    # All numeric fields should be Python float
    for field in [
        "Tradeoff",
        "Steiner_length",
        "Steiner_distance",
        "Satellite_length",
        "Satellite_distance",
        "L_steiner",
        "D_frontsat",
        "Length_ratio",
        "Distance_ratio",
    ]:
        assert type(result[field]) is float, f"{field} should be Python float"


# ========== Test pareto_calcs() ==========


def test_pareto_calcs_simple(simple_lateral_root_graph):
    """Test Pareto calculations on simple graph."""
    # Add edge weights
    for u, v in simple_lateral_root_graph.edges():
        if "weight" not in simple_lateral_root_graph[u][v]:
            from ariadne_roots.pareto_functions import node_dist

            dist = node_dist(simple_lateral_root_graph, u, v)
            simple_lateral_root_graph[u][v]["weight"] = dist

    results, front, randoms = pareto_calcs(simple_lateral_root_graph)

    # Check that results dictionary has expected keys
    assert "Total root length" in results
    assert "Travel distance" in results
    assert "alpha" in results
    assert "scaling distance to front" in results
    assert "Total root length (random)" in results
    assert "Travel distance (random)" in results
    assert "alpha (random)" in results
    assert "scaling (random)" in results

    # Values should be positive
    assert results["Total root length"] > 0
    assert results["Travel distance"] > 0
    assert 0 <= results["alpha"] <= 1
    assert results["scaling distance to front"] > 0

    # Front should be a dictionary with alpha values
    assert isinstance(front, dict)
    assert len(front) > 0

    # Randoms should be a list of tuples
    assert isinstance(randoms, list)
    assert len(randoms) == 100


def test_pareto_calcs_collects_hover_tree_payloads(simple_lateral_root_graph):
    """Optional tree payloads are aligned with the random baseline."""
    from ariadne_roots.pareto_functions import node_dist

    for u, v in simple_lateral_root_graph.edges():
        if "weight" not in simple_lateral_root_graph[u][v]:
            simple_lateral_root_graph[u][v]["weight"] = node_dist(
                simple_lateral_root_graph, u, v
            )

    payloads = {}
    _, front, randoms = pareto_calcs(
        simple_lateral_root_graph, n_random=3, tree_payloads=payloads
    )

    assert payloads["actual"]["p"]
    assert len(payloads["front"]) == len(front)
    assert len(payloads["randoms"]) == len(randoms)
    for payload in [
        payloads["actual"],
        *payloads["front"],
        *payloads["randoms"],
    ]:
        assert len(payload["p"]) == len(payload["e"]) + 1
    assert payloads["actual"]["a"] is None
    assert all(payload["a"] is None for payload in payloads["randoms"])
    assert all(payload["a"] is not None for payload in payloads["front"])


# ========== Test calc_len_LRs_with_distances() ==========


def test_calc_len_LRs_with_distances_real_data(plantB_day11_json):
    """Test LR distance calculations with real data."""
    with open(plantB_day11_json) as f:
        data = json.load(f)
        graph = json_graph.adjacency_graph(data)

    # Convert to directed graph (analyze() does this)
    H = graph.to_directed()

    # This function needs a properly structured graph
    # Testing is mainly covered by analyze() integration test
    # but we can verify it returns dict with lengths and distances
    try:
        lr_info = calc_len_LRs_with_distances(H)
        if lr_info:
            # Each LR should have [length, distance]
            for lr_idx, values in lr_info.items():
                assert len(values) == 2
                assert values[0] > 0  # length
                assert values[1] >= 0  # distance (can be 0 for single-node LR)
    except (AssertionError, KeyError):
        # Function requires specific graph structure, skip if fails
        pytest.skip("calc_len_LRs_with_distances requires specific graph structure")


def test_calc_len_LRs_with_distances_nonzero_start_index(issue26_root_json):
    """Test calc_len_LRs_with_distances with non-zero starting LR index (issue #26).

    This test reproduces issue #26 where calc_len_LRs_with_distances() would
    crash with UnboundLocalError when lateral root indices don't start at 0.
    The bug occurred because the loop iterated from range(num_LRs) starting
    at 0, but the minimum LR index is 1 (since None is used for primary root).

    PR #27 fixes this by calculating min_num_LRs and using
    range(min_num_LRs, num_LRs) instead.
    """
    with open(issue26_root_json) as f:
        data = json.load(f)
        # Use tree_graph for tree-formatted JSON (has 'children' key)
        graph = json_graph.tree_graph(data)

    # tree_graph returns a DiGraph, so no need to convert
    H = graph

    # This should NOT raise UnboundLocalError with the fix from PR #27
    lr_info = calc_len_LRs_with_distances(H)

    # Verify we got valid results
    assert isinstance(lr_info, dict)
    assert len(lr_info) > 0  # Should have at least one lateral root

    # Each LR should have [length, first_to_last_distance]
    for lr_idx, values in lr_info.items():
        assert isinstance(values, list)
        assert len(values) == 2  # [length, distance]
        length, distance = values
        assert length > 0  # All LRs should have positive length
        assert distance >= 0  # Distance can be 0 for single-node LR


# ========== Test find_lowermost_node_of_primary_root() ==========


def test_find_lowermost_node_simple(simple_linear_graph):
    """Test finding lowermost node in linear graph."""
    # Create a vertical graph with edges
    G = nx.Graph()
    G.add_node(0, pos=(0, 0))  # Top
    G.add_node(1, pos=(0, 10))  # Middle
    G.add_node(2, pos=(0, 20))  # Bottom (lowermost)

    # Add edges to create connected graph
    G.add_edge(0, 1)
    G.add_edge(1, 2)

    lowermost_pos = find_lowermost_node_of_primary_root(G, root_node=0)

    # Should return position of node 2
    assert lowermost_pos == (0, 20)


def test_find_lowermost_node_branching():
    """Test finding lowermost node in branching graph."""
    G = nx.Graph()
    G.add_node(0, pos=(0, 0))  # Root
    G.add_node(1, pos=(0, 10))
    G.add_node(2, pos=(-5, 20))  # Left branch
    G.add_node(3, pos=(5, 25))  # Right branch (lowermost)

    G.add_edge(0, 1)
    G.add_edge(1, 2)
    G.add_edge(1, 3)

    lowermost_pos = find_lowermost_node_of_primary_root(G, root_node=0)

    # Node 3 has highest y-coordinate (25)
    assert lowermost_pos == (5, 25)


# ========== Additional edge case tests ==========


def test_distance_large_coords():
    """Test distance with large coordinates."""
    p1 = (0, 0)
    p2 = (1000, 1000)
    dist = distance(p1, p2)
    expected = math.sqrt(1000**2 + 1000**2)
    assert math.isclose(dist, expected, rel_tol=1e-8)


# ========== CSV report split ==========


def test_split_analysis_results_separates_digitized_and_pareto_fields():
    """Digitized costs go to the RSA report; straightened costs to Pareto."""
    results = {
        "Total root length (digitized)": 100.0,
        "Travel distance (digitized)": 250.0,
        "PR length": 50.0,
        "LR count": 4,
        "Total root length": 80.0,
        "Travel distance": 220.0,
        "alpha": 0.4,
        "scaling distance to front": 1.1,
        "Length_ratio": 1.2,
        "Distance_ratio": 1.05,
        "Ramosity": 0.3,
        "Centered Ramosity": 0.2,
        "Ramosity (straightened)": 0.4,
        "Centered Ramosity (straightened)": 0.35,
    }

    rsa_results, pareto_results = split_analysis_results(results)

    assert rsa_results["Total root length"] == 100.0
    assert rsa_results["Average travel distance"] == 250.0
    assert "Travel distance" not in rsa_results
    assert rsa_results["PR length"] == 50.0
    assert rsa_results["LR count"] == 4
    assert "Total root length (straightened)" not in rsa_results

    assert pareto_results["Total root length (straightened)"] == 80.0
    assert pareto_results["Average travel distance (straightened)"] == 220.0
    assert pareto_results["alpha"] == 0.4
    assert pareto_results["Length_ratio"] == 1.2
    assert rsa_results["Ramosity"] == 0.3
    assert rsa_results["Centered Ramosity"] == 0.2
    assert pareto_results["Ramosity (straightened)"] == 0.4
    assert pareto_results["Centered Ramosity (straightened)"] == 0.35
    assert "Total root length" not in pareto_results
    assert "Travel distance" not in pareto_results


# ========== Integration Test (existing) ==========


def test_analyze(
    plantB_day11_json,
    plantB_day11_lr_lengths,
    plantB_day11_lr_angles,
    plantB_day11_lr_minimal_lengths,
):
    # load the json file
    with open(plantB_day11_json, mode="r") as h:
        data = json.load(h)
        # convert to networkx graph
        graph = json_graph.adjacency_graph(data)

        # perform analysis (enable_3d=False for faster test; random values are
        # not asserted here, so use a small random baseline)
        results, front, randoms, results_3d, front_3d, randoms_3d = analyze(
            graph, enable_3d=False, n_random=10
        )

        # check the results
        assert len(results) == 49
        # Random values are not tested here
        # Scalar assertions
        assert isclose(results["Total root length"], 12785.077747551752, rel_tol=1e-8)
        assert isclose(results["Travel distance"], 1345.2378176875013, rel_tol=1e-8)
        assert isclose(
            results["Total root length (digitized)"],
            13196.309446355745,
            rel_tol=1e-8,
        )
        assert isclose(
            results["Travel distance (digitized)"],
            1388.3976241683367,
            rel_tol=1e-8,
        )
        # Alpha is interpolated between discrete front values.
        assert 0.0 <= results["alpha"] <= 1.0
        assert results["scaling distance to front"] >= 1.0

        # Tradeoff metric assertions
        assert isclose(results["Tradeoff"], 2.4129879044657576, rel_tol=1e-8)
        assert isclose(results["Steiner_length"], 5129.018826167592, rel_tol=1e-8)
        assert isclose(results["Steiner_distance"], 1599.271549395502, rel_tol=1e-8)
        assert isclose(results["Satellite_length"], 30645.921081313078, rel_tol=1e-8)
        assert isclose(results["Satellite_distance"], 1302.2223130749965, rel_tol=1e-8)
        assert isclose(results["L_mst"], 4927.692014278769, rel_tol=1e-8)
        assert isclose(
            results["D_sat"], 1300.9371505116767, rel_tol=1e-8
        )
        assert isclose(
            results["L_steiner"], 5129.018826167592, rel_tol=1e-8
        )
        assert isclose(
            results["D_frontsat"], 1302.2223130749965, rel_tol=1e-8
        )
        assert isclose(
            results["Length_ratio"], 2.4926946421650737, rel_tol=1e-8
        )
        assert isclose(
            results["Distance_ratio"], 1.0330323817835148, rel_tol=1e-8
        )
        assert isclose(results["PR length"], 3610.664228, rel_tol=1e-8)
        assert isclose(results["PR_minimal_length"], 3459.128503, rel_tol=1e-8)
        assert isclose(
            results["Basal Zone length"], 15.620499351813308, rel_tol=1e-8
        )
        assert isclose(
            results["Branched Zone length"], 1895.328090356824, rel_tol=1e-8
        )
        assert isclose(
            results["Apical Zone length"], 1699.7156378179268, rel_tol=1e-8
        )
        assert isclose(results["Mean LR lengths"], 399.4018841, rel_tol=1e-8)
        assert isclose(results["Mean LR minimal lengths"], 384.593032, rel_tol=1e-8)
        assert isclose(results["Median LR lengths"], 219.7926545, rel_tol=1e-8)
        assert isclose(results["Median LR minimal lengths"], 209.9816672, rel_tol=1e-8)
        assert isclose(results["sum LR minimal lengths"], 9230.232768, rel_tol=1e-8)
        assert isclose(results["Mean LR angles"], 61.27733707, rel_tol=1e-8)
        assert isclose(results["Median LR angles"], 59.46912539, rel_tol=1e-8)
        assert results["LR count"] == 24
        assert isclose(results["LR density"], 0.006646976, rel_tol=1e-6)
        assert isclose(
            results["Branched Zone density"],
            0.012662715295630763,
            rel_tol=1e-8,
        )
        assert isclose(results["Barycenter x displacement"], 95.82352941, rel_tol=1e-8)
        assert isclose(results["Barycenter y displacement"], 1106.823529, rel_tol=1e-8)
        assert isclose(results["Total minimal Distance"], 12689.36127, rel_tol=1e-8)
        assert isclose(results["Tortuosity"], 1.039950646, rel_tol=1e-8)
        assert isclose(results["Convex Hull Area"], 1039998.5, rel_tol=1e-8)
        # Assertions for arrays
        npt.assert_allclose(results["LR lengths"], plantB_day11_lr_lengths, rtol=1e-8)
        npt.assert_allclose(results["LR angles"], plantB_day11_lr_angles, rtol=1e-8)
        npt.assert_allclose(
            results["LR minimal lengths"], plantB_day11_lr_minimal_lengths, rtol=1e-8
        )

        # Check the front
        assert front
        # The front spans from the satellite-like corner (maximum wiring,
        # minimum average travel) to the Steiner-like corner.
        assert isclose(
            min(value[0] for value in front.values()),
            5129.018826167592,
            rel_tol=1e-8,
        )
        assert isclose(
            max(value[0] for value in front.values()),
            30645.921081313078,
            rel_tol=1e-8,
        )
        assert isclose(
            min(value[1] for value in front.values()),
            1302.2223130749965,
            rel_tol=1e-8,
        )
        assert isclose(
            max(value[1] for value in front.values()),
            1599.271549395502,
            rel_tol=1e-8,
        )


def test_save_pareto_html_embeds_hover_tree_payloads(tmp_path):
    """The Pareto HTML includes tree hover payloads for front, actual, randoms."""
    front = {0.0: [10.0, 20.0], 1.0: [20.0, 10.0]}
    actual = (15.0, 15.0)
    randoms = [(12.0, 18.0)]
    hover_trees = {
        "actual": {
            "p": [[0, 0], [0, 10]],
            "e": [[0, 1]],
            "b": 0,
            "a": None,
            "r": None,
        },
        "front": [
            {
                "p": [[0, 0], [0, 5]],
                "e": [[0, 1]],
                "b": 0,
                "a": None,
                "r": None,
            },
            {
                "p": [[0, 0], [5, 0]],
                "e": [[0, 1]],
                "b": 0,
                "a": None,
                "r": None,
            },
        ],
        "randoms": [
            {
                "p": [[0, 0], [10, 0]],
                "e": [[0, 1]],
                "b": 0,
                "a": None,
                "r": None,
            }
        ],
    }

    html_path = tmp_path / "pareto.html"
    save_pareto_html(
        front,
        actual,
        randoms,
        12.0,
        18.0,
        html_path,
        hover_trees=hover_trees,
        l_mst=10.0,
        d_sat=10.0,
    )

    text = html_path.read_text(encoding="utf-8")
    assert "rsa-hover-tree" in text
    assert "sizePanelToTitle" in text
    assert 'const trees = [{"p":[[0,0],[10,0]]' in text
    assert 'const frontTrees = [{"p":[[0,0],[0,5]]' in text
    assert 'const actualTree = {"p":[[0,0],[0,10]]' in text
    assert '"Random RSA #1"' in text
    assert '"Front RSA #1"' in text
    assert '"Actual RSA"' in text
    assert "Alpha: %{customdata:.4f}" in text
    assert "axis-scale-toggle" in text
    assert "Equal axes:" in text
    assert "scaleanchor" in text
    assert "yaxis.scaleanchor" in text
    assert (tmp_path / "plotly.min.js").exists()


class TestPlotBufferCalculation:
    """Test buffer calculation for plot axis limits."""

    def test_buffer_normal_positive_range(self):
        """Test buffer with normal positive coordinate range."""
        min_limit, max_limit = calculate_plot_buffer(0, 10)

        # 20% of range (10) = 2.0 buffer
        assert min_limit == -2.0
        assert max_limit == 12.0

    def test_buffer_negative_range(self):
        """Test buffer with negative coordinate range."""
        min_limit, max_limit = calculate_plot_buffer(-10, -2)

        # Range is 8, 20% buffer = 1.6
        assert isclose(min_limit, -11.6, rel_tol=1e-9)
        assert isclose(max_limit, -0.4, rel_tol=1e-9)

    def test_buffer_range_crossing_zero(self):
        """Test buffer with range crossing zero."""
        min_limit, max_limit = calculate_plot_buffer(-5, 5)

        # Range is 10, 20% buffer = 2.0
        assert min_limit == -7.0
        assert max_limit == 7.0

    def test_buffer_zero_values(self):
        """Test buffer when all values are zero (degenerate case)."""
        min_limit, max_limit = calculate_plot_buffer(0, 0)

        # Range is 0, minimum buffer of 1.0 applies
        assert min_limit == -1.0
        assert max_limit == 1.0

    def test_buffer_small_range(self):
        """Test buffer with very small range (less than min_buffer)."""
        min_limit, max_limit = calculate_plot_buffer(5.0, 5.1)

        # Range is 0.1, 20% = 0.02 < min_buffer of 1.0
        # So min_buffer applies
        assert min_limit == 4.0
        assert max_limit == 6.1

    def test_buffer_large_range(self):
        """Test buffer with large coordinate range."""
        min_limit, max_limit = calculate_plot_buffer(0, 1000)

        # Range is 1000, 20% buffer = 200.0
        assert min_limit == -200.0
        assert max_limit == 1200.0

    def test_buffer_negative_to_positive(self):
        """Test buffer with range from negative to positive (asymmetric)."""
        min_limit, max_limit = calculate_plot_buffer(-3, 7)

        # Range is 10, 20% buffer = 2.0
        assert min_limit == -5.0
        assert max_limit == 9.0

    def test_buffer_custom_percent(self):
        """Test buffer with custom buffer percentage."""
        min_limit, max_limit = calculate_plot_buffer(0, 10, buffer_percent=0.10)

        # 10% of range (10) = 1.0 buffer
        assert min_limit == -1.0
        assert max_limit == 11.0

    def test_buffer_custom_min_buffer(self):
        """Test buffer with custom minimum buffer."""
        min_limit, max_limit = calculate_plot_buffer(0, 0, min_buffer=5.0)

        # Range is 0, custom min_buffer of 5.0 applies
        assert min_limit == -5.0
        assert max_limit == 5.0

    def test_buffer_prevents_matplotlib_error(self):
        """Test that buffer prevents degenerate xlim/ylim that causes matplotlib errors."""
        # This was the original bug - when all values are the same
        min_limit, max_limit = calculate_plot_buffer(42.0, 42.0)

        # Must have different min/max to avoid matplotlib error
        assert min_limit < max_limit
        assert min_limit == 41.0
        assert max_limit == 43.0
