"""Tests for shared interactive rendering helpers."""

import numpy as np
import plotly.graph_objects as go
import pytest

from ariadne_roots import quantify_cos, visual_js
from ariadne_roots.analyze import write_clustering_html, write_permanova_html
from ariadne_roots.pareto_functions import DEFAULT_FRONT_ALPHAS


def _tree_payload():
    return {"p": [[0.0, 0.0], [0.0, 1.0]], "e": [[0, 1]], "b": 0}


def _cluster_result():
    return quantify_cos.ward_cluster(
        np.array(
            [
                [1.0, 1.1],
                [1.1, 1.3],
                [1.9, 1.8],
                [2.1, 2.2],
            ]
        ),
        n_clusters=2,
    )


def test_permanova_stats_annotation_reports_global_tests():
    """The objective-space plot carries the global test statistics."""
    result = {
        "alpha": 0.05,
        "permutations": 999,
        "metric": "euclidean",
        "groups": ["A", "A", "B", "B"],
        "pairwise_performed": True,
        "pairwise": [{"group_a": "A", "group_b": "B"}, {"group_a": "A", "group_b": "C"}],
        "significant_pairs": [{"group_a": "A", "group_b": "B"}],
        "global": {
            "permanova": {
                "statistic_name": "pseudo-F",
                "statistic": 2.345,
                "p": 0.001,
            },
            "permdisp": {
                "statistic_name": "F",
                "statistic": 0.678,
                "p": 0.400,
            },
        },
    }
    figure = go.Figure()

    visual_js.add_test_stats_annotation(figure, result)

    text = " ".join(
        annotation.text for annotation in figure.layout.annotations
    )
    assert "PERMANOVA" in text
    assert "pseudo-F = 2.345" in text
    assert "PERMDISP" in text
    assert "F = 0.678" in text
    assert "999 permutations" in text
    assert "significant" in text
    assert "not significant" in text
    assert "Pairwise: 1/2 significant" in text
    assert "n = 4" in text
    assert "2 groups" in text


def test_nearest_label_grid_keeps_points_in_their_own_region():
    """The Voronoi guide assigns a plotted point its own Ward label."""
    points = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    labels = [0, 1, 0, 1]

    grid = visual_js.nearest_label_grid(
        points,
        labels,
        np.array([0.0, 10.0]),
        np.array([0.0, 10.0]),
    )

    assert grid.tolist() == [[0, 1], [0, 1]]


def test_clustering_figure_uses_the_labeled_point_guide():
    """The clustering figure names and colors the guide consistently."""
    result = _cluster_result()

    figure = visual_js.clustering_figure(result)

    guide = next(
        trace for trace in figure.data if trace.name == "Voronoi-like guide"
    )
    assert guide.contours.coloring == "none"
    assert guide.line.color == "rgba(55,55,55,0.58)"


def test_clustering_figure_includes_toggleable_infimum_front():
    """Every infimum alpha is a visible marker with alpha/cost hover."""
    result = _cluster_result()
    front = [(1.0, 1.0), (1.4, 1.2), (2.0, 2.0)]

    figure = visual_js.clustering_figure(
        result,
        infimum_front=front,
        front_alphas=[0.0, 0.5, 1.0],
    )

    trace = next(
        trace
        for trace in figure.data
        if trace.name == visual_js.INFIMUM_FRONT_NAME
    )
    assert trace.mode == "lines+markers"
    assert trace.showlegend is True
    assert trace.marker.size == 5
    assert list(trace.x) == pytest.approx([1.0, 1.4, 2.0])
    assert list(trace.y) == pytest.approx([1.0, 1.2, 2.0])
    assert trace.customdata[0][0] == "0.0000"
    assert trace.customdata[1][0] == "0.5000"
    assert "α = %{customdata[0]}" in trace.hovertemplate
    assert "L / L_mst" in trace.hovertemplate
    assert "(D/N) / D_sat" in trace.hovertemplate


def test_infimum_front_draws_one_marker_per_default_alpha():
    """All 120 default alphas get a marker and an alpha hover value."""
    result = _cluster_result()
    front = [
        (1.0 + index / 100.0, 2.0 - index / 100.0)
        for index in range(len(DEFAULT_FRONT_ALPHAS))
    ]

    figure = visual_js.clustering_figure(
        result,
        infimum_front=front,
        front_alphas=DEFAULT_FRONT_ALPHAS,
    )

    trace = next(
        trace
        for trace in figure.data
        if trace.name == visual_js.INFIMUM_FRONT_NAME
    )
    assert len(trace.x) == 120
    assert len(trace.y) == 120
    assert len(trace.customdata) == 120
    assert trace.customdata[0][0] == "0.0000"
    assert trace.customdata[-1][0] == "1.0000"


def test_clustering_figure_shows_alpha_on_rsa_points():
    """RSA clustering points report their fitted alpha on hover."""
    result = _cluster_result()

    figure = visual_js.clustering_figure(
        result,
        alpha_labels=[0.1, 0.2, 0.3, 0.4],
    )

    points = next(trace for trace in figure.data if trace.name == "RSA points")
    assert points.customdata[0][5] == "0.1000"
    assert points.customdata[3][5] == "0.4000"
    assert "α: %{customdata[5]}" in points.hovertemplate


def test_cluster_k_script_keeps_the_infimum_front_for_every_k():
    """Changing k must not drop the synthetic infimum trace."""
    result = _cluster_result()

    script = visual_js.cluster_k_script(
        result,
        sample_labels=["a", "b", "c", "d"],
        group_labels=["A", "A", "A", "A"],
        alpha_labels=[0.1, 0.2, 0.3, 0.4],
        x_label="L / L_mst",
        y_label="(D/N) / D_sat",
        div_id="quantify-cos-plot",
        infimum_front=[(1.0, 1.0), (1.5, 1.4)],
        front_alphas=[0.0, 0.5],
    )

    assert visual_js.INFIMUM_FRONT_NAME in script
    assert "[1.0,1.5]" in script.replace(" ", "")
    assert "[1.0,1.4]" in script.replace(" ", "")
    assert "0.5000" in script
    assert "customdata[5]" in script


def test_objective_space_figure_colors_overall_and_batch_fronts():
    """The overall infimum is black; batch fronts use their batch colors."""
    points = np.array(
        [
            [1.0, 1.1],
            [1.1, 1.3],
            [1.4, 1.2],
            [2.0, 2.1],
            [2.2, 2.4],
            [2.5, 2.2],
        ]
    )
    groups = ["A", "A", "A", "B", "B", "B"]

    figure = visual_js.objective_space_figure(
        points,
        groups,
        infimum_front=[(1.0, 1.0), (1.5, 1.4), (2.0, 2.0)],
        common_fronts={
            "A": [(1.0, 1.0), (1.1, 1.05), (1.2, 1.1)],
            "B": [(2.0, 2.0), (2.05, 2.1), (2.1, 2.2)],
        },
        front_alphas=[0.0, 0.5, 1.0],
    )

    traces = {trace.name: trace for trace in figure.data}
    assert visual_js.INFIMUM_FRONT_NAME in traces
    assert visual_js.common_front_name("A") in traces
    assert visual_js.common_front_name("B") in traces
    assert traces[visual_js.INFIMUM_FRONT_NAME].line.color == "#111111"
    assert (
        traces[visual_js.common_front_name("A")].line.color
        == traces["A"].marker.color
    )
    assert (
        traces[visual_js.common_front_name("B")].line.color
        == traces["B"].marker.color
    )
    for name in (
        visual_js.INFIMUM_FRONT_NAME,
        visual_js.common_front_name("A"),
        visual_js.common_front_name("B"),
    ):
        assert traces[name].showlegend is True
        assert traces[name].mode == "lines+markers"
        assert traces[name].marker.size == 5
        assert "α = %{customdata[0]}" in traces[name].hovertemplate
        assert "L / L_mst" in traces[name].hovertemplate
        assert "(D/N) / D_sat" in traces[name].hovertemplate


def test_clustering_html_passes_the_infimum_trace(tmp_path):
    """The report writer, not just the figure helper, keeps the infimum."""
    result = _cluster_result()
    destination = tmp_path / "clustering.html"

    write_clustering_html(
        result,
        destination,
        tree_payloads=[_tree_payload() for _ in range(4)],
        alpha_labels=[0.1, 0.2, 0.3, 0.4],
        infimum_front=[(1.0, 1.0), (1.5, 1.3)],
        front_alphas=[0.0, 0.5],
        include_plotlyjs="cdn",
    )

    page = destination.read_text(encoding="utf-8")
    assert visual_js.INFIMUM_FRONT_NAME in page
    assert '"hoverinfo":"skip"' in page
    assert "0.4000" in page
    assert "0.5000" in page


def test_permanova_html_passes_overall_and_batch_fronts(tmp_path):
    """The multi-batch writer includes the overall and per-batch fronts."""
    points = np.array(
        [
            [1.0, 1.1],
            [1.1, 1.3],
            [2.0, 2.1],
            [2.1, 2.3],
        ]
    )
    result = quantify_cos.run_permanova_permdisp(
        points,
        ["A", "A", "B", "B"],
        ids=["A a", "A b", "B c", "B d"],
        permutations=9,
    )
    destination = tmp_path / "permanova.html"

    write_permanova_html(
        result,
        destination,
        tree_payloads=[_tree_payload() for _ in range(4)],
        infimum_front=[(1.0, 1.0), (1.5, 1.3), (2.0, 2.1)],
        common_fronts={
            "A": [(1.0, 1.0), (1.1, 1.1), (1.1, 1.2)],
            "B": [(2.0, 2.0), (2.05, 2.1), (2.1, 2.2)],
        },
        front_alphas=[0.0, 0.5, 1.0],
        include_plotlyjs="cdn",
    )

    page = destination.read_text(encoding="utf-8")
    assert visual_js.INFIMUM_FRONT_NAME in page
    assert visual_js.common_front_name("A") in page
    assert visual_js.common_front_name("B") in page
    assert "1.0000" in page
