"""Tests for shared interactive rendering helpers."""

import plotly.graph_objects as go

from ariadne_roots import visual_js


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
