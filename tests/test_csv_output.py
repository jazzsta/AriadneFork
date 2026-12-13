"""Tests for CSV output validation.

These tests verify that analysis results have correct types and ranges
for clean CSV serialization. They were created as part of the TDD approach
to fix the np.float64 serialization bug reported by Matt Platre.

Tests cover:
- Field type validation (Python native types, not numpy)
- Field range validation (angles 0-180, lengths >= 0, etc.)
- CSV serialization (no numpy type strings in output)
"""

import csv
import io
import json

import numpy as np
import pytest
from networkx.readwrite import json_graph

from ariadne_roots.analyze import analyze
from ariadne_roots.analyze import write_infimum_csv
from ariadne_roots.pareto_functions import DEFAULT_FRONT_ALPHAS


_ANALYSIS_CACHE = {}


def _analyze_json(json_path):
    """Run the 2D analysis once per path with a small random baseline."""
    if json_path in _ANALYSIS_CACHE:
        return _ANALYSIS_CACHE[json_path]

    with open(json_path) as f:
        data = json.load(f)
        graph = json_graph.adjacency_graph(data)
    results, _, _, _, _, _ = analyze(
        graph, enable_3d=False, n_random=10
    )
    _ANALYSIS_CACHE[json_path] = results
    return results


@pytest.fixture
def plantB_day11_results(plantB_day11_json):
    return _analyze_json(plantB_day11_json)


@pytest.fixture
def matt_exp1_results(matt_etoh_exp1_plantB_day10_json):
    return _analyze_json(matt_etoh_exp1_plantB_day10_json)


@pytest.fixture
def matt_exp2_results(matt_etoh_exp2_plantB_day11_json):
    return _analyze_json(matt_etoh_exp2_plantB_day11_json)


@pytest.fixture
def matt_exp3_results(matt_etoh_exp3_plantE_day11_json):
    return _analyze_json(matt_etoh_exp3_plantE_day11_json)


class TestCSVFieldTypes:
    """Test that all CSV fields have correct Python native types."""

    def test_numeric_fields_are_python_types(self, plantB_day11_results):
        """Verify numeric fields are Python int/float, not numpy types."""
        results = plantB_day11_results

        # Numeric fields that should be float or int
        numeric_fields = [
            "Total root length",
            "Travel distance",
            "alpha",
            "scaling distance to front",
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
            "Barycenter x displacement",
            "Barycenter y displacement",
            "Total minimal Distance",
            "Tortuosity",
            "Convex Hull Area",
        ]

        for field in numeric_fields:
            value = results.get(field)
            if value is not None:
                assert isinstance(
                    value, (int, float)
                ), f"{field} should be numeric, got {type(value)}"
                assert not isinstance(
                    value, (np.floating, np.integer)
                ), f"{field} should not be numpy type, got {type(value)}"

    def test_lr_angles_are_python_floats(self, plantB_day11_results):
        """Verify LR angles are Python floats, not numpy types.

        This is the specific bug reported by Matt Platre where CSV output
        contained np.float64(...) instead of plain numbers.
        """
        results = plantB_day11_results

        lr_angles = results.get("LR angles", [])
        assert isinstance(lr_angles, list), "LR angles should be a list"

        for i, angle in enumerate(lr_angles):
            assert isinstance(
                angle, (int, float)
            ), f"LR angles[{i}] should be Python float, got {type(angle)}"
            assert not isinstance(
                angle, np.floating
            ), f"LR angles[{i}] should not be np.floating, got {type(angle)}"

    def test_lr_lengths_are_python_floats(self, plantB_day11_results):
        """Verify LR lengths are Python floats, not numpy types."""
        results = plantB_day11_results

        lr_lengths = results.get("LR lengths", [])
        assert isinstance(lr_lengths, list), "LR lengths should be a list"

        for i, length in enumerate(lr_lengths):
            assert isinstance(
                length, (int, float)
            ), f"LR lengths[{i}] should be Python float, got {type(length)}"
            assert not isinstance(
                length, np.floating
            ), f"LR lengths[{i}] should not be np.floating, got {type(length)}"

    def test_lr_minimal_lengths_are_python_floats(self, plantB_day11_results):
        """Verify LR minimal lengths are Python floats, not numpy types."""
        results = plantB_day11_results

        lr_minimal_lengths = results.get("LR minimal lengths", [])
        assert isinstance(
            lr_minimal_lengths, list
        ), "LR minimal lengths should be a list"

        for i, length in enumerate(lr_minimal_lengths):
            assert isinstance(
                length, (int, float)
            ), f"LR minimal lengths[{i}] should be Python float, got {type(length)}"
            assert not isinstance(
                length, np.floating
            ), f"LR minimal lengths[{i}] should not be np.floating, got {type(length)}"


class TestCSVFieldRanges:
    """Test that CSV fields have expected value ranges."""

    def test_positive_length_fields(self, plantB_day11_results):
        """Verify length fields are non-negative."""
        results = plantB_day11_results

        positive_fields = [
            "Total root length",
            "Travel distance",
            "PR length",
            "LR count",
            "Total minimal Distance",
        ]

        for field in positive_fields:
            value = results.get(field)
            if value is not None:
                assert value >= 0, f"{field} should be non-negative, got {value}"

    def test_lr_angles_in_valid_range(self, plantB_day11_results):
        """Verify LR angles are between 0 and 180 degrees."""
        results = plantB_day11_results

        lr_angles = results.get("LR angles", [])
        for i, angle in enumerate(lr_angles):
            assert 0 <= angle <= 180, f"LR angles[{i}] = {angle} out of range [0, 180]"

        mean_angle = results.get("Mean LR angles")
        if mean_angle is not None:
            assert 0 <= mean_angle <= 180, f"Mean LR angles = {mean_angle} out of range"

        median_angle = results.get("Median LR angles")
        if median_angle is not None:
            assert (
                0 <= median_angle <= 180
            ), f"Median LR angles = {median_angle} out of range"

    def test_density_fields_non_negative(self, plantB_day11_results):
        """Verify density fields are non-negative."""
        results = plantB_day11_results

        if results.get("LR density") is not None:
            assert results["LR density"] >= 0, "LR density should be non-negative"

        if results.get("Branched Zone density") is not None:
            assert (
                results["Branched Zone density"] >= 0
            ), "Branched Zone density should be non-negative"

    def test_alpha_in_valid_range(self, plantB_day11_results):
        """Verify alpha is between 0 and 1."""
        results = plantB_day11_results

        alpha = results.get("alpha")
        if alpha is not None:
            assert 0 <= alpha <= 1, f"alpha = {alpha} should be in range [0, 1]"


class TestCSVSerialization:
    """Test that CSV serialization produces clean output."""

    def test_csv_contains_no_numpy_types(self, plantB_day11_results):
        """Verify CSV output contains no numpy type representations.

        This is the core test for the bug Matt reported where CSV files
        contained 'np.float64(...)' instead of plain numbers.
        """
        results = plantB_day11_results

        # Serialize to CSV
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=results.keys())
        writer.writeheader()
        writer.writerow(results)

        csv_content = output.getvalue()

        assert "np.float64" not in csv_content, (
            f"CSV contains np.float64. "
            f"Found in: {[k for k, v in results.items() if 'np.float64' in str(v)]}"
        )
        assert "np.int64" not in csv_content, "CSV contains np.int64"
        assert "numpy" not in csv_content.lower(), "CSV contains numpy reference"

    def test_array_fields_serialize_cleanly(self, plantB_day11_results):
        """Verify array fields serialize as readable lists, not numpy arrays."""
        results = plantB_day11_results

        # Check string representation of array fields
        for field in ["LR angles", "LR lengths", "LR minimal lengths"]:
            value = results.get(field, [])
            str_repr = str(value)

            assert "np.float64" not in str_repr, (
                f"{field} contains np.float64 in string representation: "
                f"{str_repr[:100]}..."
            )
            assert (
                "numpy" not in str_repr.lower()
            ), f"{field} contains numpy in string representation"


class TestMattPlatreData:
    """Tests using Matt Platre's data from v0.1.0a1 bug report.

    These tests verify the np.float64 serialization fix works on the
    actual data that exposed the bug.
    """

    def test_matt_exp1_no_numpy_types(self, matt_exp1_results):
        """Verify EtOH EXP1 data has no numpy types in results."""
        results = matt_exp1_results

        # Check LR angles specifically (the field Matt reported)
        for i, angle in enumerate(results.get("LR angles", [])):
            assert isinstance(angle, float), f"LR angles[{i}] is {type(angle)}"
            assert not isinstance(angle, np.floating)

        # Check CSV serialization
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=results.keys())
        writer.writerow(results)
        assert "np.float64" not in output.getvalue()

    def test_matt_exp2_no_numpy_types(self, matt_exp2_results):
        """Verify EtOH EXP2 data has no numpy types in results."""
        results = matt_exp2_results

        # Check LR angles specifically (the field Matt reported)
        for i, angle in enumerate(results.get("LR angles", [])):
            assert isinstance(angle, float), f"LR angles[{i}] is {type(angle)}"
            assert not isinstance(angle, np.floating)

        # Check CSV serialization
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=results.keys())
        writer.writerow(results)
        assert "np.float64" not in output.getvalue()

    def test_matt_exp3_no_numpy_types(self, matt_exp3_results):
        """Verify EtOH EXP3 data (largest file) has no numpy types in results."""
        results = matt_exp3_results

        # Check LR angles specifically (the field Matt reported)
        for i, angle in enumerate(results.get("LR angles", [])):
            assert isinstance(angle, float), f"LR angles[{i}] is {type(angle)}"
            assert not isinstance(angle, np.floating)

        # Check CSV serialization
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=results.keys())
        writer.writerow(results)
        assert "np.float64" not in output.getvalue()

    def test_matt_data_valid_ranges(self, matt_exp1_results):
        """Verify Matt's data produces valid ranges for all fields."""
        results = matt_exp1_results

        # LR angles should be 0-180
        for angle in results.get("LR angles", []):
            assert 0 <= angle <= 180

        # Lengths should be positive
        assert results["Total root length"] > 0
        assert results["PR length"] > 0

        # Alpha should be 0-1
        assert 0 <= results["alpha"] <= 1


class TestInfimumFrontCSV:
    """Tests for the wide synthetic infimum/common-front CSV."""

    @staticmethod
    def _front(offset=0.0):
        return [
            (1.0 + offset + index / 1000.0, 2.0 + offset - index / 1000.0)
            for index in range(len(DEFAULT_FRONT_ALPHAS))
        ]

    def test_single_batch_writes_two_rows_of_120_columns(self, tmp_path):
        destination = tmp_path / "report_infimum.csv"

        write_infimum_csv(self._front(), None, destination)

        with destination.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert len(rows) == 2
        assert all(len(row) == 120 for row in rows)
        assert float(rows[0][0]) == pytest.approx(1.0)
        assert float(rows[1][0]) == pytest.approx(2.0)

    def test_three_batches_write_eight_rows_in_batch_order(self, tmp_path):
        destination = tmp_path / "report_infimum.csv"
        batch_fronts = {
            "A": self._front(0.1),
            "B": self._front(0.2),
            "C": self._front(0.3),
        }

        write_infimum_csv(self._front(), batch_fronts, destination)

        with destination.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert len(rows) == 8
        assert all(len(row) == 120 for row in rows)
        assert float(rows[2][0]) == pytest.approx(1.1)
        assert float(rows[4][0]) == pytest.approx(1.2)
        assert float(rows[6][0]) == pytest.approx(1.3)

    def test_front_with_wrong_length_is_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            write_infimum_csv(
                self._front()[:-1],
                None,
                tmp_path / "report_infimum.csv",
            )

    def test_front_with_non_finite_value_is_rejected(self, tmp_path):
        front = self._front()
        front[5] = (float("nan"), 1.0)
        with pytest.raises(ValueError):
            write_infimum_csv(
                front,
                None,
                tmp_path / "report_infimum.csv",
            )
