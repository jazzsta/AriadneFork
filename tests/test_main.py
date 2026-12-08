"""Tests for main GUI module (mock-based for testable logic)."""

from pathlib import Path


class TestGUILabels:
    """Tests for GUI label text clarity."""

    def test_3d_pareto_checkbox_label_describes_tortuosity(self):
        """Test that 3D Pareto checkbox label clearly indicates path tortuosity is added.

        The label should help users understand what the 3D analysis adds,
        not just that it exists and is slower.
        """
        # Read the source file directly to check the label text
        main_py = Path(__file__).parent.parent / "src" / "ariadne_roots" / "main.py"
        source = main_py.read_text()

        # The label should mention path tortuosity to clarify what 3D adds
        expected_label = "-> Add path tortuosity to Pareto (3D, slower)"
        assert expected_label in source, (
            f"Expected 3D Pareto checkbox label '{expected_label}' not found. "
            "The label should clearly indicate that 3D adds path tortuosity analysis."
        )


class TestAnalysisProgressFeedback:
    """Tests for GUI progress feedback during analysis."""

    def test_gui_updates_during_analysis_loop(self):
        """Test that GUI calls update_idletasks() after updating current file display.

        The GUI must call update_idletasks() to force a refresh after updating
        the output label, otherwise the interface appears frozen during analysis.
        """
        main_py = Path(__file__).parent.parent / "src" / "ariadne_roots" / "main.py"
        source = main_py.read_text()

        # Look for the pattern: update output label followed by update_idletasks()
        # The update should happen inside the analysis loop after setting file name
        assert (
            "self.output.config(text=self.output_info)" in source
        ), "Expected output label config call not found"
        assert "self.output.update_idletasks()" in source, (
            "Expected update_idletasks() call not found. "
            "The GUI must call update_idletasks() to refresh the label during analysis."
        )

    def test_initial_analyzing_status_message(self):
        """Test that analysis shows 'Analyzing N file(s)...' status at start.

        Users should immediately see that analysis has begun with a count of
        files being processed.
        """
        main_py = Path(__file__).parent.parent / "src" / "ariadne_roots" / "main.py"
        source = main_py.read_text()

        # The initial message should indicate analysis is starting
        assert (
            "Analyzing {len(self.tree_paths)} file(s)..." in source
            or 'f"Analyzing {len(self.tree_paths)} file(s)..."' in source
        ), (
            "Expected initial 'Analyzing N file(s)...' status message not found. "
            "Users need immediate feedback that analysis has started."
        )

class Test3DPlotDataConsistency:
    """Tests for 3D Pareto plot data consistency with CSV output."""

    def test_plot_all_3d_receives_random_path_tortuosity(self):
        """Test that plot_all_3d receives Path tortuosity (random) for prand argument.

        The prand parameter (6th argument) must be the mean path tortuosity
        of 1000 random trees, NOT the actual plant's path tortuosity.
        Using the actual plant's value would place the Random Centroid marker
        at the wrong z-coordinate on the 3D plot.
        """
        main_py = Path(__file__).parent.parent / "src" / "ariadne_roots" / "main.py"
        source = main_py.read_text()

        # Find the plot_all_3d call
        lines = source.split("\n")
        in_plot_call = False
        plot_call_lines = []

        for i, line in enumerate(lines):
            if "quantify.plot_all_3d(" in line:
                in_plot_call = True
                plot_call_lines.append(line)
            elif in_plot_call:
                plot_call_lines.append(line)
                if ")" in line and line.strip().endswith(")"):
                    break

        plot_call = "\n".join(plot_call_lines)

        # The call should include Path tortuosity (random) for the prand parameter
        # It should NOT use Path tortuosity without (random) suffix for prand
        assert 'results_3d["Path tortuosity (random)"]' in plot_call, (
            "plot_all_3d should receive 'Path tortuosity (random)' for the prand parameter. "
            f"Found call:\n{plot_call}"
        )

    def test_3d_plot_random_metrics_all_use_random_suffix(self):
        """Test that all random tree metrics passed to plot_all_3d use (random) suffix.

        The last three positional arguments to plot_all_3d are:
        - mrand: Total root length (random)
        - srand: Travel distance (random)
        - prand: Path tortuosity (random)

        All must use the (random) suffix to ensure consistency between
        the CSV output and the plot visualization.
        """
        main_py = Path(__file__).parent.parent / "src" / "ariadne_roots" / "main.py"
        source = main_py.read_text()

        # Find the plot_all_3d call and extract the random metric arguments
        lines = source.split("\n")
        in_plot_call = False
        plot_call_lines = []

        for i, line in enumerate(lines):
            if "quantify.plot_all_3d(" in line:
                in_plot_call = True
                plot_call_lines.append(line)
            elif in_plot_call:
                plot_call_lines.append(line)
                if ")" in line and line.strip().endswith(")"):
                    break

        plot_call = "\n".join(plot_call_lines)

        # Verify all three random metrics use (random) suffix
        assert (
            'results_3d["Total root length (random)"]' in plot_call
        ), "mrand should be 'Total root length (random)'"
        assert (
            'results_3d["Travel distance (random)"]' in plot_call
        ), "srand should be 'Travel distance (random)'"
        assert (
            'results_3d["Path tortuosity (random)"]' in plot_call
        ), "prand should be 'Path tortuosity (random)'"


class TestConfigurableAnalysisUI:
    """Tests for front and sampling progress reporting."""

    def test_loading_window_reports_plant_and_progress(self):
        """The loading window reports plant, front and sampling progress."""
        main_py = Path(__file__).parent.parent / "src" / "ariadne_roots" / "main.py"
        source = main_py.read_text()

        assert "ttk.Progressbar" in source
        assert "Plant {plant_number} of {total_plants}" in source
        assert "Front generation: {label}" in source
        assert "Semi-random trees: {done}/{total}" in source
        assert 'progress_kind="front"' in source
        assert 'progress_arg="front_progress_callback"' in source
        assert "uses_progress=True" in source
        assert "threading.Thread" in source

    def test_background_worker_keeps_tk_finalizers_on_main_thread(self):
        """Tk objects must not be finalized by the analysis worker thread."""
        main_py = Path(__file__).parent.parent / "src" / "ariadne_roots" / "main.py"
        source = main_py.read_text()

        start = source.index("def _run_in_background")
        end = source.index("def import_file", start)
        worker_source = source[start:end]

        assert "gc.collect()" in worker_source
        assert "gc.freeze()" in worker_source
        assert "gc.unfreeze()" in worker_source
        assert "thread.join()" in worker_source

    def test_region_classification_is_optional(self):
        """Users can omit classification columns to match Ariadne 0.2.0."""
        main_py = Path(__file__).parent.parent / "src" / "ariadne_roots" / "main.py"
        source = main_py.read_text()

        assert (
            'text="-> Run region classification (adds report columns)"'
            in source
        )
        assert "self.run_classification = True" in source
        assert "self.run_classification = run_classification_var.get()" in source
        assert 'if getattr(self, "run_classification", True):' in source
