"""Interactive Plotly, HTML, and JavaScript rendering helpers.

This module is analysis-agnostic: it renders figures, panels and hover
payloads supplied by the orchestration layer. It does not import
``quantify``, ``quantify_cos`` or ``analyze``.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from matplotlib.colors import hsv_to_rgb, to_hex


def as_points(points: Any) -> np.ndarray:
    """Return a finite 2-D float array."""
    array = np.asarray(points, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("points must be a 2-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError("points contain NaN or infinite values")
    return array


def group_order(groups: Sequence[Any]) -> list[str]:
    """Deduplicate group labels while preserving first-seen order."""
    return list(dict.fromkeys(str(group) for group in groups))


INFIMUM_FRONT_NAME = "Infimum front"


def common_front_name(group: Any) -> str:
    """Return the legend name for a batch-wide common front."""
    return f"{group} common front"


def format_alpha(value: Any) -> str:
    """Format an alpha value for hover text, or ``NA`` when unavailable."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(numeric):
        return "NA"
    return f"{numeric:.4f}"


def alpha_label_list(
    alpha_labels: Sequence[Any] | None,
    n: int,
) -> list[str]:
    """Return exactly ``n`` formatted alpha labels."""
    if alpha_labels is None:
        return ["NA"] * n
    values = [format_alpha(value) for value in alpha_labels]
    if len(values) != n:
        raise ValueError("alpha_labels length must match the plotted points")
    return values


def non_dominated_front_indices(points: Any) -> list[int]:
    """Return indices of the non-dominated points for plotting.

    A point is dominated when another point has no larger coordinates in
    either objective and is strictly smaller in at least one. Exact duplicate
    points are kept only at their first occurrence. The input sequence is not
    modified; the infimum CSV continues to use the full 120-point front.
    """
    array = as_points(points)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("front points must be a 2-D array of (L, D) pairs")
    keep: list[int] = []
    n = len(array)
    for index in range(n):
        x_i = float(array[index, 0])
        y_i = float(array[index, 1])
        dominated = False
        for other in range(n):
            if other == index:
                continue
            x_j = float(array[other, 0])
            y_j = float(array[other, 1])
            if x_j <= x_i and y_j <= y_i:
                if x_j < x_i or y_j < y_i:
                    dominated = True
                    break
                if other < index:
                    # Identical point: keep only the first occurrence.
                    dominated = True
                    break
        if not dominated:
            keep.append(index)
    return keep


def _front_line_trace_specs(
    infimum_front: Any | None = None,
    common_fronts: Mapping[Any, Any] | None = None,
    colors: Mapping[str, str] | None = None,
    alphas: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Build Plotly traces for synthetic infimum/common fronts.

    These traces summarize several RSAs, so they carry no RSA hover payload.
    They plot only non-dominated points (and the first copy of any duplicate)
    while hovering over each plotted marker reports its alpha value and both
    costs. The source front used by the CSV is not modified.
    """
    specs: list[dict[str, Any]] = []

    def add(points: Any, name: str, color: str, dash: str | None) -> None:
        if points is None:
            return
        array = as_points(points)
        if array.size == 0:
            return
        alpha_text = None
        if alphas is not None:
            alpha_text = [format_alpha(value) for value in alphas]
            if len(alpha_text) != len(array):
                raise ValueError(
                    "alphas length must match the front point count"
                )
        keep = non_dominated_front_indices(array)
        if not keep:
            return
        array = array[keep]
        if alpha_text is not None:
            alpha_text = [alpha_text[index] for index in keep]
        if alpha_text is None:
            customdata = [
                [float(point[0]), float(point[1])]
                for point in array
            ]
            hover_template = (
                f"<b>{html.escape(name)}</b><br>"
                "L / L_mst = %{customdata[0]:.4f}<br>"
                "(D/N) / D_sat = %{customdata[1]:.4f}<extra></extra>"
            )
        else:
            customdata = [
                [
                    alpha_text[index],
                    float(point[0]),
                    float(point[1]),
                ]
                for index, point in enumerate(array)
            ]
            hover_template = (
                f"<b>{html.escape(name)}</b><br>"
                "α = %{customdata[0]}<br>"
                "L / L_mst = %{customdata[1]:.4f}<br>"
                "(D/N) / D_sat = %{customdata[2]:.4f}<extra></extra>"
            )
        specs.append(
            {
                "type": "scatter",
                "x": array[:, 0].tolist(),
                "y": array[:, 1].tolist(),
                "mode": "lines+markers",
                "name": name,
                "line": {
                    "color": color,
                    "width": 2.0 if dash is None else 1.8,
                    **({} if dash is None else {"dash": dash}),
                },
                "marker": {
                    "color": color,
                    "size": 5,
                    "opacity": 0.9,
                    "line": {"color": "#ffffff", "width": 0.5},
                },
                "customdata": customdata,
                "hovertemplate": hover_template,
                "showlegend": True,
            }
        )

    add(infimum_front, INFIMUM_FRONT_NAME, "#111111", None)
    for group, points in (common_fronts or {}).items():
        group_name = str(group)
        color = (colors or {}).get(group_name, "#333333")
        add(points, common_front_name(group_name), color, "dash")
    return specs


def ensure_plotly_runtime(destination: str | Path) -> Path:
    """Ensure ``plotly.min.js`` exists next to the generated HTML."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    runtime = destination / "plotly.min.js"
    if runtime.exists():
        return runtime
    from plotly.offline import get_plotlyjs

    runtime.write_text(get_plotlyjs(), encoding="utf-8")
    return runtime


def calculate_plot_buffer(base_min, base_max, buffer_percent=0.20, min_buffer=1.0):
    """Calculate plot buffer for axis limits.

    Computes appropriate buffer margins for plot axes based on data range,
    handling edge cases like negative coordinates, zero values, and small ranges.

    Args:
        base_min: Minimum value in the data range
        base_max: Maximum value in the data range
        buffer_percent: Buffer size as fraction of range (default 0.20 = 20%)
        min_buffer: Minimum buffer to prevent degenerate plots (default 1.0)

    Returns:
        Tuple of (min_limit, max_limit) for axis

    Examples:
        >>> calculate_plot_buffer(0, 10)  # Normal positive range
        (-2.0, 12.0)

        >>> calculate_plot_buffer(-10, 10)  # Range crossing zero
        (-14.0, 14.0)

        >>> calculate_plot_buffer(0, 0)  # Degenerate range (all zeros)
        (-1.0, 1.0)

        >>> calculate_plot_buffer(-5, -3)  # Negative range
        (-5.4, -2.6)
    """
    data_range = abs(base_max - base_min)
    buffer = max(data_range * buffer_percent, min_buffer)
    return (base_min - buffer, base_max + buffer)


AXIS_SCALE_BUTTON_ID = "axis-scale-toggle"


def axis_scale_toggle_script(
    div_id: str, *, create_button: bool = False
) -> str:
    """Return JavaScript for the equal-axis-scale toggle button.

    The toggle starts enabled: the y axis is anchored to the x axis with a
    scale ratio of one. Turning it off removes the anchor and restores
    independent autoranging so the axes may be skewed for inspection.
    """
    template = r"""
(function () {
  const divId = __DIV_ID__;
  const createButton = __CREATE_BUTTON__;
  let equal = true;

  function attach() {
    const gd = document.getElementById(divId);
    if (!gd || !window.Plotly || !gd._fullLayout) return false;
    let button = document.getElementById("axis-scale-toggle");
    if (!button && createButton) {
      button = document.createElement("button");
      button.id = "axis-scale-toggle";
      button.type = "button";
      button.style.cssText =
        "position:fixed;top:10px;left:10px;z-index:10000;" +
        "padding:6px 10px;border:1px solid #c7ced8;border-radius:7px;" +
        "background:#ffffff;color:#20242a;font:600 12px 'Segoe UI',sans-serif;" +
        "cursor:pointer;box-shadow:0 2px 8px rgba(28,36,48,0.12);";
      document.body.appendChild(button);
    }
    if (!button) return false;
    if (button.dataset.axisScaleBound === "1") return true;
    button.dataset.axisScaleBound = "1";

    function render() {
      button.textContent = "Equal axes: " + (equal ? "ON" : "OFF");
      button.setAttribute("aria-pressed", equal ? "true" : "false");
      if (createButton) {
        button.style.borderColor = equal ? "#9fd2b3" : "#c7ced8";
        button.style.background = equal ? "#edf8f1" : "#ffffff";
        button.style.color = equal ? "#1d7a46" : "#20242a";
      }
    }

    function apply(enabled) {
      equal = Boolean(enabled);
      if (equal) {
        Plotly.relayout(gd, {
          "yaxis.scaleanchor": "x",
          "yaxis.scaleratio": 1,
        });
      } else {
        Plotly.relayout(gd, {
          "yaxis.scaleanchor": null,
          "yaxis.scaleratio": null,
          "xaxis.autorange": true,
          "yaxis.autorange": true,
        });
      }
      render();
    }

    button.addEventListener("click", function () {
      apply(!equal);
    });
    // Apply the initial preference even on pages rendered before this layout
    // default existed.
    apply(true);
    return true;
  }

  let attempts = 0;
  function attempt() {
    if (attach()) return;
    attempts += 1;
    if (attempts < 100) {
      window.setTimeout(attempt, 50);
    }
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", attempt);
  } else {
    attempt();
  }
})();
"""
    return (
        template.replace("__DIV_ID__", json.dumps(div_id))
        .replace("__CREATE_BUTTON__", "true" if create_button else "false")
    )


def save_pareto_html(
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
):  # pragma: no cover
    """Save an interactive Plotly HTML version of the 2D Pareto plot.

    Costs are displayed as common-space ratios, ``L / L_mst`` and
    ``(D/N) / D_sat``. ``hover_trees`` optionally supplies compact
    actual/random tree payloads for the hover panel.
    """
    import plotly.graph_objects as go

    front_entries = sorted(
        [
            (alpha, x / l_mst, y / d_sat)
            for alpha, (x, y) in front.items()
        ],
        key=lambda entry: entry[1],
    )
    front_x = [entry[1] for entry in front_entries]
    front_y = [entry[2] for entry in front_entries]
    front_alpha = [float(entry[0]) for entry in front_entries]

    random_points = [(x / l_mst, y / d_sat) for x, y in randoms]
    random_x = [p[0] for p in random_points]
    random_y = [p[1] for p in random_points]

    actual_x = actual[0] / l_mst
    actual_y = actual[1] / d_sat
    front_x_max = max(front_x)
    front_y_max = max(front_y)
    mrand_x = mrand / l_mst if np.isfinite(mrand) else front_x_max
    mrand_y = srand / d_sat if np.isfinite(srand) else front_y_max

    base_x_min = min(min(front_x), mrand_x)
    base_x_max = max(front_x_max, mrand_x)
    base_y_min = min(min(front_y), mrand_y)
    base_y_max = max(front_y_max, mrand_y)
    x_min, x_max = calculate_plot_buffer(
        base_x_min, base_x_max, min_buffer=0.02
    )
    y_min, y_max = calculate_plot_buffer(
        base_y_min, base_y_max, min_buffer=0.02
    )

    fig = go.Figure()

    if random_x:
        fig.add_trace(go.Scatter(
            x=random_x,
            y=random_y,
            mode="markers",
            name="Random trees",
            marker=dict(symbol="cross", size=5, color="green", opacity=0.7),
            hovertemplate=(
                "L / L_mst: %{x:.4f}<br>"
                "(D/N) / D_sat: %{y:.4f}<extra></extra>"
            ),
        ))

    fig.add_trace(go.Scatter(
        x=front_x,
        y=front_y,
        customdata=front_alpha,
        mode="lines+markers",
        name="Pareto front",
        line=dict(color="#1f77b4", width=2),
        marker=dict(
            symbol="square",
            size=6,
            color="#1f77b4",
            line=dict(color="black", width=1),
        ),
        hovertemplate=(
            "L / L_mst: %{x:.4f}<br>"
            "(D/N) / D_sat: %{y:.4f}<br>"
            "Alpha: %{customdata:.4f}<extra></extra>"
        ),
    ))

    fig.add_trace(go.Scatter(
        x=[actual_x],
        y=[actual_y],
        mode="markers",
        name="Actual tree",
        marker=dict(
            symbol="x",
            size=14,
            color="#ff7f0e",
            line=dict(width=2),
        ),
        hovertemplate=(
            f"Actual tree<br>L / L_mst: {actual_x:.4f}<br>"
            f"(D/N) / D_sat: {actual_y:.4f}<extra></extra>"
        ),
    ))

    fig.add_trace(go.Scatter(
        x=[mrand_x],
        y=[mrand_y],
        mode="markers",
        name="Random centroid",
        marker=dict(
            symbol="cross",
            size=14,
            color="red",
            line=dict(width=2),
        ),
        hovertemplate=(
            f"Random centroid<br>L / L_mst: {mrand_x:.4f}<br>"
            f"(D/N) / D_sat: {mrand_y:.4f}<extra></extra>"
        ),
    ))

    fig.update_layout(
        title="Pareto front (excess over best)",
        xaxis_title="L / L_mst",
        yaxis_title="(D/N) / D_sat",
        template="plotly_white",
        hovermode="closest",
        dragmode="zoom",
        xaxis=dict(range=[x_min, x_max]),
        yaxis=dict(
            range=[y_min, y_max],
            scaleanchor="x",
            scaleratio=1,
        ),
        margin=dict(l=70, r=30, t=60, b=60),
        autosize=True,
    )

    random_tree_payloads = []
    front_tree_payloads = []
    actual_tree_payload = None
    if hover_trees:
        random_tree_payloads = hover_trees.get("randoms") or []
        front_tree_payloads = hover_trees.get("front") or []
        actual_tree_payload = hover_trees.get("actual")
    if len(random_tree_payloads) != len(random_points):
        random_tree_payloads = []
    if len(front_tree_payloads) != len(front_x):
        front_tree_payloads = []

    post_scripts = []
    if random_tree_payloads or front_tree_payloads or actual_tree_payload:
        post_scripts.append(
            tree_hover_script(
                random_tree_payloads,
                actual_tree_payload,
                trees_trace_name="Random trees",
                actual_trace_name="Actual tree",
                trees_title_prefix="Random RSA",
                actual_title="Actual RSA",
                front_trees=front_tree_payloads,
                front_trace_name="Pareto front",
                front_title_prefix="Front RSA",
            )
        )
    post_scripts.append(
        axis_scale_toggle_script(
            "ariadne-pareto-plot", create_button=True
        )
    )
    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
        post_script="\n".join(post_scripts),
        div_id="ariadne-pareto-plot",
    )


def optimization_colorscale(n_colors=256):
    """Return the HSV color scale used for the optimization-level colorbar."""
    hue_values = np.linspace(0, 0.67, n_colors)
    sat_values = np.ones(n_colors) * 0.8
    val_values = np.ones(n_colors) * 0.9
    hsv = np.stack([hue_values, sat_values, val_values], axis=1)
    rgb = hsv_to_rgb(hsv)
    return [[i / (n_colors - 1), to_hex(rgb[i])] for i in range(n_colors)]


def add_absorption_strip(fig, mean_norm, colorscale, row=1, col=2):
    """Add a native vertical absorption strip with a dark marker stripe.

    Plotly's native colorbar cannot host an arbitrary overlay, so the
    sampling plot uses a narrow heatmap subplot as the colorbar. It shares the
    optimization colorscale and draws the mean level as a native shape.
    """
    import plotly.graph_objects as go

    levels = np.linspace(0.0, 1.0, 256)
    fig.add_trace(
        go.Heatmap(
            z=np.column_stack([levels, levels]),
            x=[0.0, 1.0],
            y=levels,
            colorscale=colorscale,
            zmin=0.0,
            zmax=1.0,
            showscale=False,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )
    if mean_norm is not None:
        level = max(0.0, min(1.0, float(mean_norm)))
        fig.add_hline(
            y=level,
            line_color="black",
            line_width=3,
            row=row,
            col=col,
        )


def tree_hover_meta(payload):
    """Return the display metadata string for one RSA payload."""
    if not isinstance(payload, dict):
        return ""
    details = []
    try:
        alpha = float(payload.get("a"))
    except (TypeError, ValueError):
        alpha = None
    if alpha is not None and np.isfinite(alpha):
        details.append(f"α = {alpha:.3f}")
    try:
        rounds = float(payload.get("r"))
    except (TypeError, ValueError):
        rounds = None
    if rounds is not None and np.isfinite(rounds):
        details.append(f"rounds = {int(round(rounds))}")
    return " · ".join(details)


def tree_hover_with_meta(payload):
    """Ensure a payload carries its Python-generated metadata string."""
    if not isinstance(payload, dict):
        return payload
    if "meta" in payload:
        return payload
    result = dict(payload)
    result["meta"] = tree_hover_meta(payload)
    return result


def tree_hover_titles(titles, n, prefix):
    """Return exactly ``n`` titles, filling missing entries in Python."""
    result = [str(title) for title in (titles or [])][:n]
    if len(result) < n:
        base = str(prefix or "RSA")
        result.extend(
            f"{base} #{index + 1}"
            for index in range(len(result), n)
        )
    return result


def tree_hover_script(
    trees,
    actual_tree,
    trees_trace_name,
    actual_trace_name,
    trees_title_prefix,
    actual_title,
    front_trees=None,
    front_trace_name="Pareto front",
    front_title_prefix="Front RSA",
    actual_trees=None,
    trees_titles=None,
    trees_by_trace=None,
    trees_titles_by_trace=None,
):
    """Return JavaScript that draws tree payloads in a hover panel."""
    trees = [
        tree_hover_with_meta(payload)
        for payload in (trees or [])
    ]
    actual_tree = tree_hover_with_meta(actual_tree)
    actual_trees = [
        tree_hover_with_meta(payload)
        for payload in (actual_trees or [])
    ]
    front_trees = [
        tree_hover_with_meta(payload)
        for payload in (front_trees or [])
    ]
    trees_by_trace = {
        name: [
            tree_hover_with_meta(payload)
            for payload in payloads
        ]
        for name, payloads in (trees_by_trace or {}).items()
    }
    trees_titles = tree_hover_titles(
        trees_titles, len(trees), trees_title_prefix
    )
    trees_titles_by_trace = {
        name: tree_hover_titles(
            (trees_titles_by_trace or {}).get(name, []),
            len(payloads),
            name,
        )
        for name, payloads in trees_by_trace.items()
    }
    front_titles = tree_hover_titles(
        [], len(front_trees), front_title_prefix
    )

    tree_json = json.dumps(trees, separators=(",", ":"))
    actual_tree_json = "null" if actual_tree is None else json.dumps(
        actual_tree, separators=(",", ":")
    )
    actual_trees_json = json.dumps(
        actual_trees, separators=(",", ":")
    )
    front_trees_json = json.dumps(
        front_trees, separators=(",", ":")
    )
    trees_titles_json = json.dumps(
        trees_titles, separators=(",", ":")
    )
    trees_by_trace_json = json.dumps(
        trees_by_trace, separators=(",", ":")
    )
    trees_titles_by_trace_json = json.dumps(
        trees_titles_by_trace, separators=(",", ":")
    )
    front_titles_json = json.dumps(
        front_titles, separators=(",", ":")
    )
    trees_trace_json = json.dumps(trees_trace_name)
    actual_trace_json = json.dumps(actual_trace_name)
    front_trace_json = json.dumps(front_trace_name)
    actual_title_json = json.dumps(actual_title)

    script = r"""
(function () {
  // {plot_id} is replaced by Plotly with the id of the graph div.
  const gd = document.getElementById("{plot_id}");
  if (!gd) return;

  const trees = __TREES__;
  const actualTree = __ACTUAL_TREE__;
  const actualTrees = __ACTUAL_TREES__;
  const frontTrees = __FRONT_TREES__;
  const treesTraceName = __TREES_TRACE__;
  const actualTraceName = __ACTUAL_TRACE__;
  const frontTraceName = __FRONT_TRACE__;
  const actualTitle = __ACTUAL_TITLE__;
  const treeTitles = __TREE_TITLES__;
  const treesByTrace = __TREES_BY_TRACE__;
  const treeTitlesByTrace = __TREE_TITLES_BY_TRACE__;
  const frontTitles = __FRONT_TITLES__;

  // ------------------------------------------------------------------
  // Left-side tree panel, shown alongside Plotly's normal hover box.
  // The drawing mirrors visualisation.draw_tree_simple: brown branches,
  // green base, red tips, inverted y axis and equal aspect.
  // ------------------------------------------------------------------
  if (
    !trees.length &&
    !frontTrees.length &&
    !actualTree &&
    !actualTrees.length &&
    !Object.keys(treesByTrace).length
  ) return;

  const style = document.createElement("style");
  style.textContent = `
    #rsa-hover-tree {
      position: fixed;
      display: none;
      z-index: 10000;
      width: 180px;
      box-sizing: border-box;
      padding: 2px 2px 2px 2px;
      background: rgba(255, 255, 255, 0.98);
      border: 1px solid #777;
      border-radius: 6px;
      box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28);
      pointer-events: none;
      font-family: "Open Sans", verdana, arial, sans-serif;
    }
    #rsa-hover-tree-title {
      font-size: 13px;
      font-weight: 600;
      color: #222;
      line-height: 1.25;
      white-space: nowrap;
    }
    #rsa-hover-tree-meta {
      margin-top: 2px;
      font-size: 11px;
      color: #555;
      line-height: 1.25;
      white-space: nowrap;
    }
    #rsa-hover-tree-svg {
      display: block;
      width: 100%;
      height: 245px;
      margin-top: 1px;
    }
  `;
  document.head.appendChild(style);

  const panel = document.createElement("div");
  panel.id = "rsa-hover-tree";
  panel.innerHTML = `
    <div id="rsa-hover-tree-title"></div>
    <div id="rsa-hover-tree-meta"></div>
    <svg id="rsa-hover-tree-svg"
         preserveAspectRatio="xMidYMid meet"
         xmlns="http://www.w3.org/2000/svg"></svg>
  `;
  document.body.appendChild(panel);

  const title = panel.querySelector("#rsa-hover-tree-title");
  const meta = panel.querySelector("#rsa-hover-tree-meta");
  const svg = panel.querySelector("#rsa-hover-tree-svg");
  const svgNS = "http://www.w3.org/2000/svg";

  const baseSvgHeight = 245;
  const magnificationFactor = 3.0;
  let panelScale = 1;
  let basePanelWidth = 180;
  let lastPayload = null;
  let lastTitle = "";
  let lastHoverEvent = null;
  let leftButtonDown = false;

  function hideTreePanel() {
    panel.style.display = "none";
  }

  function applyPanelDimensions() {
    panel.style.width = `${basePanelWidth * panelScale}px`;
    svg.style.height = `${baseSvgHeight * panelScale}px`;
  }

  function sizePanelToTitle() {
    const range = document.createRange();
    range.selectNodeContents(title);
    const textWidth = Math.ceil(range.getBoundingClientRect().width);
    // The frame is title-width plus a small margin. Padding is intentionally
    // tiny, so most of the width is available to the tree drawing.
    basePanelWidth = Math.max(120, textWidth + 22);
    applyPanelDimensions();
  }

  function setPanelScale(scale) {
    if (panelScale === scale) return;
    panelScale = scale;
    applyPanelDimensions();
    if (panel.style.display !== "none" && lastPayload) {
      drawTree(lastPayload, lastTitle);
      positionTreePanel(lastHoverEvent);
    }
  }

  function drawTree(payload, titleText) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    if (!payload || !payload.p || !payload.p.length) return;

    title.textContent = titleText;
    sizePanelToTitle();

    const points = payload.p;
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    for (const point of points) {
      minX = Math.min(minX, point[0]);
      maxX = Math.max(maxX, point[0]);
      minY = Math.min(minY, point[1]);
      maxY = Math.max(maxY, point[1]);
    }

    const xSpan = Math.max(maxX - minX, 1e-6);
    const ySpan = Math.max(maxY - minY, 1e-6);
    // Small padding on each axis: the tree should fill the frame, while
    // keeping the same equal-aspect projection as draw_tree_simple().
    const padX = xSpan * 0.02;
    const padY = ySpan * 0.02;
    const viewWidth = xSpan + 2 * padX;
    const viewHeight = ySpan + 2 * padY;
    svg.setAttribute(
      "viewBox",
      `${minX - padX} ${minY - padY} ${viewWidth} ${viewHeight}`
    );

    const edges = payload.e || [];
    const degree = new Array(points.length).fill(0);

    for (const edge of edges) {
      const a = edge[0], b = edge[1];
      if (!points[a] || !points[b]) continue;
      degree[a] += 1;
      degree[b] += 1;
      const line = document.createElementNS(svgNS, "line");
      line.setAttribute("x1", points[a][0]);
      line.setAttribute("y1", points[a][1]);
      line.setAttribute("x2", points[b][0]);
      line.setAttribute("y2", points[b][1]);
      line.setAttribute("stroke", "#3D2B1F");
      line.setAttribute("stroke-width", "1.2");
      line.setAttribute("stroke-opacity", "0.7");
      line.setAttribute("vector-effect", "non-scaling-stroke");
      svg.appendChild(line);
    }

    const bounds = svg.getBoundingClientRect();
    const scaleX = bounds.width ? bounds.width / viewWidth : 1;
    const scaleY = bounds.height ? bounds.height / viewHeight : 1;
    const uniformScale = Math.min(scaleX, scaleY) || 1;
    const pixelScale = 1 / uniformScale;
    const baseIndex = payload.b === undefined ? 0 : payload.b;

    // Tips: degree-one nodes other than the base.
    for (let i = 0; i < points.length; i += 1) {
      if (i === baseIndex || degree[i] !== 1) continue;
      const tip = document.createElementNS(svgNS, "circle");
      tip.setAttribute("cx", points[i][0]);
      tip.setAttribute("cy", points[i][1]);
      tip.setAttribute("r", 2.3 * pixelScale);
      tip.setAttribute("fill", "#FF0000");
      tip.setAttribute("stroke", "black");
      tip.setAttribute("stroke-width", "0.4");
      tip.setAttribute("vector-effect", "non-scaling-stroke");
      svg.appendChild(tip);
    }

    const base = document.createElementNS(svgNS, "circle");
    base.setAttribute("cx", points[baseIndex][0]);
    base.setAttribute("cy", points[baseIndex][1]);
    base.setAttribute("r", 4.5 * pixelScale);
    base.setAttribute("fill", "#2E8B57");
    base.setAttribute("stroke", "black");
    base.setAttribute("stroke-width", "0.5");
    base.setAttribute("vector-effect", "non-scaling-stroke");
    svg.appendChild(base);

    meta.textContent = payload.meta || "";
  }

  function positionTreePanel(event) {
    const source = event && event.event ? event.event : null;
    const width = panel.offsetWidth;
    const height = panel.offsetHeight;
    const gap = 20;
    const margin = 10;

    if (!source || typeof source.clientX !== "number") {
      panel.style.left = `${margin}px`;
      panel.style.top = "70px";
      return;
    }

    let left = source.clientX - width - gap;
    if (left < margin) {
      left = Math.min(
        source.clientX + gap,
        window.innerWidth - width - margin
      );
    }
    left = Math.max(margin, left);

    let top = source.clientY - height / 2;
    top = Math.max(
      margin,
      Math.min(top, window.innerHeight - height - margin)
    );

    panel.style.left = `${left}px`;
    panel.style.top = `${top}px`;
  }

  // Holding the left mouse button magnifies the RSA panel by 3x in both
  // dimensions (9x area). Releasing it restores the original size.
  // Capture the event so Plotly does not start a zoom/selection drag while
  // the tree panel is being magnified.
  window.addEventListener("mousedown", function (event) {
    if (event.button !== 0) return;
    leftButtonDown = true;
    if (panel.style.display === "block") {
      event.preventDefault();
      event.stopPropagation();
      setPanelScale(magnificationFactor);
    }
  }, true);

  window.addEventListener("mouseup", function (event) {
    if (event.button !== 0) return;
    leftButtonDown = false;
    setPanelScale(1);
  });

  window.addEventListener("blur", function () {
    leftButtonDown = false;
    setPanelScale(1);
  });

  gd.on("plotly_hover", function (event) {
    const point = event.points && event.points[0];
    if (!point || !point.data) {
      hideTreePanel();
      return;
    }

    let payload = null;
    let titleText = "";
    const hoveredTraceName = point.data.name;
    const traceTrees = treesByTrace[hoveredTraceName];
    if (traceTrees) {
      const index = point.pointNumber;
      payload = traceTrees[index];
      const titles = treeTitlesByTrace[hoveredTraceName] || [];
      titleText = titles[index] || "";
    } else if (hoveredTraceName === treesTraceName) {
      const index = point.pointNumber;
      payload = trees[index];
      titleText = treeTitles[index] || "";
    } else if (hoveredTraceName === frontTraceName) {
      const index = point.pointNumber;
      payload = frontTrees[index];
      titleText = frontTitles[index] || "";
    } else if (hoveredTraceName === actualTraceName) {
      if (actualTrees.length) {
        const index = point.pointNumber;
        payload = actualTrees[index];
        titleText = actualTitle;
      } else {
        payload = actualTree;
        titleText = actualTitle;
      }
    }

    if (!payload) {
      hideTreePanel();
      return;
    }
    lastPayload = payload;
    lastTitle = titleText;
    lastHoverEvent = event;
    panelScale = leftButtonDown ? magnificationFactor : 1;
    panel.style.display = "block";
    drawTree(payload, titleText);
    positionTreePanel(event);
  });

  gd.on("plotly_unhover", hideTreePanel);

  // Keep tree payloads aligned with Plotly point indices when a plot removes
  // a point. The radial alpha/epsilon figure uses this on right-click.
  gd.__rsaHoverRemovePoint = function (traceName, index) {
    let collection = null;
    if (traceName === treesTraceName) {
      collection = trees;
    } else if (traceName === frontTraceName) {
      collection = frontTrees;
    } else if (traceName === actualTraceName && actualTrees.length) {
      collection = actualTrees;
    }
    if (!collection || index < 0 || index >= collection.length) {
      return false;
    }
    collection.splice(index, 1);
    hideTreePanel();
    return true;
  };
})();
"""
    return (
        script.replace("__TREES__", tree_json)
        .replace("__ACTUAL_TREE__", actual_tree_json)
        .replace("__ACTUAL_TREES__", actual_trees_json)
        .replace("__FRONT_TREES__", front_trees_json)
        .replace("__TREES_TRACE__", trees_trace_json)
        .replace("__ACTUAL_TRACE__", actual_trace_json)
        .replace("__FRONT_TRACE__", front_trace_json)
        .replace("__ACTUAL_TITLE__", actual_title_json)
        .replace("__TREE_TITLES__", trees_titles_json)
        .replace("__TREES_BY_TRACE__", trees_by_trace_json)
        .replace(
            "__TREE_TITLES_BY_TRACE__",
            trees_titles_by_trace_json,
        )
        .replace("__FRONT_TITLES__", front_titles_json)
    )


def sampling_post_script(trees, actual_tree):
    """Return the JavaScript for the RSA hover panel."""
    return tree_hover_script(
        trees,
        actual_tree,
        trees_trace_name="Samples",
        actual_trace_name="Actual (straightened)",
        trees_title_prefix="Sampled RSA",
        actual_title="Actual (straightened) RSA",
    )


def save_sampling_html(result, dest, scale_factor=1.0, region_factor=1.0,
                       unit=""):
    """Save an interactive Plotly HTML version of the region-sampling plot.

    Costs are displayed as ``L / L_mst`` and ``(D/N) / D_sat``.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    front = result["front"]
    actual = result["actual"]
    radius_w, radius_t = result["radius"]
    all_points = result["all_points"]
    max_rounds = result["max_rounds"]
    trees = result.get("trees") or []
    if len(trees) != len(all_points):
        trees = []
    actual_tree = result.get("actual_tree")
    colorscale = optimization_colorscale()

    l_mst = result.get("l_mst")
    d_sat = result.get("d_sat")
    if (
        l_mst is None
        or d_sat is None
        or not np.isfinite(l_mst)
        or l_mst <= 0
        or not np.isfinite(d_sat)
        or d_sat <= 0
    ):
        raise ValueError(
            "sampling result must contain finite L_mst and D_sat references"
        )

    front_points = sorted(front.values(), key=lambda p: p[0])
    front_x = [p[0] / l_mst for p in front_points]
    front_y = [p[1] / d_sat for p in front_points]

    theta = np.linspace(0, 2 * np.pi, 200)
    ellipse_x = (actual[0] + radius_w * np.cos(theta)) / l_mst
    ellipse_y = (actual[1] + radius_t * np.sin(theta)) / d_sat
    actual_x = actual[0] / l_mst
    actual_y = actual[1] / d_sat

    x_label = "L / L_mst"
    y_label = "(D/N) / D_sat"

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.88, 0.12],
        horizontal_spacing=0.02,
    )
    fig.add_trace(go.Scatter(
        x=front_x, y=front_y, mode="lines", name="Pareto front",
        line=dict(color="black", width=2), hoverinfo="skip",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ellipse_x, y=ellipse_y, mode="lines", name="Target region",
        line=dict(color="red", width=2, dash="dash"), hoverinfo="skip",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[actual_x], y=[actual_y], mode="markers",
        name="Actual (straightened)",
        marker=dict(
            symbol="star", size=18, color="black",
            line=dict(color="white", width=1),
        ),
        hovertemplate=(
            "Actual (straightened)<br>"
            f"L / L_mst: {actual_x:.4f}<br>"
            f"(D/N) / D_sat: {actual_y:.4f}<extra></extra>"
        ),
    ), row=1, col=1)

    if all_points:
        xs = [p[0] / l_mst for p in all_points]
        ys = [p[1] / d_sat for p in all_points]
        rounds = [p[2] for p in all_points]
        alphas = [p[3] for p in all_points]
        inside = [p[4] for p in all_points]
        norm_rounds = [r / max(max_rounds, 1) for r in rounds]
        hover = [
            f"L / L_mst: {x:.4f}<br>(D/N) / D_sat: {y:.4f}<br>"
            f"Optimization rounds: {r}<br>Alpha: {a:.3f}<br>Inside: {i}"
            for x, y, r, a, i in zip(xs, ys, rounds, alphas, inside)
        ]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name="Samples",
            marker=dict(
                size=[6 + 14 * a for a in alphas],
                color=norm_rounds,
                colorscale=colorscale,
                cmin=0,
                cmax=1,
                showscale=False,
                opacity=0.7,
                line=dict(width=0),
            ),
            text=hover,
            hoverinfo="text",
        ), row=1, col=1)

    # Native Plotly absorption strip: the same colorscale as the samples,
    # with a dark stripe at the mean optimization level.
    mean_norm = result.get("mean_rounds_normalized")
    add_absorption_strip(fig, mean_norm, colorscale)

    if result["n_inside"] > 0:
        stats_text = (
            f"Mean opt. level: {result['mean_rounds_normalized']:.3f} "
            f"(CI: [{result['ci_low_normalized']:.3f}, "
            f"{result['ci_high_normalized']:.3f}])<br>"
            f"Mean α: {result['mean_alpha']:.3f} "
            f"(CI: [{result['alpha_ci_low']:.3f}, "
            f"{result['alpha_ci_high']:.3f}])<br>"
            f"n inside: {result['n_inside']} "
            f"(n_eff: {result['n_eff']:.1f})"
        )
    else:
        stats_text = "No points inside region"

    fig.add_annotation(
        x=0.86, y=0.02, xref="paper", yref="paper",
        xanchor="right", yanchor="bottom",
        text=stats_text, showarrow=False, align="right",
        bgcolor="rgba(255,255,255,0.9)", bordercolor="gray", borderwidth=1,
        font=dict(size=11),
    )
    fig.add_annotation(
        x=0.01, y=0.99, xref="paper", yref="paper",
        text="Point size: α value<br>(small = low α, large = high α)",
        showarrow=False, align="left",
        bgcolor="rgba(255,255,255,0.8)", borderpad=4,
        font=dict(size=10),
    )

    fig.update_layout(
        title=f"Sampling for rounds estimation (radius={region_factor})",
        template="plotly_white",
        hovermode="closest",
        dragmode="zoom",
        legend=dict(
            x=0.01, y=0.88, bgcolor="rgba(255,255,255,0.8)"
        ),
        margin=dict(l=70, r=105, t=60, b=60),
        autosize=True,
    )
    fig.update_xaxes(
        title_text=x_label,
        showgrid=True,
        zeroline=False,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text=y_label,
        showgrid=True,
        zeroline=False,
        scaleanchor="x",
        scaleratio=1,
        row=1,
        col=1,
    )
    fig.update_xaxes(visible=False, row=1, col=2)
    fig.update_yaxes(
        title_text="Optimization level<br>(0 = fully random)",
        range=[0, 1],
        tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        tickformat=".2f",
        side="right",
        showgrid=False,
        zeroline=False,
        row=1,
        col=2,
    )

    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    post_script = "\n".join(
        [
            sampling_post_script(trees, actual_tree),
            axis_scale_toggle_script(
                "ariadne-sampling-plot", create_button=True
            ),
        ]
    )
    fig.write_html(
        str(destination),
        include_plotlyjs="directory",
        full_html=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
        post_script=post_script,
        div_id="ariadne-sampling-plot",
    )


def cluster_palette(n: int) -> list[str]:
    import plotly.colors as plotly_colors

    colors = list(plotly_colors.qualitative.Dark24)
    if n <= len(colors):
        return colors[:n]
    extra = list(plotly_colors.qualitative.Light24)
    return (colors + extra)[:n]


def group_color_map(
    groups: Sequence[Any],
    group_colors: Mapping[str, str] | None = None,
) -> dict[str, str]:
    group_values = group_order(groups)
    colors = dict(group_colors or {})
    palette = cluster_palette(len(group_values))
    for index, group in enumerate(group_values):
        colors.setdefault(group, palette[index % len(palette)])
    return colors


def hex_to_rgba(color: str, alpha: float) -> str:
    value = color.lstrip("#")
    red = int(value[0:2], 16)
    green = int(value[2:4], 16)
    blue = int(value[4:6], 16)
    return f"rgba({red},{green},{blue},{alpha})"


def format_p(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return "< 0.001"
    return f"{value:.3f}"


def sig_badge(significant: bool) -> str:
    if significant:
        return '<span class="badge sig">significant</span>'
    return '<span class="badge ns">not significant</span>'


def difference_badge(label: str) -> str:
    if label == "not different":
        return '<span class="badge ns">not different</span>'
    return f'<span class="badge sig">{html.escape(label)}</span>'


# ---------------------------------------------------------------------------
# Clustering: Ward + silhouette + Voronoi-like view
# ---------------------------------------------------------------------------


def cluster_grid(
    points: np.ndarray,
    resolution: int = 280,
) -> tuple[np.ndarray, np.ndarray]:
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    pad_x = max((x_max - x_min) * 0.08, 0.02)
    pad_y = max((y_max - y_min) * 0.08, 0.005)
    grid_x = np.linspace(x_min - pad_x, x_max + pad_x, resolution)
    grid_y = np.linspace(y_min - pad_y, y_max + pad_y, resolution)
    return grid_x, grid_y


def nearest_label_grid(
    points: np.ndarray,
    labels: Sequence[int],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> np.ndarray:
    """Assign each grid point the label of its nearest plotted RSA.

    A nearest-centroid boundary can cross a point that Ward assigned to the
    other cluster.  A nearest-labeled-point Voronoi guide cannot: every
    plotted RSA is its own nearest neighbour and therefore lies in its own
    region.  The guide is still not an exact Ward decision boundary.
    """
    from scipy.spatial.distance import cdist

    points = np.asarray(points, dtype=float)
    labels_array = np.asarray(labels, dtype=int)
    if len(points) != len(labels_array):
        raise ValueError("points and labels have different lengths")
    mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)
    grid_points = np.column_stack([mesh_x.ravel(), mesh_y.ravel()])
    nearest = cdist(
        grid_points, points, metric="euclidean"
    ).argmin(axis=1)
    return labels_array[nearest].reshape(mesh_x.shape)


def clustering_figure(
    result: Any,
    *,
    sample_labels: Sequence[Any] | None = None,
    group_labels: Sequence[Any] | None = None,
    alpha_labels: Sequence[Any] | None = None,
    x_label: str = "x",
    y_label: str = "y",
    title: str = "Ward clusters",
    subtitle: str = "",
    colors: Sequence[str] | None = None,
    infimum_front: Any | None = None,
    front_alphas: Sequence[Any] | None = None,
) -> go.Figure:
    """Plot clusters with nearest-labeled-point Voronoi guides."""
    import plotly.graph_objects as go

    points = result.points
    labels = result.labels
    n = len(points)
    if n == 0:
        raise ValueError("cannot plot an empty clustering")
    if sample_labels is None:
        sample_labels = [f"s{i}" for i in range(n)]
    if group_labels is None:
        group_labels = [""] * n
    if len(sample_labels) != n or len(group_labels) != n:
        raise ValueError("label lengths do not match the points")
    alpha_text = alpha_label_list(alpha_labels, n)

    palette = list(colors) if colors is not None else cluster_palette(
        max(result.n_clusters, 1)
    )
    if len(palette) < result.n_clusters:
        palette = (palette * result.n_clusters)[: result.n_clusters]

    figure = go.Figure()

    # Voronoi-like guide: assign every grid point to the label of its
    # nearest plotted RSA.  This keeps every point inside its own region,
    # unlike a nearest-centroid boundary, which can cross a Ward point.
    if result.n_clusters > 1 and len(result.centroids) > 1:
        grid_x, grid_y = cluster_grid(points)
        nearest = nearest_label_grid(points, labels, grid_x, grid_y)
        level_end = max(0.5, float(result.n_clusters - 1.5))
        figure.add_trace(
            go.Contour(
                x=grid_x,
                y=grid_y,
                z=nearest,
                contours=dict(
                    start=0.5,
                    end=level_end,
                    size=1,
                    coloring="none",
                    showlines=True,
                ),
                line=dict(
                    color="rgba(55,55,55,0.58)",
                    width=1.2,
                ),
                showscale=False,
                hoverinfo="skip",
                name="Voronoi-like guide",
                showlegend=False,
            )
        )

    # One trace for all RSA points keeps the point order fixed when k
    # changes.  The tree-hover payload list therefore stays valid.
    point_colors = [
        palette[int(label) % len(palette)] for label in labels
    ]
    customdata = [
        [
            str(sample_labels[index]),
            str(group_labels[index]),
            float(points[index, 0]),
            float(points[index, 1]),
            int(labels[index]) + 1,
            alpha_text[index],
        ]
        for index in range(n)
    ]
    figure.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="markers",
            name="RSA points",
            showlegend=False,
            marker=dict(
                color=point_colors,
                symbol="circle",
                size=9,
                opacity=0.92,
                line=dict(color="#333333", width=0.6),
            ),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "cluster: %{customdata[4]}<br>"
                "group: %{customdata[1]}<br>"
                "α: %{customdata[5]}<br>"
                + x_label
                + ": %{customdata[2]:.4f}<br>"
                + y_label
                + ": %{customdata[3]:.4f}<extra></extra>"
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=result.centroids[:, 0],
            y=result.centroids[:, 1],
            mode="markers",
            name="Centroids",
            marker=dict(
                symbol="x",
                size=12,
                color="#111111",
                line=dict(color="#111111", width=1.0),
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    for cluster in range(result.n_clusters):
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=f"Cluster {cluster + 1}",
                marker=dict(
                    color=palette[cluster % len(palette)],
                    symbol="circle",
                    size=9,
                ),
                showlegend=True,
                hoverinfo="skip",
            )
        )

    for trace_spec in _front_line_trace_specs(
        infimum_front=infimum_front,
        alphas=front_alphas,
    ):
        figure.add_trace(trace_spec)

    figure.update_layout(
        template="plotly_white",
        title=dict(
            text=title
            + (
                "<br><sup>" + subtitle + "</sup>"
                if subtitle
                else ""
            ),
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(title=x_label, zeroline=False),
        yaxis=dict(
            title=y_label,
            zeroline=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        hovermode="closest",
        dragmode="zoom",
        legend=dict(
            title="cluster",
            font=dict(size=10),
            orientation="h",
            x=0,
            y=1.02,
            xanchor="left",
            yanchor="bottom",
        ),
        margin=dict(l=65, r=35, t=135, b=65),
        height=700,
        autosize=True,
    )
    return figure


def checked_tree_payloads(
    tree_payloads: Sequence[Any] | None,
    n: int,
) -> list[Any]:
    if tree_payloads is None:
        raise ValueError(
            "RSA tree payloads are required.  Never write an RSA hover "
            "plot without a tree payload for every point."
        )
    payloads = list(tree_payloads)
    if len(payloads) != n:
        raise ValueError(
            "tree_payloads length must match the plotted points"
        )
    missing = [index for index, payload in enumerate(payloads) if not payload]
    if missing:
        raise ValueError(
            "missing RSA payloads for point indices: "
            + ", ".join(str(index) for index in missing[:10])
        )
    return payloads


def checked_tree_titles(
    tree_titles: Sequence[Any] | None,
    sample_labels: Sequence[Any] | None,
    n: int,
) -> list[str]:
    if tree_titles is not None:
        titles = [str(value) for value in tree_titles]
    elif sample_labels is not None:
        titles = [str(value) for value in sample_labels]
    else:
        titles = [f"sample {index}" for index in range(n)]
    if len(titles) != n:
        raise ValueError("tree_titles length must match the plotted points")
    return titles


def append_tree_hover_script(
    plot_html: str,
    trees_by_trace: Mapping[str, list[Any]],
    titles_by_trace: Mapping[str, list[str]],
    div_id: str,
) -> str:
    script = tree_hover_script(
        [],
        None,
        trees_trace_name="",
        actual_trace_name="",
        trees_title_prefix="",
        actual_title="",
        trees_by_trace=dict(trees_by_trace),
        trees_titles_by_trace=dict(titles_by_trace),
    ).replace("{plot_id}", div_id)
    return plot_html + "\n<script>\n" + script + "\n</script>"


def cluster_tree_maps(
    result: Any,
    payloads: Sequence[Any],
    titles: Sequence[str],
) -> tuple[dict[str, list[Any]], dict[str, list[str]]]:
    trees: dict[str, list[Any]] = {}
    title_map: dict[str, list[str]] = {}
    for cluster in range(result.n_clusters):
        indices = np.where(result.labels == cluster)[0]
        name = f"Cluster {cluster + 1}"
        trees[name] = [payloads[index] for index in indices]
        title_map[name] = [titles[index] for index in indices]
    return trees, title_map


def group_tree_maps(
    groups: Sequence[Any],
    payloads: Sequence[Any],
    titles: Sequence[str],
) -> tuple[dict[str, list[Any]], dict[str, list[str]]]:
    groups_array = np.asarray([str(group) for group in groups])
    trees: dict[str, list[Any]] = {}
    title_map: dict[str, list[str]] = {}
    for group in group_order(groups_array):
        indices = np.where(groups_array == group)[0]
        trees[group] = [payloads[index] for index in indices]
        title_map[group] = [titles[index] for index in indices]
    return trees, title_map


def cluster_panel(result: Any) -> str:
    counts = np.bincount(result.labels, minlength=result.n_clusters)
    total = int(counts.sum())
    palette = cluster_palette(max(result.n_clusters, 1))
    rows = []
    for cluster, count in enumerate(counts):
        share = 100.0 * count / total if total else 0.0
        color = palette[cluster % len(palette)]
        rows.append(
            f'<tr data-cluster="{cluster}">'
            f'<td><span style="color:{color};font-weight:600">'
            f"Cluster {cluster + 1}</span></td>"
            f"<td>{int(count)}</td>"
            f"<td>{share:.1f}%</td>"
            "</tr>"
        )

    silhouette_text = (
        f"{result.silhouette:.3f}"
        if result.silhouette is not None
        and np.isfinite(result.silhouette)
        else "NA"
    )
    score_rows = []
    for k, score in sorted(result.silhouette_scores.items()):
        selected = " selected" if k == result.n_clusters else ""
        score_text = (
            f"{score:.3f}" if np.isfinite(score) else "NA"
        )
        score_rows.append(
            f'<tr class="k-row{selected}" data-k="{k}">'
            f"<td>{k}</td><td>{score_text}</td></tr>"
        )

    return (
        '<div class="panel-section">'
        "<h2>Cluster result</h2>"
        f'<p><strong id="selected-k">k = {result.n_clusters}</strong><br>'
        f'silhouette = <strong id="selected-silhouette">'
        f"{silhouette_text}</strong></p>"
        "<table><thead><tr><th>cluster</th><th>n</th><th>share</th>"
        '</tr></thead><tbody id="cluster-summary-body">'
        + "".join(rows)
        + "</tbody></table>"
        "</div>"
        '<div class="panel-section">'
        "<h2>k selection</h2>"
        "<table><thead><tr><th>k</th><th>silhouette</th></tr></thead>"
        '<tbody id="k-selection-body">'
        + "".join(score_rows)
        + "</tbody></table>"
        "<p class=\"note\">Click a k row to update the plot. "
        "Click a cluster name or its legend entry to toggle it on or off; "
        "double-click to isolate it. Selected k is the maximum finite "
        "silhouette. "
        "The frontiers are nearest-labeled-RSA Voronoi guides. Ward clusters "
        "do not define exact nearest-centroid regions, so use the lines as a "
        "visual guide, not an exact hierarchical boundary.</p>"
        "</div>"
    )


def cluster_k_script(
    result: Any,
    *,
    sample_labels: Sequence[Any],
    group_labels: Sequence[Any],
    alpha_labels: Sequence[Any] | None = None,
    x_label: str,
    y_label: str,
    div_id: str,
    infimum_front: Any | None = None,
    front_alphas: Sequence[Any] | None = None,
) -> str:
    max_k = max(result.solutions) if result.solutions else result.n_clusters
    palette = cluster_palette(max_k)
    if len(palette) < max_k:
        palette = (palette * max_k)[:max_k]

    points = np.asarray(result.points, dtype=float)
    points_list = points.tolist()
    n_points = len(points_list)
    alpha_text = alpha_label_list(alpha_labels, n_points)
    point_x = [point[0] for point in points_list]
    point_y = [point[1] for point in points_list]
    grid_x, grid_y = cluster_grid(points)
    grid_x_list = grid_x.tolist()
    grid_y_list = grid_y.tolist()
    hovertemplate = (
        "<b>%{customdata[0]}</b><br>"
        "cluster: %{customdata[4]}<br>"
        "group: %{customdata[1]}<br>"
        "α: %{customdata[5]}<br>"
        + x_label
        + ": %{customdata[2]:.4f}<br>"
        + y_label
        + ": %{customdata[3]:.4f}<extra></extra>"
    )

    trace_data: dict[str, Any] = {}
    panel_data: dict[str, Any] = {}
    visibility_data: dict[str, Any] = {}
    front_specs = _front_line_trace_specs(
        infimum_front=infimum_front,
        alphas=front_alphas,
    )
    # Precompute everything that depends on k. Switching k in the browser is
    # then just Plotly.react() plus a couple of DOM assignments.
    for k, solution in sorted(result.solutions.items()):
        labels = np.asarray(solution["labels"], dtype=int).tolist()
        nearest = nearest_label_grid(
            points, labels, grid_x, grid_y
        )
        centroids = np.asarray(
            solution["centroids"], dtype=float
        ).tolist()
        counts = np.asarray(solution["counts"], dtype=int).tolist()
        silhouette = solution.get("silhouette")
        if silhouette is None or not np.isfinite(silhouette):
            silhouette = None
        else:
            silhouette = float(silhouette)

        point_colors = [
            palette[label % len(palette)] for label in labels
        ]
        customdata = [
            [
                sample_labels[index],
                group_labels[index],
                point_x[index],
                point_y[index],
                labels[index] + 1,
                alpha_text[index],
            ]
            for index in range(n_points)
        ]
        point_trace = {
            "x": point_x,
            "y": point_y,
            "mode": "markers",
            "name": "RSA points",
            "showlegend": False,
            "marker": {
                "color": point_colors,
                "symbol": "circle",
                "size": 9,
                "opacity": 0.92,
                "line": {"color": "#333333", "width": 0.6},
            },
            "customdata": customdata,
            "hovertemplate": hovertemplate,
        }
        contour_trace = {
            "type": "contour",
            "x": grid_x_list,
            "y": grid_y_list,
            "z": nearest.tolist(),
            "contours": {
                "start": 0.5,
                "end": max(0.5, k - 1.5),
                "size": 1,
                "coloring": "none",
                "showlines": True,
            },
            "line": {
                "color": "rgba(55,55,55,0.58)",
                "width": 1.2,
            },
            "showscale": False,
            "hoverinfo": "skip",
            "name": "Voronoi-like guide",
            "showlegend": False,
        }
        centroid_trace = {
            "x": [point[0] for point in centroids],
            "y": [point[1] for point in centroids],
            "mode": "markers",
            "name": "Centroids",
            "marker": {
                "symbol": "x",
                "size": 12,
                "color": "#111111",
                "line": {"color": "#111111", "width": 1.0},
            },
            "hoverinfo": "skip",
            "showlegend": False,
        }
        legend_traces = [
            {
                "x": [None],
                "y": [None],
                "mode": "markers",
                "name": f"Cluster {cluster + 1}",
                "marker": {
                    "color": palette[cluster % len(palette)],
                    "symbol": "circle",
                    "size": 9,
                },
                "showlegend": True,
                "hoverinfo": "skip",
            }
            for cluster in range(k)
        ]
        trace_data[str(k)] = [
            contour_trace,
            point_trace,
            centroid_trace,
            *legend_traces,
            *front_specs,
        ]

        total = sum(counts)
        summary_rows = []
        for cluster, count in enumerate(counts):
            share = (
                f"{100 * count / total:.1f}"
                if total
                else "0.0"
            )
            color = palette[cluster % len(palette)]
            summary_rows.append(
                f'<tr data-cluster="{cluster}"><td>'
                f'<span style="color:{color};font-weight:600">'
                f"Cluster {cluster + 1}</span></td>"
                f"<td>{count}</td><td>{share}%</td></tr>"
            )
        panel_data[str(k)] = {
            "k_text": f"k = {k}",
            "silhouette_text": (
                "NA" if silhouette is None else f"{silhouette:.3f}"
            ),
            "summary_html": "".join(summary_rows),
        }
        visibility_data[str(k)] = {
            "labels": labels,
            "counts": counts,
        }

    template = r"""
<script>
(function () {
  const gd = document.getElementById("__DIV__");
  if (!gd || !window.Plotly) return;

  const traceData = __TRACE_DATA__;
  const panelData = __PANEL_DATA__;
  const visibilityData = __VISIBILITY_DATA__;
  const config = {responsive: true, displaylogo: false, scrollZoom: true};
  let currentK = __SELECTED_K__;
  let isolatedCluster = null;
  const hiddenClusters = new Set();
  const clickTimers = new Map();

  function updatePanel(k) {
    const panel = panelData[String(k)];
    if (!panel) return;
    document.getElementById("selected-k").textContent = panel.k_text;
    document.getElementById("selected-silhouette").textContent =
      panel.silhouette_text;
    document.getElementById("cluster-summary-body").innerHTML =
      panel.summary_html;
    document.querySelectorAll(".k-row").forEach((row) => {
      row.classList.toggle(
        "selected", Number(row.dataset.k) === Number(k)
      );
    });
  }

  function clusterIsVisible(cluster) {
    if (isolatedCluster !== null) return cluster === isolatedCluster;
    return !hiddenClusters.has(cluster);
  }

  function applyVisibility() {
    const visibility = visibilityData[String(currentK)];
    if (!visibility) return;
    const pointIndex = gd.data.findIndex(
      (trace) => trace.name === "RSA points"
    );
    const centroidIndex = gd.data.findIndex(
      (trace) => trace.name === "Centroids"
    );
    if (pointIndex >= 0) {
      const opacity = visibility.labels.map(
        (cluster) => clusterIsVisible(cluster) ? 0.92 : 0.0
      );
      Plotly.restyle(
        gd, {"marker.opacity": [opacity]}, [pointIndex]
      );
    }
    if (centroidIndex >= 0) {
      const opacity = visibility.counts.map(
        (_, cluster) => clusterIsVisible(cluster) ? 0.92 : 0.0
      );
      Plotly.restyle(
        gd, {"marker.opacity": [opacity]}, [centroidIndex]
      );
    }
  }

  function singleToggle(cluster) {
    if (isolatedCluster !== null) {
      isolatedCluster = null;
      hiddenClusters.clear();
    }
    if (hiddenClusters.has(cluster)) {
      hiddenClusters.delete(cluster);
    } else {
      hiddenClusters.add(cluster);
    }
    applyVisibility();
  }

  function isolateCluster(cluster) {
    if (isolatedCluster === cluster) {
      isolatedCluster = null;
      hiddenClusters.clear();
    } else {
      isolatedCluster = cluster;
      hiddenClusters.clear();
    }
    applyVisibility();
  }

  function scheduleSingle(cluster) {
    const pending = clickTimers.get(cluster);
    if (pending) clearTimeout(pending);
    const timer = window.setTimeout(() => {
      clickTimers.delete(cluster);
      singleToggle(cluster);
    }, 240);
    clickTimers.set(cluster, timer);
  }

  function handleClusterClick(cluster, event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    event.stopPropagation();
    if (event.detail > 1) {
      const pending = clickTimers.get(cluster);
      if (pending) {
        clearTimeout(pending);
        clickTimers.delete(cluster);
      }
      return;
    }
    scheduleSingle(cluster);
  }

  function handleClusterDouble(cluster, event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    event.stopPropagation();
    const pending = clickTimers.get(cluster);
    if (pending) {
      clearTimeout(pending);
      clickTimers.delete(cluster);
    }
    isolateCluster(cluster);
  }

  function bindLegendEntries() {
    document.querySelectorAll(".legend .traces").forEach((entry) => {
      if (entry.dataset.rsaClusterBound === "1") return;
      const text = (entry.textContent || "").trim();
      if (!text.startsWith("Cluster ")) return;
      entry.dataset.rsaClusterBound = "1";
      entry.style.cursor = "pointer";
      const cluster = parseInt(
        text.slice("Cluster ".length), 10
      ) - 1;
      entry.addEventListener(
        "click",
        (event) => handleClusterClick(cluster, event),
        true
      );
      entry.addEventListener(
        "dblclick",
        (event) => handleClusterDouble(cluster, event),
        true
      );
    });
  }

  function selectK(k) {
    currentK = Number(k);
    isolatedCluster = null;
    hiddenClusters.clear();
    for (const timer of clickTimers.values()) clearTimeout(timer);
    clickTimers.clear();
    Plotly.react(gd, traceData[String(k)], gd.layout, config).then(() => {
      updatePanel(k);
      bindLegendEntries();
    });
  }

  document.querySelectorAll(".k-row").forEach((row) => {
    row.addEventListener("click", () => selectK(Number(row.dataset.k)));
  });

  const summaryBody = document.getElementById("cluster-summary-body");
  if (summaryBody) {
    summaryBody.addEventListener("click", function (event) {
      const row = event.target.closest
        ? event.target.closest("tr[data-cluster]")
        : null;
      if (!row) return;
      handleClusterClick(Number(row.dataset.cluster), event);
    });
    summaryBody.addEventListener("dblclick", function (event) {
      const row = event.target.closest
        ? event.target.closest("tr[data-cluster]")
        : null;
      if (!row) return;
      handleClusterDouble(Number(row.dataset.cluster), event);
    });
  }

  bindLegendEntries();
})();
</script>
"""
    return (
        template.replace("__DIV__", div_id)
        .replace(
            "__TRACE_DATA__",
            json.dumps(trace_data, separators=(",", ":")),
        )
        .replace(
            "__PANEL_DATA__",
            json.dumps(panel_data, separators=(",", ":")),
        )
        .replace(
            "__VISIBILITY_DATA__",
            json.dumps(visibility_data, separators=(",", ":")),
        )
        .replace("__SELECTED_K__", json.dumps(int(result.n_clusters)))
    )


def objective_space_figure(
    points: Any,
    groups: Sequence[Any],
    *,
    ids: Sequence[Any] | None = None,
    sample_labels: Sequence[Any] | None = None,
    x_label: str = "L / L_mst",
    y_label: str = "(D/N) / D_sat",
    title: str = "Common objective space",
    subtitle: str = "",
    group_colors: Mapping[str, str] | None = None,
    infimum_front: Any | None = None,
    common_fronts: Mapping[Any, Any] | None = None,
    front_alphas: Sequence[Any] | None = None,
) -> go.Figure:
    """Plot points directly in the excess-over-best objective space.

    No PCA or PCoA is applied to the plotted coordinates.  The x/y
    coordinates are the normalized objective values themselves; Euclidean
    distances between these points are used directly by PERMANOVA, while
    PERMDISP uses scikit-bio's internal PCoA ordination.
    """
    import plotly.graph_objects as go
    from scipy.spatial import ConvexHull

    points = as_points(points)
    if points.shape[1] != 2:
        raise ValueError(
            "the objective-space plot needs exactly two columns: "
            "L/L_mst and (D/N)/D_sat; no PCA is applied to the plot"
        )
    groups_array = np.asarray([str(group) for group in groups])
    n = len(groups_array)
    if len(points) != n:
        raise ValueError("points and groups have different lengths")
    if ids is None:
        ids = [f"s{index}" for index in range(n)]
    if sample_labels is None:
        sample_labels = ids
    if len(sample_labels) != n or len(ids) != n:
        raise ValueError("sample label lengths do not match groups")

    group_values = group_order(groups_array)
    colors = group_color_map(groups_array, group_colors)

    x = points[:, 0]
    y = points[:, 1]
    figure = go.Figure()

    # Semi-transparent convex hulls, drawn first so the samples stay on top.
    for group in group_values:
        mask = groups_array == group
        if np.sum(mask) < 3:
            continue
        group_points = np.column_stack([x[mask], y[mask]])
        try:
            hull = ConvexHull(group_points)
        except Exception:
            continue
        vertices = list(hull.vertices)
        hull_x = [float(group_points[index, 0]) for index in vertices]
        hull_y = [float(group_points[index, 1]) for index in vertices]
        hull_x.append(hull_x[0])
        hull_y.append(hull_y[0])
        color = colors[group]
        figure.add_trace(
            go.Scatter(
                x=hull_x,
                y=hull_y,
                mode="lines",
                fill="toself",
                fillcolor=hex_to_rgba(color, 0.18),
                line=dict(color=color, width=1.3),
                name=f"{group} hull",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    for group in group_values:
        mask = groups_array == group
        color = colors[group]
        customdata = [
            [
                str(sample_labels[index]),
                group,
                float(x[index]),
                float(y[index]),
            ]
            for index in np.where(mask)[0]
        ]
        figure.add_trace(
            go.Scatter(
                x=x[mask],
                y=y[mask],
                mode="markers",
                name=group,
                marker=dict(
                    color=color,
                    symbol="circle",
                    size=9,
                    opacity=0.9,
                    line=dict(color="#333333", width=0.6),
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "batch: %{customdata[1]}<br>"
                    + x_label
                    + ": %{customdata[2]:.4f}<br>"
                    + y_label
                    + ": %{customdata[3]:.4f}<extra></extra>"
                ),
            )
        )

    front_specs = _front_line_trace_specs(
        infimum_front=infimum_front,
        common_fronts=common_fronts,
        colors=colors,
        alphas=front_alphas,
    )
    for trace_spec in front_specs:
        figure.add_trace(trace_spec)

    figure.add_trace(
        go.Scatter(
            x=[1.0],
            y=[1.0],
            mode="markers",
            name="ideal (1,1)",
            marker=dict(
                symbol="x",
                size=12,
                color="#111111",
                line=dict(color="#111111", width=1.0),
            ),
            hoverinfo="skip",
            showlegend=True,
        )
    )

    x_values = [float(value) for value in x]
    y_values = [float(value) for value in y]
    for trace_spec in front_specs:
        x_values.extend(trace_spec["x"])
        y_values.extend(trace_spec["y"])
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    figure.update_layout(
        template="plotly_white",
        title=dict(
            text=title
            + (
                "<br><sup>" + subtitle + "</sup>"
                if subtitle
                else ""
            ),
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(
            title=x_label,
            range=[min(0.95, x_min - 0.05), x_max + 0.08],
            zeroline=False,
        ),
        yaxis=dict(
            title=y_label,
            range=[min(0.995, y_min - 0.005), y_max + 0.012],
            tickformat=".3f",
            zeroline=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        hovermode="closest",
        dragmode="zoom",
        legend=dict(
            title="batch",
            font=dict(size=10),
            orientation="h",
            x=0,
            y=1.02,
            xanchor="left",
            yanchor="bottom",
        ),
        margin=dict(l=65, r=35, t=135, b=65),
        height=700,
        autosize=True,
    )
    return figure


def test_panel(
    result: Mapping[str, Any],
    group_colors: Mapping[str, str] | None = None,
) -> str:
    alpha = float(result["alpha"])
    colors = group_color_map(result["groups"], group_colors)

    def colored_group(name: Any) -> str:
        value = str(name)
        color = colors.get(value, "#333333")
        escaped = html.escape(value)
        return (
            f'<span data-group="{escaped}" '
            f'style="color:{color};font-weight:600">'
            f"{escaped}</span>"
        )
    perm = result["global"]["permanova"]
    disp = result["global"]["permdisp"]
    perm_sig = bool(np.isfinite(perm["p"]) and perm["p"] < alpha)
    disp_sig = bool(np.isfinite(disp["p"]) and disp["p"] < alpha)

    global_rows = [
        "<tr>"
        "<td>PERMANOVA</td>"
        f"<td>{html.escape(perm['statistic_name'])} = "
        f"{perm['statistic']:.3f}</td>"
        f"<td>{format_p(perm['p'])}</td>"
        f"<td>{sig_badge(perm_sig)}</td>"
        "</tr>",
        "<tr>"
        "<td>PERMDISP</td>"
        f"<td>{html.escape(disp['statistic_name'])} = "
        f"{disp['statistic']:.3f}</td>"
        f"<td>{format_p(disp['p'])}</td>"
        f"<td>{sig_badge(disp_sig)}</td>"
        "</tr>",
    ]

    parts = [
        '<div class="panel-section">',
        "<h2>Global tests</h2>",
        f"<p class=\"note\">alpha = {alpha:g}; "
        f"{result['permutations']} permutations; "
        f"metric = {html.escape(result['metric'])}.</p>",
        "<table><thead><tr><th>test</th><th>statistic</th>"
        "<th>p</th><th>result</th></tr></thead><tbody>",
        "".join(global_rows),
        "</tbody></table>",
        "<p class=\"note\">Click a batch label here or in the legend to "
        "toggle it; double-click to isolate it.</p>",
        "</div>",
    ]

    if not result["pairwise_performed"]:
        parts.extend(
            [
                '<div class="panel-section">',
                "<h2>Pairwise tests</h2>",
                "<p class=\"note\">Not performed: both global tests have "
                "p &ge; alpha.</p>",
                "</div>",
            ]
        )
        return "".join(parts)

    parts.extend(
        [
            '<div class="panel-section">',
            "<h2>Pairwise tests</h2>",
            "<p class=\"note\">At least one global test is significant, so "
            "pairwise PERMANOVA and PERMDISP were run. p-values are "
            "Benjamini-Hochberg adjusted within each test.</p>",
            "<table><thead><tr><th>pair</th><th>n</th>"
            "<th>PERMANOVA<br>p(BH)</th><th>PERMDISP<br>p(BH)</th>"
            "<th>different</th></tr></thead><tbody>",
        ]
    )
    for pair in result["pairwise"]:
        parts.append(
            "<tr>"
            f"<td>{colored_group(pair['group_a'])} vs "
            f"{colored_group(pair['group_b'])}</td>"
            f"<td>{pair['n']}</td>"
            f"<td>{format_p(pair.get('permanova_p_adj'))}</td>"
            f"<td>{format_p(pair.get('permdisp_p_adj'))}</td>"
            f"<td>{difference_badge(pair['conclusion'])}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")

    significant = result["significant_pairs"]
    if significant:
        parts.append(
            "<p class=\"summary\"><strong>Significant pairs:</strong> "
            + "; ".join(
                f"{colored_group(pair['group_a'])} vs "
                f"{colored_group(pair['group_b'])} "
                f"({html.escape(pair['conclusion'])})"
                for pair in significant
            )
            + "</p>"
        )
    else:
        parts.append(
            "<p class=\"note\">No pair remains significant after "
            "correction.</p>"
        )
    parts.append("</div>")
    return "".join(parts)


def add_test_stats_annotation(fig, result: Mapping[str, Any]) -> None:
    """Add a compact PERMANOVA/PERMDISP statistics card inside the plot."""
    alpha = float(result["alpha"])
    perm = result["global"]["permanova"]
    disp = result["global"]["permdisp"]
    perm_sig = bool(np.isfinite(perm["p"]) and perm["p"] < alpha)
    disp_sig = bool(np.isfinite(disp["p"]) and disp["p"] < alpha)

    def badge(significant: bool) -> str:
        if significant:
            return (
                '<span style="color:#1d7a46;font-weight:600">'
                "significant</span>"
            )
        return (
            '<span style="color:#5d6673;font-weight:600">'
            "not significant</span>"
        )

    result_groups = list(result.get("groups", []))
    n_samples = len(result_groups)
    n_groups = len({str(group) for group in result_groups})
    if result.get("pairwise_performed"):
        n_pairs = len(result.get("pairwise", []))
        n_significant = len(result.get("significant_pairs", []))
        pairwise_text = (
            f"Pairwise: {n_significant}/{n_pairs} significant"
        )
    else:
        pairwise_text = "Pairwise: not performed"

    text = (
        "<b>PERMANOVA</b> · "
        f"{html.escape(perm['statistic_name'])} = {perm['statistic']:.3f} · "
        f"p = {format_p(perm['p'])} · {badge(perm_sig)}<br>"
        "<b>PERMDISP</b> · "
        f"{html.escape(disp['statistic_name'])} = {disp['statistic']:.3f} · "
        f"p = {format_p(disp['p'])} · {badge(disp_sig)}<br>"
        f"{pairwise_text}<br>"
        f"<sup>n = {n_samples} · {n_groups} groups · "
        f"α = {alpha:g} · {result['permutations']} permutations · "
        f"{html.escape(result['metric'])}</sup>"
    )
    fig.add_annotation(
        x=0.015,
        y=0.985,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="top",
        text=text,
        showarrow=False,
        align="left",
        bgcolor="rgba(255,255,255,0.93)",
        bordercolor="#d8dde5",
        borderwidth=1,
        borderpad=7,
        font=dict(size=11, color="#20242a"),
    )
    fig.add_annotation(
        x=0.985,
        y=0.015,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="bottom",
        text="Click a batch to toggle · double-click to isolate",
        showarrow=False,
        align="right",
        font=dict(size=10, color="#5d6673"),
    )


def group_interaction_script(
    groups: Sequence[Any],
    group_trace_indices: Mapping[str, Sequence[int]],
    div_id: str,
) -> str:
    group_values = group_order(groups)
    template = r"""
<script>
(function () {
  const gd = document.getElementById("__DIV__");
  if (!gd || !window.Plotly) return;
  const groups = __GROUPS__;
  const groupTraceIndices = __GROUP_TRACE_INDICES__;
  const hiddenGroups = new Set();
  let isolatedGroup = null;
  const clickTimers = new Map();

  function groupIsVisible(group) {
    if (isolatedGroup !== null) return group === isolatedGroup;
    return !hiddenGroups.has(group);
  }

  function applyVisibility() {
    const indices = [];
    const visible = [];
    for (const group of groups) {
      const show = groupIsVisible(group) ? true : "legendonly";
      for (const index of groupTraceIndices[group] || []) {
        indices.push(index);
        visible.push(show);
      }
    }
    if (indices.length) {
      Plotly.restyle(gd, {"visible": visible}, indices);
    }
  }

  function singleToggle(group) {
    if (isolatedGroup !== null) {
      isolatedGroup = null;
      hiddenGroups.clear();
    }
    if (hiddenGroups.has(group)) {
      hiddenGroups.delete(group);
    } else {
      hiddenGroups.add(group);
    }
    applyVisibility();
  }

  function isolateGroup(group) {
    if (isolatedGroup === group) {
      isolatedGroup = null;
      hiddenGroups.clear();
    } else {
      isolatedGroup = group;
      hiddenGroups.clear();
    }
    applyVisibility();
  }

  function scheduleSingle(group) {
    const pending = clickTimers.get(group);
    if (pending) clearTimeout(pending);
    const timer = window.setTimeout(() => {
      clickTimers.delete(group);
      singleToggle(group);
    }, 240);
    clickTimers.set(group, timer);
  }

  function handleClick(group, event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    event.stopPropagation();
    if (event.detail > 1) {
      const pending = clickTimers.get(group);
      if (pending) {
        clearTimeout(pending);
        clickTimers.delete(group);
      }
      return;
    }
    scheduleSingle(group);
  }

  function handleDouble(group, event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    event.stopPropagation();
    const pending = clickTimers.get(group);
    if (pending) {
      clearTimeout(pending);
      clickTimers.delete(group);
    }
    isolateGroup(group);
  }

  function bindLegend() {
    document.querySelectorAll(".legend .traces").forEach((entry) => {
      if (entry.dataset.rsaGroupBound === "1") return;
      const text = (entry.textContent || "").trim();
      if (!groups.includes(text)) return;
      entry.dataset.rsaGroupBound = "1";
      entry.style.cursor = "pointer";
      entry.addEventListener(
        "click",
        (event) => handleClick(text, event),
        true
      );
      entry.addEventListener(
        "dblclick",
        (event) => handleDouble(text, event),
        true
      );
    });
  }

  const panel = document.querySelector(".panel");
  if (panel) {
    panel.addEventListener("click", function (event) {
      const element = event.target.closest
        ? event.target.closest("span[data-group]")
        : null;
      if (!element) return;
      handleClick(element.dataset.group, event);
    });
    panel.addEventListener("dblclick", function (event) {
      const element = event.target.closest
        ? event.target.closest("span[data-group]")
        : null;
      if (!element) return;
      handleDouble(element.dataset.group, event);
    });
  }

  bindLegend();
  gd.on("plotly_afterplot", bindLegend);
})();
</script>
"""
    return (
        template.replace("__DIV__", div_id)
        .replace("__GROUPS__", json.dumps(group_values))
        .replace(
            "__GROUP_TRACE_INDICES__",
            json.dumps(
                {
                    group: list(indices)
                    for group, indices in group_trace_indices.items()
                },
                separators=(",", ":"),
            ),
        )
    )


def html_page(
    *,
    page_title: str,
    subtitle: str,
    plot_html: str,
    panel_html: str,
    extra_script: str = "",
    plot_div_id: str = "quantify-cos-plot",
) -> str:
    safe_title = html.escape(page_title)
    safe_subtitle = html.escape(subtitle)
    axis_script = axis_scale_toggle_script(plot_div_id)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
:root {{
  --ink: #20242a;
  --muted: #5d6673;
  --line: #d8dde5;
  --panel: #ffffff;
  --bg: #f3f5f8;
  --green: #1d7a46;
  --red: #a23232;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 18px 20px 28px;
  background: var(--bg);
  color: var(--ink);
  font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont,
    sans-serif;
}}
header {{ max-width: 1680px; margin: 0 auto 14px; }}
h1 {{ margin: 0 0 4px; font-size: 24px; }}
.subtitle {{ margin: 0; color: var(--muted); font-size: 13px; }}
.layout {{
  max-width: 1680px;
  margin: 0 auto;
  display: flex;
  align-items: flex-start;
  gap: 14px;
}}
.plot {{ flex: 1 1 auto; min-width: 0; }}
.panel {{
  flex: 0 0 330px;
  max-width: 330px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 10px;
  box-shadow: 0 3px 14px rgba(28, 36, 48, 0.08);
  padding: 12px 13px;
  font-size: 11px;
}}
.panel-section + .panel-section {{
  border-top: 1px solid var(--line);
  margin-top: 12px;
  padding-top: 10px;
}}
h2 {{ margin: 0 0 6px; font-size: 14px; }}
p {{ margin: 6px 0; line-height: 1.4; }}
.note {{ color: var(--muted); font-size: 11px; }}
.summary {{ font-size: 11px; }}
table {{
  width: 100%;
  border-collapse: collapse;
  margin: 6px 0;
  font-size: 10.5px;
}}
th, td {{
  text-align: left;
  padding: 4px 5px;
  border-bottom: 1px solid #edf0f4;
  vertical-align: top;
}}
th {{ color: var(--muted); font-weight: 600; }}
tr.selected {{ background: #eef6ff; }}
.k-row {{ cursor: pointer; }}
.k-row:hover {{ background: #f1f6ff; }}
span[data-group] {{ cursor: pointer; }}
.badge {{
  display: inline-block;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 600;
  white-space: nowrap;
}}
.badge.sig {{ color: var(--green); background: #e5f5eb; }}
.badge.ns {{ color: var(--muted); background: #eef1f4; }}
.plot-controls {{
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 10px;
}}
.axis-toggle {{
  appearance: none;
  border: 1px solid var(--line);
  background: #ffffff;
  color: var(--ink);
  border-radius: 7px;
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}}
.axis-toggle:hover {{ border-color: #9aa6b5; background: #f8fafc; }}
.axis-toggle[aria-pressed="true"] {{
  color: var(--green);
  border-color: #9fd2b3;
  background: #edf8f1;
}}
@media (max-width: 760px) {{
  .layout {{ flex-direction: column; }}
  .panel {{ flex: 1 1 auto; max-width: none; width: 100%; }}
}}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <p class="subtitle">{safe_subtitle}</p>
  <div class="plot-controls">
    <button id="axis-scale-toggle" class="axis-toggle" type="button"
            aria-pressed="true">Equal axes: ON</button>
    <span class="note">Default uses equal x/y units; click to allow independent scaling.</span>
  </div>
</header>
<div class="layout">
  <main class="plot">{plot_html}</main>
  <aside class="panel">{panel_html}</aside>
</div>
{extra_script}
<script>
{axis_script}
</script>
</body>
</html>
"""
