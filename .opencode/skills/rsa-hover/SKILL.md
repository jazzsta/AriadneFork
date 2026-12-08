---
name: RSA Hover and Magnification
description: Mandatory rule for every interactive Ariadne/Plotly plot with RSA points. Hovering must show the RSA tree, and holding left click must magnify it 3x. Never ship a hover tooltip without the RSA panel.
---

# RSA Hover and Magnification

This is a hard requirement for Ariadne plots, not an optional enhancement.

## Required behavior

- Every interactive point that represents an RSA must show the RSA tree when hovered.
- The normal Plotly hover text may remain, but it must appear together with the RSA tree panel.
- Holding the left mouse button while the RSA panel is visible must magnify it 3x; releasing restores 1x.
- Capture the left-button event so Plotly does not start a zoom or selection drag while the RSA panel is magnified.
- If any point has no RSA payload, stop and compute/cache the payload. Do not write a page with a hover tooltip but no RSA panel.

## Implementation checklist

1. Obtain a tree payload for every plotted RSA:
   `quantify._tree_hover_payload(tree, None, alpha)`.
   For actual/straightened plants, use the straightened tree payload.

2. Build mappings aligned with the Plotly trace point order:

   ```python
   trees_by_trace = {trace_name: [payload_for_point_0, ...]}
   titles_by_trace = {trace_name: ["sample · treatment · alpha", ...]}
   ```

   `trees_by_trace` keys must match `trace.name`. If the same trace name is
   used for two measures of the same RSA, both traces must have identical
   payloads and point order.

3. Attach the shared hover script:

   ```python
   from ariadne_roots import visual_js

   post_script = visual_js.tree_hover_script(
       [],
       None,
       trees_trace_name="",
       actual_trace_name="",
       trees_title_prefix="",
       actual_title="",
       trees_by_trace=trees_by_trace,
       trees_titles_by_trace=titles_by_trace,
   )
   figure.write_html(..., post_script=post_script)
   ```

   For custom HTML pages, use `figure.to_html(..., div_id="my-plot")`,
   replace `"{plot_id}"` in the script with `"my-plot"`, and append the
   resulting `<script>` after the Plotly HTML.

4. Validate every payload before writing:

   - number of payloads equals number of plotted points;
   - no payload is `None` or empty;
   - every trace that responds to hover has a mapping;
   - hull/reference/annotation traces use `hoverinfo="skip"`.

5. Keep `plotly.min.js` next to the HTML when
   `include_plotlyjs="directory"` is used.

## Verification

Open the HTML and check:

- hovering a point makes `#rsa-hover-tree` visible and its SVG has children;
- the panel title identifies the sample/treatment/alpha;
- holding left click makes the panel 3x larger and `event.defaultPrevented` is true;
- releasing left click restores 1x;
- no console errors.

## Canonical files

- `src/ariadne_roots/pareto_functions.py`
  - `_tree_hover_payload`
- `src/ariadne_roots/visual_js.py`
  - `tree_hover_script` (hold left click for 3x)
  - `append_tree_hover_script`
  - `checked_tree_payloads`
- `src/ariadne_roots/analyze.py`
  - `write_clustering_html`
  - `write_permanova_html`
- Working examples:
  - `output/quantifymore_clustering_day10.html`
  - `output/quantifymore_permanova_day10.html`

## Anti-patterns

- `figure.write_html(...)` with no `post_script` for RSA points.
- A hover template with only sample/alpha/coordinates and no RSA tree.
- Silently omitting points whose payload is missing.
- Magnifying on right-click, or leaving the RSA panel un-magnifiable.
- Producing a plot before checking the payload mapping.
