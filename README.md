# Ariadne 0.3.6

[![Stable version](https://img.shields.io/pypi/v/ariadne-roots?label=stable "Stable version")](https://pypi.org/project/ariadne-roots/)
[![Latest pre-release](https://img.shields.io/github/v/release/jazzsta/AriadneFork?include_prereleases&label=pre-release)](https://github.com/jazzsta/AriadneFork/releases)

**Current development version:** `0.3.6`

🌱 is a small software package for analyzing images of _Arabidopsis thaliana_ roots.

📷 It features a GUI for semi-automated image segmentation

<img src="assets/color-final.gif" width="250" height="250">

⏰ with support for time-series GIFs

<img src="assets/early-final.gif" width="250" height="250">

☠️ that creates dynamic 2D skeleton graphs of the root system architecture (RSA).

🔍 It's designed specifically to handle complex, messy, and highly-branched root systems well — the same situations in which current methods fail.

📊 It also includes some (very cool) algorithms for analyzing those skeletons, which were mostly developed by other (very cool) people<sup id="a1">[1](#f1)</sup><sup>,</sup><sup id="a2">[2](#f2)</sup>. The focus is on measuring cost-performance trade-offs and Pareto optimality in RSA networks.

📈 Single batches can be clustered, and multiple batches can be compared with PERMANOVA/PERMDISP in the common excess-over-best objective space.

⚠️ This is very much a work-in-progress! These are custom scripts written for an ongoing research project — so all code is provided as-is.

🔨 That said, if you're interested in tinkering with the code, enjoy! PRs are always welcome. And please reach out with any comments, ideas, suggestions, or feedback.

## Documentation

📚 **Detailed documentation for scientists and developers:**

| Document | Description                                                                     |
|----------|---------------------------------------------------------------------------------|
| [Scientific Methods](https://github.com/jazzsta/AriadneFork/blob/v0.3.6/docs/scientific-methods.md) | Pareto optimality calculations, mathematical formulas, and academic references  |
| [Output Fields Reference](https://github.com/jazzsta/AriadneFork/blob/v0.3.6/docs/output-fields.md) | Complete reference for all CSV output fields with units and interpretation      |
| [Ariadne 0.3 Research Notebook](https://github.com/jazzsta/AriadneFork/blob/v0.3.6/Ariadne0.3_Exploration.ipynb) | Reproducible pareto fronts, random null models and sampling figures |

For citing the underlying methods, see the [References](#references) section or the [Scientific Methods](https://github.com/jazzsta/AriadneFork/blob/v0.3.6/docs/scientific-methods.md) documentation.

## Installation

Ariadne is installed as a Python package called `ariadne-roots`. We recommend using a package manager and creating an isolated environment for `ariadne-roots` and its dependencies.
You can find the latest version of `ariadne-roots` on the [Releases](https://github.com/jazzsta/AriadneFork/releases) page.

> **Version note - Ariadne 0.3.6 is not on PyPI yet.** The `pip`, `uv add`, and `uvx` commands below install the latest PyPI release, not Ariadne 0.3.6. To install 0.3.6, clone the repository and run it from source:
>
> ```sh
> git clone https://github.com/jazzsta/AriadneFork.git
> cd AriadneFork
> uv sync
> uv run ariadne-trace
> ```


## Installation (Users)

We recommend installing Ariadne in an isolated environment using `uv`.  You can install it with [uv](https://docs.astral.sh/uv/) to keep your environment clean and reproducible.

### Prerequisites

The GUI requires **tkinter**, which is part of Python's standard library:

- **uv (recommended)**: tkinter is included automatically with uv's managed Python installations
- **macOS (system Python via Homebrew)**: `brew install python-tk@3.12` (only if not using uv)
- **Ubuntu/Debian (system Python)**: `sudo apt-get install python3-tk` (only if not using uv)
- **Windows (system Python)**: tkinter is typically included with standard Python installations
- **conda/mamba**: tkinter is included automatically

To verify tkinter is available: `python -c "import tkinter"`

**Note:** If you use `uv` to manage Python (recommended), tkinter is already included and requires no separate installation.


---

There are three main ways to install and run the PyPI release (currently 0.2.x):

### Option 1. Local Environment

This creates a local `.venv` folder to hold Ariadne and its dependencies.

```sh
# Create a local environment with pip + setuptools pre-seeded
uv venv --seed .venv

# Activate it (Linux/macOS)
source .venv/bin/activate

# Activate it (Windows PowerShell)
.venv\Scripts\activate

# Install Ariadne
uv pip install ariadne-roots
```

Then run the GUI:

```sh
ariadne-trace
```

---

### Option 2. One-liner Install & Run (no manual environment necessary)

You can also run Ariadne directly with `uvx`, which installs it into an isolated cache and exposes the CLI:

```sh
uvx ariadne-trace
```

This will launch the GUI without needing to set up or activate a venv manually.

---

### Option 3. Project-Based Workflow (for developers/power users)

This approach creates a dedicated project for using Ariadne with `uv init` and `uv add`:

```sh
# Create a new project directory
uv init ariadne-project
cd ariadne-project

# Add Ariadne as a dependency (creates .venv automatically)
uv add ariadne-roots

# Run the GUI
uv run ariadne-trace
```

This is ideal if you want to:
- Keep Ariadne alongside other analysis tools in a project
- Lock dependencies with `uv.lock` for reproducibility
- Manage multiple environments for different analyses

---

## Launching Ariadne

### If installed in a local environment (Option 1)
Activate the environment and run:

```sh
source .venv/bin/activate    # or .venv\Scripts\activate on Windows
ariadne-trace
```

### If using the one-liner (Option 2)
Simply run:

```sh
uvx ariadne-trace
```

### If using project-based workflow (Option 3)
Run from your project directory:

```sh
cd ariadne-project
uv run ariadne-trace
```

### `conda` environment installation

Follow the instructions to install [Miniforge3](https://github.com/conda-forge/miniforge).

### Step-by-Step Installation

1. **Create an isolated environment:**
    ```sh
    mamba create --name ariadne python=3.11
    ```

2. **Activate your environment:**
    ```sh
    mamba activate ariadne
    ```

3. **Install `ariadne-roots` using pip:**
    ```sh
    pip install --pre ariadne-roots  # Use --pre to include pre-release versions
    ```
    - Omit the `--pre` flag if you only want to install stable releases.
    - **This installs the latest PyPI release, not Ariadne 0.3.6.** To use 0.3.6, clone the repository and run `uv sync` as described in the version note at the top of the installation section.


## Usage

1. **Activate your environment:**
    ```sh
    mamba activate ariadne
    ```

2. **Open the GUI:**
    ```sh
    ariadne-trace
    ```


### Trace with Ariadne

1. **Click on “Trace”** to trace roots.
2. The following window should open:

    <img src="assets/Trace_Menu.png" width="450" height="450">

3. **Click on “Import image file”** and select the image to trace the roots.
4. **Select the zoom factor for your image** 
    - A window should popup asking for the zoom factor
    - Use the "Zoom in" and Zoom out" button to adjust the zoom needed to trace the root system with high precision
    - Click on "OK"
    - After this, any new image imported will be opened with the identical zoom factor
    - Remark: after closing Ariadne, the zoom factor will be canceled. Therefore, take note of the zoom factor used and reapply the same everytime when restarting Ariadne.
5. **Trace the first root:**
    - Start tracing the entire primary root first (it should appear green).
    - To save time, place a dot on each region where a lateral root is emitted.
6. **Save the traced root:**
    - When the first root is fully traced, click on the “Save” button on the left-hand menu of Ariadne or press “g” on your keyboard.
    - A new window will pop up asking for the plant ID. Tap any letter “A” or number "1".
        - Each time you click on “Save”, a .json file will be saved in the folder at the location of Location_1 (see above).
7. **Trace additional roots:**
    - When you are done tracing the first root, click on the “Change root” button on the left-hand menu of Ariadne.
    - Select a new plant ID, like “B”, to trace the second root.
    - Continue tracing each root on your image following these steps.
8. **Finish tracing:**
    - When you have traced all roots on your image, click on “Change root” and repeat from “Step 3” above for any new images.

### Analyze with Ariadne

1. **Organize your files:**
    - Gather all the .json files stored at the location where Ariadne has been installed into a new folder named "OUTPUT_JSON" (referred to as "location_1" later on).
    - Create a folder named "RESULTS" (referred to as "location_2").
    - Create a new folder named "Output".
2. **Prepare for analysis:**
    - Close Ariadne but keep the terminal open.
    - Follow the instructions in step 2 above to set up the terminal.
3. **Run the analysis:**
    - Click on "Analyze" in Ariadne.

    <img src="assets/Welcome.png" width="400" height="250">

    - **Set analysis settings** (optional):
        - **Scale:** enter the pixel distance and corresponding real distance, then choose a unit (e.g. `mm`, `cm`, `µm`).
        - **3D Pareto:** enable *“-> Add path tortuosity to Pareto (3D, slower)”* to add path coverage as a third objective.
        - **Region classification:** enabled by default via *"-> Run region classification (adds report columns)"*. It estimates how much greedy optimization and which trade-off direction best describe each root.
        - **Classification samples:** number of semi-random architectures sampled per root (default `2000`).
        - **Region factor:** size of the target ellipse around the actual tree (default `1.0`; any positive finite value is accepted by both the GUI and the API).
        - **Minimal length:** per-batch minimum lateral-root length in cm. It is auto-filled from the batch pre-analysis, can be edited, and is passed to the front, random baseline, and sampler; `0` is allowed for exploratory runs.
        - **Clustering:** for a single batch, enable *"-> Run clustering analysis (single batch only)"* to run Ward clustering with automatic `k` selection. Multiple batches automatically run PERMANOVA/PERMDISP instead.
        - Click **OK** to continue, or **Cancel** to keep the default values.
    - **Select input files**:
        - Choose the .json files to analyze from "location_1"
        - An info dialog will confirm the number of files selected
    - **Select output folder**:
        - Choose "location_2" for the output
        - The software will analyze all selected files and save results
    - **Completion**:
        - A dialog will show where the results were saved (CSV reports, Pareto plots, and HTML reports)

### Results

- In the output folder you selected, you will find:
    - A Pareto optimality plot for each root in **PNG**, **SVG**, and interactive **HTML** format.
    - A 3D Pareto plot in **PNG** and **SVG** format when 3D analysis is enabled.
    - An interactive region-sampling **HTML** report when region classification is enabled.
    - An interactive clustering **HTML** report for a single batch when clustering is enabled.
    - An interactive PERMANOVA/PERMDISP **HTML** report when more than one batch is analyzed.
    - Up to four timestamped CSV reports:
        - `report_rsa_<timestamp>.csv`: digitized RSA measurements, without straightening, Pareto analysis, or random architectures.
        - `report_pareto_<timestamp>.csv`: Pareto analysis based on the straightened RSA, including the random baseline, tradeoff, and optional region classification.
        - `report_3d_<timestamp>.csv`: optional 3D Pareto analysis, written when 3D analysis is enabled.
        - `report_infimum_<timestamp>.csv`: wide synthetic-front report with the overall infimum and, for multiple batches, each batch-wide common front.
    - A shared `plotly.min.js` used by the interactive HTML reports.

The multivariate reports are named `clustering_<batch>_<timestamp>.html` and `permanova_<timestamp>.html`.

### Common Objective-Space Comparisons

Ariadne compares 2D RSA costs in the **common excess-over-best objective space**:

```text
x = L / L_mst
y = (D/N) / D_sat
```

This removes the plant-specific absolute scale, so architectures with different overall sizes can be compared directly. No PCA or PCoA is applied to the plotted coordinates. PERMANOVA uses the Euclidean distances between these two coordinates directly; PERMDISP uses scikit-bio’s internal PCoA ordination to compute group dispersions.

#### Infimum and batch common fronts

For every alpha on the 120-value front grid, Ariadne normalizes each RSA's front by that RSA's own `L_mst` and `D_sat`, then takes the componentwise minima of `L / L_mst` and `(D/N) / D_sat` across all RSAs. Missing alpha values inherit the previous non-empty point, so the synthetic front always has 120 points. This produces:

- an **overall infimum front** across every analyzed RSA, drawn in black;
- for multiple batches, a **batch-wide common front** for each batch, drawn as a dashed line in that batch's color.

Both are synthetic summaries rather than individual RSAs, so they do not open the RSA hover panel. The CSV keeps all 120 alpha coordinate pairs, while the plots hide dominated points and duplicate coordinates, drawing only the non-dominated markers; hovering a plotted marker shows its alpha value and both costs. The clustering report includes the overall infimum; the PERMANOVA/PERMDISP report includes the overall infimum and every batch-wide common front. Click a legend entry to toggle a front and double-click to isolate it.

The same fronts are written to `report_infimum_<timestamp>.csv`: one column per alpha, the overall infimum in the first two rows (length ratios, then travel ratios), and one additional row pair per batch when several batches are analyzed. For example, three batches produce eight rows of 120 columns.

#### Single batch: clustering

When exactly one batch is loaded and **“-> Run clustering analysis (single batch only)”** is enabled, Ariadne runs Ward agglomerative clustering on the common-objective-space points. The number of clusters is selected automatically from `k = 2` through `min(8, n_points - 1)` using silhouette scores. The interactive HTML report shows:

- colored cluster assignments,
- cluster centroids,
- Voronoi-like nearest-RSA guides,
- the overall infimum front,
- a cluster summary with counts and percentages.

Click a cluster to toggle it and double-click to isolate it. Hover any RSA point to see its interpolated $\alpha$, cluster, group, and common-space costs; click the infimum legend entry to toggle the synthetic front.

#### Multiple batches: PERMANOVA and PERMDISP

When more than one batch is analyzed, Ariadne automatically runs PERMANOVA and PERMDISP on the same common objective space. It reports:

- global PERMANOVA and PERMDISP tests,
- pairwise tests when at least one global test is significant,
- Benjamini-Hochberg-adjusted pairwise p-values,
- semi-transparent group hulls in the HTML report,
- the overall infimum front in black and each batch-wide common front in its batch color.

Click a batch label or legend entry to toggle it; double-click to isolate it. Click a front legend entry to toggle that synthetic line. All interactive RSA reports also show the corresponding tree on hover, and holding left click magnifies it 3×. Common-space HTML plots default to equal x/y data scaling; use the **Equal axes** button to turn it off if you want to inspect the two axes with independent scaling.

**Note on classification:** If *"-> Run region classification (adds report columns)"* is unchecked, the six classification columns are omitted from `report_pareto_*.csv` and no sampling HTML is generated.

**Note on Units:** If you configured scaling during analysis, lengths in the CSV reports are converted to your chosen units (e.g., mm, cm). Areas are converted with the squared scale factor, and inverse-length densities with its inverse. Pareto and sampling plots use dimensionless excess-over-best ratios instead.

All per-root CSV reports include a `filename` column. The wide synthetic-front report is not a per-root table and has no header or filename column.

#### RSA Measurements (`report_rsa_*.csv`)

These fields come directly from the digitized graph:

- **Total root length:** Sum of all edge lengths in the digitized root network
- **Number of tips:** Number of tips used for the average travel distance
- **Average travel distance:** Mean path length from the base to all root tips along the digitized network
- **PR length:** Length of the primary root along its digitized axis
- **PR minimal length:** Euclidean distance from the hypocotyl to the primary-root tip (the unique tip with `LR_index is None`)
- **Basal zone length:** Length from the hypocotyl to the insertion of the first lateral root along the primary root
- **Branched zone length:** Length from the insertion of the first lateral root to the insertion of the last lateral root along the primary root
- **Apical zone length:** Length from the last lateral-root insertion to the primary-root tip
- **Mean LR lengths:** Average length of all lateral roots
- **Mean LR minimal lengths:** Average Euclidean distance between each lateral-root tip and its insertion on its parent root
- **Median LR lengths:** Median length of all lateral roots
- **Median LR minimal lengths:** Median Euclidean distance between each lateral-root tip and its insertion on its parent root
- **sum LR minimal lengths:** Sum of the Euclidean distances between each lateral-root tip and its insertion on its parent root
- **Mean LR angles:** Average lateral-root set-point angles relative to gravity
- **Median LR angles:** Median lateral-root set-point angles relative to gravity
- **LR count:** Number of lateral roots
- **LR density:** Number of lateral roots divided by primary-root length
- **Branched zone density:** Number of lateral roots divided by branched-zone length
- **LR lengths:** Length of each individual lateral root
- **LR angles:** Set-point angle of each individual lateral root relative to gravity
- **LR minimal lengths:** Euclidean distance between each lateral-root tip and its insertion on its parent root
- **Barycenter x displacement:** Horizontal distance between the uppermost node and the barycenter of the convex hull
- **Barycenter y displacement:** Vertical distance between the uppermost node and the barycenter of the convex hull
- **Total minimal distance:** Sum of the primary-root base-to-tip straight-line distance and the straight-line distance from each lateral-root insertion to its tip
- **Tortuosity (Material/Straight-Axis Ratio):** Summed digitized root-axis lengths (`PR length + Σ LR lengths`) divided by total minimal distance; this measures axis straightness, not the straightened `Total root length` divided by `Total minimal Distance`
- **Convex Hull Area:** Area of the convex hull enclosing all root nodes
- **Ramosity:** Tip-equalized mean relative sharing overhead of the digitized network, `R = (1/N) Σ (q_i - p_i) / q_i`, where `p_i` is the base-to-tip path length and `q_i` is the same path weighted by edge sharing. `R = 0` for a satellite-like tree with no shared edges and increases with shared branching. Dimensionless.
- **Centered Ramosity:** `R_c = (T_total - L_total) / T_total = 1 - L_total / T_total`, where `L_total` is total root length and `T_total` is cumulative base-to-tip travel over all tips. `R_c = 0` for a satellite-like tree and increases with shared branching. Dimensionless.

`LR count` and the lateral-root arrays include all root axes with an `LR_index`, including first-order and higher-order laterals.

`Total root length` and `Average travel distance` in this report are digitized values; the Pareto report uses `Total root length (straightened)` and `Average travel distance (straightened)`.

#### Pareto Analysis Fields (`report_pareto_*.csv`)

These fields use the straightened RSA and the generated Pareto/random architectures:

- **Total root length (straightened):** Sum of all edge lengths in the straightened root network
- **Number of tips:** Number of tips used for the average travel distance; total travel distance = average travel distance × number of tips
- **Average travel distance (straightened):** Mean base-to-tip path length in the straightened network
- **Alpha:** Trade-off value between growth and transport efficiency
- **Scaling distance to front:** Multiplicative ε-indicator; `1` means on-front, `> 1` means dominated by the front, and `< 1` means the actual tree dominates the selected front point.
- **Total root length (random):** Mean total root length of the randomized analytical baseline
- **Average travel distance (random):** Mean base-to-tip path length of the randomized analytical baseline
- **Alpha (random):** Trade-off value for the mean randomized analytical baseline
- **scaling (random):** Multiplicative ε-indicator for the mean randomized analytical baseline
- **Tradeoff:** `(actual_length / L_steiner) / (actual_distance / D_frontsat)`, comparing the actual straightened root to the greedy front’s length-optimal and constrained travel-optimal corners.<sup id="a3">[3](#f3)</sup>
- **L_mst / D_sat:** Critical-node MST length and satellite tree mean direct base-to-tip travel used as the common objective-space normalizers. They are not used by `calculate_tradeoff()`.
- **L_steiner / D_frontsat:** Front-resulting tradeoff references: the minimum-length and minimum-travel corners of the greedy front. `D_frontsat` is the constrained satellite point, not the direct satellite mean.
- **Steiner_length / Steiner_distance:** Cost of the length-optimal point on the greedy front.
- **Satellite_length / Satellite_distance:** Cost of the transport-optimal point on the greedy front.
- **Length_ratio / Distance_ratio:** `actual_length / L_steiner` and `actual_distance / D_frontsat`, the two tradeoff components.
- **Ramosity (straightened):** Ramosity computed on the straightened RSA, using the same tip-equalized sharing-overhead definition as the digitized `Ramosity`. Dimensionless.
- **Centered Ramosity (straightened):** Centered Ramosity computed on the straightened RSA, `1 - L_total / T_total`. Dimensionless.

`Ramosity`, `Centered Ramosity`, and their `(straightened)` counterparts are dimensionless and are not rescaled when length units are configured.

##### Region Classification Fields (Optional)

When **“-> Run region classification (adds report columns)”** is enabled, six dimensionless fields are added to `report_pareto_*.csv`:

- **mean_rounds_normalized:** Weighted mean optimization level of the sampled architectures inside the target region, normalized to `[0, 1]`.
- **ci_low_normalized / ci_high_normalized:** Confidence interval for the normalized mean optimization level.
- **local_mean_alpha:** Weighted mean trade-off direction α of the sampled architectures inside the target region.
- **local_alpha_ci_low / local_alpha_ci_high:** Confidence interval for the local α.

These fields are computed from semi-random architectures sampled around the actual straightened RSA. They answer “how much greedy optimization would be needed to reach this root’s Pareto costs?” and “which α best describes its local position?”.

#### 3D Pareto Analysis (`report_3d_*.csv`, Optional)

When **"-> Add path tortuosity to Pareto (3D, slower)"** is enabled during analysis, a separate `report_3d_<timestamp>.csv` is written. These 3D fields use the original digitized graph, not the straightened RSA. Its `Total root length` matches the digitized total length; its `Travel distance` is the cumulative base-to-tip path length, while the RSA report uses `Average travel distance`.

- **Total root length / Travel distance:** Material and cumulative transport costs of the original graph
- **Path tortuosity:** Sum of tortuosity values for all root paths
- **alpha_3d, beta_3d, gamma_3d:** Interpolated Pareto weights (α + β + γ = 1)
- **epsilon_3d:** Multiplicative ε-indicator measuring distance from the 3D Pareto front
- **epsilon_3d_material/transport/coverage:** Individual ratio components showing which objective constrains optimality
- **Total root length (random) / Travel distance (random) / Path tortuosity (random):** Random-baseline costs
- **Corner costs (Steiner/Satellite/Coverage):** Reference values for optimal architectures at each corner of the Pareto surface

For complete field descriptions, see the [Output Fields Reference](https://github.com/jazzsta/AriadneFork/blob/v0.3.6/docs/output-fields.md).

##### Keybinds
* `Left-click`: place/select node. 
* `Ctrl`: Hold Ctrl to scroll through the image with the mouth
* `t`: toggle skeleton visibility (default: on)
* `e`: next frame (GIFs only)
* `q`: previous frame (GIFs only)
* `r`: toggle proximity override. By default, clicking on or near an existing node will select it. When this override is on, a new node will be placed instead. Useful for finer control in crowded areas (default: off)
* `i`: toggle insertion mode. By default, new nodes extend a branch (i.e., have a degree of 1). Alternatively, use insertion mode to intercalate a new node between 2 existing ones. Useful for handling emering lateral roots in regions you have already segmented (default: off)
* `g`: Save output file
* `d`: Delete currently selected node(s)
* `c`: Erase the current tree and ask for a new plant ID
* `+`: Zoom in
* `-`: Zoom out
* `Ctrl-Z`: Undo last action


## Research Notebook (Ariadne 0.3)

The notebook `Ariadne0.3_Exploration.ipynb` reproduces the scientific workflow and figures in *Road to Ariadne 0.3*: straightening, tip preservation, fixed-spacing versus analytical fronts, random null models, the optimization landscape, and sampling-based classification.

By default it loads `tests/data/_set1_day1_20230320-154926_001_EtOH_EXP2_plantB_day11.json`. Change `GRAPH_PATH` in the setup cell to analyze another example.

### Setup

From the cloned repository:

```sh
cd AriadneFork
uv sync
```

`uv sync` creates the project `.venv` and installs the runtime dependencies plus the `dev` group, including:

- `jupyterlab`
- `ipykernel`
- `nbconvert`
- `numpy`, `scipy`, `matplotlib`, `networkx`, and `plotly`

### Run interactively

```sh
uv run jupyter lab --no-browser
```

Jupyter will print a URL in the terminal, typically:

```text
http://127.0.0.1:8888/lab?token=...
```

Open that URL directly in your browser, or use:

```text
http://localhost:8888/lab/tree/Ariadne0.3_Exploration.ipynb
```

`--no-browser` avoids Jupyter trying to open its local `jpserver-*-open.html` helper file, which may be blocked by Windows permissions.

If Windows also blocks Jupyter’s runtime directory, point it to a project-local folder:

```sh
$env:JUPYTER_RUNTIME_DIR = Join-Path $PWD ".jupyter-runtime"
New-Item -ItemType Directory -Force $env:JUPYTER_RUNTIME_DIR | Out-Null
uv run jupyter lab --no-browser
```

Open `Ariadne0.3_Exploration.ipynb` and select the Python kernel from the project `.venv`. If it is not listed, register it once:

```sh
uv run python -m ipykernel install --user --name ariadne-0.3 --display-name "Ariadne 0.3 (.venv)"
```

Then select **Ariadne 0.3 (.venv)** in Jupyter.

### Run headlessly

```sh
uv run jupyter nbconvert --to notebook --execute --inplace Ariadne0.3_Exploration.ipynb
```

To preserve the unexecuted notebook:

```sh
uv run jupyter nbconvert --to notebook --execute Ariadne0.3_Exploration.ipynb --output Ariadne0.3_Exploration_executed.ipynb
```

The publication-scale settings are declared at the top of the notebook. Reduce `N_MST`, `N_TOPDOWN`, `N_BOTTOMUP`, `N_ANALYTICAL`, `N_LANDSCAPE`, and `N_SAMPLES` for a faster exploratory run.

## Contributing
Follow these steps to set up your development environment and start making contributions to the project.

1. **Navigate to the desired directory**

    Change directories to where you would like the repository to be downloaded
    ```sh
    cd /path/on/computer/for/repos
    ```

2. **Clone the repository**
    ```sh
    git clone https://github.com/jazzsta/AriadneFork.git
    ```

3. **Navigate to the root of the cloned repository**
    ```sh
    cd AriadneFork
    ```

## 🛠️ For Developers

### Requirements
- [uv](https://github.com/astral-sh/uv) for dependency management
- Python 3.11+

### Setting Up a Development Environment

Clone the repository:

```bash
git clone https://github.com/jazzsta/AriadneFork.git
cd AriadneFork
```

## 🛠️ Development with uv

We use [uv](https://github.com/astral-sh/uv) for dependency management and tooling.
- This workflow is tested in GitHub Actions using `.github/workflows/test-dev.yml`.
- Python version is pinned to 3.12 in `.python-version` (CI tests 3.12 and 3.13).
- Dependencies are locked in `uv.lock` for reproducible builds.

### Quick Start

After cloning the repository, set up your development environment:

```bash
uv sync
```

This command:
- Reads `.python-version` to use Python 3.12 automatically
- Creates `.venv` (if it doesn't exist)
- Installs dependencies from the committed `uv.lock` file (reproducible!)
- Installs runtime dependencies plus the `dev` group (tests, linters, etc.)

**Important:** Always use `uv sync` (not `uv pip install`) to ensure you get the exact dependency versions from the lockfile.

---

### Running Commands

Use `uv run` to execute commands **inside the project environment** without manually activating `.venv`:

```bash
# Run tests with coverage
uv run pytest --cov=ariadne_roots --cov-report=term-missing

# Check code formatting
uv run black --check .

# Run linting
uv run ruff check .

# Run the CLI
uv run ariadne-trace

# Launch the Ariadne 0.3 research notebook
uv run jupyter lab --no-browser
```

**Cross-platform:** `uv run` works on Linux, macOS, and Windows without needing venv activation.

For the research notebook, select the Python kernel from the project `.venv` when Jupyter opens. If it is not listed, register it once:

```bash
uv run python -m ipykernel install --user --name ariadne-0.3 --display-name "Ariadne 0.3 (.venv)"
```

---

### Updating Dependencies

To update dependencies, modify `pyproject.toml` then regenerate the lockfile:

```bash
# Update lockfile after changing dependencies
uv lock

# Sync environment with new lockfile
uv sync

# Commit both files
git add pyproject.toml uv.lock
git commit -m "Update dependencies"
```

**CI Integration:** Our CI uses `uv sync --frozen` to ensure the lockfile isn't modified during builds, catching any uncommitted dependency changes.

---

### Security & Dependency Scanning

We maintain secure dependencies through regular vulnerability scanning. To check for known vulnerabilities:

```bash
# Scan current dependencies for security issues
uvx pip-audit
```

**Best Practices:**
- Run `uvx pip-audit` before each release
- Check the lockfile regularly for outdated dependencies with known vulnerabilities
- Review [GitHub Security Advisories](https://github.com/jazzsta/AriadneFork/security/advisories) for this repository

**Automated Monitoring:**
Consider enabling GitHub Dependabot to receive automated pull requests for dependency updates and security patches.

**Current Status:** No known vulnerabilities (last checked: November 2025)

---

### 3. Building artifacts
To build source and wheel distributions:

```bash
uv build
```

Artifacts will be created in the `dist/` directory.

---

### Alternative: install dev extras with pip
If you’re not using `uv`, you can still install everything with pip:

```bash
pip install -e ".[dev]"
```

This installs runtime + dev dependencies into your current environment.

---

### Instructions for `conda` environment

1. **Create a development environment**

    This will install the necessary dependencies and the `ariadne-roots` package in editable mode
    ```sh
    mamba create --name ariadne_dev python=3.11 # python 3.11, 3.12, 3.13 are tested in the CI
    ```

2. **Activate the development environment**
    ```sh
    mamba activate ariadne_dev
    ```

3. **Install dev dependencies and source code in editable mode**
    ```bash
    pip install -e ".[dev]"
    ```


## Development Rules
1. **Create a branch for your changes**

    Before making any changes, create a new branch
    ```sh
    git checkout -b your-branch-name
    ```

2. **Code**

    Make your changes. Please make sure your code is readable and documented.

    - The Google style is preferred.
    - Use docstrings with args and returns defined for each function.
    - Typing annotations are preferred.
    - Use comments to explain steps of calculations and algorithms.
    - Use consistent variable names.
        - Please use full words and not letters as variable names so that variables are readable.

3. **Commit often**

    Commit your changes frequently with short, descriptive messages. This helps track progress and makes it easier to identify issues.

    ```sh
    git add <changed_files>
    git commit -m "Short, descriptive commit message"
    ```

4. **Open a pull request**

    Before you make any changes, you can write a descriptive plan of what you intend to do and why.
    Once your changes are ready, push your branch to the remote repository. Provide a clear explanation of what you changed and why.

    ```sh
    git push origin your-branch-name
    ```

    - Go to the repository on GitHub.
    - Click on **Compare & pull request**.
    - Fill in the title and description of your pull request.
    - Click **Create pull request**.

5. **Test your changes**

    Ensure your changes pass all tests and do not break existing functionality.

6. **Request a review**

    In the pull request, request a review from the appropriate team members. Notify them via GitHub.

7. **Merge your changes to main**

    After your code passes review, merge your changes to the `main` branch.

    - Click **Merge pull request** on GitHub.
    - Confirm the merge.

8. **Delete your remote branch**

    Once your changes are merged, delete your remote branch to keep the repository clean.



## Releasing `ariadne-roots`

The GitHub Action workflow `.github/workflows/python-publish.yml` results in the package, `ariadne-roots`, being released at [PyPI](https://pypi.org/project/ariadne-roots/).

To release a new package, follow these instructions:

**Follow contributing instructions above**

1. **Make a new branch to record your changes**
    ```sh
    git checkout -b <your_name>/bump_version_to_<version>
    ```

2. **Modify version**

    The `pyproject.toml` file contains the information for the pip package. Incrementally increase the "version" with each release.

    **Semantic Versioning**

    Semantic versioning (SemVer) is a versioning system that uses the format:
    `MAJOR.MINOR.PATCH`

    - **MAJOR:** Increase when you make incompatible API changes.
    - **MINOR:** Increase when you add functionality in a backward-compatible manner.
    - **PATCH:** Increase when you make backward-compatible bug fixes.

    For example:

    - If the current version is `1.2.3`:
    - A breaking change would result in `2.0.0`.
    - Adding a new feature would result in `1.3.0`.
    - Fixing a bug would result in `1.2.4`.

    Learn more about the rules of semantic versioning [here](https://semver.org).

3. **Commit changes**

    After making the required modifications, commit your changes:
    ```sh
    git add pyproject.toml
    git commit -m "Bump version to <version>"
    git push origin <your_name>/bump_version_to_<version>
    ```

4. **Open a pull request**

    1. Go to the repository on GitHub.
    2. You should see a banner prompting you to compare & create a pull request for your branch. Click it.
    3. Fill in the pull request title and description. For example:
        - **Title:** Bump version to `<version>`
        - **Description:** "This PR updates the version to `<version>` for release."
    4. Click **Create pull request**.

5. **Request a review**

    After creating the pull request, in the right-hand sidebar, click on **Reviewers** and select the appropriate reviewer(s). Notify the reviewer(s) via GitHub.

6. **Merge your changes to `main` after review**

    Once the reviewer approves your pull request, merge it into the `main` branch.

7. **Release to trigger the workflow**

    1. Go to the [release page](https://github.com/jazzsta/AriadneFork/releases).
    2. Draft a new release:
        - Create a new tag with the version number you used in the repository.
        - Have GitHub draft the release notes to include all the changes since the last release.
        - Modify the release name to include `ariadne-roots`, so that it says `ariadne-roots v<version>` like the rest.
    3. Please ask for your release to be reviewed before releasing.

8. **Verify the release**

    Check [PyPI](https://pypi.org/project/ariadne-roots/#history) and the GitHub Actions of our repository to make sure the pip package was created and published successfully.
    - You should see the latest release with the correct version number at pypi.org.
    - The Github Actions should have green checkmarks and not red X's associated with your release.

## Contributors

- Kian Faizi
- Matthieu Platre
- Elizabeth Berrigan
- Stathis Delivorias

## Contact

For any questions or further information, please contact:

- **Matthieu Platre:** [matthieu.platre@inrae.fr](mailto:matthieu.platre@inrae.fr)


## References
<b id="f1">1.</b> Chandrasekhar, Arjun, and Navlakha, Saket. "Neural arbors are Pareto optimal." _Proceedings of the Royal Society B_ 286.1902 (2019): 20182727. https://doi.org/10.1098/rspb.2018.2727 [↩](#a1)

<b id="f2">2.</b> Conn, Adam, et al. "High-resolution laser scanning reveals plant architectures that reflect universal network design principles." _Cell Systems_ 5.1 (2017): 53-62. https://doi.org/10.1016/j.cels.2017.06.017 [↩](#a2)

<b id="f3">3.</b> Conn, Adam, et al. "Network trade-offs and homeostasis in Arabidopsis shoot architectures." _PLOS Computational Biology_ 15.9 (2019): e1007325. https://doi.org/10.1371/journal.pcbi.1007325 [↩](#a3)
