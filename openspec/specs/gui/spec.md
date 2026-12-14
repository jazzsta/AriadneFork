# gui Specification

## Purpose
Define the Analyzer GUI's progress feedback, layout stability, and analysis-option clarity.
## Requirements
### Requirement: Analysis Progress Feedback

The Analyzer GUI SHALL provide visual feedback to users during the analysis process so they can see the application is actively working.

#### Scenario: Analysis status shown at start
- **WHEN** user initiates analysis of one or more files
- **THEN** the GUI SHALL immediately display "Analyzing N file(s)..." where N is the count of selected files
- **AND** the GUI SHALL remain responsive (not appear frozen)

#### Scenario: Current file list updates during analysis
- **WHEN** the analysis loop begins processing each file
- **THEN** the GUI SHALL update the "Current files" display to show each filename as it is processed
- **AND** the display SHALL update in real-time (not batch at the end)

#### Scenario: GUI remains responsive during long analysis
- **WHEN** analysis is running on multiple files
- **THEN** the GUI event loop SHALL be allowed to process updates via `update_idletasks()`
- **AND** the interface SHALL not appear frozen or unresponsive

### Requirement: Determinate Front-Generation Progress

The Analyzer GUI SHALL report percentage progress during 2D and 3D Pareto front generation.

#### Scenario: 2D front progress
- **WHEN** a 2D excess-over-best front is generated
- **THEN** the loading window displays the current alpha value and a percentage based on completed alpha values

#### Scenario: 3D front progress
- **WHEN** a 3D path-tortuosity front is generated
- **THEN** the loading window displays the current `(alpha, beta)` combination and a percentage based on completed valid combinations

### Requirement: Stable Layout During Analysis

The Analyzer GUI layout SHALL remain stable when the file list display updates, preventing visual artifacts from widget position shifts.

#### Scenario: Button position remains fixed during text updates
- **WHEN** the analysis status label text changes (adding filenames)
- **THEN** the "Load file(s)" button SHALL NOT move or shift position
- **AND** no visual duplication or ghosting artifacts SHALL appear

#### Scenario: Left panel has fixed width
- **WHEN** the Analyzer GUI is displayed
- **THEN** the left panel containing the Load button SHALL have a fixed width
- **AND** the left panel width SHALL NOT change when the right panel content changes

#### Scenario: Text does not overlap button
- **WHEN** the file list display shows many filenames
- **THEN** the text content SHALL NOT overlap or cover the Load button
- **AND** the left and right panels SHALL be visually separated

### Requirement: Clean Visual Layout

The Analyzer GUI SHALL have a clean, professional appearance with properly aligned text and adequate spacing.

#### Scenario: File list text is left-aligned
- **WHEN** the file list display shows filenames
- **THEN** the text SHALL be aligned to the top-left of the display area (not centered)
- **AND** multi-line text SHALL be left-justified

#### Scenario: Adequate padding between panels
- **WHEN** the Analyzer GUI is displayed
- **THEN** the right panel SHALL have padding to separate content from edges
- **AND** the visual layout SHALL appear balanced and professional

#### Scenario: Appropriately sized window
- **WHEN** the Analyzer GUI is displayed
- **THEN** the window size SHALL be compact and appropriate for the content
- **AND** the window SHALL NOT have excessive empty space

### Requirement: 3D Pareto Option Label Clarity

The Analyzer UI 3D Pareto checkbox SHALL clearly indicate that enabling 3D analysis adds path tortuosity as an additional optimization dimension.

The label text SHALL be: "Add path tortuosity to Pareto (3D, slower)"

#### Scenario: User sees descriptive 3D option label
- **GIVEN** the user opens the Analyzer scale configuration dialog
- **WHEN** the 3D Pareto checkbox is displayed
- **THEN** the checkbox label reads "Add path tortuosity to Pareto (3D, slower)"
- **AND** the user understands that 3D adds path tortuosity analysis

### Requirement: Synthetic-Front Legend Interaction

The Analyzer reports SHALL expose every synthetic infimum and batch common front as its own legend entry so the user can toggle it together with the other report layers.

#### Scenario: Toggle an infimum front
- **GIVEN** a clustering or PERMANOVA/PERMDISP report with an infimum trace
- **WHEN** the user clicks the `Infimum front` legend entry
- **THEN** the trace is hidden or shown without changing the RSA points

#### Scenario: Toggle a batch common front
- **GIVEN** a multi-batch report with a batch common-front trace
- **WHEN** the user clicks that batch's common-front legend entry
- **THEN** only that synthetic front is hidden or shown

#### Scenario: Inspect the alpha of a synthetic point
- **GIVEN** a synthetic front with non-dominated alpha markers
- **WHEN** the user hovers over one marker
- **THEN** the native hover label shows the alpha value
- **AND** it shows the length and travel ratios
- **AND** no RSA tree panel opens

### Requirement: Equal-Axis HTML Plot Toggle

Common-space interactive HTML plots SHALL default to equal x/y data scaling and SHALL provide an **Equal axes** button to toggle independent axis scaling. This applies to clustering, PERMANOVA/PERMDISP, Pareto, and sampling HTML reports.

#### Scenario: Default equal scaling
- **GIVEN** an interactive common-space HTML plot
- **WHEN** the plot loads
- **THEN** the y axis is anchored to the x axis with a scale ratio of 1
- **AND** the **Equal axes** button reports `ON`

#### Scenario: Disabling equal scaling
- **GIVEN** an interactive HTML plot with equal scaling enabled
- **WHEN** the user clicks the **Equal axes** button
- **THEN** the axis anchor is removed
- **AND** both axes autorange independently
- **AND** the button reports `OFF`

#### Scenario: Re-enabling equal scaling
- **GIVEN** an interactive HTML plot with independent axis scaling
- **WHEN** the user clicks the **Equal axes** button again
- **THEN** the y axis is anchored to the x axis with a scale ratio of 1
- **AND** the button reports `ON`

