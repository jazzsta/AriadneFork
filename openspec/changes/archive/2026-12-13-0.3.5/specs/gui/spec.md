## MODIFIED Requirements

### Requirement: Determinate Front-Generation Progress

The Analyzer GUI SHALL report percentage progress during 2D and 3D Pareto front generation.

#### Scenario: 2D front progress
- **WHEN** a 2D excess-over-best front is generated
- **THEN** the loading window displays the current alpha value and a percentage based on completed alpha values

#### Scenario: 3D front progress
- **WHEN** a 3D path-tortuosity front is generated
- **THEN** the loading window displays the current `(alpha, beta)` combination and a percentage based on completed valid combinations
