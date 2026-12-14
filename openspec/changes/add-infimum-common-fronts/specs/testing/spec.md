## ADDED Requirements

### Requirement: Infimum and Synthetic-Front Tests

The test suite SHALL verify the infimum calculation, the 120-point contract, the wide CSV layout, and the rendered synthetic-front traces.

#### Scenario: Componentwise minimum and inheritance
- **WHEN** infimum tests run on synthetic fronts
- **THEN** they verify the componentwise minima per alpha
- **AND** they verify previous-point inheritance and leading-gap filling

#### Scenario: CSV row and column counts
- **WHEN** the synthetic-front CSV tests run
- **THEN** a single batch is verified to produce 2 rows of 120 columns
- **AND** three batches are verified to produce 8 rows of 120 columns

#### Scenario: Report traces
- **WHEN** rendering tests build the clustering and PERMANOVA/PERMDISP figures
- **THEN** they verify the `Infimum front` trace is present and toggleable
- **AND** they verify dominated points and duplicate coordinates are omitted from plotted traces
- **AND** they verify plotted markers retain alpha/cost hover text
- **AND** they verify each batch common front uses the batch color
- **AND** they verify the synthetic traces do not attach an RSA hover payload
- **AND** they verify the wide infimum CSV still contains all 120 alpha pairs
