# Dataset Validation Report

- **File:** `passenger_flow.csv` (2,693,075 bytes)
- **SHA-256:** `04d150c80677520c693b8fd9c876b3c32bdff41199d2531b61a0b12ab7b8e74a`
- **Raw Records:** 33,750 rows × 15 columns
- **Unique Hourly Timestamps:** 28,589 (`5,161` duplicate timestamp rows with `0` target conflicts)
- **Time Span:** `2012-10-02 09:00:00` → `2017-05-17 23:00:00` (median step: 1.0h; gaps > 1h: 2,564; max gap: 7387.0h)

## Origin-Destination Scope Verification

- **OD / Station Identifiers Present:** `False` (columns found: `[]`)
- **Verified Task Type:** **Aggregate Network Hourly Passenger-Flow Forecasting (Single-Series)**
- **Provenance Note:** Schema matches the public hourly traffic/passenger-flow meteorological benchmark (15 columns, Oct 2012 - May 2017, Kelvin temperature, no station IDs or OD adjacency matrices).

## Data Quality & Anomalies Detected

- **Exact Duplicate Rows:** 0
- **Identical Column Pairs:** `[['visibility_in_miles', 'dew_point']]` (`dew_point` is 100% identical to `visibility_in_miles`)
- **`is_holiday` Non-Null Rows:** 43 (recorded only at `00:00:00` on holidays; propagated across full holiday dates during preprocessing)
- **Invalid Temperature (`< 150 K`):** 10 rows (`0.0 K` sensor dropouts)
- **Extreme Rain Outliers (`> 200 mm/h`):** 1 row (`9831.3 mm/h`)
- **Zero Passenger-Flow Targets:** 2 rows (`passenger_flow == 0`)

## Target Variable Summary (`passenger_flow`)

| Count | Mean | Std | Min | 25% | Median | 75% | 95% | Max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 33,750 | 3240.12 | 1991.49 | 0 | 1165.25 | 3335.0 | 4926.00 | 6193.55 | 7280 |
