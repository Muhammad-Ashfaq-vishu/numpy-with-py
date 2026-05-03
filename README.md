# 📊 Data Analysis & Statistics Toolkit

A clean sample project demonstrating **pure Python** and **NumPy** working together.

## Project Structure

```
data_toolkit/
├── stats.py            # Pure Python — descriptive statistics engine
├── numpy_analysis.py   # NumPy — numerical analysis & ML utilities
├── report.py           # Pure Python — ASCII table / chart renderer
├── main.py             # Full demo: student score analysis
└── tests.py            # Unit tests (no test framework needed)
```

## Quick Start

```bash
pip install numpy
python main.py      # run the full demo
python tests.py     # run unit tests
```

## What Each Module Does

### `stats.py` — Pure Python
| Function | Description |
|---|---|
| `mean`, `median`, `mode` | Central tendency |
| `variance`, `std_dev` | Spread / dispersion |
| `percentile`, `iqr` | Quantile statistics |
| `z_scores` | Standardisation |
| `summarise` | Full five-number summary |

### `numpy_analysis.py` — NumPy
| Function | Description |
|---|---|
| `normalise`, `standardise` | Array scaling |
| `moving_average` | Smoothing via convolution |
| `correlation_matrix` | Pearson correlations |
| `least_squares_fit` | OLS linear regression |
| `r_squared` | Model quality metric |
| `monte_carlo_pi` | π estimation (vectorised) |
| `solve_linear_system` | Exact solver via `np.linalg` |
| `eigen_decompose` | Eigenvalues / eigenvectors |

### `report.py` — Pure Python
| Function | Description |
|---|---|
| `table` | Fixed-width ASCII table |
| `bar_chart` | Horizontal bar chart |
| `scatter` | ASCII scatter plot |
| `box` | Key-value summary box |

## Sample Output

```
============================================================
              STUDENT SCORE ANALYSIS
============================================================

📊 Per-Subject Summary Statistics

+------------+------------+------------+------------+------------+------------+
|  Subject   |    Mean    |   Median   |  Std Dev   |    Min     |    Max     |
+------------+------------+------------+------------+------------+------------+
|    Math    |   72.23    |   72.0     |   15.41    |    45      |    99      |
...
```

## Concepts Demonstrated

- **Pure Python**: `math.fsum` for compensated summation, generators, type hints, docstrings
- **NumPy**: broadcasting, `np.linalg`, `np.random.default_rng`, vectorised operations
- **Software design**: separation of concerns, single-responsibility modules
- **Testing**: lightweight assertion-based tests with clear pass/fail output
