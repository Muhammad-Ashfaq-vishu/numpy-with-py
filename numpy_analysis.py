import numpy as np


# ── 1. Array Utilities ──────────────────────────────────────────────────────

def normalise(arr: np.ndarray) -> np.ndarray:
    """Min-max normalisation to [0, 1]."""
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo) if hi != lo else np.zeros_like(arr, dtype=float)


def standardise(arr: np.ndarray) -> np.ndarray:
    """Z-score standardisation (zero mean, unit variance)."""
    return (arr - arr.mean()) / arr.std(ddof=1)


def moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    """Simple moving average via convolution."""
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


# ── 2. Linear Algebra ───────────────────────────────────────────────────────

def correlation_matrix(data: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix for a 2-D array (rows = observations)."""
    return np.corrcoef(data, rowvar=False)


def covariance_matrix(data: np.ndarray) -> np.ndarray:
    return np.cov(data, rowvar=False)


def least_squares_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """
    Ordinary Least Squares: fit y = slope*x + intercept.
    Returns (slope, intercept).
    """
    A = np.column_stack([x, np.ones_like(x)])
    result, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope, intercept = result
    return float(slope), float(intercept)


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R²."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot != 0 else 1.0


# ── 3. Signal / Random ──────────────────────────────────────────────────────

def generate_synthetic_data(
    n: int = 200,
    noise_std: float = 5.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    y = 3x + 7 + Gaussian noise  (a classic regression toy dataset).
    Returns (x, y).
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 50, n)
    y = 3 * x + 7 + rng.normal(0, noise_std, n)
    return x, y


def histogram_bins(arr: np.ndarray, bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return (counts, bin_edges) for a quick histogram."""
    return np.histogram(arr, bins=bins)


def monte_carlo_pi(n_samples: int = 1_000_000, seed: int = 0) -> float:
    """Estimate π via Monte Carlo sampling."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, (n_samples, 2))
    inside = np.sum(pts[:, 0] ** 2 + pts[:, 1] ** 2 <= 1)
    return 4 * inside / n_samples


# ── 4. Matrix Operations ────────────────────────────────────────────────────

def solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve Ax = b using numpy's solver."""
    return np.linalg.solve(A, b)


def eigen_decompose(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (eigenvalues, eigenvectors) sorted by descending eigenvalue."""
    vals, vecs = np.linalg.eigh(matrix)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]
