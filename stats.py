from math import sqrt, fsum


def mean(data: list[float]) -> float:
    """Arithmetic mean using compensated summation."""
    if not data:
        raise ValueError("Cannot compute mean of empty list")
    return fsum(data) / len(data)


def median(data: list[float]) -> float:
    """Middle value of sorted data."""
    if not data:
        raise ValueError("Cannot compute median of empty list")
    s = sorted(data)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def variance(data: list[float], ddof: int = 0) -> float:
    """Population (ddof=0) or sample (ddof=1) variance."""
    n = len(data)
    if n <= ddof:
        raise ValueError(f"Need more than {ddof} data point(s)")
    mu = mean(data)
    return fsum((x - mu) ** 2 for x in data) / (n - ddof)


def std_dev(data: list[float], ddof: int = 0) -> float:
    return sqrt(variance(data, ddof))


def mode(data: list) -> list:
    """Returns all modes (handles multimodal data)."""
    if not data:
        raise ValueError("Cannot compute mode of empty list")
    freq: dict = {}
    for x in data:
        freq[x] = freq.get(x, 0) + 1
    max_freq = max(freq.values())
    return sorted(k for k, v in freq.items() if v == max_freq)


def percentile(data: list[float], p: float) -> float:
    """Compute the p-th percentile (0–100) using linear interpolation."""
    if not 0 <= p <= 100:
        raise ValueError("Percentile must be between 0 and 100")
    s = sorted(data)
    n = len(s)
    idx = (p / 100) * (n - 1)
    lo, hi = int(idx), min(int(idx) + 1, n - 1)
    return s[lo] + (idx - lo) * (s[hi] - s[lo])


def iqr(data: list[float]) -> float:
    """Interquartile range (Q3 - Q1)."""
    return percentile(data, 75) - percentile(data, 25)


def z_scores(data: list[float]) -> list[float]:
    """Standardise each value to its z-score."""
    mu, sigma = mean(data), std_dev(data, ddof=1)
    if sigma == 0:
        return [0.0] * len(data)
    return [(x - mu) / sigma for x in data]


def summarise(data: list[float]) -> dict:
    """Full five-number summary + extra stats."""
    return {
        "n":       len(data),
        "min":     min(data),
        "q1":      round(percentile(data, 25), 4),
        "median":  round(median(data), 4),
        "q3":      round(percentile(data, 75), 4),
        "max":     max(data),
        "mean":    round(mean(data), 4),
        "std_dev": round(std_dev(data, ddof=1), 4),
        "iqr":     round(iqr(data), 4),
        "mode":    mode(data),
    }
