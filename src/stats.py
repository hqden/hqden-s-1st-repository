import numpy as np


def bootstrap_median(values, n_boot=2000, seed=42):
    """95% бутстрап-интервал для медианы."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype="float64")
    values = values[~np.isnan(values)]
    n = len(values)
    medians = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        medians[i] = np.median(sample)
    return np.percentile(medians, [2.5, 97.5])


def bootstrap_diff_medians(a, b, n_boot=2000, seed=42):
    """95% бутстрап-интервал для разности медиан (a - b)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = np.median(sa) - np.median(sb)
    return np.percentile(diffs, [2.5, 97.5])
