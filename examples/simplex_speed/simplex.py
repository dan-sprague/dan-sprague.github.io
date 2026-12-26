# Projection onto the probability simplex (Duchi et al. 2008), timed.
# Prints CSV rows: language,variant,n,microseconds
import time

import numpy as np


def project_to_simplex_loop(y):
    mu = np.sort(y)[::-1]

    rho = 1
    current_sum = 0.0
    sum_at_rho = 0.0

    for j in range(1, len(mu) + 1):
        current_sum += mu[j - 1]

        if mu[j - 1] + (1 / j) * (1 - current_sum) > 0:
            rho = j
            sum_at_rho = current_sum

    lam = (1 / rho) * (1 - sum_at_rho)

    return np.maximum(y + lam, 0)


def project_to_simplex_vectorised(y):
    mu = np.sort(y)[::-1]
    cumulative = np.cumsum(mu)
    j = np.arange(1, len(y) + 1)
    rho = np.nonzero(mu + (1 - cumulative) / j > 0)[0][-1]
    lam = (1 - cumulative[rho]) / (rho + 1)
    return np.maximum(y + lam, 0)


def sort_only(y):
    return np.sort(y)[::-1]


def time_us(f, y):
    """Best of 5 batches; each batch does about 2 million elements of work."""
    reps = max(1, 2_000_000 // len(y))
    f(y)  # warm-up
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(reps):
            f(y)
        best = min(best, (time.perf_counter() - t0) / reps * 1e6)
    return best


for n in (10**2, 10**3, 10**4, 10**5, 10**6):
    y = 2 * np.sin(np.arange(1, n + 1))
    assert np.allclose(project_to_simplex_loop(y), project_to_simplex_vectorised(y))
    for variant, f in (("loop", project_to_simplex_loop),
                       ("vectorised", project_to_simplex_vectorised),
                       ("sort_only", sort_only)):
        print(f"python,{variant},{n},{time_us(f, y):.3f}")
