import math
import numpy as np
import random
from scipy.integrate import quad
from scipy.optimize import fsolve


def ln_PDF(D, mu, sig):
    """The standard log-normal probability density function. [cite: 15]"""
    if D <= 0:
        return 0.0
    p = 1 / (D * sig * math.sqrt(2 * math.pi))
    _exp = -((math.log(D) - mu) ** 2) / (2 * sig ** 2)
    return p * math.exp(_exp)


def make_sample(mu, sig, D_min, D_max, f_min, f_max, N=100):
    """Generates N rocks using fsolve to find D. """
    denom = f_max - f_min
    sample_D = []

    for _ in range(N):
        target_p = random.random()

        # Function to solve: F_trunc(D) - P = 0
        def objective(D_val):
            # Ensure we treat the input as a simple number
            val = np.atleast_1d(D_val)[0]

            # Clamp values to prevent fsolve from wandering outside boundaries
            if val <= D_min: return -target_p
            if val >= D_max: return 1.0 - target_p

            # Integral replaces Simpson method [cite: 17]
            integral, _ = quad(ln_PDF, D_min, val, args=(mu, sig))
            return (integral / denom) - target_p

        # fsolve replaces Secant method [cite: 17]
        # Start guess at the midpoint of the screens
        d_root = fsolve(objective, (D_min + D_max) / 2)[0]
        sample_D.append(d_root)

    return sample_D


def main():
    """
    MAE 3403 Gravel Production Simulation. [cite: 3, 5]
    Assumptions: Rocks are spherical. [cite: 8]
    """
    # Defaults based on homework [cite: 11]
    mu, sig = math.log(2), 1.0
    D_Max, D_Min = 1.0, 0.375
    N_samples = 11
    N_size = 100

    print("--- Problem 1: Gravel Simulation ---")
    # Solicit input [cite: 11]
    mu = float(input(f"Mean of ln(D)? ({mu:.3f}): ") or mu)
    sig = float(input(f"Std dev of ln(D)? ({sig:.3f}): ") or sig)
    D_Max = float(input(f"Large aperture (Dmax)? ({D_Max:.3f}): ") or D_Max)
    D_Min = float(input(f"Small aperture (Dmin)? ({D_Min:.3f}): ") or D_Min)

    # Pre-calculate limits for the truncated PDF [cite: 15]
    f_min, _ = quad(ln_PDF, 0, D_Min, args=(mu, sig))
    f_max, _ = quad(ln_PDF, 0, D_Max, args=(mu, sig))

    all_means = []
    # Report sample mean (D) and variance (S2)
    for i in range(N_samples):
        sample = make_sample(mu, sig, D_Min, D_Max, f_min, f_max, N=N_size)
        s_mean = np.mean(sample)
        s_var = np.var(sample, ddof=1)
        all_means.append(s_mean)
        print(f"Sample {i + 1:2}: Mean = {s_mean:.4f}, Var = {s_var:.4f}")

    # Report stats for the sampling mean
    print("-" * 30)
    print(f"Mean of Sampling Means: {np.mean(all_means):.4f}")
    print(f"Variance of Sampling Means: {np.var(all_means, ddof=1):.6f}")


if __name__ == "__main__":
    main()