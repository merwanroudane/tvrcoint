"""
Purchasing Power Parity (PPP) Example

This example demonstrates how to use the tvrcoint library to test
the Purchasing Power Parity hypothesis using time-varying cointegration,
replicating the empirical application from Martins (2015).

PPP Hypothesis:
    The same bundle of goods should have the same real value across countries.
    
    In log form: ln(S_t) + ln(P^f_t) - ln(P^n_t) = stationary
    
    Where:
    - S_t = nominal exchange rate (home currency per unit of foreign currency)
    - P^n_t = domestic price index
    - P^f_t = foreign price index
    
The test:
    H0: Time-invariant cointegration (β constant over time)
    H1: Time-varying cointegration (β_t varies smoothly)
    
Under H0, the PPP relationship is stable over time.
Under H1, market frictions or measurement errors cause time-varying adjustments.
"""

import numpy as np
import pandas as pd
from typing import Optional

# Import from tvrcoint
import sys
sys.path.insert(0, '../src')

from tvrcoint import (
    TVCTest,
    BootstrapTVCTest,
    results_to_latex,
    results_to_markdown
)
from tvrcoint.simulation import generate_cointegrated_data


def generate_ppp_data(
    T: int = 324,
    time_varying: bool = False,
    omega_scale: float = 0.02,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate simulated PPP data.
    
    Parameters
    ----------
    T : int
        Number of observations
    time_varying : bool
        Whether to generate data with time-varying cointegration
    omega_scale : float
        Scale of innovation variance
    seed : int, optional
        Random seed
        
    Returns
    -------
    np.ndarray
        Simulated data of shape (T, 3): [ln(S), ln(P^n), ln(P^f)]
    """
    if seed is not None:
        np.random.seed(seed)
    
    k = 3  # exchange rate, domestic prices, foreign prices
    r = 1  # one cointegrating relationship
    
    # Parameters (similar to empirical values)
    alpha = np.array([[-0.1], [0.05], [0.02]])
    
    if time_varying:
        # Time-varying beta
        beta_0 = np.array([[1.0], [-1.0], [1.0]])
        
        # Generate data with slowly varying beta
        Y = np.zeros((T, k))
        omega = omega_scale * np.eye(k)
        eps = np.random.randn(T, k) @ np.linalg.cholesky(omega).T
        
        for t in range(1, T):
            # Time-varying beta (smooth transition)
            tau = t / T
            beta_t = beta_0.copy()
            beta_t[1, 0] = -1.0 + 0.3 * np.sin(2 * np.pi * tau)  # varying domestic price coef
            beta_t[2, 0] = 1.0 - 0.2 * np.cos(2 * np.pi * tau)   # varying foreign price coef
            
            ec_term = (alpha @ beta_t.T @ Y[t-1]).flatten()
            Y[t] = Y[t-1] + ec_term + eps[t]
        
        return Y
    else:
        # Standard time-invariant cointegration
        beta = np.array([[1.0], [-1.0], [1.0]])  # PPP restriction
        omega = omega_scale * np.eye(k)
        
        return generate_cointegrated_data(T, k, r, alpha, beta, omega=omega, seed=seed)


def run_ppp_example():
    """
    Run the full PPP hypothesis testing example.
    """
    print("=" * 70)
    print("Time-Varying Cointegration Test: PPP Hypothesis")
    print("Based on Bierens & Martins (2010) and Martins (2015)")
    print("=" * 70)
    
    # Generate simulated PPP data
    print("\n--- Generating Simulated PPP Data ---")
    np.random.seed(42)
    
    # Case 1: Time-invariant cointegration (H0 is true)
    print("\nCase 1: Data under H0 (time-invariant cointegration)")
    Y_ti = generate_ppp_data(T=200, time_varying=False, seed=42)
    print(f"Data shape: {Y_ti.shape}")
    
    # Case 2: Time-varying cointegration (H1 is true)
    print("\nCase 2: Data under H1 (time-varying cointegration)")
    Y_tv = generate_ppp_data(T=200, time_varying=True, seed=43)
    print(f"Data shape: {Y_tv.shape}")
    
    # Test parameters
    r = 1   # cointegration rank
    m = 5   # Chebyshev polynomial order
    p = 1   # VAR lag order
    B = 399 # bootstrap replications
    
    # Run tests on time-invariant data
    print("\n" + "=" * 70)
    print("Testing Data Generated Under H0 (Time-Invariant)")
    print("=" * 70)
    
    # Asymptotic test
    print("\n--- Asymptotic LR Test ---")
    tvc_test = TVCTest()
    results_ti_asym = tvc_test.test(Y_ti, r=r, m=m, p=p)
    print(f"LR statistic: {results_ti_asym.statistic:.4f}")
    print(f"df: {results_ti_asym.df}")
    print(f"Asymptotic p-value: {results_ti_asym.pvalue:.4f}")
    
    # Bootstrap test
    print("\n--- Wild Bootstrap Test ---")
    boot_test = BootstrapTVCTest()
    results_ti_boot = boot_test.test(
        Y_ti, r=r, m=m, p=p, 
        method='wild', 
        B=B, 
        seed=100
    )
    print(f"LR statistic: {results_ti_boot.statistic:.4f}")
    print(f"Bootstrap p-value: {results_ti_boot.pvalue_bootstrap:.4f}")
    print(f"Bootstrap 5% CV: {results_ti_boot.critical_values[0.05]:.4f}")
    
    if results_ti_boot.pvalue_bootstrap > 0.05:
        print("\n✓ Correctly fails to reject H0 (time-invariant cointegration)")
    else:
        print("\n✗ Type I error: Incorrectly rejects H0")
    
    # Run tests on time-varying data
    print("\n" + "=" * 70)
    print("Testing Data Generated Under H1 (Time-Varying)")
    print("=" * 70)
    
    # Asymptotic test
    print("\n--- Asymptotic LR Test ---")
    results_tv_asym = tvc_test.test(Y_tv, r=r, m=m, p=p)
    print(f"LR statistic: {results_tv_asym.statistic:.4f}")
    print(f"df: {results_tv_asym.df}")
    print(f"Asymptotic p-value: {results_tv_asym.pvalue:.4f}")
    
    # Bootstrap test
    print("\n--- Wild Bootstrap Test ---")
    results_tv_boot = boot_test.test(
        Y_tv, r=r, m=m, p=p, 
        method='wild', 
        B=B, 
        seed=101
    )
    print(f"LR statistic: {results_tv_boot.statistic:.4f}")
    print(f"Bootstrap p-value: {results_tv_boot.pvalue_bootstrap:.4f}")
    print(f"Bootstrap 5% CV: {results_tv_boot.critical_values[0.05]:.4f}")
    
    if results_tv_boot.pvalue_bootstrap < 0.05:
        print("\n✓ Correctly rejects H0 (detects time-varying cointegration)")
    else:
        print("\n✗ Type II error: Fails to detect time-varying cointegration")
    
    # Test multiple values of m
    print("\n" + "=" * 70)
    print("Testing Multiple Values of m (Chebyshev Order)")
    print("=" * 70)
    
    m_values = [1, 2, 5, 10]
    print("\n--- Time-Invariant Data ---")
    print(f"{'m':<5}{'LR stat':<12}{'p (asym)':<12}{'p (boot)':<12}")
    print("-" * 45)
    
    for m_val in m_values:
        try:
            r_asym = tvc_test.test(Y_ti, r=r, m=m_val, p=p)
            r_boot = boot_test.test(Y_ti, r=r, m=m_val, p=p, method='wild', B=199, seed=m_val)
            print(f"{m_val:<5}{r_asym.statistic:<12.4f}{r_asym.pvalue:<12.4f}{r_boot.pvalue_bootstrap:<12.4f}")
        except Exception as e:
            print(f"{m_val:<5}Error: {e}")
    
    print("\n--- Time-Varying Data ---")
    print(f"{'m':<5}{'LR stat':<12}{'p (asym)':<12}{'p (boot)':<12}")
    print("-" * 45)
    
    for m_val in m_values:
        try:
            r_asym = tvc_test.test(Y_tv, r=r, m=m_val, p=p)
            r_boot = boot_test.test(Y_tv, r=r, m=m_val, p=p, method='wild', B=199, seed=m_val+50)
            print(f"{m_val:<5}{r_asym.statistic:<12.4f}{r_asym.pvalue:<12.4f}{r_boot.pvalue_bootstrap:<12.4f}")
        except Exception as e:
            print(f"{m_val:<5}Error: {e}")
    
    # Publication-ready output
    print("\n" + "=" * 70)
    print("Publication-Ready Output (LaTeX)")
    print("=" * 70)
    print(results_to_latex(results_tv_boot))
    
    print("\n" + "=" * 70)
    print("Publication-Ready Output (Markdown)")
    print("=" * 70)
    print(results_to_markdown(results_tv_boot))
    
    return results_ti_boot, results_tv_boot


if __name__ == "__main__":
    results_ti, results_tv = run_ppp_example()
