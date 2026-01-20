"""
Synthetic Data Example

This example demonstrates the basic usage of the tvrcoint library
with synthetically generated cointegrated data.
"""

import numpy as np
import sys
sys.path.insert(0, '../src')

from tvrcoint import (
    TVCTest,
    BootstrapTVCTest,
    TVVECM
)
from tvrcoint.simulation import (
    generate_cointegrated_data,
    dgp_bm,
    dgp_js,
    dgp_ey
)
from tvrcoint.chebyshev import chebyshev_polynomials, verify_orthonormality


def example_chebyshev_polynomials():
    """
    Example: Chebyshev Time Polynomials
    """
    print("=" * 60)
    print("Example 1: Chebyshev Time Polynomials")
    print("=" * 60)
    
    T = 100
    m = 3
    
    # Compute Chebyshev polynomials
    P = chebyshev_polynomials(m, T)
    
    print(f"\nChebyshev polynomials P_{{i,T}}(t) for m={m}, T={T}")
    print(f"P shape: {P.shape}")
    print(f"\nFirst 5 values of each polynomial:")
    for i in range(m + 1):
        print(f"  P_{i}: {P[i, :5]}")
    
    # Verify orthonormality
    is_orthonormal = verify_orthonormality(m, T)
    print(f"\nOrthonormality check: {'PASSED' if is_orthonormal else 'FAILED'}")
    
    # Show inner products
    print("\nInner product matrix (should be identity):")
    inner_prod = (1/T) * P @ P.T
    print(np.round(inner_prod, 4))


def example_vecm_estimation():
    """
    Example: TV-VECM Estimation
    """
    print("\n" + "=" * 60)
    print("Example 2: Time-Varying VECM Estimation")
    print("=" * 60)
    
    # Generate bivariate cointegrated data
    np.random.seed(42)
    T, k, r = 200, 2, 1
    
    Y = dgp_bm(T, k=k, p=2, seed=42)
    
    print(f"\nGenerated data: T={T}, k={k}")
    print(f"Data shape: {Y.shape}")
    print(f"First 5 observations:\n{Y[:5]}")
    
    # Fit standard VECM (m=0)
    print("\n--- Standard VECM (m=0) ---")
    model = TVVECM()
    results_0 = model.fit(Y, r=r, m=0, p=2, include_drift=True)
    
    print(f"Log-likelihood: {results_0.log_likelihood:.4f}")
    print(f"Eigenvalues: {results_0.eigenvalues[:r]}")
    print(f"Alpha:\n{results_0.alpha}")
    print(f"Beta:\n{results_0.beta}")
    
    # Fit TV-VECM (m=2)
    print("\n--- Time-Varying VECM (m=2) ---")
    results_2 = model.fit(Y, r=r, m=2, p=2, include_drift=True)
    
    print(f"Log-likelihood: {results_2.log_likelihood:.4f}")
    print(f"Eigenvalues: {results_2.eigenvalues[:r]}")
    print(f"Xi (Chebyshev coefficients):\n{results_2.xi}")


def example_lr_test():
    """
    Example: LR Test for Time-Varying Cointegration
    """
    print("\n" + "=" * 60)
    print("Example 3: LR Test for Time-Varying Cointegration")
    print("=" * 60)
    
    # Generate data under H0 (time-invariant)
    np.random.seed(123)
    T, k, r = 200, 3, 1
    Y = dgp_js(T, k=k, seed=123)
    
    print(f"\nData: T={T}, k={k}, r={r}")
    
    # Asymptotic test
    print("\n--- Asymptotic LR Test ---")
    test = TVCTest()
    
    for m in [1, 2, 5]:
        results = test.test(Y, r=r, m=m, p=1)
        df = m * k * r
        print(f"m={m}: LR={results.statistic:8.4f}, df={df:3d}, p-value={results.pvalue:.4f}")
    
    # Full summary for m=5
    print("\n--- Detailed Results (m=5) ---")
    results = test.test(Y, r=r, m=5, p=1)
    print(results.summary())


def example_bootstrap_test():
    """
    Example: Bootstrap Test for Time-Varying Cointegration
    """
    print("\n" + "=" * 60)
    print("Example 4: Bootstrap Test (Wild Bootstrap)")
    print("=" * 60)
    
    # Generate data
    np.random.seed(456)
    T, k, r = 150, 2, 1
    Y = dgp_bm(T, k=k, p=2, seed=456)
    
    print(f"\nData: T={T}, k={k}, r={r}")
    print(f"Using Wild Bootstrap with B=399 replications")
    
    # Bootstrap test
    test = BootstrapTVCTest()
    
    print("\n--- Results by m ---")
    print(f"{'m':<4}{'LR stat':<10}{'p(asym)':<10}{'p(boot)':<10}{'Decision':<15}")
    print("-" * 50)
    
    for m in [1, 2, 5]:
        results = test.test(
            Y, r=r, m=m, p=2, 
            method='wild', 
            B=399, 
            seed=m*100
        )
        
        if results.pvalue_bootstrap < 0.05:
            decision = "Reject H0"
        else:
            decision = "Fail to reject"
        
        print(f"{m:<4}{results.statistic:<10.4f}"
              f"{results.pvalue_asymptotic:<10.4f}"
              f"{results.pvalue_bootstrap:<10.4f}"
              f"{decision:<15}")
    
    # Detailed results for m=5
    print("\n--- Detailed Bootstrap Results (m=5) ---")
    results = test.test(Y, r=r, m=5, p=2, method='wild', B=399, seed=500)
    print(results.summary())


def example_compare_wild_iid():
    """
    Example: Compare Wild vs i.i.d. Bootstrap
    """
    print("\n" + "=" * 60)
    print("Example 5: Wild Bootstrap vs i.i.d. Bootstrap")
    print("=" * 60)
    
    np.random.seed(789)
    T, k, r, m, p = 100, 3, 1, 5, 1
    Y = dgp_js(T, k=k, seed=789)
    
    print(f"\nData: T={T}, k={k}, r={r}, m={m}, p={p}")
    
    test = BootstrapTVCTest()
    
    # Wild bootstrap
    print("\n--- Wild Bootstrap ---")
    results_wild = test.test(Y, r=r, m=m, p=p, method='wild', B=399, seed=10)
    print(f"LR statistic: {results_wild.statistic:.4f}")
    print(f"Bootstrap p-value: {results_wild.pvalue_bootstrap:.4f}")
    print(f"5% Critical Value: {results_wild.critical_values[0.05]:.4f}")
    
    # i.i.d. bootstrap
    print("\n--- i.i.d. Bootstrap ---")
    results_iid = test.test(Y, r=r, m=m, p=p, method='iid', B=399, seed=10)
    print(f"LR statistic: {results_iid.statistic:.4f}")
    print(f"Bootstrap p-value: {results_iid.pvalue_bootstrap:.4f}")
    print(f"5% Critical Value: {results_iid.critical_values[0.05]:.4f}")
    
    print("\n--- Comparison ---")
    print(f"Wild bootstrap p-value:  {results_wild.pvalue_bootstrap:.4f}")
    print(f"i.i.d. bootstrap p-value: {results_iid.pvalue_bootstrap:.4f}")
    print(f"Asymptotic p-value:      {results_wild.pvalue_asymptotic:.4f}")
    
    print("\nNote: Wild bootstrap is recommended for heteroskedastic errors.")
    print("      i.i.d. bootstrap is suitable for i.i.d. Gaussian errors.")


def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("TVRCoint Library - Synthetic Data Examples")
    print("Time-Varying Cointegration Tests")
    print("=" * 70)
    
    example_chebyshev_polynomials()
    example_vecm_estimation()
    example_lr_test()
    example_bootstrap_test()
    example_compare_wild_iid()
    
    print("\n" + "=" * 70)
    print("All Examples Completed")
    print("=" * 70)


if __name__ == "__main__":
    main()
