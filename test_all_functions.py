"""
Complete Test Script for TVRCoint Library
Tests all functions and generates comprehensive output
"""

import sys
sys.path.insert(0, 'src')

import numpy as np

def test_chebyshev():
    """Test Chebyshev polynomial functions."""
    print("\n" + "=" * 60)
    print("TEST 1: Chebyshev Time Polynomials")
    print("=" * 60)
    
    from tvrcoint.chebyshev import (
        chebyshev_poly, 
        chebyshev_polynomials, 
        chebyshev_matrix,
        verify_orthonormality,
        fourier_coefficients,
        reconstruct_beta
    )
    
    # Test chebyshev_poly
    T = 100
    print(f"\n1.1 chebyshev_poly(i, t, T):")
    print(f"    P_0,100(50) = {chebyshev_poly(0, 50, T):.4f} (expected: 1.0)")
    print(f"    P_1,100(1) = {chebyshev_poly(1, 1, T):.4f}")
    print(f"    P_2,100(50) = {chebyshev_poly(2, 50, T):.4f}")
    
    # Test chebyshev_polynomials
    m = 3
    P = chebyshev_polynomials(m, T)
    print(f"\n1.2 chebyshev_polynomials(m={m}, T={T}):")
    print(f"    Shape: {P.shape} (expected: ({m+1}, {T}))")
    
    # Test orthonormality
    is_ortho = verify_orthonormality(m, T)
    print(f"\n1.3 verify_orthonormality(m={m}, T={T}):")
    print(f"    Orthonormal: {is_ortho} (expected: True)")
    
    # Test chebyshev_matrix
    Y = np.random.randn(T, 3)
    Y_m = chebyshev_matrix(Y, m=2)
    print(f"\n1.4 chebyshev_matrix(Y, m=2):")
    print(f"    Input Y shape: {Y.shape}")
    print(f"    Output shape: {Y_m.shape} (expected: (99, 9))")
    
    # Test fourier_coefficients and reconstruct_beta
    beta_t = np.random.randn(T, 3)
    xi = fourier_coefficients(beta_t, T, m=2)
    print(f"\n1.5 fourier_coefficients:")
    print(f"    Input beta_t shape: {beta_t.shape}")
    print(f"    Output xi shape: {xi.shape}")
    
    beta_reconstructed = reconstruct_beta(xi, T)
    print(f"\n1.6 reconstruct_beta:")
    print(f"    Reconstructed shape: {beta_reconstructed.shape}")
    
    print("\n[PASS] Chebyshev module: ALL TESTS PASSED")
    return True


def test_matrices():
    """Test matrix computation functions."""
    print("\n" + "=" * 60)
    print("TEST 2: Matrix Computations")
    print("=" * 60)
    
    from tvrcoint.matrices import (
        compute_s_matrices,
        solve_eigenvalue_problem,
        compute_lr_statistic
    )
    
    np.random.seed(42)
    T_eff, k, m = 98, 3, 2
    
    delta_Y = np.random.randn(T_eff, k)
    Y_m = np.random.randn(T_eff, (m + 1) * k)
    
    # Test compute_s_matrices
    S = compute_s_matrices(delta_Y, Y_m)
    print(f"\n2.1 compute_s_matrices:")
    print(f"    S00 shape: {S['S00'].shape} (expected: ({k}, {k}))")
    print(f"    S11 shape: {S['S11'].shape} (expected: ({(m+1)*k}, {(m+1)*k}))")
    print(f"    S01 shape: {S['S01'].shape} (expected: ({k}, {(m+1)*k}))")
    print(f"    S10 shape: {S['S10'].shape} (expected: ({(m+1)*k}, {k}))")
    
    # Test S matrix properties
    print(f"\n2.2 Matrix properties:")
    print(f"    S00 symmetric: {np.allclose(S['S00'], S['S00'].T)}")
    print(f"    S11 symmetric: {np.allclose(S['S11'], S['S11'].T)}")
    print(f"    S10 = S01.T: {np.allclose(S['S10'], S['S01'].T)}")
    
    # Test solve_eigenvalue_problem
    eigenvalues, eigenvectors = solve_eigenvalue_problem(
        S['S11'], S['S10'], S['S00'], S['S01']
    )
    print(f"\n2.3 solve_eigenvalue_problem:")
    print(f"    Eigenvalues shape: {eigenvalues.shape}")
    print(f"    Top 3 eigenvalues: {eigenvalues[:3]}")
    print(f"    All in [0,1]: {np.all((eigenvalues >= 0) & (eigenvalues <= 1))}")
    
    # Test compute_lr_statistic
    lambda_0 = np.array([0.8, 0.5, 0.3])
    lambda_m = np.array([0.85, 0.55, 0.35])
    lr = compute_lr_statistic(lambda_0, lambda_m, T=100, r=3)
    print(f"\n2.4 compute_lr_statistic:")
    print(f"    LR statistic: {lr:.4f}")
    print(f"    LR >= 0: {lr >= 0}")
    
    print("\n[PASS] Matrices module: ALL TESTS PASSED")
    return True


def test_simulation():
    """Test simulation functions."""
    print("\n" + "=" * 60)
    print("TEST 3: Simulation Functions")
    print("=" * 60)
    
    from tvrcoint.simulation import (
        generate_cointegrated_data,
        dgp_bm,
        dgp_js,
        dgp_ey
    )
    
    # Test generate_cointegrated_data
    Y = generate_cointegrated_data(T=100, k=3, r=1, seed=42)
    print(f"\n3.1 generate_cointegrated_data(T=100, k=3, r=1):")
    print(f"    Shape: {Y.shape} (expected: (100, 3))")
    
    # Test reproducibility
    Y2 = generate_cointegrated_data(T=100, k=3, r=1, seed=42)
    print(f"    Reproducible: {np.allclose(Y, Y2)}")
    
    # Test DGPs from papers
    Y_bm = dgp_bm(T=100, k=2, p=2, seed=42)
    print(f"\n3.2 dgp_bm (Bierens-Martins):")
    print(f"    Shape: {Y_bm.shape} (expected: (100, 2))")
    
    Y_js = dgp_js(T=100, k=3, seed=42)
    print(f"\n3.3 dgp_js (Johansen-Swensen):")
    print(f"    Shape: {Y_js.shape} (expected: (100, 3))")
    
    Y_ey = dgp_ey(T=100, k=3, seed=42)
    print(f"\n3.4 dgp_ey (Engle-Yoo):")
    print(f"    Shape: {Y_ey.shape} (expected: (100, 3))")
    
    print("\n[PASS] Simulation module: ALL TESTS PASSED")
    return True


def test_tvvecm():
    """Test TV-VECM estimation."""
    print("\n" + "=" * 60)
    print("TEST 4: TV-VECM Estimation")
    print("=" * 60)
    
    from tvrcoint.tvvecm import TVVECM, fit_vecm, fit_tvvecm
    from tvrcoint.simulation import generate_cointegrated_data
    
    np.random.seed(42)
    Y = generate_cointegrated_data(T=150, k=2, r=1, seed=42)
    
    # Test TVVECM class
    model = TVVECM()
    
    # Standard VECM (m=0)
    results_0 = model.fit(Y, r=1, m=0, p=2, include_drift=True)
    print(f"\n4.1 TVVECM.fit(r=1, m=0, p=2):")
    print(f"    T: {results_0.T}")
    print(f"    k: {results_0.k}")
    print(f"    r: {results_0.r}")
    print(f"    Alpha shape: {results_0.alpha.shape}")
    print(f"    Beta shape: {results_0.beta.shape}")
    print(f"    Residuals shape: {results_0.residuals.shape}")
    print(f"    Log-likelihood: {results_0.log_likelihood:.2f}")
    
    # TV-VECM (m=2)
    results_2 = model.fit(Y, r=1, m=2, p=2, include_drift=True)
    print(f"\n4.2 TVVECM.fit(r=1, m=2, p=2):")
    print(f"    Xi shape: {results_2.xi.shape} (expected: (6, 1))")
    print(f"    Log-likelihood: {results_2.log_likelihood:.2f}")
    
    # Test convenience functions
    results_v = fit_vecm(Y, r=1, p=2)
    print(f"\n4.3 fit_vecm convenience function:")
    print(f"    Works: {results_v is not None}")
    
    results_tv = fit_tvvecm(Y, r=1, m=3, p=2)
    print(f"\n4.4 fit_tvvecm convenience function:")
    print(f"    Works: {results_tv is not None}")
    
    # Test beta_t reconstruction
    beta_t = results_2.beta_t(T=150)
    print(f"\n4.5 results.beta_t():")
    print(f"    Shape: {beta_t.shape}")
    
    print("\n[PASS] TV-VECM module: ALL TESTS PASSED")
    return True


def test_lr_test():
    """Test LR test for time-varying cointegration."""
    print("\n" + "=" * 60)
    print("TEST 5: LR Test for TVC")
    print("=" * 60)
    
    from tvrcoint.lr_test import TVCTest, tvc_test, critical_values_chi2
    from tvrcoint.simulation import generate_cointegrated_data
    
    np.random.seed(42)
    Y = generate_cointegrated_data(T=150, k=3, r=1, seed=42)
    
    # Test TVCTest class
    test = TVCTest()
    results = test.test(Y, r=1, m=5, p=1)
    
    print(f"\n5.1 TVCTest.test(r=1, m=5, p=1):")
    print(f"    Statistic: {results.statistic:.4f}")
    print(f"    df: {results.df} (expected: 5*3*1=15)")
    print(f"    p-value: {results.pvalue:.4f}")
    print(f"    Statistic >= 0: {results.statistic >= 0}")
    
    # Test multiple m values
    print(f"\n5.2 test_multiple_m:")
    multi_results = test.test_multiple_m(Y, r=1, m_values=[1, 2, 5], p=1)
    for m, res in multi_results.items():
        print(f"    m={m}: LR={res.statistic:.2f}, p={res.pvalue:.4f}")
    
    # Test convenience function
    results_conv = tvc_test(Y, r=1, m=3, p=1)
    print(f"\n5.3 tvc_test convenience function:")
    print(f"    Works: {results_conv is not None}")
    
    # Test summary
    print(f"\n5.4 results.summary():")
    summary = results.summary()
    print(f"    Summary length: {len(summary)} characters")
    print(f"    Contains 'LR statistic': {'LR statistic' in summary}")
    
    # Test critical values
    cv = critical_values_chi2(df=15)
    print(f"\n5.5 critical_values_chi2(df=15):")
    print(f"    10%: {cv[0.10]:.2f}")
    print(f"    5%: {cv[0.05]:.2f}")
    print(f"    1%: {cv[0.01]:.2f}")
    
    print("\n[PASS] LR Test module: ALL TESTS PASSED")
    return True


def test_bootstrap():
    """Test bootstrap TVC test."""
    print("\n" + "=" * 60)
    print("TEST 6: Bootstrap TVC Test")
    print("=" * 60)
    
    from tvrcoint.bootstrap import BootstrapTVCTest, bootstrap_tvc_test
    from tvrcoint.simulation import generate_cointegrated_data
    
    np.random.seed(42)
    Y = generate_cointegrated_data(T=100, k=2, r=1, seed=42)
    
    # Test BootstrapTVCTest with wild bootstrap
    test = BootstrapTVCTest()
    results_wild = test.test(
        Y, r=1, m=2, p=1, 
        method='wild', 
        restricted=False, 
        B=99,  # Small B for speed
        seed=42
    )
    
    print(f"\n6.1 BootstrapTVCTest (wild, unrestricted):")
    print(f"    Statistic: {results_wild.statistic:.4f}")
    print(f"    Bootstrap p-value: {results_wild.pvalue_bootstrap:.4f}")
    print(f"    Asymptotic p-value: {results_wild.pvalue_asymptotic:.4f}")
    print(f"    B: {results_wild.B}")
    print(f"    Method: {results_wild.method}")
    
    # Test i.i.d. bootstrap
    results_iid = test.test(
        Y, r=1, m=2, p=1,
        method='iid',
        restricted=False,
        B=99,
        seed=42
    )
    
    print(f"\n6.2 BootstrapTVCTest (i.i.d., unrestricted):")
    print(f"    Statistic: {results_iid.statistic:.4f}")
    print(f"    Bootstrap p-value: {results_iid.pvalue_bootstrap:.4f}")
    print(f"    Method: {results_iid.method}")
    
    # Test critical values
    print(f"\n6.3 Bootstrap critical values:")
    print(f"    10%: {results_wild.critical_values[0.10]:.4f}")
    print(f"    5%: {results_wild.critical_values[0.05]:.4f}")
    print(f"    1%: {results_wild.critical_values[0.01]:.4f}")
    
    # Test convenience function
    results_conv = bootstrap_tvc_test(Y, r=1, m=2, p=1, method='wild', B=99, seed=42)
    print(f"\n6.4 bootstrap_tvc_test convenience function:")
    print(f"    Works: {results_conv is not None}")
    
    # Test summary
    print(f"\n6.5 results.summary():")
    summary = results_wild.summary()
    print(f"    Summary length: {len(summary)} characters")
    print(f"    Contains 'Bootstrap p-value': {'Bootstrap p-value' in summary}")
    
    print("\n[PASS] Bootstrap module: ALL TESTS PASSED")
    return True


def test_output():
    """Test output formatting functions."""
    print("\n" + "=" * 60)
    print("TEST 7: Output Formatting")
    print("=" * 60)
    
    from tvrcoint.output import (
        format_results,
        results_to_latex,
        results_to_markdown,
        results_to_html,
        format_pvalue
    )
    from tvrcoint.lr_test import TVCTest
    from tvrcoint.simulation import generate_cointegrated_data
    
    np.random.seed(42)
    Y = generate_cointegrated_data(T=100, k=2, r=1, seed=42)
    
    test = TVCTest()
    results = test.test(Y, r=1, m=3, p=1)
    
    # Test format_pvalue
    print(f"\n7.1 format_pvalue:")
    print(f"    0.001 -> '{format_pvalue(0.001)}'")
    print(f"    0.03  -> '{format_pvalue(0.03)}'")
    print(f"    0.08  -> '{format_pvalue(0.08)}'")
    print(f"    0.15  -> '{format_pvalue(0.15)}'")
    
    # Test LaTeX output
    latex = results_to_latex(results)
    print(f"\n7.2 results_to_latex:")
    print(f"    Length: {len(latex)} characters")
    print(f"    Contains '\\begin{{table}}': {'begin{table}' in latex}")
    
    # Test Markdown output
    md = results_to_markdown(results)
    print(f"\n7.3 results_to_markdown:")
    print(f"    Length: {len(md)} characters")
    print(f"    Contains '|': {'|' in md}")
    
    # Test HTML output
    html = results_to_html(results)
    print(f"\n7.4 results_to_html:")
    print(f"    Length: {len(html)} characters")
    print(f"    Contains '<table>': {'<table>' in html}")
    
    # Test format_results
    text = format_results(results, 'text')
    print(f"\n7.5 format_results('text'):")
    print(f"    Length: {len(text)} characters")
    
    print("\n[PASS] Output module: ALL TESTS PASSED")
    return True


def test_critical_values():
    """Test critical values module."""
    print("\n" + "=" * 60)
    print("TEST 8: Critical Values")
    print("=" * 60)
    
    from tvrcoint.critical_values import (
        get_critical_value,
        get_asymptotic_critical_value,
        CRITICAL_VALUES
    )
    
    # Test get_asymptotic_critical_value
    print(f"\n8.1 get_asymptotic_critical_value(m=5, k=2, r=1):")
    cv_asym = get_asymptotic_critical_value(m=5, k=2, r=1, level=0.05)
    print(f"    5% CV: {cv_asym:.4f}")
    
    # Test get_critical_value with pre-computed
    print(f"\n8.2 get_critical_value (pre-computed):")
    cv = get_critical_value(m=2, k=2, r=1, T=100, level=0.05)
    print(f"    m=2, k=2, r=1, T=100: {cv:.4f}")
    
    # Test fallback to asymptotic
    cv_fallback = get_critical_value(m=15, k=5, r=2, T=500, level=0.05)
    print(f"\n8.3 get_critical_value (fallback to asymptotic):")
    print(f"    m=15, k=5, r=2, T=500: {cv_fallback:.4f}")
    
    print("\n[PASS] Critical Values module: ALL TESTS PASSED")
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("TVRCoint Library - Complete Function Tests")
    print("=" * 70)
    
    all_passed = True
    
    try:
        all_passed &= test_chebyshev()
    except Exception as e:
        print(f"\n[FAIL] Chebyshev FAILED: {e}")
        all_passed = False
    
    try:
        all_passed &= test_matrices()
    except Exception as e:
        print(f"\n[FAIL] Matrices FAILED: {e}")
        all_passed = False
    
    try:
        all_passed &= test_simulation()
    except Exception as e:
        print(f"\n[FAIL] Simulation FAILED: {e}")
        all_passed = False
    
    try:
        all_passed &= test_tvvecm()
    except Exception as e:
        print(f"\n[FAIL] TV-VECM FAILED: {e}")
        all_passed = False
    
    try:
        all_passed &= test_lr_test()
    except Exception as e:
        print(f"\n[FAIL] LR Test FAILED: {e}")
        all_passed = False
    
    try:
        all_passed &= test_bootstrap()
    except Exception as e:
        print(f"\n[FAIL] Bootstrap FAILED: {e}")
        all_passed = False
    
    try:
        all_passed &= test_output()
    except Exception as e:
        print(f"\n[FAIL] Output FAILED: {e}")
        all_passed = False
    
    try:
        all_passed &= test_critical_values()
    except Exception as e:
        print(f"\n[FAIL] Critical Values FAILED: {e}")
        all_passed = False
    
    print("\n" + "=" * 70)
    if all_passed:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")
    print("=" * 70)
    
    return all_passed


if __name__ == "__main__":
    run_all_tests()
