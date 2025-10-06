import numpy as np
from scipy.optimize import brentq

# -------------------------------------------------------------------
# Compute l^p-Ball Projection 
# -------------------------------------------------------------------

def project_lp_ball(y, p=1.5, radius=1.0, tol=1e-12, max_iter=10000):
    """
    Projects vector y onto the L^p-ball of radius `radius` (1 < p < 2)
    using a nested Brent's method approach:
      - Outer brentq for lambda
      - Inner brentq for each coordinate's 'eta_j'.

    Returns (proj, lam_star).
    """
    abs_y = np.abs(y)
    d = len(y)
    target = radius**p

    # Precompute powers for efficiency
    p_minus_1 = p - 1

    def solve_eta_j(h, lam):
        # Solve for eta in [0, h] of  eta + lam*eta^(p-1) = h
        if h == 0.0:
            return 0.0

        def fz(z):
            return z + lam * (z**p_minus_1) - h

        return brentq(fz, 0.0, h, xtol=tol, maxiter=max_iter)

    def phi(lam):
        # sum of eta_j^p, vectorized for efficiency
        etas = np.array([solve_eta_j(h, lam) for h in abs_y])
        return np.sum(etas**p)

    # Early exit if y is already inside the ball
    if np.sum(abs_y**p)**(1/p) <= radius:
        return (y, 0.0)

    # Efficiently find upper bound for lambda
    lam_lo = 0.0
    lam_hi = 1.0
    while phi(lam_hi) > target:
        lam_hi *= 2.0
        if lam_hi > 1e16:
            break

    lam_star = brentq(lambda lam: phi(lam) - target,
                      lam_lo, lam_hi, xtol=tol, maxiter=max_iter)

    # Vectorized final projection
    etas = np.array([solve_eta_j(h, lam_star) for h in abs_y])
    proj = np.sign(y) * etas

    return (proj, lam_star)

# -------------------------------------------------------------------
# Single Monte Carlo Rep of Projection Estimator
# -------------------------------------------------------------------
def projection_rep(theta, tau, p, d, seed=None):
    """
    Compute  y = theta + tau * Normal(0, I) and project y to l^p-ball
    """
    if seed is not None:
        np.random.seed(seed)

    # sample y
    y = theta + tau*np.random.randn(d)

    # project
    y_proj, lam_star = project_lp_ball(y, p=p, radius=1.0)

    # compute squared error
    sq_err = np.sum((y_proj - theta)**2)
    return (sq_err, lam_star)

# -------------------------------------------------------------------
# Soft Thresholding OLS
# -------------------------------------------------------------------
def lambda_opt_soft_threshold(d, sigma, p, n = 1, R = 1, B = 1):
    """
    Compute the optimal soft-thresholding parameter given in Thrm 2
    of "On the design-dependent suboptimality of the Lasso."
    """
    tau_sq = (sigma**2 * B)  /  (R**2 * n)
    return np.sqrt( 2 * R**2 *  tau_sq * np.log(np.e * d * np.sqrt(tau_sq)**p) )

def soft_threshold_rep(theta, tau, p, d, seed = None):
    """
    Run one repetition of soft-thresholded OLS under:
      y = theta + tau * Normal(0, I) soft-threshold y at lambda_opt_soft_threshold(d, sismga, p)
    """
    if seed is not None:
        np.random.seed(seed)

    # Sample y from Gaussian sequence model
    y = theta + tau * np.random.randn(d)

    # Soft threshold
    lambda_val = lambda_opt_soft_threshold(d, tau, p)
    y_thresh = np.sign(y) * np.maximum(np.abs(y) - lambda_val, 0)

    # Compute squared error
    sq_err = np.sum((y_thresh - theta) ** 2)
    return (sq_err, lambda_val)

# -------------------------------------------------------------------
# Construct true signal \theta^\star corresponding to Prop 2 
# -------------------------------------------------------------------

def construct_theta_star(p, d, alpha, constant):
        q = p/(p - 1)
        sigma = constant * d**(alpha)
        lamb = sigma * (d**(1/q))
        k = int(np.ceil(lamb ** (-p / (2 - p))))
        k = min(max(1,k), d//2)

        theta_star = np.zeros(d)
        theta_star[:k] = 1 / k**(1 / p)
        return theta_star, sigma