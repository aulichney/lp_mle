import numpy as np
import matplotlib.pyplot as plt
import matplot2tikz
import os

# -------------------------------------------------------------------
# Optional: LaTeX Plotting Setup
# -------------------------------------------------------------------
def setup_plotting():
    """
    Configures matplotlib to use LaTeX for rendering.
    """
    plt.rcParams['text.usetex'] = True
    plt.rcParams['text.latex.preamble'] = r'''
    \usepackage{mathtools}
    \usepackage[scaled=0.825]{helvet}
    \renewcommand{\familydefault}{\sfdefault}
    \usepackage{amsmath}
    \usepackage{amsfonts}
    \usepackage{xcolor}
    \usepackage[bb=pazo]{mathalpha}
    \usepackage{bbding}
    '''
    plt.rcParams['font.size'] = 15
    plt.rcParams['lines.linewidth'] = 3.5
    plt.rcParams['lines.markersize'] = 12
    plt.rcParams['axes.titlepad'] = 10

# -------------------------------------------------------------------
# Computes a log-log regression for slope in plotting
# -------------------------------------------------------------------
def get_rate(x, y):
    """
    Fit log(y) = a * log(x) + b, returns slope a (rounded).
    """
    log_x = np.log(x)
    log_y = np.log(y)
    a, _ = np.polyfit(log_x, log_y, 1)
    return np.round(a, 3)

# -------------------------------------------------------------------
# Main plot function 
# -------------------------------------------------------------------
def plot_results(errors_mle, errors_stols, dim_range, p_val, regime, figs_dir_base, alpha_val, constant_val, GENERATE_TEX):
    """
    Generates and saves plots for simulation results.

    Args:
        errors_mle (np.ndarray): Mean Squared Error for MLE.
        errors_stols (np.ndarray): Mean Squared Error for Soft-Thresholding.
        dim_range (np.ndarray): Array of dimension values.
        p_val (float): The p-value parameter.
        regime (int): The current simulation regime (1 or 2).
        figs_dir_base (str): Base directory for saving figures.
        alpha_val : Exponent chosen in regime 2.
        constant_val: Constant chosen in regime 2.
        GENERATE_TEX: Toggle to generate .tex files of figures.
    """
    setup_plotting()

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 4.5))

    # Ensure numerical stability
    errors_mle = np.maximum(errors_mle, 1e-25)
    errors_stols = np.maximum(errors_stols, 1e-25)

    # Estimate slopes
    slope_est_mle = get_rate(dim_range, errors_mle)
    slope_est_stols = get_rate(dim_range, errors_stols)

    # Theoretical minimax rate
    def minimax_func(dim, p_val, regime):
        if regime == 1: 
            tau = np.power(dim, 1/p_val - 1)
        if regime == 2:
            tau = constant_val * np.power(dim, alpha_val)
        return np.power(tau**2 * np.log(np.e * dim * tau**p_val), 1 - p_val/2)

    first_theory = max(minimax_func(dim_range[0], p_val, regime), 1e-15)
    scale_factor_theory = errors_mle[0] / first_theory
    theory_curve = minimax_func(dim_range, p_val, regime) * scale_factor_theory

    #estimate minimax rate
    minimax_slope_est = get_rate(dim_range, theory_curve)

    # Rescale soft-thresholding to match starting point
    scale_factor_stols = errors_mle[0] / errors_stols[0]
    errors_stols_scaled = errors_stols * scale_factor_stols

    # Plot
    if regime == 1:
        ax.loglog(dim_range, theory_curve,
              linestyle='--', color='black', linewidth=2,
              label=rf"\textbf{{Minimax}} ($\sim d^{{{np.round((1/p_val - 1)*(2 - p_val), 2)}}}$)")
    elif regime == 2: 
        ax.loglog(dim_range, theory_curve,
            linestyle='--', color='black', linewidth=2,
            label=rf"\textbf{{Minimax}} ($\sim d^{{{minimax_slope_est}}}$)")

    ax.loglog(dim_range, errors_mle,
              marker='o', linestyle='-', color='#1f77b4', linewidth=2, ms=1,
              label=rf"\textbf{{MLE}} ($\sim d^{{{slope_est_mle}}}$)")

    ax.loglog(dim_range, errors_stols_scaled,
              marker='^', linestyle='-', color='#d62728', linewidth=2, ms=1,
              label=rf"\textbf{{Soft-Thresholding}} ($\sim d^{{{slope_est_stols}}}$)")

    ax.set_xlabel(r"\textbf{Dimension} $d$", fontsize=10, labelpad=10)
    ax.set_ylabel(r"\textbf{MSE}", fontsize=10, labelpad=10)

    #Different title for each regime reflecting the true theta used in each proposition
    if regime == 1:
        ax.set_title(rf"\textbf{{Comparison of Estimators at}} $\boldsymbol{{\theta^\star = e_1 }}$", fontsize=13, pad=15)
    elif regime == 2:
        ax.set_title(rf"\textbf{{Comparison of Estimators at}} $\boldsymbol{{\theta^\star = k^{{-1/p}}\cdot(1_k, 0_{{d-k}}) }}, \alpha={alpha_val}, C = {constant_val}$", fontsize=13, pad=15)

    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.grid(True, which='both', linestyle=':', linewidth=0.5)

    # Legend
    ax.legend(loc='best', frameon=True, fontsize=10)

    plt.tight_layout(pad=2.0)
    #Save as .tex and png
    if GENERATE_TEX: matplot2tikz.save(f"{figs_dir_base}_{regime}.tex")
    plt.savefig(f"{figs_dir_base}_{regime}.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

# -------------------------------------------------------------------
# Load saved simulation data for plotting
# -------------------------------------------------------------------
def load_results(regime_val, DATA_DIR_BASE, ALPHA, CONSTANT):
    """
    Loads simulation results for a specific regime (1 or 2)
    """

    data_path = f"{DATA_DIR_BASE}_{regime_val}_{np.round(int(str(ALPHA).strip("-0.")), 2)}_{CONSTANT}.npz"

    data = np.load(data_path, allow_pickle=True)
    errors_mle = data['errors_mle']
    errors_stols = data['errors_stols']
    lambdas = data['lambdas']
    dim_range = data['dim_range']
    p_val = data['p_val']
    return errors_mle, errors_stols, lambdas, dim_range, p_val