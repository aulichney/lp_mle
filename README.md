# Suboptimality of the MLE Simulations

## Citation 
```
@article{aolaritei2025revisiting,
  title={Revisiting mean estimation over $$\backslash$ell\_p $ balls: Is the MLE optimal?},
  author={Aolaritei, Liviu and Jordan, Michael I and Pathak, Reese and Ulichney, Annie},
  journal={arXiv preprint arXiv:2506.10354},
  year={2025}
}
```

## Setup
```
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Overview
- [simulate.ipynb](simulations/simulate.ipynb) contains simulations of regime 1 (Proposition 1) and regime 2 (Proposition 2)
- Change `RUN_SIMULATION_1` and `RUN_SIMULATION_2` to `False` in [simulate.ipynb](simulations/simulate.ipynb) to plot without rerunning
- Change `GENERATE_TEX` to `False` in [simulate.ipynb](simulations/simulate.ipynb) to avoid generating .tex output

## Default Parameters
- Data in [data](simulations/data) corresponds to running regimes 1 and 2 with the following parameters
```
num_dimensions = 50
n_reps = 100
dim_min = 100
dim_max = 100000
p_val = 1.5  

ALPHA = -0.5

CONSTANT = 1
```

## Figures
- [figs](simulations/figs) includes '.tex' and '.png' versions of regime 1 and regime 2 plots (.tex optional as above)

## Timing and Specs
- Regime 1 simulations ran in 199.6 sec
- Regime 2 simulations ran in 233.12 sec
