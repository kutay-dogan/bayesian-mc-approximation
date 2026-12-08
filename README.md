# Bayesian MC Approximation

A Bayesian statistics term project exploring Monte Carlo approximation, direct sampling, importance sampling, Markov chain Monte Carlo (MCMC), and Monte Carlo standard error.

The project combines a LaTeX report with an interactive [marimo](https://marimo.io/) notebook to explain the theoretical foundations and demonstrate the models through practical examples.

## Project Structure

- `report/main.tex` — Main report containing theoretical explanations, mathematical derivations, and results.
- `notebooks/presentation.py` — Interactive presentation following the structure of the report.
- `pixi.toml` — Project environment, dependencies, and task definitions.

## Getting Started

The project uses [Pixi](https://pixi.sh/) for environment management.

First, install the dependencies from the project root:

```bash
pixi install
```

### Run the Interactive Presentation

Launch the notebook in presentation (app) mode:

```bash
pixi run marimo run notebooks/presentation.py
```

To open the notebook in edit mode:

```bash
pixi run marimo edit notebooks/presentation.py
```

### Alternative: Using the Pixi Shell

You can also activate the project environment:

```bash
pixi shell
```

Once inside the environment, run marimo directly:

```bash
marimo run notebooks/presentation.py
```

Or open the notebook in edit mode:

```bash
marimo edit notebooks/presentation.py
```

## Interactive Presentation

The marimo notebook follows the sections of `report/main.tex`, combining theoretical explanations with live interactive simulations that recompute whenever a slider or dropdown changes.

Topics include:

- **Analytical benchmark (Section 2):** Conjugate Beta–Binomial posterior with adjustable prior parameters ($a, b$), data ($n, y$), and tail threshold ($c$) to compute exact ground-truth posterior mean and tail probability.
- **Direct Monte Carlo sampling (Section 3):** Running average and $\pm 1.96 \times \mathrm{MCSE}$ funnel across sample sizes $S$ and random seeds.
- **Importance sampling (Section 4):** Self-normalised importance sampling across preset proposals (Prior, Uniform, Narrow, Tail) or custom $\operatorname{Beta}(a_q, b_q)$ sliders, showing weight distributions, Kish's ESS, the finite-variance check ($a_q < 2a', b_q < 2b'$), and 95% interval coverage.
- **Markov chain Monte Carlo (Section 5):** Random-walk Metropolis trace plots, autocorrelation functions, Geyer's ESS, and step-size ($\delta$) tuning vs. acceptance rate.
- **Simulation study (Section 6):** Side-by-side comparison of all three methods across repeated independent runs, log–log RMSE convergence ($1/\sqrt{S}$), and required sample sizes for a target MCSE $\varepsilon$.

## Report

The accompanying LaTeX report, `report/main.tex`, provides the full mathematical derivations, theoretical justification, and 1000-run simulation study results underlying the interactive presentation.