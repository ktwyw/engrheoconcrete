# Contributing to `engrheoconcrete`

Contributions that improve mathematical derivations, numerical discretizations, primary benchmark coverage, or pedagogical clarity are welcome.

## Scientific and Software Invariants

Every pull request must satisfy the four *Learning by Computing* verification gates enforced in CI (`.github/workflows/tests.yml`):

1. **Minimal-Core Isolation (`numpy` + `scipy` only):**
   - Modules under `src/engrheoconcrete/` (other than lazy-loaded `plotting.py`) must never import `matplotlib` or notebook/UI libraries.
   - Verified in CI by installing `python -m pip install .` without extras and running headless solver checks from `/tmp` with `assert "matplotlib" not in sys.modules`.
2. **4-Tier Scientific Honesty & Zero Post-Hoc Rescaling:**
   - **Tier 1:** Independent PDE/ODE/FEM/quadrature verification against exact analytical limits or multi-grid convergence orders ($O(h^2)$, $O(h^4)$, $O(\Delta t^4)$).
   - **Tier 2:** Synthetic forward-inverse identifiability and parameter-recovery tests with explicitly stated noise levels.
   - **Tier 3:** Quoted primary experimental/numerical benchmark tables (excluded from CC BY 4.0 in `DATA_LICENSE.md`) and bounded empirical `*_fit` correlations that raise `ValueError` outside their calibrated domain.
   - **Tier 4:** Explicitly labelled kinematic schematics preserving $\nabla\cdot\mathbf{u} = 0$.
3. **Table-Free Falsifiability & Scale Invariance:**
   - Every forward and inverse solver is tested for signed parity ($\pm\dot{\gamma}, \pm\Omega$), smooth zero-rate limits, $SO(2)$ frame rotation invariance (where tensorial), and $10^{\pm 6}$ stress/pressure unit-scale invariance (`Pa` $\leftrightarrow$ `MPa`).
4. **Notebook & Bibliography Hygiene:**
   - Zero prose or comment exclamation marks (`!`) and zero promotional adjectives.
   - 1-to-1 cell-source correspondence between `scripts/build_part1..4_notebooks.py` and the `Ch 01–20` executed notebooks, plus stored-output verification across all 42 executed `.ipynb` files (`Ch 00–20` in `notebooks/` and `Sol 00–20` in `solutions/`).
   - Every `(Author, Year)` citation in prose or docstrings must appear in `docs/references.md`.

## Local Verification Commands

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest -W error -v
python scripts/validate.py --check
```
