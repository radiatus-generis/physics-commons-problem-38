# OpenPhysics-Bench Problem 38: `spherical-dynamo-onset`

Submission package for **OpenPhysics-Bench Problem 38 (`spherical-dynamo-onset`)** — *A more efficient no-slip spherical dynamo* — targeting the minimum enstrophy-normalized critical magnetic Reynolds number $R_m$ for a steady, incompressible, no-slip velocity field $\mathbf{u}$ ($\mathbf{u}=\mathbf{0}$ at $r=1$) in a unit sphere with pseudo-vacuum magnetic boundary conditions ($\hat{\mathbf{r}}\times\mathbf{B}=\mathbf{0}$ at $r=1$).

## Verified Submission Summary

- **Submission artifact:** [`submission/flow.json`](submission/flow.json) (`format: "sphere-flow-v1"`)
- **SHA-256 (`submission/flow.json`):** `1916109d22490407411708163681433fa228af3deb18a64a939be50f7b35d8a8`
- **Verification receipt:** [`check_output.json`](check_output.json)
- **Spectral truncation:** `N = 16`, `L = 16`, all azimuthal modes $m \le 16$ (9216 toroidal+poloidal coefficients)
- **Evaluated magnetic resolutions:** $(N_B=16, L_B=32)$ and $(N_B=20, L_B=40)$
- **Upstream OpenPhysics-Bench commit SHA:** `9874732f3a16e76baab16fe3891df479f0cc9353` (`OpenRSI-Foundation/openphysics-bench`)

| Metric | Verified Value |
| --- | --- |
| `Rm_safe` | `62.03985849561612` |
| `Rm_worst` | `62.03935849561612` |
| `difference` ($\|R_m^{(16,32)} - R_m^{(20,40)}\|$) | `0.00017987148754627924` |
| `numerical_allowance` | `0.0005` |
| `score` | `30.0` |
| `level` / `milestone` | `L2` |
| `valid` | `true` |
| `solver_version` | `sphere-induction-1.0` |
| `records_version` | `f0042fdec426` |
| `elapsed_seconds` | `251.236176` |

### Two-Resolution Checker Breakdown

| Resolution $(N_B, L_B)$ | $R_m$ | Residual | Adjoint Residual | Eigenvalue Condition | Operator Actions | Growth Slope |
| --- | --- | --- | --- | --- | --- | --- |
| $(16, 32)$ | `62.039178624128574` | `1.9985681278346358e-09` | `2.3954242406839974e-11` | `1.5007605954304506` | `146` | `0.30008002050679544` |
| $(20, 40)$ | `62.03935849561612` | `4.013744098761382e-08` | `1.579760530976468e-10` | `1.5007586800482202` | `98` | `0.30007668130472426` |

## Multi-Stage Optimization Progression

Starting from an axisymmetric $m=0$ search (`AxiSolver`) and Dudley–James-inspired baselines, we performed adjoint-gradient L-BFGS-B optimization across progressively refined velocity truncations $(N, L, m_{\max})$ and magnetic grids $(N_B, L_B)$:

| Stage / Checkpoint | $(N, L)$ | Active / Total DOF | `Rm_safe` | `Rm_worst` | Two-Res Diff | Score (`L1`) | Checkpoint SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stage 1–2 (`flow_L1_65.23.json`) | $(8, 5)$ | `368 / 560` | `65.23112299872255` | `65.23062299872255` | `1.381931e-04` | `26.460158263` | `0b1c22f2a0c5873b52806ab557d660ad7e43062591b1aa71794d309b332a4348` |
| Stage 3 (`flow_L1_62.65.json`) | $(8, 6)$ | `576 / 768` | `62.64829000505003` | `62.64779000505003` | `1.784274e-05` | `29.338768454` | `403a49894ef831e680b5c0f758347143e3c1911dae47257035457bb1de87406c` |
| Stage 4 (`flow_L1_62.116.json`) | $(10, 7)$ | `1020 / 1260` | `62.11687847823734` | `62.11637847823734` | `2.593489e-05` | `29.93103541` | `fca05e7c29183683e30443de0d8373ec313e4344472babc9bff30338911faebb` |
| Stage 5–6 (`flow_L1_62.113.json`) | $(12, 8)$ | `1440 / 1920` ($m \le 4$) | `62.11346602302519` | `62.11296602302519` | `2.309293e-05` | `29.934838648` | `1059007dabb9657ad648348d6f7b9cd1cc8b12cd9d178923b188f8c99a4121fd` |
| Stage 7 (`flow_L1_62.113.json`) | $(12, 8)$ | `1440 / 1920` ($m \le 4$) | `62.11255182402417` | `62.11205182402417` | `2.004578e-05` | `29.935857538` (`L1`) | `bbbf8e46cc60dd1d9f934ae278ace9062d36f621576f673adc407a1d573174a3` |
| **Stage 8 (`submission/flow.json`)** | **$(16, 16)$** | **`9216 / 9216`** | **`62.03985849561612`** | **`62.03935849561612`** | **`1.798715e-04`** | **`30.0` (`L2`)** | **`1916109d22490407411708163681433fa228af3deb18a64a939be50f7b35d8a8`** |

## Repository Contents

- `submission/flow.json`: Final verified velocity field (`N=16, L=16`, `sphere-flow-v1`).
- `check_output.json`: Exact JSON output from `check.py` for `submission/flow.json`.
- `solver.py`: Spectral Bullard–Gellman spherical induction solver (`sphere-induction-1.0`).
- `axi_solver.py`: Fast axisymmetric ($m=0$ velocity, $m_B=1$ magnetic) induction solver for Stage 1 seeding.
- `optimize_dynamo.py`: Stage 1–2 axisymmetric seeding and initial 3D adjoint L-BFGS-B optimizer.
- `optimize_stage3.py`: Dipole-parity multi-start and $(N=8, L=6)$ refinement.
- `optimize_stage4.py`: Expansion to $(N=10, L=7)$ with complex-eigenvalue tracking.
- `optimize_stage5.py`, `optimize_stage6_lbfgs.py`: Expansion and L-BFGS-B refinement at $(N=12, L=8, m \le 4)$.
- `optimize_stage7_parallel.py`: Parallel multi-start / two-resolution adjoint L-BFGS-B polish to `Rm_safe = 62.11255182402417`.
- `optimize_stage8_l2.py`: Parallel $(N=12, L=8)$ full-$m$ / flow-reversal dual search + $(N=16, L=16)$ spectral expansion to verified `L2` (`Rm_safe = 62.03985849561612`).
- `test_dj_baseline.py`, `test_grad.py`: Dudley–James baseline and analytical adjoint-gradient verification scripts.
- `requirements.txt`: Pinned Python dependencies (`numpy==2.4.6`, `scipy==1.17.1`).

## Reproducibility & Verification

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify `submission/flow.json` with `check.py`

Using the `spherical-dynamo-onset` task package (`tests/check.py` from OpenPhysics-Bench):

```bash
python3 /path/to/spherical-dynamo-onset/tests/check.py submission/flow.json
```

Quick schema validation against `check.py`:

```bash
python3 -c "import sys; sys.path.insert(0, '/path/to/spherical-dynamo-onset/tests'); import check; c, N, L = check.parse('submission/flow.json'); print(N, L, len(c))"
```

### 3. Run Solver & Optimization Scripts

```bash
# Verify analytical adjoint gradient against finite differences
python3 test_grad.py

# Stage 1-2: Axisymmetric seeding + initial 3D L-BFGS-B optimization (writes flow.json)
python3 optimize_dynamo.py

# Subsequent refinement stages (each reads/updates flow.json in the repository root)
python3 optimize_stage3.py
python3 optimize_stage4.py
python3 optimize_stage5.py
python3 optimize_stage6_lbfgs.py
python3 optimize_stage7_parallel.py
```

## Literature & Benchmark Citations

1. **OpenPhysics-Bench / OpenRSI-Foundation (`spherical-dynamo-onset`):**
   - OpenRSI-Foundation, *OpenPhysics-Bench* (`spherical-dynamo-onset`, Problem 38), upstream commit `9874732f3a16e76baab16fe3891df479f0cc9353`, https://github.com/OpenRSI-Foundation/openphysics-bench and https://github.com/OpenRSI-Foundation/physics-commons.
   - Checker `solver_version`: `sphere-induction-1.0`; `records_version`: `f0042fdec426`.
   - Built-in onset scoring milestones: L0/baseline (`Rm <= 80` for L1), L2 published record (`62.05`, `match_tol = 0.005`, `beat_margin = 0.010`, from Luo, Chen, Li & Jackson 2020 Table 1 `ns,T` transferred to pseudo-vacuum via flow-reversal spectral duality), and strong target (`55` for L4).
2. **Bullard & Gellman (1954):**
   - E. C. Bullard & H. Gellman, "Homogeneous dynamos and terrestrial magnetism," *Phil. Trans. R. Soc. Lond. A* **247**, 213–278 (1954).
3. **Kumar & Roberts (1975) and Dudley & James (1989):**
   - S. Kumar & P. H. Roberts, "Three-dimensional kinematic dynamos," *Proc. R. Soc. Lond. A* **344**, 235–258 (1975).
   - M. L. Dudley & R. W. James, "Time-dependent kinematic dynamos in stationary flows," *Proc. R. Soc. Lond. A* **425**, 407–429 (1989).
4. **Gubbins (1973), Love & Gubbins (1996), Willis (2012), Chen et al. (2018), and Luo et al. (2020):**
   - D. Gubbins, "Numerical solutions of the kinematic dynamo problem," *Phil. Trans. R. Soc. Lond. A* **274**, 493–521 (1973).
   - J. J. Love & D. Gubbins, "Dynamos driven by poloidal flows exist," *Geophys. Res. Lett.* **23**, 857–860 (1996).
   - A. P. Willis, "Optimization of the magnetic dynamo," *Phys. Rev. Lett.* **109**, 251101 (2012).
   - L. Chen, W. Herreman, K. Li, P. W. Livermore, J. W. Luo, & A. Jackson, "The optimal kinematic dynamo driven by steady flows in a sphere," *J. Fluid Mech.* **839**, 1–32 (2018).
   - J. W. Luo, L. Chen, K. Li, & A. Jackson, "Optimal kinematic dynamos in a sphere," *Proc. R. Soc. A* **476**, 20190675 (2020), DOI: `10.1098/rspa.2019.0675`.
