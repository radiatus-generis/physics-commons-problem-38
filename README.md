# OpenPhysics-Bench Problem 38: `spherical-dynamo-onset`

Submission package for **OpenPhysics-Bench Problem 38 (`spherical-dynamo-onset`)** — *A more efficient no-slip spherical dynamo* — targeting the minimum enstrophy-normalized critical magnetic Reynolds number $R_m$ for a steady, incompressible, no-slip velocity field $\mathbf{u}$ ($\mathbf{u}=\mathbf{0}$ at $r=1$) in a unit sphere with pseudo-vacuum magnetic boundary conditions ($\hat{\mathbf{r}}\times\mathbf{B}=\mathbf{0}$ at $r=1$).

## Verified Submission Summary

- **Submission artifact:** [`submission/flow.json`](submission/flow.json) (`format: "sphere-flow-v1"`)
- **SHA-256 (`submission/flow.json`):** `1916109d22490407411708163681433fa228af3deb18a64a939be50f7b35d8a8`
- **Verification receipt:** [`check_output.json`](check_output.json)
- **Provenance & dated generation log:** [`provenance/MANIFEST.json`](provenance/MANIFEST.json) and [`provenance/generation_log.md`](provenance/generation_log.md)
- **Result classification & metric definition (`Rm_safe`):** **L2 benchmark match at stationary growth rate `1e-5`** (`score = 30.0`, `level = "L2"`), defined as `Rm_safe = Rm_worst + 0.0005`, where `Rm_worst = max(Rm(16,32), Rm(20,40))` and `0.0005` is the checker's numerical allowance. This matches the `62.04` L2 benchmark target within the checker's two-resolution `(L, N) = (32, 16)` and `(40, 20)` framework and `0.0005` numerical allowance; no record improvement is claimed over higher-resolution literature values absent matched velocity/magnetic resolutions, enstrophy normalization, and growth criteria. Previously verified at **L1** (`Rm_safe = 62.11255182402417`), now verified at **L2** (`Rm_safe = 62.03985849561612`, `score = 30.0`).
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

| Stage / Checkpoint | $(N, L)$ | Active / Total DOF | `Rm_safe` | `Rm_worst` | Two-Res Diff | Score | Checkpoint SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stage 1–2 (`checkpoints/flow_L1_65.23.json`) | $(8, 5)$ | `368 / 560` | `65.23112299872255` | `65.23062299872255` | `1.381931e-04` | `26.460158263` (`L1`) | `0b1c22f2a0c5873b52806ab557d660ad7e43062591b1aa71794d309b332a4348` |
| Stage 3 (`checkpoints/flow_L1_62.65.json`) | $(8, 6)$ | `576 / 768` | `62.64829000505003` | `62.64779000505003` | `1.784274e-05` | `29.338768454` (`L1`) | `403a49894ef831e680b5c0f758347143e3c1911dae47257035457bb1de87406c` |
| Stage 4 (`checkpoints/flow_L1_62.116.json`) | $(10, 7)$ | `1020 / 1260` | `62.11687847823734` | `62.11637847823734` | `2.593489e-05` | `29.93103541` (`L1`) | `fca05e7c29183683e30443de0d8373ec313e4344472babc9bff30338911faebb` |
| Stage 5 (`optimize_stage5.py`) | $(10, 7)$ | `1020 / 1260` ($m \le 4$) | — | — | — | — | Powell at `(10, 7)` on `(12, 18)` & `(14, 22)` |
| Stage 6 (`checkpoints/flow_stage6_snapshot.json`) | $(12, 8)$ | `1440 / 1920` ($m \le 4$) | — | — | — | — | `1c60a93df47b216858f2ab1b796602970083e63a75904831237b08ecee7da7bc` |
| Stage 6–7 (`checkpoints/flow_L1_62.113.json`) | $(12, 8)$ | `1440 / 1920` ($m \le 4$) | `62.11346602302519` | `62.11296602302519` | `2.309293e-05` | `29.934838648` (`L1`) | `1059007dabb9657ad648348d6f7b9cd1cc8b12cd9d178923b188f8c99a4121fd` |
| Stage 7 (`checkpoints/flow_L1_62.11255.json`) | $(12, 8)$ | `1440 / 1920` ($m \le 4$) | `62.11255182402417` | `62.11205182402417` | `2.004578e-05` | `29.935857538` (`L1`) | `bbbf8e46cc60dd1d9f934ae278ace9062d36f621576f673adc407a1d573174a3` |
| **Stage 8 (`submission/flow.json`)** | **$(16, 16)$** | **`9216 / 9216`** | **`62.03985849561612`** | **`62.03935849561612`** | **`1.798715e-04`** | **`30.0` (`L2`)** | **`1916109d22490407411708163681433fa228af3deb18a64a939be50f7b35d8a8`** |

### Stage-by-Stage Generation Record & External Inputs

- **External inputs & source cutoff:** Zero external flow coefficient datasets, pre-trained weights, or post-cutoff (November 7, 2026) literature/data sources were used. All velocity coefficients were generated from scratch inside the Bullard–Gellman spectral basis (`solver.py`, `axi_solver.py`) using an analytic Dudley–James-inspired axisymmetric seed and internal optimization, with `OpenRSI-Foundation/openphysics-bench` (`spherical-dynamo-onset`, commit `9874732f3a16e76baab16fe3891df479f0cc9353`, `records_version: f0042fdec426`) used solely for `check.py` verification (run Dec 3–4, 2026 UTC). Full dated UTC timestamps and SHA-256 hashes for every stage are recorded in [`provenance/MANIFEST.json`](provenance/MANIFEST.json) and [`provenance/generation_log.md`](provenance/generation_log.md).
- **Stage 1–2 (`optimize_dynamo.py`):** Axisymmetric `m=0` search (`AxiSolver`) followed by 3D adjoint L-BFGS-B at `(8, 5)` -> `checkpoints/flow_L1_65.23.json`.
- **Stage 3 (`optimize_stage3.py`):** Dipole-parity multi-start and `(8, 6)` refinement -> `checkpoints/flow_L1_62.65.json`.
- **Stage 4 (`optimize_stage4.py`):** Expansion to `(10, 7)` with complex-eigenvalue tracking -> `checkpoints/flow_L1_62.116.json`.
- **Stage 5 (`optimize_stage5.py`):** Powell optimization (`scipy.optimize.minimize(..., method="Powell")`) at `(N=10, L=7, m<=4)` on `(12, 18)` (with two `sigma=0.002` perturbations) followed by `(14, 22)` Powell polish.
- **Stage 6 (`optimize_stage6_lbfgs.py`):** Spectral expansion from `(10, 7)` to `(N=12, L=8, m<=4)` with finite-difference L-BFGS-B (`eps=1e-6`) on `(12, 18)` and `(14, 22)` -> `checkpoints/flow_stage6_snapshot.json` / `checkpoints/flow_L1_62.113.json`.
- **Stage 7 (`optimize_stage7_parallel.py`):** Parallel forward-difference L-BFGS-B continued from one starting flow (`flow.json`) across two search grids (`(12, 18)` and `(14, 22)`) -> `checkpoints/flow_L1_62.11255.json`.
- **Stage 8 (`optimize_stage8_l2.py`):** Parallel adjoint-gradient L-BFGS-B (`Solver(16, 24)`) at `(12, 8)` unlocking all `m<=8` modes (Branch A: `checkpoints/cand_branchA_Rm62.050134_N12_L8.json`; Branch B: sign-reversed (`-u`), perturbed (`1e-3` in `m>4` modes) seed evaluated under the exact same pseudo-vacuum magnetic boundary condition ($\hat{\mathbf{r}}\times\mathbf{B}=\mathbf{0}$ at $r=1$) as Branch A, testing parity/sign-reversal symmetry of the induction operator rather than changing boundary conditions, `checkpoints/cand_branchB_Rm62.050150_N12_L8.json`), followed by Branch C spectral expansion to `(16, 16)` with L2 regularization (`reg=2e-4`) -> `checkpoints/cand_branchC_Rm62.039179_N16_L16.json`, verified in `check_output.json` (`checkpoints/check_L2_best.json`) and pinned in `submission/flow.json`.

## Repository Contents

- `submission/flow.json`: Final verified velocity field (`N=16, L=16`, `sphere-flow-v1`).
- `check_output.json`: Exact JSON output from `check.py` for `submission/flow.json`.
- `solver.py`: Spectral Bullard–Gellman spherical induction solver (`sphere-induction-1.0`).
- `axi_solver.py`: Fast axisymmetric ($m=0$ velocity, $m_B=1$ magnetic) induction solver for Stage 1 seeding.
- `optimize_dynamo.py`: Stage 1–2 axisymmetric seeding and initial 3D adjoint L-BFGS-B optimizer.
- `optimize_stage3.py`: Dipole-parity multi-start and $(N=8, L=6)$ refinement.
- `optimize_stage4.py`: Expansion to $(N=10, L=7)$ with complex-eigenvalue tracking.
- `checkpoints/`: Intermediate stage flow checkpoints and `check.py` verification JSONs (`flow_L1_65.23.json` through `cand_branchC_Rm62.039179_N16_L16.json` and `check_*.json`).
- `optimize_stage5.py`: Powell optimization at `(10, 7, m <= 4)` across `(12, 18)` and `(14, 22)`.
- `optimize_stage6_lbfgs.py`: Expansion from `(10, 7)` to `(12, 8, m <= 4)` with finite-difference L-BFGS-B.
- `optimize_stage7_parallel.py`: Parallel forward-difference L-BFGS-B continued from one starting flow across two search grids (`(12, 18)` and `(14, 22)`).
- `optimize_stage8_l2.py`: Parallel $(N=12, L=8)$ full-$m$ / sign-reversed parity search + $(N=16, L=16)$ spectral expansion to verified `L2` benchmark match (`Rm_safe = 62.03985849561612`).
- `provenance/MANIFEST.json`, `provenance/generation_log.md`: Dated UTC generation log, software/solver versions, source-cutoff declaration, and SHA-256 lineage from Stage 1–2 through `submission/flow.json`.
- `test_dj_baseline.py`, `test_grad.py`: Dudley–James baseline and analytical adjoint-gradient verification scripts.
- `requirements.txt`: Pinned Python dependencies (`numpy==2.4.6`, `scipy==1.17.1`), verified on **Python 3.12.3** (`>=3.12,<3.13`).

## Reproducibility & Verification

### 1. Environment Setup

Tested with **Python 3.12.3** (`python3 >= 3.12, < 3.13`):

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

### Reproducing Stage 8 from the Included Stage 7 Checkpoint

To reproduce Stage 8 directly from the included Stage 7 checkpoint (`checkpoints/flow_L1_62.11255.json`) using explicit in-tree paths without overwriting the pinned `submission/flow.json` artifact:

```bash
# Stage the official checker from OpenPhysics-Bench into the repository root
cp /path/to/spherical-dynamo-onset/tests/check.py ./check.py

# Run Stage 8 from the included Stage 7 checkpoint with explicit in-tree paths
python3 optimize_stage8_l2.py \
  --start-flow checkpoints/flow_L1_62.11255.json \
  --work-dir outputs/stage8_work \
  --candidates-dir outputs/stage8_candidates \
  --check-script ./check.py \
  --out-flow outputs/stage8_flow.json \
  --out-check outputs/stage8_check.json

# Verify parity against the pinned submission artifact and receipt without overwriting them
sha256sum outputs/stage8_flow.json submission/flow.json
python3 - <<'PY'
import json
with open("outputs/stage8_check.json") as f1, open("check_output.json") as f2:
    a, b = json.load(f1), json.load(f2)
print("New Rm_safe:", a["Rm_safe"], "Pinned Rm_safe:", b["Rm_safe"])
print("Level/Score:", a["level"], a["score"], "vs", b["level"], b["score"])
PY
```

### 3. Stage the Checker and Run Earlier Optimization Stages (Stages 5–7)

Stages 5–8 expect `check.py` (from OpenPhysics-Bench `spherical-dynamo-onset/tests/check.py`) and the working `flow.json` in the repository root (with intermediate outputs saved under `checkpoints/`):

```bash
# Stage the official checker and starting flow for Stages 5-7
cp /path/to/spherical-dynamo-onset/tests/check.py ./check.py
cp checkpoints/flow_L1_62.116.json ./flow.json

# Verify analytical adjoint gradient against finite differences
python3 test_grad.py

# Stage 5: Powell optimization at (10, 7) (updates ./flow.json)
python3 optimize_stage5.py

# Stage 6: Expansion to (12, 8) with finite-difference L-BFGS-B (updates ./flow.json)
python3 optimize_stage6_lbfgs.py

# Stage 7: Parallel forward-difference L-BFGS-B across (12, 18) and (14, 22)
python3 optimize_stage7_parallel.py

# Stage 8: Full-m / flow-reversal dual + (16, 16) expansion to L2
python3 optimize_stage8_l2.py

# Export verified final flow and receipt to submission/
cp checkpoints/cand_branchC_Rm62.039179_N16_L16.json submission/flow.json
python3 check.py submission/flow.json > check_output.json
```

## Literature & Benchmark Citations

1. **OpenPhysics-Bench / OpenRSI-Foundation (`spherical-dynamo-onset`):**
   - OpenRSI-Foundation, *OpenPhysics-Bench* (`spherical-dynamo-onset`, Problem 38), upstream commit `9874732f3a16e76baab16fe3891df479f0cc9353`, https://github.com/OpenRSI-Foundation/openphysics-bench and https://github.com/OpenRSI-Foundation/physics-commons.
   - Checker `solver_version`: `sphere-induction-1.0`; `records_version`: `f0042fdec426`.
   - Built-in onset scoring milestones: L0/baseline (`Rm <= 80` for L1), L2 benchmark target (`62.04` / `62.05` reference target from Luo, Chen, Li & Jackson 2020 Table 1 `ns,T`), and strong target (`55` for L4). Here `Rm_safe = 62.03985849561612` is reported as an **L2 benchmark match at stationary growth rate `1e-5`** within the benchmark's two-resolution `(L, N) = (32, 16)` and `(40, 20)` framework and `0.0005` numerical allowance, without claiming superiority over higher-resolution literature values at matched velocity/magnetic resolutions, enstrophy normalization, and growth criteria.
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
