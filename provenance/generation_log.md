# Generation Log & Input Provenance — Problem 38 (`spherical-dynamo-onset`)

This log records the complete, dated UTC lineage from the analytic Bullard–Gellman / Dudley–James-inspired axisymmetric seed through Stages 1–8 to the pinned submission artifact [`submission/flow.json`](../submission/flow.json).

## Environment & Tooling Versions

- **Python:** `3.12.3`
- **NumPy:** `2.4.6`
- **SciPy:** `1.17.1`
- **Solver / Checker:** `sphere-induction-1.0` (`solver.py` SHA-256: `a4d96f4f93216cccb02daa03a468a598fe373ed36636944113aa80f8a06f07f6`, `axi_solver.py` SHA-256: `fe3b3213afdda03393ba13b390970b6282b2e3091ce4ef06b74795eca0fd8cf0`)
- **Benchmark Task:** `OpenRSI-Foundation/openphysics-bench` (`spherical-dynamo-onset`, Problem 38), commit `9874732f3a16e76baab16fe3891df479f0cc9353`, `records_version: f0042fdec426`, verified `2026-12-03` – `2026-12-04` UTC.

## Source Cutoff & External Input Declaration

- **Cutoff date:** November 7, 2026.
- **External datasets:** **None.** Zero external velocity-coefficient datasets, pre-computed solutions, or pre-trained weights were used.
- **Post-cutoff sources:** **None.** All cited literature (Bullard & Gellman 1954 through Luo et al. 2020) predates the November 7, 2026 cutoff.
- **Seed origin:** All velocity coefficients were generated from scratch inside the Bullard–Gellman spectral basis using an analytic axisymmetric ($m=0$) seed in `optimize_dynamo.py` (`AxiSolver`) and refined via internal optimization.

## Dated UTC Stage Lineage & Checkpoint Hashes

| Timestamp (UTC) | Stage / Event | Script | Truncation $(N, L)$ | Metric | Artifact Path | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `2026-12-03T17:14:27Z` | Stage 1 axisymmetric seeding | `optimize_dynamo.py` | $(8, 5)$ | — | `opt.log` (local run log) | — |
| `2026-12-03T17:24:44Z` | Stage 1–2 checkpoint & check | `optimize_dynamo.py` | $(8, 5)$ | `Rm_safe = 65.23112299872255` (`L1`) | `checkpoints/flow_L1_65.23.json` | `0b1c22f2a0c5873b52806ab557d660ad7e43062591b1aa71794d309b332a4348` |
| `2026-12-03T19:28:28Z` | Stage 3 dipole-parity refinement | `optimize_stage3.py` | $(8, 6)$ | `Rm_safe = 62.64829000505003` (`L1`) | `checkpoints/flow_L1_62.65.json` | `403a49894ef831e680b5c0f758347143e3c1911dae47257035457bb1de87406c` |
| `2026-12-03T20:16:52Z` | Stage 4 expansion | `optimize_stage4.py` | $(10, 7)$ | `Rm_safe = 62.11687847823734` (`L1`) | `checkpoints/flow_L1_62.116.json` | `fca05e7c29183683e30443de0d8373ec313e4344472babc9bff30338911faebb` |
| `2026-12-03T21:38:46Z` | Stage 5–6 intermediate snapshot | `optimize_stage5.py` / `optimize_stage6_lbfgs.py` | $(12, 8)$ | — | `checkpoints/flow_stage6_snapshot.json` | `1c60a93df47b216858f2ab1b796602970083e63a75904831237b08ecee7da7bc` |
| `2026-12-04T00:15:05Z` | Stage 6 FD L-BFGS-B checkpoint | `optimize_stage6_lbfgs.py` | $(12, 8)$ | `Rm_safe = 62.11346602302519` (`L1`) | `checkpoints/flow_L1_62.113.json` | `1059007dabb9657ad648348d6f7b9cd1cc8b12cd9d178923b188f8c99a4121fd` |
| `2026-12-04T14:00:55Z` | Stage 7 parallel FD L-BFGS-B | `optimize_stage7_parallel.py` | $(12, 8)$ | `Rm_safe = 62.11255182402417` (`L1`) | `checkpoints/flow_L1_62.11255.json` | `bbbf8e46cc60dd1d9f934ae278ace9062d36f621576f673adc407a1d573174a3` |
| `2026-12-04T18:17:10Z` | Stage 8 Branch A (best of A) | `optimize_stage8_l2.py` | $(12, 8)$ | `Rm_eval = 62.050134` | `checkpoints/cand_branchA_Rm62.050134_N12_L8.json` | `e458b3cdbf638f579e4c68220a894ab626784cb777af23ea467742fc604b136e` |
| `2026-12-04T18:20:50Z` | Stage 8 Branch B (best of B) | `optimize_stage8_l2.py` | $(12, 8)$ | `Rm_eval = 62.050150` | `checkpoints/cand_branchB_Rm62.050150_N12_L8.json` | `8dcb093c8d291b551ad4af5632d3a5c0e80660c44831bbd404f827ae925018f1` |
| `2026-12-04T18:37:24Z` | Stage 8 Branch C (expansion) | `optimize_stage8_l2.py` | $(16, 16)$ | `Rm_eval = 62.039179` | `checkpoints/cand_branchC_Rm62.039179_N16_L16.json` | `1916109d22490407411708163681433fa228af3deb18a64a939be50f7b35d8a8` |
| `2026-12-04T18:41:48Z` | Official L2 verification & export | `check.py` | $(16, 16)$ | `Rm_safe = 62.03985849561612` (`L2`, `30.0`) | `submission/flow.json` | `1916109d22490407411708163681433fa228af3deb18a64a939be50f7b35d8a8` |

## Stage 8 Execution Summary (`2026-12-04T18:17` – `18:41` UTC)

- **Warm start:** `checkpoints/flow_L1_62.11255.json` (`N=12, L=8`, SHA-256 `bbbf8e46cc60dd1d9f934ae278ace9062d36f621576f673adc407a1d573174a3`).
- **Branch A:** Adjoint L-BFGS-B on `Solver(16, 24)` unlocking all azimuthal modes $m \le 8$, converging to `Rm_eval = 62.050134` in 93 evaluations (`3510.3s`).
- **Branch B:** Sign-reversed (`-u`), perturbed (`scale=1e-3` in $m>4$ modes, `seed=20261204`) seed evaluated under the exact same pseudo-vacuum magnetic boundary condition ($\hat{\mathbf{r}}\times\mathbf{B}=\mathbf{0}$ at $r=1$) as Branch A, testing parity/sign-reversal symmetry of the induction operator; converged to `Rm_eval = 62.050150` in 93 evaluations (`3729.6s`).
- **Branch C:** Spectral expansion of Branch A (`62.050134`) to `(N=16, L=16)` on `Solver(16, 24)` with tail regularization `reg=2e-4`, converging to `Rm_eval = 62.039179` in 52 evaluations (`993.7s`).
- **Final Verification (`check.py`):** Verified at `(16, 32)` (`Rm = 62.039178624128574`) and `(20, 40)` (`Rm = 62.03935849561612`), yielding `Rm_worst = 62.03935849561612`, `Rm_safe = 62.03985849561612`, `level = "L2"`, `score = 30.0`, `valid = true` (`elapsed_seconds = 251.236176`). Verification receipt saved in `check_output.json` (`checkpoints/check_L2_best.json`, SHA-256 `42bac53eb0d97dfcdd5548821cf638537cbef9b3ec4a47fc8fd6c86bd4d3e425`).
