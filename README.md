# `kistler-cohn` — Mechanistic Chemical Engineering & Physics-Informed ML Suite for Cold-Ethanol Plasma Fractionation

A standalone, strictly typed (`mypy --strict`, Pydantic v2, zero PyTorch runtime dependency) Python process modeling, unit-operation simulation, NetworkX DAG flowsheet analysis, ICH Q8 QbD, and physics-informed ML suite for **Kistler–Nitschmann (1962)** and **Cohn Method 6 / Oncley Method 9 (1946/1949)** industrial human plasma protein fractionation.

Built directly for **process engineers, biochemical engineers, and plasma fractionation plant operators & managers**—with machine-precision **mass conservation ($\le 3.5 \times 10^{-16}$)** and **First-Law energy conservation ($\le 2.0 \times 10^{-15}$)** self-check proofs across every unit operation and plant-wide flowsheet.

---

## Visual Showcase (5,000 L Cryo-Poor Plasma Batch)

### Typed Process Flowsheet DAG & Verified Mass/Energy Closure
![Kistler-Nitschmann 1962 Process Flowsheet DAG](reports/plant_dossier/01_kn1962_flowsheet_dag.png)

### Mechanistic Ethanol–pH Selectivity & Sub-Zero Freeze-Boundary Atlas
![Cold-Ethanol Precipitation Selectivity Atlas](reports/plant_dossier/02_phase_envelopes_atlas.png)

### Transient Vessel Control (Cascade PI Ramp, Wall-Ice Fouling) & 32-Bin Smoluchowski PBE
![Precipitate A Vessel Control, Wall-Icing & PBE Floc PSD](reports/plant_dossier/03_vessel_dynamics_pbe_thermophysics.png)

### Control-Room Operator Shift Dashboard & First-Law Conservation Proof
![Control-Room Operator Shift Dashboard](reports/plant_dossier/07_operator_control_room_dashboard.png)

---

## Core Scientific & Engineering Thesis

Textbook fractionation spreadsheets assume linear split factors, additive liquid volumes, and isothermal mixing. Industrial cold-ethanol fractionation suites (2,000–12,000 L plasma pools) are governed by **six coupled physical nonlinearities** modeled here from primary literature:

1. **Non-Ideal Ethanol–Water Volume Contraction ($V^E < 0$, OIML R22 / CRC):**
   Mixing 95% v/v ethanol with aqueous plasma contracts liquid volume by up to **3.6%** (`78.5 L` in Precipitate A; `136.2 L` in Precipitate IV). Naive volume-additive metering overshoots target ethanol by **+0.68 to +1.05 pct pts**, exceeding typical $\pm 0.5\%$ GMP control limits and wasting ~231 L of 95% ethanol per batch. Our solver inverts exact gravimetric mass addition via `scipy.optimize.brentq`.
2. **Sub-Zero Exothermic Mixing Amplification ($H^E < 0$, $C_p^E > 0$) & Conservative Enthalpy ODE:**
   Larkin (1975) / Boyne–Williamson (1967) $H^E(25\,^\circ\text{C})$ integrated strictly to sub-zero $T$ via Benson & D'Arcy (1982) $C_p^E$ ($\partial H^E / \partial T \equiv C_p^E$) shows mixing at $-5\,^\circ\text{C}$ is **~45% more exothermic** ($H^E_{\min} \approx -1150\text{ J/mol}$, releasing ~208 MJ in a 5,000 L Precipitate A addition). Conserved total vessel enthalpy $H(t)$ is integrated directly and inverted to $T_{\text{bulk}}(t)$ to prove First-Law closure to `< 1e-15`.
3. **Wall-Film Ice Fouling & Cascade PI Freeze-Safe Cooling Ramp:**
   Models viscosity-degraded inside film conductance ($h_i \propto \mu^{-0.33}$), inside wall temperature $T_{\text{wall}}(t)$, Stefan ice crust thickness $\delta_{\text{ice}}(t)$ ($k_{\text{ice}} = 2.22\text{ W/(m}\cdot\text{K)}$), and a DCS anti-windup PI glycol controller ramping $T_{\text{sp}}(t) = \max(T_{\text{target}}, T_f(w_E(t), I) + 1.2\,^\circ\text{C})$.
4. **Why Kistler–Nitschmann Precipitate A Works (Multi-Site HH Titration + Bjerrum Polyion Co-Precipitation):**
   Single-protein Cohn–Kirkwood dielectric theory fails on IgG at KN Precipitate A (21.1% RMSE). Coupling multi-site Henderson–Hasselbalch side-chain titration (Asp/Glu carboxyl $\text{p}K_a$ ethanol shift + His plateau) with opposite-charge Bjerrum electrostatic co-precipitation against the anionic plasma matrix cuts IgG RMSE across all 12 Cohn & KN stages to **4.7%**—and explains why removing Albumin in Paste A enables IgG to redissolve cleanly at Precipitate B (12% EtOH, pH 5.10, $I \approx 0.015\text{ M}$).
5. **Mixing–Shear vs. Plume–Denaturation Pareto Frontier (32-Bin Fixed-Pivot Smoluchowski PBE):**
   Couples Baldyga–Bourne mesomixing plume heating (Lumry–Eyring unfolding) with a 32-bin Smoluchowski coagulation + shear-erosion breakage PBE (Bell, Hoare & Dunnill 1983) and realistic Westfalia CSA-160 disc-stack centrifuge $\Sigma$ physics (`d_cut ~ 1.4–2.6 µm`).
6. **Sub-Zero Viscosity Peak & Depth-Filter + Cake-Wash Economics:**
   At 40% EtOH / $-8\,^\circ\text{C}$, slurry viscosity peaks at **7.5–8.2 mPa·s**, pulling disc-stack centrifuge capture down to ~91% on Precipitate IV/C. Swapping to enclosed Celite depth filter presses (`98.2%` capture) with Paste-A matched-ethanol wash recovers occluded Albumin, cuts cycle time from `21.5 hr` to `17.3 hr`, and increases single-suite annual contribution from `$103M/yr` to `$138M/yr` (vs. `$53M/yr` for Cohn Method 6/9).

---

## Quick Start

```bash
uv sync --extra dev

# 1. Run a 5,000 L Kistler-Nitschmann batch with mass & First-Law energy proofs
uv run kistler-cohn simulate --process kn --volume-l 5000 --use-ml

# 2. Generate a control-room Master Batch Record (gravimetric charges, DCS pH_app, freeze ramps)
uv run kistler-cohn batch-sheet --process kn --volume-l 5000 --out reports/OPERATOR_SOP.md

# 3. Compare Kistler-Nitschmann vs. Depth Filter+Wash vs. Cohn Method 6/9
uv run kistler-cohn compare --volume-l 5000 --use-ml

# 4. Run Mixing-Shear vs. Plume-Denaturation Pareto Optimization
uv run kistler-cohn pareto --volume-l 5000 --use-ml

# 5. Run ICH Q8 Design Space Monte Carlo QbD & Spearman Tornado Sensitivity
uv run kistler-cohn design-space --samples 250 --use-ml

# 6. Audit naive volumetric vs. exact gravimetric ethanol dosing & print parameter ledger
uv run kistler-cohn audit --volume-l 5000 --ledger

# 7. Generate the full 7-figure + 2-HTML interactive + SOP Engineering Dossier
uv run kistler-cohn dossier --out-dir reports/plant_dossier --qbd-samples 250 --use-ml
```

---

## Physics-Informed ML Acceleration (Zero PyTorch Runtime Dependency)

Two compact pure-NumPy `.npz` neural artifacts ship pre-trained in [`src/kistler_cohn/artifacts/`](src/kistler_cohn/artifacts/) with full JSON parity certificates (and can be retrained or scaled to 16k+ trajectories on Google Colab L4/A100 GPU via [`ml/kistler_cohn_colab_gpu_training.ipynb`](ml/kistler_cohn_colab_gpu_training.ipynb)):

- **`NeuralPBEThermalSurrogate`** (`pbe_thermal_surrogate_v1.npz`): 3-head Residual LayerNorm-SiLU neural operator distilling 2,048 Sobol 13-D trajectories of the 32-bin Smoluchowski PBE + conservative thermal/wall-icing/PI DAE. Held-out parity: $d_{50}$ $R^2 = 0.9956$ (`0.69 µm` MAE), peak bulk $T$ `0.175 °C` MAE, wall ice `0.085 mm` MAE, IgG denaturation `0.0044%` MAE — ~0.15 ms/vessel inference.
- **`NeuralSolubilityClosure`** (`solubility_closure_v1.npz`): Zero-ethanol-gated ($\Delta(w_E=0) \equiv 0$), autograd-monotonic ($\partial \ln S / \partial w_E \le 0$) neural residual atop the mechanistic Cohn–Edsall–Kirkwood–Bjerrum backbone, cutting 10-protein × 12-stage RMSE by **2.39×** (`7.08% -> 2.96%`).

---

## Verification & Quality Gates

```bash
uv run ruff check src tests examples ml/train_colab_surrogates.py
uv run mypy src
uv run pytest
```

See also:
- [`reports/plant_dossier/ENGINEERING_DOSSIER.md`](reports/plant_dossier/ENGINEERING_DOSSIER.md)
- [`reports/plant_dossier/OPERATOR_MASTER_BATCH_SHEET.md`](reports/plant_dossier/OPERATOR_MASTER_BATCH_SHEET.md)
- [`reports/plant_dossier/parameter_provenance_ledger.md`](reports/plant_dossier/parameter_provenance_ledger.md)
