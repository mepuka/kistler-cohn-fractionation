# Kistler–Nitschmann & Cohn Plasma Fractionation Engineering Dossier (5,000 L Batch)

## 1. Executive Architecture Comparison & First-Law Verification

| Architecture | HSA Yield | HSA Purity | IgG Yield | IgG Purity | Gross EtOH (L/L) | Steam (t) | Cooling (MJ) | Crit. Path (hr) | Net Margin ($/L) | Annual ($M/yr) | Mass Err | Energy Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kistler-Nitschmann (1962) [centrifuge] | 78.2% | 99.22% | 76.5% | 96.02% | 0.807 | 7.28 | 797 | 21.5 | $113.17 | $103.2M | 2.5e-16 | 2.0e-15 |
| Kistler-Nitschmann (1962) + Depth Filter & Paste-A Wash | 85.9% | 99.73% | 82.3% | 96.97% | 0.866 | 7.81 | 780 | 17.3 | $135.16 | $137.9M | 2.8e-16 | 9.2e-13 |
| Cohn Method 6 / Oncley 9 [centrifuge] | 83.2% | 99.64% | 64.0% | 98.18% | 1.127 | 10.18 | 1,069 | 34.7 | $77.79 | $53.2M | 4.8e-16 | 7.3e-13 |

## 2. Mixing–Shear vs. Plume–Denaturation Pareto Optimum (Precipitate A)
- **Solver Engine:** `ml_surrogate`
- **Optimal Agitator Power:** `15.0 W/m³` (RMS Shear `G = 75 s⁻¹`)
- **Optimal Ethanol Dosing Duration:** `210 min`
- **Median Floc Diameter `d50`:** `53.4 µm` (Fines `< 5 µm`: `13.2%`)
- **IgG Plume Denaturation:** `0.003%` | **Centrifuge Capture:** `94.85%` | **Combined Loss:** `5.16%`

## 3. ICH Q8 Design Space Robustness (Monte Carlo)
- **Samples:** `250` (`ml_surrogate`)
- **Overall QTPP Pass Rate:** `30.0%`
- **Process Capability:** `Cpk(HSA Yield) = 0.05`, `Cpk(IgG Yield) = 0.14`, `Cpk(HSA Purity) = 1.05`, `Cpk(IgG Purity) = 2.22`

## 4. Non-Ideal Volume Contraction Audit (Naive Volumetric vs. Exact Gravimetric Ethanol Dosing)

| vessel_id | target_etoh_vol_pct | exact_achieved_vol_pct | naive_achieved_vol_pct | overshoot_pct_pts | volume_contraction_l | excess_ethanol_wasted_l |
| --- | --- | --- | --- | --- | --- | --- |
| rx_precip_a | 19.0 | 19.0 | 19.68 | 0.676 | 78.5 | 50.3 |
| rx_precip_b | 12.0 | 12.0 | 12.33 | 0.335 | 18.0 | 9.7 |
| rx_precip_gg | 25.0 | 25.0 | 25.56 | 0.557 | 31.8 | 21.9 |
| rx_precip_iv | 40.0 | 40.0 | 41.05 | 1.048 | 136.5 | 143.4 |
| rx_precip_c | 40.0 | 40.0 | 40.46 | 0.463 | 4.0 | 4.1 |

## 5. Generated Visual, Interactive & Control-Room Artifacts
- `OPERATOR_MASTER_BATCH_SHEET.md` — Shift-ready gravimetric charge & DCS SOP
- `01_kn1962_flowsheet_dag.png` & `interactive_flowsheet_dag.html`
- `interactive_protein_sankey.html`
- `02_phase_envelopes_atlas.png`
- `03_vessel_dynamics_pbe_thermophysics.png`
- `04_mixing_dosing_pareto.png`
- `05_qbd_monte_carlo_design_space.png`
- `06_kn_vs_cohn_plant_scorecard.png`
- `07_operator_control_room_dashboard.png`
- `parameter_provenance_ledger.md`
