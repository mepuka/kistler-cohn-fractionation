# Control-Room Master Batch Record & Operator Run Sheet — Kistler-Nitschmann (1962) [centrifuge]

> **Batch Scale:** `5,006 L` Cryo-Poor Pooled Human Plasma (`5,138.3 kg`)  
> **Target Bulk Harvest:** Albumin `156.4 kg` (`78.2%` yield, `99.22%` pure) | IgG `44.0 kg` (`76.5%` yield, `96.02%` pure)  
> **Verification Self-Check:** Mass Closure `2.54e-16` (**PASS**) | First-Law Energy Closure `1.96e-15` (**PASS**, residual `+1.36e-12 MJ`)

## 1. Stage-by-Stage Gravimetric Charge & DCS Setpoint Table

> [!IMPORTANT]
> Always meter cold 95% v/v ethanol **gravimetrically by load cell / Coriolis mass flow [kg]**, never by additive tank volume. Record **DCS Probe pH (`pH_app`)** when reading in-situ cold hydro-alcoholic electrodes calibrated in aqueous buffers; `pH_true` corresponds to 1:5 WFI-diluted QC grab samples at 20 °C.

| Stage / Vessel | 95% EtOH Charge [kg] | EtOH Vol @ −18 °C [L] | Buffer Charge [kg] | Target EtOH [% v/v] | `pH_true` (QC 1:5) | **DCS `pH_app`** (In-Situ) | Target T [°C] | Ice Liquidus $T_f$ [°C] | Peak Cool [kW / RT] | Wall Ice [mm] | Flash Pt [°C] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rx_precip_a` (Precipitate A Vessel (19% EtOH, pH 5.85, -5 C)) | **950.5** | 1,142.4 | 20.9 | 19.00% | 5.85 | **5.92** | -5.6 | -8.8 | 33.6 / 9.6 | 2.71 | 41 |
| `rx_precip_b` (Precipitate B Vessel (12% EtOH, pH 5.10, -3 C)) | **225.6** | 271.2 | 0.0 | 12.00% | 5.10 | **5.14** | -2.3 | -4.7 | 12.4 / 3.5 | 2.33 | 50 |
| `rx_precip_gg` (Precipitate GG Vessel (25% EtOH, pH 7.20, -7 C)) | **354.4** | 426.0 | 7.3 | 25.00% | 7.20 | **7.30** | -7.6 | -11.8 | 14.7 / 4.2 | 2.39 | 35 |
| `rx_precip_iv` (Precipitate IV Vessel (40% EtOH, pH 5.85, -8 C)) | **1,683.9** | 2,023.9 | 0.0 | 40.00% | 5.85 | **6.04** | -8.1 | -23.1 | 35.7 / 10.2 | 1.66 | 26 |
| `rx_precip_c` (Precipitate C Vessel (40% EtOH, pH 4.80, -8 C)) | **59.6** | 71.6 | 134.7 | 40.00% | 4.80 | **4.99** | -8.0 | -23.1 | 4.6 / 1.3 | 0.00 | 26 |

## 2. Freeze-Safe DCS Temperature Ramp Schedule (`rx_precip_a`)

| Elapsed Time [min] | Ethanol [% v/v] | Ice Liquidus $T_f$ [°C] | **DCS Setpoint $T_{sp}$ [°C]** | Bulk $T$ [°C] | Inside Wall $T_w$ [°C] | Glycol Valve [%] | Wall Ice [mm] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|   0.0 |  0.00% | -0.57 | **+0.63** | +0.50 | +0.50 |   0.0% | 0.00 |
|  42.0 |  7.56% | -3.28 | **-2.08** | +1.66 | -4.78 | 100.0% | 0.96 |
|  84.0 | 14.08% | -6.20 | **-5.00** | +0.88 | -6.63 | 100.0% | 1.54 |
| 126.0 | 19.00% | -8.75 | **-5.00** | -0.96 | -9.03 | 100.0% | 1.68 |
| 168.0 | 19.00% | -8.75 | **-5.00** | -3.78 | -9.88 |  94.0% | 2.19 |
| 210.0 | 19.00% | -8.75 | **-5.00** | -5.61 | -6.72 |  20.1% | 2.55 |

## 3. Solid–Liquid Separation Harvest & Occluded Liquor Checklist

| Separator | Mode | Capture η [%] | Cut Size $d_{cut}$ [µm] | Slurry μ [mPa·s] | Run Time [hr] | Paste Mass [kg] | Moisture [wt%] | Occluded HSA [kg] |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sep_a` | centrifuge | 92.9% | 1.98 | 4.67 | 2.77 | 271.9 | 64.0% | 5.77 |
| `sep_b` | centrifuge | 96.8% | 1.42 | 3.11 | 1.44 | 109.7 | 64.0% | 0.19 |
| `sep_gg` | centrifuge | 94.9% | 1.75 | 5.20 | 1.62 | 126.0 | 64.0% | 0.19 |
| `sep_iv` | centrifuge | 90.7% | 2.58 | 8.23 | 3.20 | 144.4 | 64.0% | 2.17 |
| `sep_c` | centrifuge | 91.4% | 2.42 | 7.47 | 3.23 | 437.0 | 64.0% | 0.14 |

## 4. Plant-Wide First-Law Mass & Energy Self-Check Proof

| Conservation Ledger Item | Value | Status |
| :--- | ---: | :--- |
| Total Mass In (Plasma + Ethanol + Buffers + Wash + Celite) | `10,616.343 kg` | Verified |
| Total Mass Out (Bulk Pastes + Side Pastes + Recycled EtOH + Bottoms) | `10,616.343 kg` | Max Rel Err `2.54e-16` |
| Stream Enthalpy In ($\sum H_{in}$) | `-140.12 MJ` | Ref: 0 °C pure liquids |
| Mechanical Shaft & Pump Work In ($\sum W_{shaft}$) | `+108.65 MJ` | Agitators + Centrifuge bowls |
| Distillation Reboiler Steam Heat In ($Q_{reb}$) | `+15,740.45 MJ` | `7,277 kg` 3-bar steam |
| Sub-Zero Refrigeration Removed ($\sum Q_{refrig}$) | `-793.20 MJ` | Peak `35.7 kW` (`10.2 RT`) |
| Distillation Condenser Cooling Removed ($Q_{cond}$) | `-12,150.35 MJ` | Cooling tower loop |
| Stream Enthalpy Out ($\sum H_{out}$) | `+2,765.42 MJ` | Includes hot bottoms + pastes |
| **Global First-Law Closure Residual** | **`+1.364e-12 MJ`** | **Rel Err `1.96e-15` (PASS)** |

## 5. Control-Room Deviation & Rapid Troubleshooting Matrix

| Observed DCS Deviation | Primary Physical Mechanism | Immediate Product Impact | Operator Corrective Action |
| :--- | :--- | :--- | :--- |
| **pH probe reads +0.08 high at Precip C** | Albumin pI cliff at pH 4.80 (Spearman ρ = +0.87 driver!) | −4 to −7% HSA yield loss into Spent Supernatant C | Confirm 1:5 WFI grab sample vs. `pH_app` offset (+0.23 at 40% EtOH); trim slowly with 4 M pH 4.0 acetate buffer. |
| **Glycol valve saturated at 100% + rising bulk T** | Wall ice crust > 3 mm insulating jacket OR fouled UA | Plume overheating & slow cooldown; delayed harvest | Temporarily reduce ethanol dosing rate by 30%; verify glycol supply floor ≥ $T_f - 7.5\,^\circ\text{C}$. |
| **Elevated turbidity in Centrifuge Supernatant IV/C** | Sub-zero 40% EtOH viscosity peak (~7–9 mPa·s) + high shear fines < 5 µm | 5–12% precipitate carryover loss | Cut centrifuge feed flow Q by 20–25% (lowers $d_{cut}$) and verify upstream agitator $P/V \le 100\text{ W/m}^3$. |
| **Ethanol mass balance low vs. tank level gauge** | Negative excess volume contraction ($V^E < 0$, −3.6% shrinkage) | Naive top-up causes +0.7 to +1.0% v/v EtOH overshoot | Trust Coriolis mass totalizer, NOT radar level volume; verify density via inline oscillating U-tube meter. |
