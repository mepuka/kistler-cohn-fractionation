"""Non-ideal hydro-alcoholic thermophysical property kernel for ethanol-water-salt mixtures.

Covers sub-zero cold ethanol plasma fractionation conditions (-20 C to +40 C,
0 to 100 wt% ethanol) with strict thermodynamic consistency:
- Negative excess molar volume V^E(x_E, T) calibrated to OIML R22 / CRC tables
  with exact non-ideal volumetric ethanol dosing solver (Brent root-finder).
- Exothermic excess enthalpy H^E(x_E, T) from Larkin (1975) / Boyne-Williamson (1967)
  extrapolated rigorously to sub-zero T via Benson-D'Arcy (1982) excess heat capacity C_p^E,
  guaranteeing dH^E/dT == C_p^E and exact First-Law adiabatic mixing temperatures.
- Akerlof (1932) static dielectric constant eps(w_E, T).
- Sub-zero ethanol-water dynamic viscosity peak mu(w_E, T) + Krieger-Dougherty slurry factor.
- CRC ethanol-water liquidus freezing point T_f(w_E, I) + flash point T_flash(w_E).
- Bates-Gelsema hydro-alcoholic acetate pKa shift and glass-electrode apparent pH offset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import optimize

# Fundamental IUPAC molecular weights [g/mol] and gas constant [J/(mol*K)]
MW_WATER: float = 18.01528
MW_ETHANOL: float = 46.06844
MW_NACL: float = 58.4428
MW_ACETIC_ACID: float = 60.0520
MW_CITRIC_ACID: float = 192.124
R_GAS: float = 8.314462618

# Reference pure protein partial specific volume [m^3/kg] (~0.73 mL/g, Cohn & Edsall 1943)
PROTEIN_PARTIAL_SPECIFIC_VOL_M3_KG: float = 0.00073
PROTEIN_SOLID_DENSITY_KG_M3: float = 1350.0  # hydrated amorphous protein solid skeleton
FILTER_AID_DENSITY_KG_M3: float = 2300.0  # diatomaceous earth (Celite Hyflo Super-Cel)

# Standard reference temperature for enthalpy and ABV definition
T_REF_20C_K: float = 293.15
T_REF_25C_K: float = 298.15


def _clamp_unit(val: float, name: str) -> float:
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val}")
    if val < -1e-12 or val > 1.0 + 1e-12:
        raise ValueError(f"{name} must lie in [0, 1], got {val}")
    return min(1.0, max(0.0, val))


def _check_temp_c(temp_c: float) -> float:
    if not math.isfinite(temp_c) or temp_c < -40.0 or temp_c > 115.0:
        raise ValueError(f"Temperature {temp_c} C outside supported range [-40, 115] C.")
    return temp_c


def mass_frac_to_mole_frac(w_e: float) -> float:
    """Convert ethanol mass fraction w_E to ethanol mole fraction x_E."""
    w = _clamp_unit(w_e, "w_e")
    if w <= 0.0:
        return 0.0
    if w >= 1.0:
        return 1.0
    n_e = w / MW_ETHANOL
    n_w = (1.0 - w) / MW_WATER
    return n_e / (n_e + n_w)


def mole_frac_to_mass_frac(x_e: float) -> float:
    """Convert ethanol mole fraction x_E to ethanol mass fraction w_E."""
    x = _clamp_unit(x_e, "x_e")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    m_e = x * MW_ETHANOL
    m_w = (1.0 - x) * MW_WATER
    return m_e / (m_e + m_w)


def pure_water_density_kg_m3(temp_c: float) -> float:
    """Pure liquid (or supercooled liquid) water density [kg/m^3], Kell (1975) smooth form.

    Matches Kell/Tanaka: 999.84 (0 C), 999.97 (4 C), 998.21 (20 C), 997.05 (25 C),
    and smooth supercooled liquid continuation down to -20 C (~998.1 at -10 C).
    """
    t = _check_temp_c(temp_c)
    if t >= 0.0:
        # Kell (1975) / Tanaka (2001) standard formula
        return 999.97495 * (
            1.0 - ((t - 3.983035) ** 2 * (t + 301.797)) / (522528.9 * (t + 69.34881))
        )
    # Smooth C1-continuous continuation into supercooled water (Hare & Sorensen 1987)
    rho_0 = 999.842594
    drho_dt_0 = 0.06793952
    return rho_0 + drho_dt_0 * t - 0.00909529 * t * t - 0.00018 * t * t * t


def pure_ethanol_density_kg_m3(temp_c: float) -> float:
    """Pure anhydrous ethanol density [kg/m^3], OIML R22 polynomial (-20 to +40 C).

    Matches OIML R22: 806.25 (0 C), 789.24 (20 C), 785.06 (25 C), 814.65 (-10 C).
    """
    t = _check_temp_c(temp_c)
    dt = t - 20.0
    return 789.24 - 0.8465 * dt - 0.00024 * dt * dt - 5.0e-6 * dt * dt * dt


def excess_molar_volume_cm3_mol(x_e: float, temp_c: float) -> float:
    """Excess molar volume V^E(x_E, T) [cm^3/mol] of ethanol-water mixtures.

    Calibrated to OIML R22 / CRC density tables across w_E in [0, 1] and T in [-20, 40] C.
    Negative everywhere (volume contraction upon mixing), vanishing identically at x_E=0,1.
    """
    x = _clamp_unit(x_e, "x_e")
    t = _check_temp_c(temp_c)
    if x <= 0.0 or x >= 1.0:
        return 0.0
    # Redlich-Kister expansion in u = 1 - 2*x_E (water minus ethanol mole fraction)
    # Least-squares fit to exact CRC / OIML R22 density tables at 0 C and 20 C
    # (RMSE < 0.55 kg/m^3 across full 0-100 wt% range).
    u = 1.0 - 2.0 * x
    dt = t - 20.0
    a0 = -4.2865 - 0.04007 * dt
    a1 = -0.8847 + 0.03666 * dt
    a2 = -3.2978 - 0.01998 * dt
    a3 = -1.1506 + 0.05901 * dt
    a4 = 4.8816 - 0.08965 * dt
    return x * (1.0 - x) * (a0 + a1 * u + a2 * u * u + a3 * u * u * u + a4 * u**4)


def ethanol_water_density_kg_m3(
    w_e: float,
    temp_c: float,
    ionic_strength_m: float = 0.0,
    protein_conc_g_l: float = 0.0,
) -> float:
    """Density [kg/m^3] of ethanol-water-salt-protein liquid solution.

    Accounts for exact Redlich-Kister excess molar volume V^E(x_E, T),
    electrolyte electrostriction (~41 kg/m^3 per mol/L NaCl), and dissolved
    protein density increment (~0.27 kg/m^3 per g/L protein, v_bar = 0.73 mL/g).
    """
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    x_e = mass_frac_to_mole_frac(w)
    x_w = 1.0 - x_e
    mw_mix = x_w * MW_WATER + x_e * MW_ETHANOL
    v_w_mol = MW_WATER / pure_water_density_kg_m3(t) * 1000.0  # cm^3/mol
    v_e_mol = MW_ETHANOL / pure_ethanol_density_kg_m3(t) * 1000.0  # cm^3/mol
    v_mix_mol = x_w * v_w_mol + x_e * v_e_mol + excess_molar_volume_cm3_mol(x_e, t)
    rho_solv = (mw_mix / v_mix_mol) * 1000.0  # kg/m^3
    # Electrolyte + dissolved protein contributions (partial specific volume)
    rho_salt_inc = 41.0 * max(0.0, ionic_strength_m)
    rho_prot_inc = (1.0 - PROTEIN_PARTIAL_SPECIFIC_VOL_M3_KG * rho_solv) * max(
        0.0, protein_conc_g_l
    )
    return rho_solv + rho_salt_inc + rho_prot_inc


def volume_contraction_fraction(w_e: float, temp_c: float = 20.0) -> float:
    """Fractional volume contraction (V_ideal - V_actual) / V_ideal >= 0."""
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    if w <= 0.0 or w >= 1.0:
        return 0.0
    v_ideal = (1.0 - w) / pure_water_density_kg_m3(t) + w / pure_ethanol_density_kg_m3(t)
    v_actual = 1.0 / ethanol_water_density_kg_m3(w, t)
    return max(0.0, (v_ideal - v_actual) / v_ideal)


def mass_frac_to_vol_frac(w_e: float, temp_c: float = 20.0) -> float:
    """Convert ethanol mass fraction w_E to % v/v (as fraction in [0, 1]) at temp_c.

    Standard OIML/Cohn industrial alcoholometry defines % v/v at 20 C:
        phi_E = w_E * rho_mix(w_E, T) / rho_ethanol(T).
    """
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    if w <= 0.0:
        return 0.0
    if w >= 1.0:
        return 1.0
    rho_mix = ethanol_water_density_kg_m3(w, t)
    rho_e = pure_ethanol_density_kg_m3(t)
    return min(1.0, max(0.0, w * rho_mix / rho_e))


def vol_frac_to_mass_frac(vol_frac: float, temp_c: float = 20.0) -> float:
    """Invert ethanol volume fraction phi_E (at temp_c) to exact mass fraction w_E."""
    phi = _clamp_unit(vol_frac, "vol_frac")
    t = _check_temp_c(temp_c)
    if phi <= 0.0:
        return 0.0
    if phi >= 1.0:
        return 1.0

    def residual(w: float) -> float:
        return mass_frac_to_vol_frac(w, t) - phi

    return float(optimize.brentq(residual, 0.0, 1.0, xtol=1e-12, rtol=1e-12))


@dataclass(frozen=True)
class EthanolDosingSolution:
    """Exact vs. naive-additive comparison for dosing concentrated ethanol."""

    exact_reagent_mass_kg: float
    exact_reagent_vol_l_at_reagent_t: float
    naive_additive_reagent_vol_l: float
    naive_vol_bias_pct: float
    naive_resulting_vol_frac_20c: float
    target_vol_frac_20c: float
    resulting_vol_frac_error_pct_pts: float
    volume_contraction_l: float


def solve_ethanol_addition(
    base_water_kg: float,
    base_ethanol_kg: float,
    target_vol_frac_20c: float,
    reagent_vol_frac_20c: float = 0.95,
    reagent_temp_c: float = -15.0,
    vessel_temp_c: float = -5.0,
) -> EthanolDosingSolution:
    """Solve exact mass of cold ethanol reagent needed to hit target % v/v (20 C basis).

    Also computes the hidden dosing error that occurs when a plant uses naive
    volume-additive dosing (ignoring ethanol-water excess volume contraction V^E < 0).
    """
    if base_water_kg < 0.0 or base_ethanol_kg < 0.0:
        raise ValueError("Base masses must be non-negative.")
    w_reag = vol_frac_to_mass_frac(reagent_vol_frac_20c, 20.0)
    w_target = vol_frac_to_mass_frac(target_vol_frac_20c, 20.0)
    base_tot = base_water_kg + base_ethanol_kg
    if base_tot <= 0.0:
        raise ValueError("Base liquid mass must be strictly positive.")
    w_base = base_ethanol_kg / base_tot
    if w_target <= w_base + 1e-12:
        return EthanolDosingSolution(
            exact_reagent_mass_kg=0.0,
            exact_reagent_vol_l_at_reagent_t=0.0,
            naive_additive_reagent_vol_l=0.0,
            naive_vol_bias_pct=0.0,
            naive_resulting_vol_frac_20c=mass_frac_to_vol_frac(w_base, 20.0),
            target_vol_frac_20c=target_vol_frac_20c,
            resulting_vol_frac_error_pct_pts=0.0,
            volume_contraction_l=0.0,
        )
    if w_target >= w_reag:
        raise ValueError(
            f"Target ethanol ({target_vol_frac_20c:.3f} v/v) cannot reach or exceed "
            f"reagent strength ({reagent_vol_frac_20c:.3f} v/v)."
        )

    # Exact mass balance: (base_e + m_r * w_r) / (base_tot + m_r) = w_target
    m_reag_exact = base_tot * (w_target - w_base) / (w_reag - w_target)
    rho_reag_t = ethanol_water_density_kg_m3(w_reag, reagent_temp_c)
    v_reag_exact_l = m_reag_exact / rho_reag_t * 1000.0

    # Compare against naive volumetric-additive formula commonly coded in plant spreadsheets:
    # V_r_naive = V_base * (phi_target - phi_base) / (phi_reag - phi_target)
    phi_base = mass_frac_to_vol_frac(w_base, 20.0)
    rho_base_t = ethanol_water_density_kg_m3(w_base, vessel_temp_c)
    v_base_l = base_tot / rho_base_t * 1000.0
    v_reag_naive_l = (
        v_base_l * (target_vol_frac_20c - phi_base) / (reagent_vol_frac_20c - target_vol_frac_20c)
    )
    m_reag_naive = v_reag_naive_l * rho_reag_t / 1000.0
    w_naive_result = (base_ethanol_kg + m_reag_naive * w_reag) / (base_tot + m_reag_naive)
    phi_naive_result = mass_frac_to_vol_frac(w_naive_result, 20.0)

    # Actual volume contraction at vessel temperature
    rho_final_t = ethanol_water_density_kg_m3(w_target, vessel_temp_c)
    v_final_actual_l = (base_tot + m_reag_exact) / rho_final_t * 1000.0
    v_reag_at_vessel_t_l = (
        m_reag_exact / ethanol_water_density_kg_m3(w_reag, vessel_temp_c) * 1000.0
    )
    contraction_l = max(0.0, (v_base_l + v_reag_at_vessel_t_l) - v_final_actual_l)

    vol_bias_pct = (
        100.0 * (v_reag_naive_l - v_reag_exact_l) / v_reag_exact_l if v_reag_exact_l > 0.0 else 0.0
    )
    return EthanolDosingSolution(
        exact_reagent_mass_kg=m_reag_exact,
        exact_reagent_vol_l_at_reagent_t=v_reag_exact_l,
        naive_additive_reagent_vol_l=v_reag_naive_l,
        naive_vol_bias_pct=vol_bias_pct,
        naive_resulting_vol_frac_20c=phi_naive_result,
        target_vol_frac_20c=target_vol_frac_20c,
        resulting_vol_frac_error_pct_pts=100.0 * (phi_naive_result - target_vol_frac_20c),
        volume_contraction_l=contraction_l,
    )


def pure_water_cp_j_kg_k(temp_c: float) -> float:
    """Isobaric specific heat capacity of liquid/supercooled water [J/(kg*K)]."""
    t = _check_temp_c(temp_c)
    # Matches 4217.6 (0 C), 4184.4 (20 C), 4181.3 (25 C), slight rise into supercooled region
    return 4217.6 - 2.38 * t + 0.039 * t * t


def pure_ethanol_cp_j_kg_k(temp_c: float) -> float:
    """Isobaric specific heat capacity of pure liquid ethanol [J/(kg*K)]."""
    t = _check_temp_c(temp_c)
    # Matches NIST: 2246 (0 C), 2394 (20 C), 2438 (25 C), 2178 (-10 C)
    return 2246.0 + 7.15 * t + 0.022 * t * t


def excess_heat_capacity_j_mol_k(x_e: float) -> float:
    """Excess molar isobaric heat capacity C_p^E(x_E) [J/(mol*K)], Benson & D'Arcy (1982).

    Positive asymmetric peak (~ +12.5 J/(mol*K) near x_E = 0.14), reflecting
    hydrophobic hydration structure breaking with increasing temperature.
    """
    x = _clamp_unit(x_e, "x_e")
    if x <= 0.0 or x >= 1.0:
        return 0.0
    u = 1.0 - 2.0 * x
    # Redlich-Kister least-squares fit to Benson & D'Arcy (1982) J. Chem. Eng. Data 27:439
    # Max residual < 0.5 J/(mol*K), peak ~ +12.6 J/(mol*K) near x_E = 0.15.
    return x * (1.0 - x) * (20.31 + 25.71 * u + 68.60 * u * u + 71.27 * u * u * u)


def excess_enthalpy_j_mol(x_e: float, temp_c: float) -> float:
    """Molar excess enthalpy of mixing H^E(x_E, T) [J/mol] for ethanol + water.

    At 25 C reproduces Boyne & Williamson (1967) and Larkin (1975) (minimum ~ -782 J/mol
    at x_E ~ 0.175). Integrated thermodynamically to sub-zero T via Kirchhoff's law
    dH^E/dT = C_p^E(x_E) so mixing enthalpy and mixture heat capacity are strictly coupled.
    """
    x = _clamp_unit(x_e, "x_e")
    t = _check_temp_c(temp_c)
    if x <= 0.0 or x >= 1.0:
        return 0.0
    u = 1.0 - 2.0 * x
    # Larkin (1975) / Lama & Lu (1965) 298.15 K Redlich-Kister fit (max err < 19 J/mol):
    # x=0.05 -> -415, x=0.10 -> -675, x=0.175 -> -782 (min), x=0.30 -> -660, x=0.50 -> -455 J/mol
    h_e_25 = (
        x
        * (1.0 - x)
        * (-1781.59 - 1749.22 * u - 2941.69 * u * u - 3358.95 * u * u * u - 1584.92 * u**4)
    )
    # Exact Kirchhoff shift from 25 C to T: H^E(T) = H^E(25) + C_p^E * (T - 25)
    return h_e_25 + excess_heat_capacity_j_mol_k(x) * (t - 25.0)


def mixture_cp_j_kg_k(w_e: float, temp_c: float) -> float:
    """Specific heat capacity c_p(w_E, T) [J/(kg*K)] including excess C_p^E."""
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    x_e = mass_frac_to_mole_frac(w)
    mw_mix_kg = ((1.0 - x_e) * MW_WATER + x_e * MW_ETHANOL) / 1000.0
    cp_ideal = (1.0 - w) * pure_water_cp_j_kg_k(t) + w * pure_ethanol_cp_j_kg_k(t)
    cp_excess = excess_heat_capacity_j_mol_k(x_e) / mw_mix_kg
    return cp_ideal + cp_excess


def liquid_specific_enthalpy_j_kg(w_e: float, temp_c: float) -> float:
    """Specific enthalpy h(w_E, T) [J/kg] relative to pure liquids at 0 C.

    Strictly consistent with mixture_cp_j_kg_k(w_E, T) = dh/dT and excess_enthalpy_j_mol.
    """
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    # Exact integral of pure component cp(T) from 0 C to T
    h_w = 4217.6 * t - 1.19 * t * t + (0.039 / 3.0) * t * t * t
    h_e = 2246.0 * t + 3.575 * t * t + (0.022 / 3.0) * t * t * t
    x_e = mass_frac_to_mole_frac(w)
    mw_mix_kg = ((1.0 - x_e) * MW_WATER + x_e * MW_ETHANOL) / 1000.0
    h_excess_kg = excess_enthalpy_j_mol(x_e, t) / mw_mix_kg
    return (1.0 - w) * h_w + w * h_e + h_excess_kg


def adiabatic_mixing_temperature_c(
    m_w1: float,
    m_e1: float,
    t1_c: float,
    m_w2: float,
    m_e2: float,
    t2_c: float,
) -> tuple[float, float]:
    """Compute exact adiabatic mixing temperature [C] and isothermal heat release [kJ].

    Returns:
        (T_adiabatic_c, Q_exothermic_isothermal_at_t1_kj) where positive Q_exo means
        heat released upon isothermal mixing at t1_c.
    """
    m1 = m_w1 + m_e1
    m2 = m_w2 + m_e2
    m_tot = m1 + m2
    if m_tot <= 0.0:
        raise ValueError("Total mixing mass must be positive.")
    w1 = m_e1 / m1 if m1 > 0.0 else 0.0
    w2 = m_e2 / m2 if m2 > 0.0 else 0.0
    w_mix = (m_e1 + m_e2) / m_tot

    h_in_j = m1 * liquid_specific_enthalpy_j_kg(w1, t1_c) + m2 * liquid_specific_enthalpy_j_kg(
        w2, t2_c
    )

    def h_res(temp_c: float) -> float:
        return m_tot * liquid_specific_enthalpy_j_kg(w_mix, temp_c) - h_in_j

    t_low = min(t1_c, t2_c) - 10.0
    t_high = max(t1_c, t2_c) + 35.0
    t_ad = float(optimize.brentq(h_res, max(-39.0, t_low), min(89.0, t_high), xtol=1e-9))

    # Isothermal mixing enthalpy release at t1_c (positive = exothermic heat to remove)
    h_mix_at_t1 = m_tot * liquid_specific_enthalpy_j_kg(w_mix, t1_c)
    h_unmixed_at_t1 = m1 * liquid_specific_enthalpy_j_kg(
        w1, t1_c
    ) + m2 * liquid_specific_enthalpy_j_kg(w2, t1_c)
    q_exo_kj = -(h_mix_at_t1 - h_unmixed_at_t1) / 1000.0
    return t_ad, q_exo_kj


def dielectric_constant(w_e: float, temp_c: float) -> float:
    """Static dielectric constant eps(w_E, T) of ethanol-water, Akerlof (1932).

    Matches Akerlof (1932) JACS 54:4125:
    - Water: 87.74 (0 C), 78.36 (25 C)
    - 20 wt% EtOH: 75.7 (0 C), 67.0 (25 C)
    - 40 wt% EtOH: 62.6 (0 C), 55.0 (25 C)
    - Ethanol: 28.4 (0 C), 24.3 (25 C)
    """
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    # Akerlof exponential law eps(w, T) = eps_25(w) * exp(-b(w) * (T - 25))
    # Smooth cubic polynomial fit to Akerlof Table I (1932) across w in [0, 1]
    eps_25 = 78.36 - 56.8 * w - 6.9 * w * w + 9.64 * w * w * w
    # Thermal coefficient b(w) [1/K]: 0.00455 (water) -> 0.00615 (ethanol)
    b_coeff = 0.00455 + 0.00095 * w + 0.00065 * w * w
    return float(eps_25 * math.exp(-b_coeff * (t - 25.0)))


def dynamic_viscosity_mpa_s(
    w_e: float,
    temp_c: float,
    protein_conc_g_l: float = 0.0,
    solid_vol_frac: float = 0.0,
) -> float:
    """Dynamic viscosity mu [mPa*s = cP] of ethanol-water + dissolved protein + slurry.

    Captures the strong sub-zero hydrogen-bonding viscosity maximum (~5.3-6.8 mPa*s
    at 40 wt% EtOH, -8 to -10 C) plus intrinsic protein viscosity and Krieger-Dougherty
    slurry crowding factor.
    """
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    t_k = t + 273.15
    x_e = mass_frac_to_mole_frac(w)

    # Pure water VFT correlation: 1.002 mPa*s (20 C), 1.792 mPa*s (0 C), ~2.65 (-10 C supercooled)
    mu_w = 0.02939 * math.exp(507.88 / (t_k - 149.3))
    # Pure ethanol Arrhenius-VFT: 1.19 mPa*s (20 C), 1.77 mPa*s (0 C), 2.23 mPa*s (-10 C)
    mu_e = 0.0176 * math.exp(1235.0 / t_k)

    # Excess log-viscosity peak (strongest near x_E ~ 0.22 / w_E ~ 0.42, intensifies at low T)
    u = 1.0 - 2.0 * x_e
    temp_amp = 1.0 + 0.0175 * (20.0 - t)  # sharper cluster network at sub-zero T
    d_ln_mu = x_e * (1.0 - x_e) * temp_amp * (3.15 + 3.05 * u + 1.45 * u * u)
    mu_solv = math.exp((1.0 - x_e) * math.log(mu_w) + x_e * math.log(mu_e) + d_ln_mu)

    # Dissolved globular plasma proteins (intrinsic viscosity [eta] ~ 0.0042 L/g -> Huggins)
    c_prot = max(0.0, protein_conc_g_l)
    prot_factor = 1.0 + 0.0042 * c_prot + 0.000018 * c_prot * c_prot

    # Suspended precipitate slurry: Krieger-Dougherty with phi_max = 0.58
    phi_s = min(0.50, max(0.0, solid_vol_frac))
    slurry_factor = (1.0 - phi_s / 0.58) ** (-2.5 * 0.58)

    return float(mu_solv * prot_factor * slurry_factor)


def freezing_point_c(w_e: float, ionic_strength_m: float = 0.0) -> float:
    """Liquidus freezing point T_f(w_E, I) [degC] of ethanol-water-salt mixture.

    Calibrated to CRC Handbook ethanol-water freezing points:
    0 wt% -> 0.0 C, 8 wt% (~10% v/v) -> -3.5 C, 16 wt% (~20% v/v) -> -8.2 C,
    25 wt% (~30% v/v) -> -15.4 C, 32 wt% (~40% v/v) -> -22.2 C, 40 wt% -> -29.8 C,
    plus cryoscopic 1:1 electrolyte depression (-3.72 C per mol/L ionic strength).
    """
    w = _clamp_unit(w_e, "w_e")
    # Smooth monotonic liquidus up to w_E = 0.70 (well beyond 45% fractionation ceiling)
    w_eff = min(0.75, w)
    t_f_solv = -39.5 * w_eff - 92.0 * w_eff * w_eff + 18.0 * w_eff * w_eff * w_eff
    # Cryoscopic depression: K_f = 1.86 K*kg/mol, nu = 2 for 1:1 NaCl/NaOAc -> 3.72 * I
    t_f_salt = -3.72 * max(0.0, ionic_strength_m)
    return t_f_solv + t_f_salt


def flash_point_c(w_e: float) -> float:
    """Closed-cup flash point [degC] of aqueous ethanol (NFPA 30 / CRC data).

    Used by plant managers for ATEX / Class I Div 1 explosion-proof ventilation audits.
    Returns +100.0 C for non-flammable mixtures below 2 wt% ethanol.
    """
    w = _clamp_unit(w_e, "w_e")
    if w < 0.02:
        return 100.0
    # Matches standard closed-cup curve: 5 wt% -> ~58 C, 10 wt% -> 46 C,
    # 20 wt% -> 35 C, 40 wt% -> 26 C, 95 wt% -> 16 C, 100 wt% -> 13 C.
    return 13.0 + 46.5 * math.exp(-5.8 * (w - 0.02)) + 7.5 * (1.0 - w)


def acetate_pka(w_e: float, temp_c: float = 25.0) -> float:
    """Thermodynamic pKa of acetic acid in ethanol-water mixtures (Bates 1963 / Gelsema 1968).

    Rises from 4.756 (water, 25 C) to ~5.08 (20 wt% EtOH) and ~5.58 (40 wt% EtOH)
    due to reduced dielectric stabilization of the acetate anion and hydronium ion.
    """
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    eps_mix = dielectric_constant(w, t)
    eps_w_25 = dielectric_constant(0.0, 25.0)
    # Born electrostatic transfer term calibrated to Bates/Gelsema (0, 10, 20, 40 wt%)
    # plus weak van 't Hoff enthalpy effect (dH_ion ~ -0.4 kJ/mol for acetic acid near 25 C)
    inv_eps_shift = (1.0 / eps_mix) - (1.0 / eps_w_25)
    return float(4.756 + 150.0 * inv_eps_shift + 0.38 * w * w)


def apparent_ph_offset(w_e: float, temp_c: float = -5.0) -> float:
    """Glass-electrode apparent pH offset delta = pH_apparent - pH_true (Bates/Gelsema).

    An aqueous-calibrated glass electrode immersed directly in cold ethanol-water
    reads systematically HIGHER than true aqueous-scale proton activity pH_true
    because of liquid-junction potential and proton primary medium effect.
    """
    w = _clamp_unit(w_e, "w_e")
    t = _check_temp_c(temp_c)
    # ~ +0.04 at 10 wt%, +0.09 at 20 wt%, +0.22 at 40 wt%, weakly larger at sub-zero T
    t_factor = 1.0 + 0.004 * (20.0 - t)
    return float((0.36 * w + 0.48 * w * w) * t_factor)


def true_to_apparent_ph(ph_true: float, w_e: float, temp_c: float) -> float:
    """Convert effective proton-activity pH_true to in-situ glass-electrode reading pH_app."""
    return ph_true + apparent_ph_offset(w_e, temp_c)


def apparent_to_true_ph(ph_apparent: float, w_e: float, temp_c: float) -> float:
    """Convert in-situ aqueous-calibrated glass-electrode reading to effective pH_true."""
    return ph_apparent - apparent_ph_offset(w_e, temp_c)


def debye_huckel_a_coeff(w_e: float, temp_c: float) -> float:
    """Debye-Huckel limiting slope A_DH [(L/mol)^0.5] in natural-log units (ln gamma).

    Standard physical formula: A_DH = 1.8248e6 * sqrt(rho/1000) / (eps * T)^(3/2) * ln(10).
    At water 25 C: log10 slope = 0.509, ln slope = 1.172.
    """
    t_k = _check_temp_c(temp_c) + 273.15
    eps = dielectric_constant(w_e, temp_c)
    rho_g_cm3 = ethanol_water_density_kg_m3(w_e, temp_c) / 1000.0
    a_log10 = 1.8248e6 * math.sqrt(rho_g_cm3) / ((eps * t_k) ** 1.5)
    return float(a_log10 * math.log(10.0))


def ethanol_latent_heat_vaporization_kj_kg(temp_c: float = 78.3) -> float:
    """Latent heat of vaporization of pure ethanol [kJ/kg] (NIST: 846 kJ/kg at NBP 78.3 C)."""
    t = _check_temp_c(temp_c)
    return 924.0 - 0.996 * t
