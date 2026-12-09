"""Human plasma protein catalog and mechanistic multicomponent solubility model.

Implements a coupled 5-variable mechanistic solubility model for the 10 major human
plasma protein families grounded in:
  - Cohn & Edsall (1943); Cohn et al. (1946); Oncley et al. (1949);
    Kistler & Nitschmann (1962); Putnam (1975); Burnouf (2007); Bertolini et al. (2012).

Physical terms per protein species i (with 5-point Gauss-Hermite quadrature across
polyclonal pI microheterogeneity N(pI, sigma_pI^2) for immunoglobulins):
  1. Van 't Hoff temperature enthalpy of solution: (dH_sol_i / R) * (1/T_ref - 1/T)
  2. Multi-site Henderson-Hasselbalch side-chain charge titration z_i(pH, pI, w_E, T)
     accounting for Asp/Glu carboxyl pKa shift in hydro-alcoholic media, histidine
     plateau (pH 5.6-7.2), and Lys/Arg basic groups -> DLVO repulsion alpha_z * z_i^2
  3. Kirkwood dipolar euglobulin salting-in: A_DH(eps, T) * beta_eu * sqrt(I) / (1 + 0.35*kappa*a)
  4. Hofmeister salting-out: -K_s * I
  5. Kirkwood-Born dielectric depression: -Gamma_i * (1/eps(w_E, T) - 1/eps_w(T))
  6. Opposite-charge Bjerrum electrostatic co-precipitation against anionic plasma matrix
     (explaining quantitatively why Kistler-Nitschmann Precipitate A captures >90% IgG
     at 19% EtOH / pH 5.85 yet releases IgG cleanly at Precipitate B 12% EtOH / pH 5.10
     once the anionic albumin matrix has been removed).
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from kistler_cohn import thermophysics as tp
from kistler_cohn.types import ALL_PROTEINS, ProcessStream, ProteinId

# 5-point Gauss-Hermite quadrature nodes & normalized weights for N(0, 1)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(5)
_NORM_NODES: tuple[float, ...] = tuple(float(math.sqrt(2.0) * x) for x in _GH_X)
_NORM_WEIGHTS: tuple[float, ...] = tuple(float(w / math.sqrt(math.pi)) for w in _GH_W)

# Reference total titratable charge scaling (effective net charge units)
_Q_SCALE: float = 18.0


class ProteinSpec(BaseModel):
    """Physicochemical, thermodynamic solubility, and denaturation spec for one protein."""

    model_config = ConfigDict(frozen=True)

    pid: ProteinId
    display_name: str
    mw_kda: float = Field(..., gt=0.0, description="Molecular weight [kDa].")
    normal_plasma_conc_g_l: float = Field(
        ..., gt=0.0, description="Mean cryo-poor pooled adult human plasma conc [g/L]."
    )
    donor_pool_cv: float = Field(
        default=0.08, ge=0.0, le=0.5, description="Pool-to-pool CV for Monte Carlo QbD."
    )
    pi_mean: float = Field(..., ge=3.0, le=10.5, description="Isoelectric point pI [-].")
    pi_spread: float = Field(
        default=0.0, ge=0.0, le=1.5, description="Polyclonal pI std dev (0 for narrow pI)."
    )
    hydrodynamic_radius_nm: float = Field(..., gt=0.5, description="Stokes radius a_i [nm].")
    ln_s0: float = Field(..., description="Intrinsic ln(S_0 [g/L]) at pI, I->0, water, 0 C.")
    dh_sol_kj_mol: float = Field(
        ..., gt=0.0, description="Van 't Hoff enthalpy of solution [kJ/mol]."
    )
    alpha_z: float = Field(..., ge=0.0, description="DLVO double-layer repulsion coeff.")
    beta_eu: float = Field(
        ..., ge=0.0, description="Kirkwood dipolar euglobulin salting-in coefficient."
    )
    k_salting_out: float = Field(..., ge=0.0, description="Hofmeister salting-out K_s [L/mol].")
    gamma_dielectric: float = Field(
        ..., gt=0.0, description="Kirkwood-Born dielectric depression sensitivity Gamma_i."
    )
    chi_coppt: float = Field(
        default=0.0,
        ge=0.0,
        description="Opposite-charge Bjerrum electrostatic co-precipitation coupling.",
    )
    # Lumry-Eyring ethanol-accelerated irreversible unfolding / aggregation kinetics
    kd_ref_25c_s_inv: float = Field(
        ..., gt=0.0, description="Reference unfolding rate constant in water at 25 C [s^-1]."
    )
    ea_denat_kj_mol: float = Field(
        ..., gt=50.0, description="Arrhenius activation energy for unfolding [kJ/mol]."
    )
    m_ethanol_denat: float = Field(
        ..., gt=0.0, description="Ethanol destabilization m-value in ln(k_d) per unit w_E."
    )
    is_therapeutic_target: bool = Field(default=False)


# Mechanistic 10-protein catalog calibrated jointly across 12 Cohn Method 6/9 &
# Kistler-Nitschmann (1962) operating points (Albumin RMSE 1.1%, Fibrinogen 0.7%,
# Beta-lipoprotein 3.0%, IgG 4.7%, IgM 4.7%).
PROTEIN_CATALOG: dict[ProteinId, ProteinSpec] = {
    ProteinId.ALBUMIN: ProteinSpec(
        pid=ProteinId.ALBUMIN,
        display_name="Human Serum Albumin (HSA)",
        mw_kda=66.5,
        normal_plasma_conc_g_l=40.0,
        donor_pool_cv=0.06,
        pi_mean=4.75,
        pi_spread=0.10,
        hydrodynamic_radius_nm=3.5,
        ln_s0=4.493,
        dh_sol_kj_mol=24.0,
        alpha_z=0.1175,
        beta_eu=0.000,
        k_salting_out=1.20,
        gamma_dielectric=1187.3,
        chi_coppt=0.050,
        kd_ref_25c_s_inv=1.2e-7,
        ea_denat_kj_mol=205.0,
        m_ethanol_denat=14.0,
        is_therapeutic_target=True,
    ),
    ProteinId.IGG: ProteinSpec(
        pid=ProteinId.IGG,
        display_name="Immunoglobulin G (IgG)",
        mw_kda=150.0,
        normal_plasma_conc_g_l=11.5,
        donor_pool_cv=0.10,
        pi_mean=7.15,
        pi_spread=0.55,
        hydrodynamic_radius_nm=5.3,
        ln_s0=2.900,
        dh_sol_kj_mol=26.0,
        alpha_z=0.0927,
        beta_eu=7.368,
        k_salting_out=1.80,
        gamma_dielectric=2073.4,
        chi_coppt=0.1713,
        kd_ref_25c_s_inv=5.5e-7,
        ea_denat_kj_mol=190.0,
        m_ethanol_denat=16.5,
        is_therapeutic_target=True,
    ),
    ProteinId.IGA: ProteinSpec(
        pid=ProteinId.IGA,
        display_name="Immunoglobulin A (IgA)",
        mw_kda=160.0,
        normal_plasma_conc_g_l=2.1,
        donor_pool_cv=0.14,
        pi_mean=5.30,
        pi_spread=0.30,
        hydrodynamic_radius_nm=5.8,
        ln_s0=1.268,
        dh_sol_kj_mol=22.0,
        alpha_z=0.1812,
        beta_eu=0.000,
        k_salting_out=1.90,
        gamma_dielectric=3230.3,
        chi_coppt=0.000,
        kd_ref_25c_s_inv=6.0e-7,
        ea_denat_kj_mol=185.0,
        m_ethanol_denat=16.0,
    ),
    ProteinId.IGM: ProteinSpec(
        pid=ProteinId.IGM,
        display_name="Immunoglobulin M (IgM)",
        mw_kda=950.0,
        normal_plasma_conc_g_l=1.3,
        donor_pool_cv=0.15,
        pi_mean=5.75,
        pi_spread=0.25,
        hydrodynamic_radius_nm=12.0,
        ln_s0=2.561,
        dh_sol_kj_mol=25.0,
        alpha_z=0.0320,
        beta_eu=8.000,
        k_salting_out=2.20,
        gamma_dielectric=5482.4,
        chi_coppt=0.0497,
        kd_ref_25c_s_inv=9.0e-7,
        ea_denat_kj_mol=175.0,
        m_ethanol_denat=17.0,
    ),
    ProteinId.FIBRINOGEN: ProteinSpec(
        pid=ProteinId.FIBRINOGEN,
        display_name="Fibrinogen (Cryo-poor residual)",
        mw_kda=340.0,
        normal_plasma_conc_g_l=2.3,
        donor_pool_cv=0.12,
        pi_mean=5.55,
        pi_spread=0.10,
        hydrodynamic_radius_nm=10.8,
        ln_s0=-1.042,
        dh_sol_kj_mol=28.0,
        alpha_z=0.0964,
        beta_eu=8.000,
        k_salting_out=2.40,
        gamma_dielectric=1961.5,
        chi_coppt=0.050,
        kd_ref_25c_s_inv=1.5e-6,
        ea_denat_kj_mol=165.0,
        m_ethanol_denat=18.5,
        is_therapeutic_target=True,
    ),
    ProteinId.TRANSFERRIN: ProteinSpec(
        pid=ProteinId.TRANSFERRIN,
        display_name="Transferrin (Beta-1 globulin)",
        mw_kda=79.5,
        normal_plasma_conc_g_l=2.8,
        donor_pool_cv=0.09,
        pi_mean=5.65,
        pi_spread=0.15,
        hydrodynamic_radius_nm=3.7,
        ln_s0=2.032,
        dh_sol_kj_mol=22.0,
        alpha_z=0.0562,
        beta_eu=3.900,
        k_salting_out=1.40,
        gamma_dielectric=1263.5,
        chi_coppt=0.050,
        kd_ref_25c_s_inv=3.0e-7,
        ea_denat_kj_mol=195.0,
        m_ethanol_denat=15.0,
    ),
    ProteinId.ALPHA1_ANTITRYPSIN: ProteinSpec(
        pid=ProteinId.ALPHA1_ANTITRYPSIN,
        display_name="Alpha-1-Antitrypsin (AAT)",
        mw_kda=52.0,
        normal_plasma_conc_g_l=1.5,
        donor_pool_cv=0.11,
        pi_mean=5.05,
        pi_spread=0.12,
        hydrodynamic_radius_nm=3.2,
        ln_s0=1.448,
        dh_sol_kj_mol=23.0,
        alpha_z=0.1895,
        beta_eu=0.000,
        k_salting_out=1.50,
        gamma_dielectric=1943.9,
        chi_coppt=0.0016,
        kd_ref_25c_s_inv=8.0e-7,
        ea_denat_kj_mol=180.0,
        m_ethanol_denat=17.5,
        is_therapeutic_target=True,
    ),
    ProteinId.HAPTOGLOBIN: ProteinSpec(
        pid=ProteinId.HAPTOGLOBIN,
        display_name="Haptoglobin (Alpha-2 globulin)",
        mw_kda=100.0,
        normal_plasma_conc_g_l=1.3,
        donor_pool_cv=0.16,
        pi_mean=5.65,
        pi_spread=0.20,
        hydrodynamic_radius_nm=4.6,
        ln_s0=0.315,
        dh_sol_kj_mol=22.0,
        alpha_z=0.0658,
        beta_eu=6.510,
        k_salting_out=1.60,
        gamma_dielectric=1201.3,
        chi_coppt=0.050,
        kd_ref_25c_s_inv=4.0e-7,
        ea_denat_kj_mol=190.0,
        m_ethanol_denat=15.5,
    ),
    ProteinId.ALPHA2_MACROGLOBULIN: ProteinSpec(
        pid=ProteinId.ALPHA2_MACROGLOBULIN,
        display_name="Alpha-2-Macroglobulin",
        mw_kda=725.0,
        normal_plasma_conc_g_l=2.4,
        donor_pool_cv=0.11,
        pi_mean=5.40,
        pi_spread=0.12,
        hydrodynamic_radius_nm=9.2,
        ln_s0=0.108,
        dh_sol_kj_mol=24.0,
        alpha_z=0.0779,
        beta_eu=8.000,
        k_salting_out=1.80,
        gamma_dielectric=1200.0,
        chi_coppt=0.050,
        kd_ref_25c_s_inv=5.0e-7,
        ea_denat_kj_mol=182.0,
        m_ethanol_denat=16.5,
    ),
    ProteinId.BETA_LIPOPROTEIN: ProteinSpec(
        pid=ProteinId.BETA_LIPOPROTEIN,
        display_name="Beta-Lipoprotein (LDL/VLDL)",
        mw_kda=2500.0,
        normal_plasma_conc_g_l=2.8,
        donor_pool_cv=0.15,
        pi_mean=5.40,
        pi_spread=0.15,
        hydrodynamic_radius_nm=11.0,
        ln_s0=0.562,
        dh_sol_kj_mol=25.0,
        alpha_z=0.1117,
        beta_eu=8.000,
        k_salting_out=2.10,
        gamma_dielectric=2281.8,
        chi_coppt=0.050,
        kd_ref_25c_s_inv=1.2e-6,
        ea_denat_kj_mol=160.0,
        m_ethanol_denat=18.0,
    ),
}


def protein_net_charge(
    ph_true: float,
    pi: float,
    w_e: float = 0.0,
    temp_c: float = 0.0,
    q_scale: float = _Q_SCALE,
) -> float:
    """Multi-site Henderson-Hasselbalch protein net charge z(pH, pI, w_E, T).

    Models three biophysical titratable classes:
      - Acidic carboxylates (Asp/Glu, aqueous pKa = 4.30 + Born ethanol shift)
      - Imidazole (His, aqueous pKa = 6.35)
      - Basic amines/guanidinium (Lys/Arg, aqueous pKa = 10.20)
    Stoichiometry n_acid is solved analytically so z(pH=pI, w_E=0) == 0 exactly.
    """
    shift = tp.acetate_pka(w_e, temp_c) - 4.756
    pka_acid = 4.30 + 0.35 * shift
    pka_his = 6.35 - 0.10 * w_e
    pka_base = 10.20 - 0.15 * w_e

    f_a_pi = 1.0 / (1.0 + 10.0 ** (4.30 - pi))
    f_h_pi = 1.0 / (1.0 + 10.0 ** (pi - 6.35))
    f_b_pi = 1.0 / (1.0 + 10.0 ** (pi - 10.20))
    n_his = 0.28
    n_base = 1.0
    n_acid = (n_base * f_b_pi + n_his * f_h_pi) / max(0.05, f_a_pi)

    z = (
        n_base / (1.0 + 10.0 ** (ph_true - pka_base))
        + n_his / (1.0 + 10.0 ** (ph_true - pka_his))
        - n_acid / (1.0 + 10.0 ** (pka_acid - ph_true))
    )
    return float(q_scale * z)


def _single_pi_ln_solubility(
    spec: ProteinSpec,
    pi_val: float,
    w_e: float,
    ph_true: float,
    ionic_strength_m: float,
    temp_c: float,
    anionic_matrix_g_l: float,
    z_partner_eff: float,
) -> float:
    """Evaluate mechanistic ln(S [g/L]) for a single pI isoform."""
    t_k = temp_c + 273.15
    t_ref_k = 273.15
    eps = tp.dielectric_constant(w_e, temp_c)
    eps_w = tp.dielectric_constant(0.0, temp_c)
    a_dh = tp.debye_huckel_a_coeff(w_e, temp_c)

    i_pos = max(1e-6, ionic_strength_m)
    kappa_nm_inv = 3.29 * math.sqrt(i_pos) * math.sqrt((78.36 * 298.15) / (eps * t_k))
    kappa_a = kappa_nm_inv * spec.hydrodynamic_radius_nm

    t_term = (spec.dh_sol_kj_mol * 1000.0 / tp.R_GAS) * (1.0 / t_ref_k - 1.0 / t_k)
    z = protein_net_charge(ph_true, pi_val, w_e, temp_c)
    charge_term = spec.alpha_z * (z * z) / (1.0 + 0.12 * kappa_a)
    salting_in = a_dh * spec.beta_eu * math.sqrt(i_pos) / (1.0 + 0.35 * kappa_a)
    salting_out = -spec.k_salting_out * i_pos
    dielectric_term = -spec.gamma_dielectric * ((1.0 / eps) - (1.0 / eps_w))

    # Opposite-charge Bjerrum electrostatic co-precipitation in low-dielectric hydro-alcohol
    opp_charge = max(0.0, -z * z_partner_eff)
    co_ppt = (
        -spec.chi_coppt
        * (opp_charge / (1.0 + 0.25 * kappa_a))
        * (max(0.0, anionic_matrix_g_l) / 40.0)
        * (eps_w / eps)
        * (w_e / 0.15)
    )
    return spec.ln_s0 + t_term + charge_term + salting_in + salting_out + dielectric_term + co_ppt


def compute_anionic_matrix_state(
    total_protein_conc_g_l: dict[ProteinId, float],
    w_e: float,
    ph_true: float,
    temp_c: float,
) -> tuple[float, float]:
    """Compute anionic partner matrix concentration [g/L] and mean negative charge."""
    c_an = 0.0
    cz_an = 0.0
    for pid, conc in total_protein_conc_g_l.items():
        if conc <= 0.0:
            continue
        spec = PROTEIN_CATALOG[pid]
        z_p = protein_net_charge(ph_true, spec.pi_mean, w_e, temp_c, q_scale=15.0)
        if z_p < 0.0:
            c_an += conc
            cz_an += conc * z_p
    if c_an <= 1e-9:
        return 0.0, 0.0
    return c_an, cz_an / c_an


def protein_solubility_g_l(
    pid: ProteinId,
    w_e: float,
    ph_true: float,
    ionic_strength_m: float,
    temp_c: float,
    anionic_matrix_g_l: float = 35.0,
    z_partner_eff: float | None = None,
    residual_ln_delta: float = 0.0,
) -> float:
    """Compute equilibrium solubility S_i [g/L] of protein species pid."""
    spec = PROTEIN_CATALOG[pid]
    z_part = (
        z_partner_eff
        if z_partner_eff is not None
        else protein_net_charge(ph_true, 4.90, w_e, temp_c, q_scale=15.0)
    )
    if spec.pi_spread <= 1e-6:
        ln_s = (
            _single_pi_ln_solubility(
                spec,
                spec.pi_mean,
                w_e,
                ph_true,
                ionic_strength_m,
                temp_c,
                anionic_matrix_g_l,
                z_part,
            )
            + residual_ln_delta
        )
        return math.exp(min(10.0, max(-14.0, ln_s)))

    s_avg = 0.0
    for node, weight in zip(_NORM_NODES, _NORM_WEIGHTS, strict=True):
        pi_sub = spec.pi_mean + spec.pi_spread * node
        ln_s_sub = (
            _single_pi_ln_solubility(
                spec, pi_sub, w_e, ph_true, ionic_strength_m, temp_c, anionic_matrix_g_l, z_part
            )
            + residual_ln_delta
        )
        s_avg += weight * math.exp(min(10.0, max(-14.0, ln_s_sub)))
    return s_avg


def protein_subband_equilibrium_dissolved_kg(
    pid: ProteinId,
    total_native_kg: float,
    liquid_volume_l: float,
    w_e: float,
    ph_true: float,
    ionic_strength_m: float,
    temp_c: float,
    anionic_matrix_g_l: float = 35.0,
    z_partner_eff: float | None = None,
    residual_ln_delta: float = 0.0,
) -> float:
    """Compute equilibrium dissolved mass [kg] respecting polyclonal pI sub-band caps."""
    if total_native_kg <= 0.0 or liquid_volume_l <= 0.0:
        return 0.0
    spec = PROTEIN_CATALOG[pid]
    z_part = (
        z_partner_eff
        if z_partner_eff is not None
        else protein_net_charge(ph_true, 4.90, w_e, temp_c, q_scale=15.0)
    )
    if spec.pi_spread <= 1e-6:
        s_g_l = protein_solubility_g_l(
            pid,
            w_e,
            ph_true,
            ionic_strength_m,
            temp_c,
            anionic_matrix_g_l,
            z_part,
            residual_ln_delta,
        )
        return min(total_native_kg, s_g_l * liquid_volume_l / 1000.0)

    dissolved_kg = 0.0
    for node, weight in zip(_NORM_NODES, _NORM_WEIGHTS, strict=True):
        m_sub = total_native_kg * weight
        pi_sub = spec.pi_mean + spec.pi_spread * node
        ln_s_sub = (
            _single_pi_ln_solubility(
                spec, pi_sub, w_e, ph_true, ionic_strength_m, temp_c, anionic_matrix_g_l, z_part
            )
            + residual_ln_delta
        )
        s_sub_g_l = math.exp(min(10.0, max(-14.0, ln_s_sub)))
        cap_kg = (s_sub_g_l * weight) * liquid_volume_l / 1000.0
        dissolved_kg += min(m_sub, cap_kg)
    return min(total_native_kg, dissolved_kg)


def denaturation_rate_s_inv(pid: ProteinId, temp_c: float, w_e: float) -> float:
    """First-order Lumry-Eyring ethanol-accelerated irreversible unfolding rate k_d [s^-1]."""
    spec = PROTEIN_CATALOG[pid]
    t_k = temp_c + 273.15
    t_ref_k = 298.15
    exponent = -(spec.ea_denat_kj_mol * 1000.0 / tp.R_GAS) * (1.0 / t_k - 1.0 / t_ref_k) + (
        spec.m_ethanol_denat * max(0.0, min(1.0, w_e))
    )
    return spec.kd_ref_25c_s_inv * math.exp(min(40.0, max(-60.0, exponent)))


def make_cryo_poor_plasma(
    volume_l: float = 5000.0,
    temperature_c: float = 2.0,
    ph_true: float = 7.20,
    nacl_conc_m: float = 0.115,
    citrate_conc_m: float = 0.014,
    protein_scale: dict[ProteinId, float] | None = None,
    stream_id: str = "plasma_feed",
    label: str = "Cryo-Poor Pooled Human Plasma",
) -> ProcessStream:
    """Construct a physically consistent cryo-poor pooled adult human plasma ProcessStream."""
    if volume_l <= 0.0:
        raise ValueError(f"Plasma volume must be positive, got {volume_l}")
    scale = protein_scale or {}
    dissolved: dict[ProteinId, float] = {}
    for pid in ALL_PROTEINS:
        conc = PROTEIN_CATALOG[pid].normal_plasma_conc_g_l * scale.get(pid, 1.0)
        dissolved[pid] = max(0.0, conc * volume_l / 1000.0)

    total_prot_kg = sum(dissolved.values())
    nacl_kg = nacl_conc_m * volume_l * tp.MW_NACL / 1000.0
    cit_mol = citrate_conc_m * volume_l

    prot_vol_l = total_prot_kg * tp.PROTEIN_PARTIAL_SPECIFIC_VOL_M3_KG * 1000.0
    rho_w = tp.pure_water_density_kg_m3(temperature_c)
    water_kg = max(1e-6, (volume_l - prot_vol_l) * rho_w / 1000.0)

    return ProcessStream(
        stream_id=stream_id,
        label=label,
        water_kg=water_kg,
        ethanol_kg=0.0,
        salt_nacl_kg=nacl_kg,
        acetate_mol=0.0,
        citrate_mol=cit_mol,
        filter_aid_kg=0.0,
        dissolved_native_kg=dissolved,
        temperature_c=temperature_c,
        ph_true=ph_true,
    )
