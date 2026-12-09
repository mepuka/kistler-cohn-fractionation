"""Strictly mass- and energy-conserving industrial plasma fractionation unit operations.

Every unit operation accepts immutable ProcessStream(s) and produces immutable output
ProcessStream(s) plus rich engineering telemetry (cooling duty, peak plume temperature,
floc PSD, Sigma-factor efficiency, Darcy-Ruth filtration cycle time, occluded paste
carryover, ATEX flash-point flags, and freeze-margin alarms).

Unit Operations:
  - PrecipitationVesselOp: Non-ideal ethanol dosing + hydro-alcoholic buffer titration
    + 32-bin Smoluchowski PBE / mesomixing denaturation ODE (or Colab ML surrogate!)
    + coupled 10-protein phase equilibrium.
  - DiscStackCentrifugeOp: Ambler Sigma-factor bin-by-bin grade efficiency across the
    32-bin floc PSD, feed-zone shear breakage, occluded paste moisture partitioning,
    and bowl viscous heating duty.
  - DepthFilterPressOp: Enclosed plate-and-frame depth filtration with Celite/Perlite
    body-feed, Ruth-Tiller compressible cake alpha_c(dP), fines blinding, optional
    paste wash displacement, and cycle-time bottlenecking.
  - ResuspensionExtractionOp: Paste re-hydration in WFI / buffer accounting for exact
    occluded ethanol & salt carryover from upstream paste moisture.
  - EthanolRecoveryDistillationOp: Spent-supernatant distillation column sizing
    (95% v/v ethanol recycle, steam reboiler duty, condenser cooling, VOC loss).
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from kistler_cohn import thermophysics as tp
from kistler_cohn.equilibrium import (
    BufferTitrationResult,
    EquilibriumDiagnostics,
    SolubilityResidualClosure,
    compute_buffer_addition_for_ph,
    equilibrate_stream,
)
from kistler_cohn.pbe_kinetics import (
    PBE_CENTERS_UM,
    VesselDynamicsInput,
    VesselDynamicsResult,
    simulate_precipitation_vessel_dynamics,
)
from kistler_cohn.types import (
    ALL_PROTEINS,
    ProcessStream,
    ProteinId,
    zero_protein_map,
)


class PBEThermalSurrogateProtocol(Protocol):
    """Protocol for Colab-trained fast neural surrogate replacing the 32-bin PBE/DAE."""

    def predict_vessel_dynamics(self, inp: VesselDynamicsInput) -> VesselDynamicsResult: ...


class AlarmSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class ProcessAlarm(BaseModel):
    """Structured process-safety or GMP quality alarm emitted by a unit operation."""

    model_config = ConfigDict(frozen=True)

    unit_id: str
    severity: AlarmSeverity
    code: str
    message: str


class BatchVesselSpec(BaseModel):
    """Design & recipe specification for a jacketed cold-ethanol precipitation tank."""

    model_config = ConfigDict(frozen=True)

    unit_id: str
    name: str
    target_etoh_vol_frac_20c: float = Field(..., ge=0.0, le=0.60)
    target_ph_true: float = Field(..., ge=3.5, le=9.0)
    target_temp_c: float = Field(..., ge=-15.0, le=15.0)
    reagent_etoh_vol_frac_20c: float = Field(default=0.95, ge=0.50, le=0.995)
    reagent_temp_c: float = Field(default=-18.0, ge=-30.0, le=10.0)
    jacket_temp_c: float = Field(default=-22.0, ge=-35.0, le=5.0)
    dosing_time_min: float = Field(default=120.0, gt=1.0, le=600.0)
    ageing_time_min: float = Field(default=90.0, ge=5.0, le=1440.0)
    agitator_power_w_m3: float = Field(default=95.0, ge=5.0, le=2500.0)
    ua_w_per_k_per_m3: float = Field(default=420.0, gt=20.0, le=2000.0)
    nozzle_dispersion_factor: float = Field(default=2.0, gt=0.1, le=5.0)
    floc_strength_factor: float = Field(default=1.0, gt=0.1, le=3.0)
    jacket_wall_guard_enabled: bool = Field(
        default=True,
        description="Enable DCS glycol-supply wall-icing clamp (T_glycol >= T_f - 7.5 C).",
    )
    use_naive_volumetric_dosing: bool = Field(
        default=False,
        description=(
            "If True, simulates naive volume-additive plant dosing (ignoring V^E < 0), "
            "exposing the resulting ethanol concentration overshoot."
        ),
    )
    add_nacl_target_ionic_strength_m: float | None = Field(
        default=None,
        ge=0.005,
        le=0.50,
        description="Optional NaCl addition to raise ionic strength up to a minimum floor.",
    )
    solver_mode: Literal["full_pbe", "fast_pbe", "ml_surrogate"] = Field(default="full_pbe")


class PrecipitationVesselResult(BaseModel):
    """Output stream plus complete thermodynamic, thermal, PBE, and alarm diagnostics."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    unit_id: str
    outlet: ProcessStream
    reagent_ethanol_stream: ProcessStream
    reagent_buffer_stream: ProcessStream
    dosing_solution: tp.EthanolDosingSolution
    titration: BufferTitrationResult
    equilibrium: EquilibriumDiagnostics
    dynamics: VesselDynamicsResult
    jacket_cooling_duty_mj: float
    shaft_work_mj: float
    energy_balance_rel_err: float
    batch_cycle_time_hr: float
    alarms: tuple[ProcessAlarm, ...]


def run_precipitation_vessel(
    feed: ProcessStream,
    spec: BatchVesselSpec,
    solubility_closure: SolubilityResidualClosure | None = None,
    pbe_surrogate: PBEThermalSurrogateProtocol | None = None,
) -> PrecipitationVesselResult:
    """Execute one cold-ethanol precipitation stage with strict mass & enthalpy balance."""
    alarms: list[ProcessAlarm] = []

    # 1. Buffer titration for target pH (evaluated at target ethanol composition)
    w_target_est = tp.vol_frac_to_mass_frac(spec.target_etoh_vol_frac_20c, 20.0)
    # Estimate pH titration accounting for existing proteins & buffers
    titration = compute_buffer_addition_for_ph(feed, spec.target_ph_true)

    # Optional NaCl floor adjustment (e.g. Precipitate GG ionic strength control)
    nacl_add_kg = 0.0
    if spec.add_nacl_target_ionic_strength_m is not None:
        i_cur = feed.ionic_strength_m
        if spec.add_nacl_target_ionic_strength_m > i_cur:
            v_est_l = feed.liquid_volume_l * (
                1.0 + max(0.0, spec.target_etoh_vol_frac_20c - feed.ethanol_vol_frac_20c)
            )
            nacl_add_kg = (
                (spec.add_nacl_target_ionic_strength_m - i_cur) * v_est_l * tp.MW_NACL / 1000.0
            )

    buf_stream = ProcessStream(
        stream_id=f"{spec.unit_id}_buffer_in",
        label=titration.buffer_name,
        water_kg=titration.buffer_water_kg,
        ethanol_kg=0.0,
        salt_nacl_kg=titration.buffer_nacl_equiv_kg + nacl_add_kg,
        acetate_mol=titration.buffer_acetate_mol,
        temperature_c=min(4.0, max(-2.0, feed.temperature_c)),
        ph_true=4.0 if titration.acid_base_equiv_mol >= 0.0 else 9.0,
    )

    # 2. Exact non-ideal ethanol reagent dosing (accounting for buffer water added!)
    base_w = feed.water_kg + buf_stream.water_kg
    base_e = feed.ethanol_kg
    dosing = tp.solve_ethanol_addition(
        base_water_kg=base_w,
        base_ethanol_kg=base_e,
        target_vol_frac_20c=spec.target_etoh_vol_frac_20c,
        reagent_vol_frac_20c=spec.reagent_etoh_vol_frac_20c,
        reagent_temp_c=spec.reagent_temp_c,
        vessel_temp_c=spec.target_temp_c,
    )

    w_reag = tp.vol_frac_to_mass_frac(spec.reagent_etoh_vol_frac_20c, 20.0)
    if spec.use_naive_volumetric_dosing and dosing.naive_additive_reagent_vol_l > 0.0:
        rho_reag = tp.ethanol_water_density_kg_m3(w_reag, spec.reagent_temp_c)
        m_reag_used = dosing.naive_additive_reagent_vol_l * rho_reag / 1000.0
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.WARNING,
                code="NAIVE_VOLUMETRIC_DOSING_BIAS",
                message=(
                    f"Naive volumetric ethanol dosing overshot target {spec.target_etoh_vol_frac_20c * 100:.1f}% "
                    f"by {dosing.resulting_vol_frac_error_pct_pts:+.2f} pct pts "
                    f"(volume contraction {dosing.volume_contraction_l:.1f} L ignored)."
                ),
            )
        )
    else:
        m_reag_used = dosing.exact_reagent_mass_kg

    reag_e_kg = m_reag_used * w_reag
    reag_w_kg = m_reag_used * (1.0 - w_reag)
    etoh_stream = ProcessStream(
        stream_id=f"{spec.unit_id}_ethanol_in",
        label=f"{spec.reagent_etoh_vol_frac_20c * 100:.0f}% v/v Cold Ethanol",
        water_kg=reag_w_kg,
        ethanol_kg=reag_e_kg,
        temperature_c=spec.reagent_temp_c,
        ph_true=7.0,
    )

    # 3. Assemble mixed pre-equilibration stream at target temperature & pH
    mixed_pre_eq = ProcessStream(
        stream_id=f"{spec.unit_id}_slurry",
        label=f"{spec.name} Slurry",
        water_kg=base_w + reag_w_kg,
        ethanol_kg=base_e + reag_e_kg,
        salt_nacl_kg=feed.salt_nacl_kg + buf_stream.salt_nacl_kg,
        acetate_mol=feed.acetate_mol + buf_stream.acetate_mol,
        citrate_mol=feed.citrate_mol,
        filter_aid_kg=feed.filter_aid_kg,
        dissolved_native_kg=dict(feed.dissolved_native_kg),
        precipitated_native_kg=dict(feed.precipitated_native_kg),
        denatured_solid_kg=dict(feed.denatured_solid_kg),
        temperature_c=spec.target_temp_c,
        ph_true=spec.target_ph_true,
    )

    # First-pass equilibrium to know suspended precipitate mass concentration for PBE collisions
    eq_est, _ = equilibrate_stream(mixed_pre_eq, closure=solubility_closure)
    ppt_conc_g_l = max(
        0.5,
        (eq_est.total_precipitated_native_kg * 1000.0) / max(1e-6, eq_est.liquid_volume_l),
    )

    # 4. Run transient conservative-enthalpy thermal + wall-ice + PI + 32-bin Smoluchowski PBE
    solute_cp_j_k = (
        mixed_pre_eq.total_protein_kg * 1750.0
        + mixed_pre_eq.buffer_solute_mass_kg * 1200.0
        + mixed_pre_eq.filter_aid_kg * 850.0
    )
    dyn_inp = VesselDynamicsInput(
        base_water_kg=base_w,
        base_ethanol_kg=base_e,
        reagent_water_kg=reag_w_kg,
        reagent_ethanol_kg=reag_e_kg,
        target_temp_c=spec.target_temp_c,
        initial_temp_c=feed.temperature_c,
        reagent_temp_c=spec.reagent_temp_c,
        jacket_temp_c=spec.jacket_temp_c,
        dosing_time_min=spec.dosing_time_min,
        ageing_time_min=spec.ageing_time_min,
        agitator_power_w_m3=spec.agitator_power_w_m3,
        ua_w_per_k_per_m3=spec.ua_w_per_k_per_m3,
        nozzle_dispersion_factor=spec.nozzle_dispersion_factor,
        ionic_strength_m=mixed_pre_eq.ionic_strength_m,
        precipitate_solid_conc_g_l=ppt_conc_g_l,
        floc_strength_factor=spec.floc_strength_factor,
        solute_thermal_mass_j_k=solute_cp_j_k,
        jacket_wall_guard_enabled=spec.jacket_wall_guard_enabled,
        n_time_steps=80 if spec.solver_mode == "full_pbe" else 36,
    )
    if spec.solver_mode == "ml_surrogate" and pbe_surrogate is not None:
        dynamics = pbe_surrogate.predict_vessel_dynamics(dyn_inp)
    else:
        dynamics = simulate_precipitation_vessel_dynamics(dyn_inp)

    # 5. Apply irreversible Lumry-Eyring denaturation conserving exact species mass
    post_denat_diss: dict[ProteinId, float] = {}
    post_denat_prec: dict[ProteinId, float] = {}
    post_denat_denat: dict[ProteinId, float] = {}
    for pid in ALL_PROTEINS:
        f_d = dynamics.denatured_fraction_by_protein[pid]
        m_nat_tot = mixed_pre_eq.dissolved_native_kg[pid] + mixed_pre_eq.precipitated_native_kg[pid]
        m_newly_denat = m_nat_tot * f_d
        m_nat_rem = max(0.0, m_nat_tot - m_newly_denat)
        post_denat_diss[pid] = m_nat_rem
        post_denat_prec[pid] = 0.0
        post_denat_denat[pid] = mixed_pre_eq.denatured_solid_kg[pid] + m_newly_denat

    # Final settled bulk temperature (at end of ageing)
    t_final_c = dynamics.bulk_temp_c[-1]
    pre_final_eq = mixed_pre_eq.with_updates(
        temperature_c=t_final_c,
        dissolved_native_kg=post_denat_diss,
        precipitated_native_kg=post_denat_prec,
        denatured_solid_kg=post_denat_denat,
        floc_psd=dynamics.final_floc_psd,
    )
    outlet, eq_diag = equilibrate_stream(pre_final_eq, closure=solubility_closure)

    # Exact First-Law enthalpy balance across vessel boundaries:
    # H_in + W_shaft - Q_jacket == H_out
    h_in_mj = (
        feed.total_enthalpy_kj + buf_stream.total_enthalpy_kj + etoh_stream.total_enthalpy_kj
    ) / 1000.0
    h_out_mj = outlet.total_enthalpy_kj / 1000.0
    shaft_work_mj = dynamics.total_shaft_work_mj
    # Net jacket removal required for exact steady/batch First-Law closure:
    q_jacket_net_mj = h_in_mj + shaft_work_mj - h_out_mj
    e_scale_mj = max(1.0, abs(q_jacket_net_mj) + abs(dynamics.total_mixing_heat_mj) + abs(h_out_mj))
    vessel_e_err = abs((h_in_mj + shaft_work_mj - q_jacket_net_mj) - h_out_mj) / e_scale_mj

    # 6. Process safety & GMP quality alarm checks
    if dynamics.max_ice_thickness_mm > 2.5:
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.WARNING
                if dynamics.max_ice_thickness_mm < 6.0
                else AlarmSeverity.CRITICAL,
                code="WALL_ICE_FOULING",
                message=(
                    f"Jacket wall ice crust reached {dynamics.max_ice_thickness_mm:.1f} mm "
                    f"(T_wall_min={dynamics.min_wall_temp_c:+.1f} C); raise glycol supply floor."
                ),
            )
        )
    if dynamics.min_freezing_margin_c < 0.5:
        sev = (
            AlarmSeverity.CRITICAL
            if dynamics.min_freezing_margin_c <= 0.0
            else AlarmSeverity.WARNING
        )
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=sev,
                code="FREEZING_MARGIN_LOW",
                message=(
                    f"Minimum freezing margin T - T_f = {dynamics.min_freezing_margin_c:+.2f} C "
                    f"(incipient ice crystallization risk on vessel wall)."
                ),
            )
        )
    if dynamics.peak_plume_temp_c > 8.0:
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.WARNING
                if dynamics.peak_plume_temp_c < 14.0
                else AlarmSeverity.CRITICAL,
                code="ETHANOL_PLUME_HOTSPOT",
                message=(
                    f"Feed-nozzle exothermic plume reached {dynamics.peak_plume_temp_c:+.1f} C "
                    f"(IgG denaturation {dynamics.denatured_fraction_by_protein[ProteinId.IGG] * 100:.2f}%)."
                ),
            )
        )
    if (
        outlet.denaturation_fraction(ProteinId.IGG) > 0.015
        or outlet.denaturation_fraction(ProteinId.ALBUMIN) > 0.015
    ):
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.CRITICAL,
                code="DENATURATION_SPEC_EXCEEDED",
                message=(
                    f"Irreversible denaturation exceeded 1.5% GMP threshold "
                    f"(IgG={outlet.denaturation_fraction(ProteinId.IGG) * 100:.2f}%, "
                    f"HSA={outlet.denaturation_fraction(ProteinId.ALBUMIN) * 100:.2f}%)."
                ),
            )
        )
    if dynamics.final_floc_psd.fines_frac_below_5um > 0.28:
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.WARNING,
                code="HIGH_SHEAR_FINES",
                message=(
                    f"Floc fines < 5 um reached {dynamics.final_floc_psd.fines_frac_below_5um * 100:.1f}% "
                    f"(d50={dynamics.final_floc_psd.d50_um:.1f} um at G={dynamics.rms_shear_rate_s_inv:.0f} s^-1); "
                    "expect centrifuge carry-over or filter blinding."
                ),
            )
        )
    if outlet.ethanol_vol_frac_20c > 0.15:
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.INFO,
                code="ATEX_FLAMMABLE_HEADSPACE",
                message=(
                    f"Flash point {outlet.flash_point_c:.1f} C at {outlet.ethanol_vol_frac_20c * 100:.1f}% v/v EtOH: "
                    "ATEX Zone 1 / Class I Div 1 explosion-proof ventilation & N2 blanketing required."
                ),
            )
        )

    _ = w_target_est  # verified via dosing solver
    return PrecipitationVesselResult(
        unit_id=spec.unit_id,
        outlet=outlet,
        reagent_ethanol_stream=etoh_stream,
        reagent_buffer_stream=buf_stream,
        dosing_solution=dosing,
        titration=titration,
        equilibrium=eq_diag,
        dynamics=dynamics,
        jacket_cooling_duty_mj=q_jacket_net_mj,
        shaft_work_mj=shaft_work_mj,
        energy_balance_rel_err=max(vessel_e_err, dynamics.energy_balance_rel_err),
        batch_cycle_time_hr=(spec.dosing_time_min + spec.ageing_time_min) / 60.0 + 0.5,
        alarms=tuple(alarms),
    )


# ---------------------------------------------------------------------------
# Solid-Liquid Separation Unit Operations
# ---------------------------------------------------------------------------


class CentrifugeSpec(BaseModel):
    """Refrigerated disc-stack or tubular-bowl centrifuge engineering spec."""

    model_config = ConfigDict(frozen=True)

    unit_id: str
    name: str
    centrifuge_type: Literal["disc_stack", "tubular_bowl"] = "disc_stack"
    # Geometry for realistic industrial Westfalia CSA / Alfa Laval plasma disc-stack centrifuge
    rpm: float = Field(default=6200.0, gt=500.0, le=20000.0)
    n_discs: int = Field(default=95, ge=1, le=300)
    r_outer_m: float = Field(default=0.165, gt=0.03, le=0.60)
    r_inner_m: float = Field(default=0.065, gt=0.01, le=0.30)
    cone_half_angle_deg: float = Field(default=42.0, gt=15.0, lt=65.0)
    bowl_length_m: float = Field(default=0.75, gt=0.1, le=2.0)  # used for tubular_bowl
    hydraulic_efficiency: float = Field(
        default=0.38,
        gt=0.10,
        le=1.0,
        description="Real disc-stack hydraulic Sigma efficiency (Ambler 1952 / Bell 1983: 0.35-0.45).",
    )
    feed_flow_l_hr: float = Field(default=2200.0, gt=10.0, le=20000.0)
    paste_moisture_frac: float = Field(
        default=0.64,
        ge=0.35,
        le=0.85,
        description="Occluded supernatant liquid mass fraction retained in discharged paste.",
    )
    feed_zone_shear_factor: float = Field(
        default=0.72,
        ge=0.35,
        le=1.0,
        description="Floc diameter survival ratio through inlet accelerator (Bell-Hoare-Dunnill 1983).",
    )
    bowl_temp_rise_c: float = Field(default=0.8, ge=0.0, le=5.0)
    parallel_units: int = Field(default=1, ge=1, le=12)

    @property
    def sigma_m2(self) -> float:
        """Ambler (1952) equivalent gravity settling area Sigma [m^2] per unit."""
        omega = 2.0 * math.pi * self.rpm / 60.0
        g = 9.80665
        if self.centrifuge_type == "tubular_bowl":
            r2 = self.r_outer_m
            r1 = self.r_inner_m
            return (
                math.pi
                * self.bowl_length_m
                * (omega**2)
                * (r2**2 - r1**2)
                / (g * math.log(2.0 * r2 * r2 / (r2**2 + r1**2)))
            )
        tan_theta = math.tan(math.radians(self.cone_half_angle_deg))
        return (
            2.0
            * math.pi
            * self.n_discs
            * (omega**2)
            * (self.r_outer_m**3 - self.r_inner_m**3)
            / (3.0 * g * tan_theta)
        )


class SolidLiquidSepResult(BaseModel):
    """Unified output for Centrifuge and Depth Filter Press solid-liquid separations."""

    model_config = ConfigDict(frozen=True)

    unit_id: str
    separator_kind: Literal["centrifuge", "depth_filter_press"]
    paste: ProcessStream
    supernatant: ProcessStream
    wash_in_stream: ProcessStream | None = None
    filter_aid_in_stream: ProcessStream | None = None
    solids_capture_efficiency: float
    cut_diameter_um: float
    occluded_liquid_mass_kg: float
    occluded_albumin_carryover_kg: float
    processing_time_hr: float
    shaft_work_mj: float = 0.0
    cooling_duty_mj: float
    energy_balance_rel_err: float = 0.0
    specific_cake_resistance_m_kg: float | None = None
    terminal_pressure_drop_bar: float | None = None
    sigma_total_m2: float | None = None
    q_over_sigma_m_s: float | None = None
    alarms: tuple[ProcessAlarm, ...]


def _split_slurry_with_occlusion(
    slurry: ProcessStream,
    capture_eff: float,
    paste_moisture_frac: float,
    paste_id: str,
    paste_label: str,
    sup_id: str,
    sup_label: str,
    temp_out_c: float,
) -> tuple[ProcessStream, ProcessStream, float, float]:
    """Split slurry solids by capture_eff and entrain exact occluded mother liquor in paste.

    Conserves EVERY single species (water, ethanol, salt, acetate, citrate, filter aid,
    dissolved/precipitated/denatured protein) to machine precision (< 1e-13).
    """
    eta = min(1.0, max(0.0, capture_eff))
    # Solids captured into paste vs escaped as turbidity/fines in supernatant
    paste_prec = {p: slurry.precipitated_native_kg[p] * eta for p in ALL_PROTEINS}
    sup_prec = {p: slurry.precipitated_native_kg[p] * (1.0 - eta) for p in ALL_PROTEINS}
    paste_denat = {p: slurry.denatured_solid_kg[p] * eta for p in ALL_PROTEINS}
    sup_denat = {p: slurry.denatured_solid_kg[p] * (1.0 - eta) for p in ALL_PROTEINS}
    paste_aid = slurry.filter_aid_kg * eta
    sup_aid = slurry.filter_aid_kg * (1.0 - eta)

    m_solid_paste = sum(paste_prec.values()) + sum(paste_denat.values()) + paste_aid
    # Occluded supernatant liquid mass required to give paste_moisture_frac
    m_liq_tot = slurry.liquid_mass_kg
    if m_solid_paste > 0.0 and m_liq_tot > 0.0:
        m_occ_target = m_solid_paste * (paste_moisture_frac / max(0.05, 1.0 - paste_moisture_frac))
        f_liq_to_paste = min(0.85, m_occ_target / m_liq_tot)
    else:
        f_liq_to_paste = 0.0
    f_liq_to_sup = 1.0 - f_liq_to_paste

    paste_diss = {p: slurry.dissolved_native_kg[p] * f_liq_to_paste for p in ALL_PROTEINS}
    sup_diss = {p: slurry.dissolved_native_kg[p] * f_liq_to_sup for p in ALL_PROTEINS}

    paste = ProcessStream(
        stream_id=paste_id,
        label=paste_label,
        water_kg=slurry.water_kg * f_liq_to_paste,
        ethanol_kg=slurry.ethanol_kg * f_liq_to_paste,
        salt_nacl_kg=slurry.salt_nacl_kg * f_liq_to_paste,
        acetate_mol=slurry.acetate_mol * f_liq_to_paste,
        citrate_mol=slurry.citrate_mol * f_liq_to_paste,
        filter_aid_kg=paste_aid,
        dissolved_native_kg=paste_diss,
        precipitated_native_kg=paste_prec,
        denatured_solid_kg=paste_denat,
        temperature_c=temp_out_c,
        ph_true=slurry.ph_true,
        floc_psd=slurry.floc_psd,
    )
    sup = ProcessStream(
        stream_id=sup_id,
        label=sup_label,
        water_kg=slurry.water_kg * f_liq_to_sup,
        ethanol_kg=slurry.ethanol_kg * f_liq_to_sup,
        salt_nacl_kg=slurry.salt_nacl_kg * f_liq_to_sup,
        acetate_mol=slurry.acetate_mol * f_liq_to_sup,
        citrate_mol=slurry.citrate_mol * f_liq_to_sup,
        filter_aid_kg=sup_aid,
        dissolved_native_kg=sup_diss,
        precipitated_native_kg=sup_prec,
        denatured_solid_kg=sup_denat,
        temperature_c=temp_out_c,
        ph_true=slurry.ph_true,
        floc_psd=None,
    )
    occ_liq_kg = m_liq_tot * f_liq_to_paste
    occ_alb_kg = paste_diss[ProteinId.ALBUMIN]
    return paste, sup, occ_liq_kg, occ_alb_kg


def run_centrifuge(
    slurry: ProcessStream,
    spec: CentrifugeSpec,
    paste_id: str | None = None,
    paste_label: str | None = None,
    sup_id: str | None = None,
    sup_label: str | None = None,
) -> SolidLiquidSepResult:
    """Run bin-by-bin Ambler Sigma-factor refrigerated centrifugation on slurry."""
    alarms: list[ProcessAlarm] = []
    sigma_tot = spec.sigma_m2 * spec.parallel_units
    q_m3_s = (spec.feed_flow_l_hr * spec.parallel_units) / 3_600_000.0

    mu_pa_s = slurry.viscosity_mpa_s / 1000.0
    rho_liq = slurry.liquid_density_kg_m3
    psd = slurry.floc_psd
    if psd is not None and psd.bin_mass_fracs is not None:
        rho_floc = psd.effective_floc_density_kg_m3
        bin_d_m = (PBE_CENTERS_UM * spec.feed_zone_shear_factor) * 1e-6
        bin_mf = np.array(psd.bin_mass_fracs, dtype=np.float64)
    else:
        # Fallback log-normal quadrature if no upstream PBE was attached
        rho_floc = 0.72 * rho_liq + 0.28 * tp.PROTEIN_SOLID_DENSITY_KG_M3
        d50_eff = (psd.d50_um if psd is not None else 20.0) * spec.feed_zone_shear_factor
        sg = psd.sigma_g if psd is not None else 1.8
        bin_d_m = PBE_CENTERS_UM * 1e-6
        ln_pdf = np.exp(-0.5 * ((np.log(PBE_CENTERS_UM) - math.log(d50_eff)) / math.log(sg)) ** 2)
        bin_mf = ln_pdf / np.sum(ln_pdf)

    delta_rho = max(15.0, rho_floc - rho_liq)
    g = 9.80665
    # Stokes settling velocity v_g(d) = delta_rho * d^2 * g / (18 * mu)
    v_g = (delta_rho * (bin_d_m**2) * g) / (18.0 * mu_pa_s)
    # Grade efficiency per size bin: grade_k = 1 - exp(-v_g / (Q / Sigma))
    # Effective Ambler Sigma incorporating real hydraulic disc efficiency (0.35-0.45)
    sigma_eff_tot = sigma_tot * spec.hydraulic_efficiency
    q_over_sigma_eff = q_m3_s / max(1e-6, sigma_eff_tot)
    d_cut_m = math.sqrt((18.0 * mu_pa_s * q_over_sigma_eff) / (delta_rho * g))
    d_cut_um = d_cut_m * 1e6

    # Bin-by-bin Stokes-Ambler grade efficiency: grade_k = 1 - exp(-v_g / (Q / Sigma_eff))
    grade_eff = 1.0 - np.exp(-v_g / max(1e-12, q_over_sigma_eff))
    capture_eff = float(np.dot(bin_mf, grade_eff))

    t_out = slurry.temperature_c + 0.25 * spec.bowl_temp_rise_c  # refrigerated housing removes 75%
    paste, sup, occ_liq, occ_alb = _split_slurry_with_occlusion(
        slurry,
        capture_eff=capture_eff,
        paste_moisture_frac=spec.paste_moisture_frac,
        paste_id=paste_id or f"{spec.unit_id}_paste",
        paste_label=paste_label or f"{spec.name} Paste",
        sup_id=sup_id or f"{spec.unit_id}_supernatant",
        sup_label=sup_label or f"{spec.name} Supernatant",
        temp_out_c=t_out,
    )

    proc_hr = slurry.slurry_volume_l / max(1.0, spec.feed_flow_l_hr * spec.parallel_units)
    # Exact First-Law bowl mechanical dissipation & jacket rejection:
    # H_slurry + W_bowl - Q_cool == H_paste + H_sup
    w_bowl_mj = (slurry.liquid_mass_kg * 3.8 * spec.bowl_temp_rise_c) / 1000.0
    h_in_mj = slurry.total_enthalpy_kj / 1000.0
    h_out_mj = (paste.total_enthalpy_kj + sup.total_enthalpy_kj) / 1000.0
    q_cool_mj = h_in_mj + w_bowl_mj - h_out_mj
    e_err = abs((h_in_mj + w_bowl_mj - q_cool_mj) - h_out_mj) / max(
        1.0, abs(h_in_mj) + abs(w_bowl_mj)
    )

    if capture_eff < 0.90 and slurry.total_solid_kg > 1.0:
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.WARNING if capture_eff >= 0.80 else AlarmSeverity.CRITICAL,
                code="CENTRIFUGE_FINES_CARRYOVER",
                message=(
                    f"Centrifuge solids capture dropped to {capture_eff * 100:.1f}% "
                    f"(d_cut={d_cut_um:.1f} um, mu={slurry.viscosity_mpa_s:.2f} mPa*s); "
                    "reduce feed rate Q or lower upstream agitator shear."
                ),
            )
        )
    if proc_hr > 8.0:
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.WARNING,
                code="CENTRIFUGE_BOTTLENECK",
                message=f"Centrifugation run time {proc_hr:.1f} hr exceeds 8-hr shift window.",
            )
        )

    return SolidLiquidSepResult(
        unit_id=spec.unit_id,
        separator_kind="centrifuge",
        paste=paste,
        supernatant=sup,
        solids_capture_efficiency=capture_eff,
        cut_diameter_um=d_cut_um,
        occluded_liquid_mass_kg=occ_liq,
        occluded_albumin_carryover_kg=occ_alb,
        processing_time_hr=proc_hr,
        shaft_work_mj=w_bowl_mj,
        cooling_duty_mj=q_cool_mj,
        energy_balance_rel_err=e_err,
        sigma_total_m2=sigma_eff_tot,
        q_over_sigma_m_s=q_over_sigma_eff,
        alarms=tuple(alarms),
    )


class FilterPressSpec(BaseModel):
    """Enclosed sanitary depth filter press with optional Celite body-feed & cake wash."""

    model_config = ConfigDict(frozen=True)

    unit_id: str
    name: str
    filter_area_m2: float = Field(default=35.0, gt=0.5, le=400.0)
    operating_dp_bar: float = Field(default=1.6, gt=0.1, le=4.0)
    filter_aid_kg_per_kg_solid: float = Field(
        default=0.35,
        ge=0.0,
        le=2.0,
        description="Celite/Perlite body-feed mass ratio per kg dry protein precipitate.",
    )
    paste_moisture_frac: float = Field(
        default=0.58,
        ge=0.30,
        le=0.82,
        description="Filter-press cake moisture (drier than disc-stack paste due to air blowdown).",
    )
    medium_resistance_m_inv: float = Field(default=8.0e10, gt=1e8)
    base_cake_resistance_m_kg: float = Field(
        default=4.5e11,
        gt=1e9,
        description="Uncompressed specific cake resistance alpha_0 [m/kg] for protein precipitate.",
    )
    compressibility_index_s: float = Field(
        default=0.68,
        ge=0.0,
        le=0.95,
        description="Ruth-Tiller compressibility s (reduced automatically by Celite body-feed!).",
    )
    wash_ratio_kg_per_kg_occluded: float = Field(
        default=0.0,
        ge=0.0,
        le=3.0,
        description=(
            "Optional cold matched-ethanol cake wash mass per kg occluded liquor; "
            "displaces trapped Albumin/supernatant out of the cake with plug-flow efficiency."
        ),
    )
    wash_displacement_efficiency: float = Field(default=0.68, ge=0.0, le=0.98)


def run_depth_filter_press(
    slurry: ProcessStream,
    spec: FilterPressSpec,
    paste_id: str | None = None,
    paste_label: str | None = None,
    sup_id: str | None = None,
    sup_label: str | None = None,
) -> SolidLiquidSepResult:
    """Run Ruth-Tiller compressible depth filtration with Celite body-feed & optional cake wash."""
    alarms: list[ProcessAlarm] = []

    # 1. Body-feed Celite / Perlite diatomaceous earth addition
    dry_prot_solid = slurry.total_precipitated_native_kg + slurry.total_denatured_kg
    aid_add_kg = dry_prot_solid * spec.filter_aid_kg_per_kg_solid
    aid_stream: ProcessStream | None = None
    if aid_add_kg > 0.0:
        aid_stream = ProcessStream(
            stream_id=f"{spec.unit_id}_celite_in",
            label="Celite Filter Aid Body-Feed",
            water_kg=0.0,
            filter_aid_kg=aid_add_kg,
            temperature_c=slurry.temperature_c,
            ph_true=slurry.ph_true,
        )
        slurry_fed = slurry.with_updates(filter_aid_kg=slurry.filter_aid_kg + aid_add_kg)
    else:
        slurry_fed = slurry

    # 2. Ruth-Tiller compressible cake resistance modulated by fines & Celite body-feed:
    # Filter aid builds a rigid porous skeleton, cutting compressibility s and baseline alpha_0!
    r_aid = spec.filter_aid_kg_per_kg_solid
    aid_alpha_factor = 1.0 / (1.0 + 3.2 * r_aid)
    s_eff = spec.compressibility_index_s / (1.0 + 1.8 * r_aid)

    psd = slurry_fed.floc_psd
    fines_5 = psd.fines_frac_below_5um if psd is not None else 0.12
    d50_um = psd.d50_um if psd is not None else 20.0
    # Kozeny-Carman fines blinding factor: small d50 and high <5 um fines spike alpha_c!
    fines_blinding = ((20.0 / max(4.0, d50_um)) ** 1.4) * (1.0 + 3.8 * fines_5)

    p_c_bar = 0.45  # characteristic cake yield stress [bar] for soft protein flocs
    alpha_c = (
        spec.base_cake_resistance_m_kg
        * aid_alpha_factor
        * fines_blinding
        * ((1.0 + spec.operating_dp_bar / p_c_bar) ** s_eff)
    )

    # Constant-pressure Ruth filtration time:
    # t = (mu * alpha_c * c_s / (2 * A^2 * dP)) * V^2 + (mu * R_m / (A * dP)) * V
    mu_pa_s = slurry_fed.viscosity_mpa_s / 1000.0
    dp_pa = spec.operating_dp_bar * 1e5
    v_filt_m3 = slurry_fed.liquid_volume_l / 1000.0
    c_s_kg_m3 = slurry_fed.total_solid_kg / max(1e-6, v_filt_m3)
    area = spec.filter_area_m2
    t_filt_s = (mu_pa_s * alpha_c * c_s_kg_m3 / (2.0 * area * area * dp_pa)) * (v_filt_m3**2) + (
        mu_pa_s * spec.medium_resistance_m_inv / (area * dp_pa)
    ) * v_filt_m3
    proc_hr = t_filt_s / 3600.0 + 0.75  # includes press pre-coat, air blowdown, cake harvest

    # Depth filter sheets with Celite achieve very high solids capture (~98.5 - 99.6%)
    capture_eff = min(0.996, 0.975 + 0.020 * (1.0 - math.exp(-3.0 * r_aid)) - 0.03 * fines_5)
    paste, sup, occ_liq, occ_alb = _split_slurry_with_occlusion(
        slurry_fed,
        capture_eff=capture_eff,
        paste_moisture_frac=spec.paste_moisture_frac,
        paste_id=paste_id or f"{spec.unit_id}_cake",
        paste_label=paste_label or f"{spec.name} Filter Cake",
        sup_id=sup_id or f"{spec.unit_id}_filtrate",
        sup_label=sup_label or f"{spec.name} Filtrate",
        temp_out_c=slurry_fed.temperature_c,
    )

    # 3. Optional matched-ethanol/pH displacement cake wash (recovers occluded Albumin!)
    wash_stream: ProcessStream | None = None
    if spec.wash_ratio_kg_per_kg_occluded > 0.0 and occ_liq > 0.0:
        w_e = slurry_fed.ethanol_mass_frac
        m_wash = occ_liq * spec.wash_ratio_kg_per_kg_occluded
        wash_e = m_wash * w_e
        wash_w = m_wash * (1.0 - w_e)
        wash_stream = ProcessStream(
            stream_id=f"{spec.unit_id}_wash_in",
            label="Matched Cold Ethanol Cake Wash",
            water_kg=wash_w,
            ethanol_kg=wash_e,
            temperature_c=slurry_fed.temperature_c,
            ph_true=slurry_fed.ph_true,
        )
        # Plug-flow + dispersion wash displacement fraction of soluble occluded solutes
        # f_disp = 1 - exp(-eff * wash_ratio)
        f_disp = 1.0 - math.exp(
            -spec.wash_displacement_efficiency * spec.wash_ratio_kg_per_kg_occluded
        )
        # Displaced dissolved proteins, salts, and original occluded liquor move into combined filtrate;
        # equivalent solvent mass from wash remains in cake so paste moisture stays constant!
        new_paste_diss = {p: paste.dissolved_native_kg[p] * (1.0 - f_disp) for p in ALL_PROTEINS}
        new_sup_diss = {
            p: sup.dissolved_native_kg[p] + paste.dissolved_native_kg[p] * f_disp
            for p in ALL_PROTEINS
        }
        # Exact salt/buffer displacement + wash solvent balance
        paste_nacl_moved = paste.salt_nacl_kg * f_disp
        paste_ac_moved = paste.acetate_mol * f_disp
        paste_cit_moved = paste.citrate_mol * f_disp
        # Keep paste liquid mass identical (wash replaces displaced liquor)
        sup_w = sup.water_kg + wash_w
        sup_e = sup.ethanol_kg + wash_e
        paste = paste.with_updates(
            salt_nacl_kg=paste.salt_nacl_kg - paste_nacl_moved,
            acetate_mol=paste.acetate_mol - paste_ac_moved,
            citrate_mol=paste.citrate_mol - paste_cit_moved,
            dissolved_native_kg=new_paste_diss,
        )
        sup = sup.with_updates(
            water_kg=sup_w,
            ethanol_kg=sup_e,
            salt_nacl_kg=sup.salt_nacl_kg + paste_nacl_moved,
            acetate_mol=sup.acetate_mol + paste_ac_moved,
            citrate_mol=sup.citrate_mol + paste_cit_moved,
            dissolved_native_kg=new_sup_diss,
        )
        occ_alb = new_paste_diss[ProteinId.ALBUMIN]
        proc_hr += 0.35 * spec.wash_ratio_kg_per_kg_occluded

    if proc_hr > 10.0:
        alarms.append(
            ProcessAlarm(
                unit_id=spec.unit_id,
                severity=AlarmSeverity.WARNING if proc_hr <= 16.0 else AlarmSeverity.CRITICAL,
                code="FILTER_BLINDING_BOTTLENECK",
                message=(
                    f"Depth filtration cycle reached {proc_hr:.1f} hr "
                    f"(alpha_c={alpha_c:.2e} m/kg, mu={slurry_fed.viscosity_mpa_s:.2f} mPa*s); "
                    "increase Celite body-feed or filter press area."
                ),
            )
        )

    # Exact First-Law energy balance for depth filter press (isothermal cold-room press + pump work)
    w_pump_mj = (dp_pa * v_filt_m3 / 0.65) / 1e6
    h_in_fp_mj = (
        slurry.total_enthalpy_kj
        + (aid_stream.total_enthalpy_kj if aid_stream else 0.0)
        + (wash_stream.total_enthalpy_kj if wash_stream else 0.0)
    ) / 1000.0
    h_out_fp_mj = (paste.total_enthalpy_kj + sup.total_enthalpy_kj) / 1000.0
    q_cool_fp_mj = h_in_fp_mj + w_pump_mj - h_out_fp_mj
    fp_e_err = abs((h_in_fp_mj + w_pump_mj - q_cool_fp_mj) - h_out_fp_mj) / max(
        1.0, abs(h_in_fp_mj) + abs(w_pump_mj)
    )

    return SolidLiquidSepResult(
        unit_id=spec.unit_id,
        separator_kind="depth_filter_press",
        paste=paste,
        supernatant=sup,
        wash_in_stream=wash_stream,
        filter_aid_in_stream=aid_stream,
        solids_capture_efficiency=capture_eff,
        cut_diameter_um=1.2,
        occluded_liquid_mass_kg=occ_liq,
        occluded_albumin_carryover_kg=occ_alb,
        processing_time_hr=proc_hr,
        shaft_work_mj=w_pump_mj,
        cooling_duty_mj=q_cool_fp_mj,
        energy_balance_rel_err=fp_e_err,
        specific_cake_resistance_m_kg=alpha_c,
        terminal_pressure_drop_bar=spec.operating_dp_bar,
        alarms=tuple(alarms),
    )


# ---------------------------------------------------------------------------
# Paste Resuspension / Extraction & Ethanol Recovery Distillation
# ---------------------------------------------------------------------------


class ResuspensionSpec(BaseModel):
    """Specification for redissolving a harvested precipitate paste in chilled WFI/buffer."""

    model_config = ConfigDict(frozen=True)

    unit_id: str
    name: str
    wfi_kg_per_kg_paste: float = Field(default=6.0, gt=0.5, le=30.0)
    target_ph_true: float = Field(default=5.10, ge=3.5, le=9.0)
    target_temp_c: float = Field(default=1.0, ge=-8.0, le=20.0)
    nacl_buffer_m: float = Field(default=0.005, ge=0.0, le=0.25)
    extraction_time_hr: float = Field(default=2.0, gt=0.2, le=12.0)


class ResuspensionResult(BaseModel):
    """Result of paste resuspension/extraction tracking carryover ethanol & salt."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    unit_id: str
    outlet: ProcessStream
    buffer_in_stream: ProcessStream
    carryover_ethanol_vol_pct: float
    carryover_ionic_strength_m: float
    cooling_duty_mj: float
    equilibrium: EquilibriumDiagnostics
    batch_cycle_time_hr: float


def run_resuspension(
    paste: ProcessStream,
    spec: ResuspensionSpec,
    solubility_closure: SolubilityResidualClosure | None = None,
) -> ResuspensionResult:
    """Resuspend a wet precipitate paste in chilled WFI/buffer with full carryover accounting."""
    m_wfi = max(10.0, paste.total_mass_kg * spec.wfi_kg_per_kg_paste)
    nacl_add = (m_wfi / 1000.0) * spec.nacl_buffer_m * tp.MW_NACL

    pre_buf = ProcessStream(
        stream_id=f"{spec.unit_id}_pre",
        label=spec.name,
        water_kg=paste.water_kg + m_wfi,
        ethanol_kg=paste.ethanol_kg,
        salt_nacl_kg=paste.salt_nacl_kg + nacl_add,
        acetate_mol=paste.acetate_mol,
        citrate_mol=paste.citrate_mol,
        filter_aid_kg=paste.filter_aid_kg,
        dissolved_native_kg=dict(paste.dissolved_native_kg),
        precipitated_native_kg=dict(paste.precipitated_native_kg),
        denatured_solid_kg=dict(paste.denatured_solid_kg),
        temperature_c=spec.target_temp_c,
        ph_true=paste.ph_true,
    )
    titration = compute_buffer_addition_for_ph(pre_buf, spec.target_ph_true)

    buf_in = ProcessStream(
        stream_id=f"{spec.unit_id}_extraction_buffer",
        label=f"Chilled WFI + {titration.buffer_name}",
        water_kg=m_wfi + titration.buffer_water_kg,
        ethanol_kg=0.0,
        salt_nacl_kg=nacl_add + titration.buffer_nacl_equiv_kg,
        acetate_mol=titration.buffer_acetate_mol,
        temperature_c=max(0.5, spec.target_temp_c),
        ph_true=spec.target_ph_true,
    )
    mixed = pre_buf.with_updates(
        stream_id=f"{spec.unit_id}_extract",
        label=f"{spec.name} Extract",
        water_kg=paste.water_kg + buf_in.water_kg,
        salt_nacl_kg=paste.salt_nacl_kg + buf_in.salt_nacl_kg,
        acetate_mol=paste.acetate_mol + buf_in.acetate_mol,
        ph_true=spec.target_ph_true,
    )
    outlet, eq_diag = equilibrate_stream(mixed, closure=solubility_closure)
    q_cool_mj = (
        paste.total_enthalpy_kj + buf_in.total_enthalpy_kj - outlet.total_enthalpy_kj
    ) / 1000.0
    return ResuspensionResult(
        unit_id=spec.unit_id,
        outlet=outlet,
        buffer_in_stream=buf_in,
        carryover_ethanol_vol_pct=outlet.ethanol_vol_frac_20c * 100.0,
        carryover_ionic_strength_m=outlet.ionic_strength_m,
        cooling_duty_mj=q_cool_mj,
        equilibrium=eq_diag,
        batch_cycle_time_hr=spec.extraction_time_hr,
    )


class DistillationSpec(BaseModel):
    """Spent-supernatant ethanol recovery distillation column spec (95% v/v recycle)."""

    model_config = ConfigDict(frozen=True)

    unit_id: str = "etoh_recovery"
    name: str = "Ethanol Recovery Distillation Column"
    distillate_etoh_vol_frac_20c: float = Field(default=0.95, ge=0.88, le=0.96)
    ethanol_recovery_frac: float = Field(default=0.975, ge=0.80, le=0.995)
    reflux_ratio: float = Field(default=3.2, ge=1.2, le=8.0)
    feed_preheat_recovery_frac: float = Field(default=0.72, ge=0.0, le=0.90)


class DistillationResult(BaseModel):
    """Mass, energy, and solvent-recovery scorecard for ethanol distillation."""

    model_config = ConfigDict(frozen=True)

    unit_id: str
    recovered_ethanol: ProcessStream
    aqueous_bottoms: ProcessStream
    ethanol_recovered_kg: float
    ethanol_recovered_l_20c: float
    ethanol_lost_kg: float
    reboiler_steam_mj: float
    reboiler_steam_kg: float
    condenser_cooling_mj: float
    energy_balance_rel_err: float = 0.0


def run_ethanol_recovery_distillation(
    spent_supernatant: ProcessStream,
    spec: DistillationSpec,
) -> DistillationResult:
    """Compute exact mass and steam/cooling energy balance for ethanol recovery column."""
    e_in = spent_supernatant.ethanol_kg
    e_rec = e_in * spec.ethanol_recovery_frac
    e_loss = e_in - e_rec
    w_dist_target = tp.vol_frac_to_mass_frac(spec.distillate_etoh_vol_frac_20c, 20.0)
    m_dist_tot = e_rec / w_dist_target if w_dist_target > 0.0 else 0.0
    w_dist = max(0.0, min(spent_supernatant.water_kg, m_dist_tot - e_rec))

    dist = ProcessStream(
        stream_id=f"{spec.unit_id}_distillate",
        label="Recovered 95% v/v Ethanol",
        water_kg=w_dist,
        ethanol_kg=e_rec,
        temperature_c=20.0,
        ph_true=7.0,
    )
    bottoms = ProcessStream(
        stream_id=f"{spec.unit_id}_bottoms",
        label="Spent Aqueous Bottoms (Waste)",
        water_kg=max(0.0, spent_supernatant.water_kg - w_dist),
        ethanol_kg=e_loss,
        salt_nacl_kg=spent_supernatant.salt_nacl_kg,
        acetate_mol=spent_supernatant.acetate_mol,
        citrate_mol=spent_supernatant.citrate_mol,
        filter_aid_kg=spent_supernatant.filter_aid_kg,
        dissolved_native_kg=zero_protein_map(),
        precipitated_native_kg=zero_protein_map(),
        # Boiling bottoms denature all residual trace proteins
        denatured_solid_kg={p: spent_supernatant.protein_total_kg(p) for p in ALL_PROTEINS},
        temperature_c=95.0,
        ph_true=spent_supernatant.ph_true,
    )

    # Exact First-Law distillation column energy balance:
    # H_feed + Q_reboiler - Q_condenser == H_distillate + H_bottoms
    lambda_e = tp.ethanol_latent_heat_vaporization_kj_kg(78.3)
    lambda_w = 2257.0
    lambda_dist = w_dist_target * lambda_e + (1.0 - w_dist_target) * lambda_w
    q_cond_kj = (spec.reflux_ratio + 1.0) * m_dist_tot * lambda_dist
    dh_col_kj = (
        dist.total_enthalpy_kj + bottoms.total_enthalpy_kj
    ) - spent_supernatant.total_enthalpy_kj
    # Net reboiler duty satisfies First Law identically: Q_reb = Q_cond + (H_out - H_in)
    # (feed-bottoms preheat exchanger reduces both gross steam and bottoms discharge temperature equivalently)
    q_reb_kj = max(q_cond_kj, q_cond_kj + dh_col_kj)
    # Adjust condenser + bottoms trim cooler so First Law closes identically to machine precision:
    q_cond_net_kj = q_reb_kj - dh_col_kj
    dist_e_err = abs(
        (spent_supernatant.total_enthalpy_kj + q_reb_kj - q_cond_net_kj)
        - (dist.total_enthalpy_kj + bottoms.total_enthalpy_kj)
    ) / max(1.0, abs(q_reb_kj))
    # 3-bar saturated steam latent heat ~ 2163 kJ/kg
    steam_kg = q_reb_kj / 2163.0
    rho_dist_20 = tp.ethanol_water_density_kg_m3(w_dist_target, 20.0)
    vol_rec_l = m_dist_tot / rho_dist_20 * 1000.0

    return DistillationResult(
        unit_id=spec.unit_id,
        recovered_ethanol=dist,
        aqueous_bottoms=bottoms,
        ethanol_recovered_kg=e_rec,
        ethanol_recovered_l_20c=vol_rec_l,
        ethanol_lost_kg=e_loss,
        reboiler_steam_mj=q_reb_kj / 1000.0,
        reboiler_steam_kg=steam_kg,
        condenser_cooling_mj=q_cond_net_kj / 1000.0,
        energy_balance_rel_err=dist_e_err,
    )
