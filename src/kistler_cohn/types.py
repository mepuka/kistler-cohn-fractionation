"""Strict, immutable Pydantic v2 domain types for plasma fractionation streams and flocs."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from kistler_cohn import thermophysics as tp


class ProteinId(StrEnum):
    """Canonical identifiers for the 10 tracked human plasma protein families."""

    ALBUMIN = "albumin"
    IGG = "igg"
    IGA = "iga"
    IGM = "igm"
    FIBRINOGEN = "fibrinogen"
    TRANSFERRIN = "transferrin"
    ALPHA1_ANTITRYPSIN = "alpha1_antitrypsin"
    HAPTOGLOBIN = "haptoglobin"
    ALPHA2_MACROGLOBULIN = "alpha2_macroglobulin"
    BETA_LIPOPROTEIN = "beta_lipoprotein"


ALL_PROTEINS: tuple[ProteinId, ...] = tuple(ProteinId)


def zero_protein_map() -> dict[ProteinId, float]:
    """Return a clean dict mapping every tracked ProteinId to 0.0 kg."""
    return {p: 0.0 for p in ALL_PROTEINS}


class FlocPSD(BaseModel):
    """Particle-size distribution summary for precipitated protein flocs.

    Captures either log-normal summary moments or a full discrete bin representation
    produced by the 32-bin Smoluchowski Population Balance Equation (PBE) solver or
    its Colab-trained neural surrogate.
    """

    model_config = ConfigDict(frozen=True)

    d10_um: float = Field(..., gt=0.0, description="10th-percentile mass diameter [um].")
    d50_um: float = Field(..., gt=0.0, description="Median mass diameter [um].")
    d90_um: float = Field(..., gt=0.0, description="90th-percentile mass diameter [um].")
    sigma_g: float = Field(..., ge=1.0, description="Geometric standard deviation [-].")
    fines_frac_below_5um: float = Field(
        ..., ge=0.0, le=1.0, description="Mass fraction of shear-generated fines < 5 um [-]."
    )
    floc_porosity: float = Field(
        default=0.72,
        ge=0.0,
        lt=0.98,
        description="Intraparticle occluded solvent porosity (Bell-Hoare-Dunnill 1983).",
    )
    effective_floc_density_kg_m3: float = Field(
        ..., gt=500.0, description="Effective hydrated floc density [kg/m^3]."
    )
    camp_number_gt: float = Field(
        default=1.0e5, ge=0.0, description="Cumulative orthokinetic Camp number G*t [-]."
    )
    rms_shear_rate_s_inv: float = Field(
        default=150.0, ge=0.0, description="Characteristic RMS velocity gradient G [s^-1]."
    )
    bin_edges_um: tuple[float, ...] | None = Field(
        default=None, description="Optional discrete PBE bin edges [um] (N+1 values)."
    )
    bin_mass_fracs: tuple[float, ...] | None = Field(
        default=None, description="Optional discrete PBE mass fractions (N values, sum=1)."
    )


class ProcessStream(BaseModel):
    """Immutable, strictly conserved multicomponent plasma fractionation stream.

    Protein mass for each species p is partitioned into three mutually exclusive
    compartments:
      - dissolved_native_kg[p]: soluble native protein in liquid phase
      - precipitated_native_kg[p]: reversible native protein precipitate solid
      - denatured_solid_kg[p]: irreversibly denatured / aggregated protein solid

    Exact species mass conservation requires sum of all three compartments across
    inlets and outlets of every unit operation to close to machine tolerance.
    """

    model_config = ConfigDict(frozen=True)

    stream_id: str = Field(..., min_length=1)
    label: str = Field(default="")
    water_kg: float = Field(..., ge=0.0)
    ethanol_kg: float = Field(default=0.0, ge=0.0)
    salt_nacl_kg: float = Field(default=0.0, ge=0.0)
    acetate_mol: float = Field(default=0.0, ge=0.0)
    citrate_mol: float = Field(default=0.0, ge=0.0)
    filter_aid_kg: float = Field(default=0.0, ge=0.0)
    dissolved_native_kg: dict[ProteinId, float] = Field(default_factory=zero_protein_map)
    precipitated_native_kg: dict[ProteinId, float] = Field(default_factory=zero_protein_map)
    denatured_solid_kg: dict[ProteinId, float] = Field(default_factory=zero_protein_map)
    temperature_c: float = Field(..., ge=-35.0, le=110.0)
    pressure_bar: float = Field(default=1.01325, gt=0.0)
    ph_true: float = Field(default=7.2, ge=1.0, le=13.0)
    floc_psd: FlocPSD | None = Field(default=None)

    @field_validator("dissolved_native_kg", "precipitated_native_kg", "denatured_solid_kg")
    @classmethod
    def _validate_protein_map(cls, v: dict[ProteinId, float]) -> dict[ProteinId, float]:
        out: dict[ProteinId, float] = {p: 0.0 for p in ALL_PROTEINS}
        for key, mass in v.items():
            pid = ProteinId(key)
            if not math.isfinite(mass) or mass < -1e-12:
                raise ValueError(f"Protein mass for {pid} must be finite and >= 0, got {mass}")
            out[pid] = max(0.0, float(mass))
        return out

    @property
    def solvent_mass_kg(self) -> float:
        """Total water + ethanol solvent mass [kg]."""
        return self.water_kg + self.ethanol_kg

    @property
    def ethanol_mass_frac(self) -> float:
        """Solvent-basis ethanol mass fraction w_E in [0, 1]."""
        solv = self.solvent_mass_kg
        return self.ethanol_kg / solv if solv > 0.0 else 0.0

    @property
    def ethanol_mole_frac(self) -> float:
        """Solvent-basis ethanol mole fraction x_E in [0, 1]."""
        return tp.mass_frac_to_mole_frac(self.ethanol_mass_frac)

    @property
    def ethanol_vol_frac_20c(self) -> float:
        """Industrial alcoholometric % v/v (as fraction in [0, 1]) at 20 C reference."""
        return tp.mass_frac_to_vol_frac(self.ethanol_mass_frac, 20.0)

    @property
    def ethanol_vol_frac_at_temp(self) -> float:
        """Actual ethanol volume fraction at stream operating temperature."""
        return tp.mass_frac_to_vol_frac(self.ethanol_mass_frac, self.temperature_c)

    @property
    def ph_apparent(self) -> float:
        """Expected in-situ aqueous-calibrated glass-electrode pH reading."""
        return tp.true_to_apparent_ph(self.ph_true, self.ethanol_mass_frac, self.temperature_c)

    @property
    def total_dissolved_protein_kg(self) -> float:
        return sum(self.dissolved_native_kg.values())

    @property
    def total_precipitated_native_kg(self) -> float:
        return sum(self.precipitated_native_kg.values())

    @property
    def total_denatured_kg(self) -> float:
        return sum(self.denatured_solid_kg.values())

    @property
    def total_native_protein_kg(self) -> float:
        return self.total_dissolved_protein_kg + self.total_precipitated_native_kg

    @property
    def total_protein_kg(self) -> float:
        return self.total_native_protein_kg + self.total_denatured_kg

    @property
    def total_solid_kg(self) -> float:
        return self.total_precipitated_native_kg + self.total_denatured_kg + self.filter_aid_kg

    @property
    def buffer_solute_mass_kg(self) -> float:
        return (
            self.salt_nacl_kg
            + self.acetate_mol * tp.MW_ACETIC_ACID / 1000.0
            + self.citrate_mol * tp.MW_CITRIC_ACID / 1000.0
        )

    @property
    def liquid_mass_kg(self) -> float:
        return self.solvent_mass_kg + self.buffer_solute_mass_kg + self.total_dissolved_protein_kg

    @property
    def total_mass_kg(self) -> float:
        return self.liquid_mass_kg + self.total_solid_kg

    @property
    def paste_moisture_frac(self) -> float:
        """Liquid mass fraction of stream (relevant for wet pastes/cakes)."""
        tot = self.total_mass_kg
        return self.liquid_mass_kg / tot if tot > 0.0 else 0.0

    @property
    def ionic_strength_m(self) -> float:
        """Liquid-phase molar ionic strength I [mol/L] from NaCl + ionized acetate + citrate."""
        if self.solvent_mass_kg <= 0.0:
            return 0.0
        # First-pass solvent volume for electrolyte concentration
        rho_solv = tp.ethanol_water_density_kg_m3(self.ethanol_mass_frac, self.temperature_c)
        vol_l = max(1e-9, self.solvent_mass_kg / rho_solv * 1000.0)
        # NaCl: 1:1 electrolyte -> I_NaCl = c_NaCl
        c_nacl = (self.salt_nacl_kg * 1000.0 / tp.MW_NACL) / vol_l
        # Acetate dissociation fraction alpha_AcO- at current hydro-alcoholic pKa
        pka_ac = tp.acetate_pka(self.ethanol_mass_frac, self.temperature_c)
        alpha_ac = 1.0 / (1.0 + 10.0 ** (pka_ac - self.ph_true))
        c_aco = (self.acetate_mol / vol_l) * alpha_ac
        # Citrate (pKa1~3.13, pKa2~4.76, pKa3~6.40 shifted slightly in EtOH)
        c_cit = self.citrate_mol / vol_l
        shift = pka_ac - 4.756
        h = 10.0 ** (-self.ph_true)
        k1 = 10.0 ** (-(3.13 + 0.6 * shift))
        k2 = 10.0 ** (-(4.76 + 0.9 * shift))
        k3 = 10.0 ** (-(6.40 + 1.1 * shift))
        denom = h**3 + k1 * h**2 + k1 * k2 * h + k1 * k2 * k3
        f1 = (k1 * h**2) / denom
        f2 = (k1 * k2 * h) / denom
        f3 = (k1 * k2 * k3) / denom
        # Counter-ion Na+ neutralizes negative charge z_avg = f1 + 2*f2 + 3*f3:
        # I = 0.5 * (c_Na * 1^2 + c_cit * (f1*1^2 + f2*2^2 + f3*3^2))
        i_cit = 0.5 * c_cit * ((f1 + 2.0 * f2 + 3.0 * f3) + (f1 + 4.0 * f2 + 9.0 * f3))
        return float(c_nacl + c_aco + i_cit)

    @property
    def liquid_density_kg_m3(self) -> float:
        """Liquid phase density [kg/m^3] accounting for V^E, electrolytes, and dissolved protein."""
        if self.liquid_mass_kg <= 0.0:
            return tp.pure_water_density_kg_m3(self.temperature_c)
        rho0 = tp.ethanol_water_density_kg_m3(
            self.ethanol_mass_frac, self.temperature_c, self.ionic_strength_m, 0.0
        )
        v_est_l = max(1e-9, self.liquid_mass_kg / rho0 * 1000.0)
        c_prot_g_l = self.total_dissolved_protein_kg * 1000.0 / v_est_l
        return tp.ethanol_water_density_kg_m3(
            self.ethanol_mass_frac, self.temperature_c, self.ionic_strength_m, c_prot_g_l
        )

    @property
    def liquid_volume_l(self) -> float:
        """Liquid phase volume [L] at stream temperature."""
        if self.liquid_mass_kg <= 0.0:
            return 0.0
        return self.liquid_mass_kg / self.liquid_density_kg_m3 * 1000.0

    @property
    def solid_volume_l(self) -> float:
        """Solid skeleton volume [L] of precipitated/denatured protein + filter aid."""
        v_prot = (
            (self.total_precipitated_native_kg + self.total_denatured_kg)
            / tp.PROTEIN_SOLID_DENSITY_KG_M3
            * 1000.0
        )
        v_aid = self.filter_aid_kg / tp.FILTER_AID_DENSITY_KG_M3 * 1000.0
        return v_prot + v_aid

    @property
    def slurry_volume_l(self) -> float:
        """Total liquid + solid slurry volume [L] at stream temperature."""
        return self.liquid_volume_l + self.solid_volume_l

    @property
    def solid_vol_frac(self) -> float:
        v_tot = self.slurry_volume_l
        return self.solid_volume_l / v_tot if v_tot > 0.0 else 0.0

    @property
    def dissolved_protein_conc_g_l(self) -> float:
        v_l = self.liquid_volume_l
        return self.total_dissolved_protein_kg * 1000.0 / v_l if v_l > 0.0 else 0.0

    @property
    def total_protein_conc_g_l(self) -> float:
        v_l = self.liquid_volume_l
        return self.total_protein_kg * 1000.0 / v_l if v_l > 0.0 else 0.0

    @property
    def dielectric_constant(self) -> float:
        return tp.dielectric_constant(self.ethanol_mass_frac, self.temperature_c)

    @property
    def viscosity_mpa_s(self) -> float:
        return tp.dynamic_viscosity_mpa_s(
            self.ethanol_mass_frac,
            self.temperature_c,
            protein_conc_g_l=self.dissolved_protein_conc_g_l,
            solid_vol_frac=self.solid_vol_frac,
        )

    @property
    def freezing_point_c(self) -> float:
        return tp.freezing_point_c(self.ethanol_mass_frac, self.ionic_strength_m)

    @property
    def freezing_margin_c(self) -> float:
        """Safety margin above ice liquidus T - T_f [degC]; negative means ice formation!"""
        return self.temperature_c - self.freezing_point_c

    @property
    def flash_point_c(self) -> float:
        return tp.flash_point_c(self.ethanol_mass_frac)

    @property
    def total_enthalpy_kj(self) -> float:
        """Total stream enthalpy [kJ] relative to 0 C pure liquid/solid reference state."""
        h_solv_j = self.solvent_mass_kg * tp.liquid_specific_enthalpy_j_kg(
            self.ethanol_mass_frac, self.temperature_c
        )
        # Sensible enthalpy of solutes & solids (protein cp ~ 1750 J/(kg*K), filter aid ~ 850 J/(kg*K))
        h_prot_j = self.total_protein_kg * 1750.0 * self.temperature_c
        h_salt_j = self.buffer_solute_mass_kg * 1200.0 * self.temperature_c
        h_aid_j = self.filter_aid_kg * 850.0 * self.temperature_c
        return (h_solv_j + h_prot_j + h_salt_j + h_aid_j) / 1000.0

    def protein_total_kg(self, pid: ProteinId) -> float:
        return (
            self.dissolved_native_kg[pid]
            + self.precipitated_native_kg[pid]
            + self.denatured_solid_kg[pid]
        )

    def protein_native_kg(self, pid: ProteinId) -> float:
        return self.dissolved_native_kg[pid] + self.precipitated_native_kg[pid]

    def protein_conc_g_l(self, pid: ProteinId) -> float:
        v_l = self.liquid_volume_l
        return self.dissolved_native_kg[pid] * 1000.0 / v_l if v_l > 0.0 else 0.0

    def protein_purity_native(self, pid: ProteinId) -> float:
        """Mass fraction of species pid (native) among ALL proteins (native + denatured)."""
        tot = self.total_protein_kg
        return self.protein_native_kg(pid) / tot if tot > 0.0 else 0.0

    def protein_purity_dissolved(self, pid: ProteinId) -> float:
        tot = self.total_dissolved_protein_kg
        return self.dissolved_native_kg[pid] / tot if tot > 0.0 else 0.0

    def protein_purity_solid(self, pid: ProteinId) -> float:
        tot = self.total_precipitated_native_kg + self.total_denatured_kg
        return self.precipitated_native_kg[pid] / tot if tot > 0.0 else 0.0

    def denaturation_fraction(self, pid: ProteinId | None = None) -> float:
        """Irreversibly denatured fraction for one protein or total plasma protein."""
        if pid is None:
            tot = self.total_protein_kg
            return self.total_denatured_kg / tot if tot > 0.0 else 0.0
        tot_p = self.protein_total_kg(pid)
        return self.denatured_solid_kg[pid] / tot_p if tot_p > 0.0 else 0.0

    def with_updates(self, **kwargs: Any) -> ProcessStream:
        """Create a validated copy with selected fields replaced."""
        return self.model_copy(update=kwargs)

    def summary_dict(self) -> dict[str, float | str]:
        """Compact process-engineer stream summary table row."""
        return {
            "stream_id": self.stream_id,
            "label": self.label,
            "total_mass_kg": round(self.total_mass_kg, 3),
            "liquid_vol_l": round(self.liquid_volume_l, 2),
            "slurry_vol_l": round(self.slurry_volume_l, 2),
            "temp_c": round(self.temperature_c, 2),
            "etoh_vol_pct_20c": round(self.ethanol_vol_frac_20c * 100.0, 2),
            "etoh_wt_pct": round(self.ethanol_mass_frac * 100.0, 2),
            "ph_true": round(self.ph_true, 3),
            "ph_apparent": round(self.ph_apparent, 3),
            "ionic_strength_m": round(self.ionic_strength_m, 4),
            "viscosity_mpa_s": round(self.viscosity_mpa_s, 3),
            "freezing_margin_c": round(self.freezing_margin_c, 2),
            "total_protein_kg": round(self.total_protein_kg, 3),
            "albumin_kg": round(self.protein_native_kg(ProteinId.ALBUMIN), 3),
            "igg_kg": round(self.protein_native_kg(ProteinId.IGG), 3),
            "denatured_pct": round(self.denaturation_fraction() * 100.0, 3),
            "solid_kg": round(self.total_solid_kg, 3),
            "moisture_pct": round(self.paste_moisture_frac * 100.0, 2),
        }


def mix_streams_isothermal_or_adiabatic(
    streams: list[ProcessStream],
    stream_id: str,
    label: str = "",
    target_temp_c: float | None = None,
) -> tuple[ProcessStream, float]:
    """Mix arbitrary ProcessStreams conserving every component and exact enthalpy.

    If target_temp_c is None, solves exact First-Law adiabatic temperature including
    non-ideal ethanol-water exothermic heat of mixing H^E(x_E, T).
    If target_temp_c is specified, returns required cooling duty Q_cool_kj (positive =
    heat removed from the mixer to maintain target_temp_c).
    """
    if not streams:
        raise ValueError("Cannot mix an empty list of streams.")

    w_kg = sum(s.water_kg for s in streams)
    e_kg = sum(s.ethanol_kg for s in streams)
    nacl_kg = sum(s.salt_nacl_kg for s in streams)
    ac_mol = sum(s.acetate_mol for s in streams)
    cit_mol = sum(s.citrate_mol for s in streams)
    aid_kg = sum(s.filter_aid_kg for s in streams)

    diss = {p: sum(s.dissolved_native_kg[p] for s in streams) for p in ALL_PROTEINS}
    prec = {p: sum(s.precipitated_native_kg[p] for s in streams) for p in ALL_PROTEINS}
    denat = {p: sum(s.denatured_solid_kg[p] for s in streams) for p in ALL_PROTEINS}

    h_in_kj = sum(s.total_enthalpy_kj for s in streams)

    # Mass-weighted initial pH guess (unit ops adjust pH via buffer titration)
    tot_liq = sum(s.liquid_mass_kg for s in streams)
    ph_mix = (
        sum(s.ph_true * s.liquid_mass_kg for s in streams) / tot_liq
        if tot_liq > 0.0
        else streams[0].ph_true
    )

    if target_temp_c is not None:
        out = ProcessStream(
            stream_id=stream_id,
            label=label,
            water_kg=w_kg,
            ethanol_kg=e_kg,
            salt_nacl_kg=nacl_kg,
            acetate_mol=ac_mol,
            citrate_mol=cit_mol,
            filter_aid_kg=aid_kg,
            dissolved_native_kg=diss,
            precipitated_native_kg=prec,
            denatured_solid_kg=denat,
            temperature_c=target_temp_c,
            ph_true=ph_mix,
        )
        # Positive Q_cool means heat removed from the mixture to reach target_temp_c
        q_cool_kj = h_in_kj - out.total_enthalpy_kj
        return out, q_cool_kj

    # Solve adiabatic temperature where out.total_enthalpy_kj == h_in_kj
    from scipy import optimize

    def build_at(t_c: float) -> ProcessStream:
        return ProcessStream(
            stream_id=stream_id,
            label=label,
            water_kg=w_kg,
            ethanol_kg=e_kg,
            salt_nacl_kg=nacl_kg,
            acetate_mol=ac_mol,
            citrate_mol=cit_mol,
            filter_aid_kg=aid_kg,
            dissolved_native_kg=diss,
            precipitated_native_kg=prec,
            denatured_solid_kg=denat,
            temperature_c=t_c,
            ph_true=ph_mix,
        )

    t_min = max(-34.5, min(s.temperature_c for s in streams) - 10.0)
    t_max = min(84.5, max(s.temperature_c for s in streams) + 35.0)
    t_ad = float(optimize.brentq(lambda tc: build_at(tc).total_enthalpy_kj - h_in_kj, t_min, t_max))
    return build_at(t_ad), 0.0
