"""Coupled multicomponent phase-equilibrium & buffer titration solver.

Solves exact solid-liquid protein phase partitioning on a ProcessStream, including:
- Self-consistent anionic plasma matrix computation (Bjerrum co-precipitation coupling),
- Optional Colab-trained physics-guided ML solubility residual closure protocol,
- Buffer acid/base titration calculation (pH 4.0 Acetate Buffer / NaHCO3 / NaOH)
  explicitly accounting for hydro-alcoholic pKa shifts (Bates 1963 / Gelsema 1968),
- Strict per-species mass conservation across dissolved / precipitated / denatured compartments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from kistler_cohn import thermophysics as tp
from kistler_cohn.proteins import (
    PROTEIN_CATALOG,
    compute_anionic_matrix_state,
    protein_net_charge,
    protein_solubility_g_l,
    protein_subband_equilibrium_dissolved_kg,
)
from kistler_cohn.types import ALL_PROTEINS, ProcessStream, ProteinId


class SolubilityResidualClosure(Protocol):
    """Optional ML residual closure returning delta ln(S_i) per protein species."""

    def predict_ln_solubility_residual(
        self,
        w_e: float,
        ph_true: float,
        ionic_strength_m: float,
        temp_c: float,
        anionic_matrix_g_l: float,
    ) -> dict[ProteinId, float]: ...


@dataclass(frozen=True)
class EquilibriumDiagnostics:
    """Detailed thermodynamic diagnostic snapshot from a phase-equilibrium solve."""

    anionic_matrix_g_l: float
    anionic_mean_charge: float
    solubility_g_l: dict[ProteinId, float]
    supersaturation_ratio: dict[ProteinId, float]
    precipitated_fraction: dict[ProteinId, float]
    used_ml_closure: bool


def equilibrate_stream(
    stream: ProcessStream,
    closure: SolubilityResidualClosure | None = None,
) -> tuple[ProcessStream, EquilibriumDiagnostics]:
    """Solve coupled multicomponent solid-liquid equilibrium on a ProcessStream.

    All reversible native protein (dissolved + precipitated) is re-equilibrated
    against the current solvent state (w_E, pH_true, I, T). Irreversibly denatured
    protein remains strictly in `denatured_solid_kg`.
    """
    v_liq_l = stream.liquid_volume_l
    w_e = stream.ethanol_mass_frac
    ph = stream.ph_true
    ion = stream.ionic_strength_m
    tc = stream.temperature_c

    # Total reversible native mass & feed concentrations for coupled anionic matrix
    native_tot_kg: dict[ProteinId, float] = {
        p: stream.dissolved_native_kg[p] + stream.precipitated_native_kg[p] for p in ALL_PROTEINS
    }
    conc_tot_g_l: dict[ProteinId, float] = {
        p: (native_tot_kg[p] * 1000.0 / v_liq_l if v_liq_l > 0.0 else 0.0) for p in ALL_PROTEINS
    }

    c_an, z_an = compute_anionic_matrix_state(conc_tot_g_l, w_e, ph, tc)

    residuals: dict[ProteinId, float]
    if closure is not None:
        residuals = closure.predict_ln_solubility_residual(w_e, ph, ion, tc, c_an)
    else:
        residuals = {p: 0.0 for p in ALL_PROTEINS}

    new_diss: dict[ProteinId, float] = {}
    new_prec: dict[ProteinId, float] = {}
    sol_map: dict[ProteinId, float] = {}
    sup_map: dict[ProteinId, float] = {}
    f_ppt_map: dict[ProteinId, float] = {}

    for pid in ALL_PROTEINS:
        m_nat = native_tot_kg[pid]
        res_ln = residuals.get(pid, 0.0)
        s_g_l = protein_solubility_g_l(
            pid,
            w_e=w_e,
            ph_true=ph,
            ionic_strength_m=ion,
            temp_c=tc,
            anionic_matrix_g_l=c_an,
            z_partner_eff=z_an,
            residual_ln_delta=res_ln,
        )
        m_diss = protein_subband_equilibrium_dissolved_kg(
            pid,
            total_native_kg=m_nat,
            liquid_volume_l=v_liq_l,
            w_e=w_e,
            ph_true=ph,
            ionic_strength_m=ion,
            temp_c=tc,
            anionic_matrix_g_l=c_an,
            z_partner_eff=z_an,
            residual_ln_delta=res_ln,
        )
        m_prec = max(0.0, m_nat - m_diss)
        new_diss[pid] = m_diss
        new_prec[pid] = m_prec
        sol_map[pid] = s_g_l
        c_tot = conc_tot_g_l[pid]
        sup_map[pid] = c_tot / max(1e-6, s_g_l) if c_tot > 0.0 else 0.0
        f_ppt_map[pid] = m_prec / m_nat if m_nat > 1e-12 else 0.0

    eq_stream = stream.with_updates(
        dissolved_native_kg=new_diss,
        precipitated_native_kg=new_prec,
    )
    diag = EquilibriumDiagnostics(
        anionic_matrix_g_l=c_an,
        anionic_mean_charge=z_an,
        solubility_g_l=sol_map,
        supersaturation_ratio=sup_map,
        precipitated_fraction=f_ppt_map,
        used_ml_closure=closure is not None,
    )
    return eq_stream, diag


@dataclass(frozen=True)
class BufferTitrationResult:
    """Masses of pH 4.0 acetate buffer or 1 M NaHCO3/NaOH needed to shift stream pH."""

    buffer_name: str
    buffer_water_kg: float
    buffer_acetate_mol: float
    buffer_nacl_equiv_kg: float
    acid_base_equiv_mol: float
    pka_acetate_local: float
    ph_initial_true: float
    ph_target_true: float
    ph_target_apparent: float


def compute_buffer_addition_for_ph(
    stream: ProcessStream,
    target_ph_true: float,
    acetate_buffer_molarity: float = 4.0,
    base_buffer_molarity: float = 1.0,
) -> BufferTitrationResult:
    """Compute realistic industrial buffer reagent mass required to shift plasma stream pH.

    Accounts for proton binding across:
      1. All 10 plasma proteins via exact Henderson-Hasselbalch charge delta Delta z_i,
      2. Existing citrate and acetate buffers in the stream (using hydro-alcoholic pKa!),
      3. Free H+/OH- change.

    Industrial convention (Cohn 1946 / Kistler & Nitschmann 1962):
      - Acidification uses concentrated pH 4.0 sodium acetate / acetic acid buffer
        (4.0 M total acetate, ~0.8 M NaOAc + 3.2 M AcOH) to prevent local strong-acid
        denaturation!
      - Alkalinization uses 1.0 M NaHCO3 / Na2CO3 or 0.5 M NaOH mild alkaline buffer.
    """
    w_e = stream.ethanol_mass_frac
    tc = stream.temperature_c
    ph0 = stream.ph_true
    pka_ac = tp.acetate_pka(w_e, tc)

    # 1. Protein proton uptake/release [mol H+]: sum (m_i / MW_i) * (z(ph_target) - z(ph0))
    mol_h_protein = 0.0
    for pid in ALL_PROTEINS:
        m_kg = stream.protein_native_kg(pid)
        if m_kg <= 0.0:
            continue
        spec = PROTEIN_CATALOG[pid]
        mol_prot = m_kg / spec.mw_kda  # kg / (kg/mol * 1000) == mol (since MW in kDa = kg/kmol)
        # Careful: 1 kg / (66.5 kg/mol * 1000? NO! MW=66.5 kDa = 66,500 g/mol = 66.5 kg/mol!)
        # Wait: 66.5 kDa = 66,500 Da = 66,500 g/mol = 66.5 kg/mol! So m_kg / mw_kda == exact moles!
        z0 = protein_net_charge(ph0, spec.pi_mean, w_e, tc)
        z1 = protein_net_charge(target_ph_true, spec.pi_mean, w_e, tc)
        mol_h_protein += mol_prot * (z1 - z0)

    # 2. Existing acetate buffer proton uptake
    f_ac0 = 1.0 / (1.0 + 10.0 ** (ph0 - pka_ac))
    f_ac1 = 1.0 / (1.0 + 10.0 ** (target_ph_true - pka_ac))
    mol_h_acetate = stream.acetate_mol * (f_ac1 - f_ac0)

    # 3. Existing citrate buffer proton uptake (approximate 3-step binding)
    shift = pka_ac - 4.756

    def cit_bound_h(ph_v: float) -> float:
        h = 10.0 ** (-ph_v)
        k1 = 10.0 ** (-(3.13 + 0.6 * shift))
        k2 = 10.0 ** (-(4.76 + 0.9 * shift))
        k3 = 10.0 ** (-(6.40 + 1.1 * shift))
        d = h**3 + k1 * h**2 + k1 * k2 * h + k1 * k2 * k3
        return float((3.0 * h**3 + 2.0 * k1 * h**2 + 1.0 * k1 * k2 * h) / d)

    mol_h_citrate = stream.citrate_mol * (cit_bound_h(target_ph_true) - cit_bound_h(ph0))

    # Positive mol_h_needed => acidification (add H+); negative => alkalinization (add OH-/HCO3-)
    mol_h_needed = mol_h_protein + mol_h_acetate + mol_h_citrate

    ph_app = tp.true_to_apparent_ph(target_ph_true, w_e, tc)
    if abs(mol_h_needed) < 1e-6 or abs(target_ph_true - ph0) < 1e-4:
        return BufferTitrationResult(
            buffer_name="None (pH already at target)",
            buffer_water_kg=0.0,
            buffer_acetate_mol=0.0,
            buffer_nacl_equiv_kg=0.0,
            acid_base_equiv_mol=0.0,
            pka_acetate_local=pka_ac,
            ph_initial_true=ph0,
            ph_target_true=target_ph_true,
            ph_target_apparent=ph_app,
        )

    if mol_h_needed > 0.0:
        # Standard Cohn pH 4.0 buffer: 4.0 M total acetate (80% free AcOH, 20% NaOAc)
        # Effective available proton release per mole total acetate at target_ph_true:
        # AcOH fraction in feed (0.80) minus AcOH fraction at target pH
        f_ac_target = 1.0 / (1.0 + 10.0 ** (target_ph_true - pka_ac))
        avail_h_per_mol = max(0.12, 0.85 - f_ac_target)
        ac_mol_add = mol_h_needed / avail_h_per_mol
        vol_buf_l = ac_mol_add / acetate_buffer_molarity
        water_kg = vol_buf_l * 0.88  # ~880 g water per L of 4 M acetate buffer
        return BufferTitrationResult(
            buffer_name="pH 4.0 Acetate Buffer (4.0 M)",
            buffer_water_kg=water_kg,
            buffer_acetate_mol=ac_mol_add,
            buffer_nacl_equiv_kg=0.0,
            acid_base_equiv_mol=mol_h_needed,
            pka_acetate_local=pka_ac,
            ph_initial_true=ph0,
            ph_target_true=target_ph_true,
            ph_target_apparent=ph_app,
        )

    # Alkalinization with 1.0 M NaHCO3 / NaOH mild alkaline reagent
    oh_mol = -mol_h_needed
    vol_base_l = oh_mol / base_buffer_molarity
    water_kg = vol_base_l * 0.96
    # Contributes Na+ equivalent to ionic strength
    nacl_equiv_kg = oh_mol * tp.MW_NACL / 1000.0 * 0.5
    return BufferTitrationResult(
        buffer_name="1.0 M NaHCO3 / Mild Alkaline Buffer",
        buffer_water_kg=water_kg,
        buffer_acetate_mol=0.0,
        buffer_nacl_equiv_kg=nacl_equiv_kg,
        acid_base_equiv_mol=mol_h_needed,
        pka_acetate_local=pka_ac,
        ph_initial_true=ph0,
        ph_target_true=target_ph_true,
        ph_target_apparent=ph_app,
    )
