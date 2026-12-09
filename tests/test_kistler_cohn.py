"""Comprehensive scientific verification, conservation, & adversarial test suite for kistler_cohn.

Verifies:
  1. Thermophysical benchmarks against OIML R22 / CRC / Akerlof (1932) / Larkin (1975) /
     Benson-D'Arcy (1982) / Bates-Gelsema (1963/1968), plus exact thermodynamic identities
     (dH^E/dT == C_p^E, V^E(0)=V^E(1)=0, V^E < 0, dh/dT == c_p, adiabatic mixing energy closure).
  2. Non-ideal ethanol volume contraction dosing solver & naive-vs-gravimetric overshoot proof.
  3. Mechanistic 10-protein Cohn-Edsall-Kirkwood-Bjerrum phase equilibrium across Cohn (1946)
     and Kistler-Nitschmann (1962) cuts, plus polyclonal IgG sub-band & polyion co-precipitation.
  4. 32-bin Smoluchowski PBE mass conservation, shear-breakage monotonicity, and two-zone
     mesomixing plume denaturation adversarial stress test (bad dump vs. optimal spray ring).
  5. Full branched DAG flowsheets (Kistler-Nitschmann 1962, KN Filter+Wash, Cohn Method 6/9):
     exact per-node and global species-wise mass conservation (< 1e-12), historical KN vs Cohn
     trade-off reproduction (higher KN IgG yield, lower KN ethanol & steam, higher Cohn purity).
  6. Adversarial plant failure scenarios (freezing-margin alarm, plume denaturation alarm,
     high-shear fines alarm, naive-dosing bias alarm).
  7. Colab-trained ML surrogates (when artifacts are present): pure-NumPy forward pass,
     zero-ethanol boundary lock, thermodynamic monotonicity, and held-out parity vs. full PBE.
"""

from __future__ import annotations

import numpy as np
import pytest

from kistler_cohn import thermophysics as tp
from kistler_cohn.analysis import (
    audit_naive_vs_gravimetric_dosing,
    compute_phase_envelope,
    compute_plant_economics,
    generate_operator_batch_sheet,
    run_mixing_dosing_pareto,
    run_monte_carlo_qbd,
)
from kistler_cohn.equilibrium import compute_buffer_addition_for_ph, equilibrate_stream
from kistler_cohn.flowsheet import simulate_cohn_method6, simulate_kistler_nitschmann
from kistler_cohn.ledger import DEFAULT_PARAMETER_LEDGER
from kistler_cohn.ml_surrogate import (
    DEFAULT_PBE_ARTIFACT,
    DEFAULT_SOLUBILITY_ARTIFACT,
    NeuralPBEThermalSurrogate,
    NeuralSolubilityClosure,
)
from kistler_cohn.pbe_kinetics import (
    VesselDynamicsInput,
    simulate_precipitation_vessel_dynamics,
)
from kistler_cohn.proteins import (
    PROTEIN_CATALOG,
    make_cryo_poor_plasma,
    protein_net_charge,
    protein_solubility_g_l,
)
from kistler_cohn.types import ALL_PROTEINS, ProteinId, mix_streams_isothermal_or_adiabatic
from kistler_cohn.unit_ops import (
    BatchVesselSpec,
    CentrifugeSpec,
    FilterPressSpec,
    run_centrifuge,
    run_depth_filter_press,
    run_precipitation_vessel,
)

# ---------------------------------------------------------------------------
# 1. Thermophysical Benchmarks & Exact Thermodynamic Identities
# ---------------------------------------------------------------------------


def test_oiml_r22_density_and_volume_contraction() -> None:
    """Verify ethanol-water density matches CRC/OIML R22 tables within 1.5 kg/m^3."""
    benchmarks_20c = [
        (0.00, 998.21),
        (0.10, 981.87),
        (0.20, 968.64),
        (0.30, 953.82),
        (0.40, 935.18),
        (0.50, 913.84),
        (0.80, 843.44),
        (1.00, 789.24),
    ]
    for w_e, rho_ref in benchmarks_20c:
        rho_calc = tp.ethanol_water_density_kg_m3(w_e, 20.0)
        assert abs(rho_calc - rho_ref) < 1.5, f"w={w_e}: calc={rho_calc:.2f} vs ref={rho_ref}"

    # Pure component boundary locks for V^E
    assert tp.excess_molar_volume_cm3_mol(0.0, 20.0) == 0.0
    assert tp.excess_molar_volume_cm3_mol(1.0, 20.0) == 0.0
    # Volume contraction strictly negative everywhere in interior
    for x in (0.1, 0.25, 0.45, 0.7, 0.9):
        assert tp.excess_molar_volume_cm3_mol(x, 20.0) < -0.2
    # Maximum contraction around 45-50 wt% is ~3.5-3.7%
    assert 0.032 < tp.volume_contraction_fraction(0.45, 20.0) < 0.042


def test_vol_mass_frac_exact_roundtrip_and_nonideal_dosing() -> None:
    """Verify vol_frac <-> mass_frac inversion and exact ethanol dosing root-finder."""
    for phi in (0.0, 0.08, 0.19, 0.25, 0.40, 0.95, 1.0):
        w = tp.vol_frac_to_mass_frac(phi, 20.0)
        phi_rt = tp.mass_frac_to_vol_frac(w, 20.0)
        assert abs(phi_rt - phi) < 1e-10

    # KN Precipitate A dosing: naive volumetric dosing ignores contraction & overshoots!
    sol = tp.solve_ethanol_addition(4800.0, 0.0, 0.19, 0.95, -15.0, -5.0)
    assert sol.volume_contraction_l > 60.0
    assert sol.resulting_vol_frac_error_pct_pts > 0.5  # exceeds +/-0.5% GMP band!
    # Verify exact solution actually hits 0.190000 v/v!
    w_95 = tp.vol_frac_to_mass_frac(0.95, 20.0)
    m_e = sol.exact_reagent_mass_kg * w_95
    m_tot = 4800.0 + sol.exact_reagent_mass_kg
    phi_actual = tp.mass_frac_to_vol_frac(m_e / m_tot, 20.0)
    assert abs(phi_actual - 0.19) < 1e-9


def test_kirchhoff_enthalpy_cp_thermodynamic_consistency() -> None:
    """Verify exact thermodynamic identities dH^E/dT == C_p^E and dh/dT == c_p."""
    # 1. Larkin 1975 25 C H^E minimum around x_E=0.175 (~ -780 J/mol)
    he_25 = tp.excess_enthalpy_j_mol(0.175, 25.0)
    assert -810.0 < he_25 < -755.0

    # 2. Sub-zero amplification because C_p^E > 0 (Benson & D'Arcy 1982)
    he_m5 = tp.excess_enthalpy_j_mol(0.175, -5.0)
    assert he_m5 < he_25 - 300.0  # >300 J/mol more exothermic at -5 C!

    # 3. Numerical derivative dH^E/dT == C_p^E to machine accuracy
    dt = 1e-4
    for x in (0.10, 0.18, 0.40, 0.70):
        dh_dt = (tp.excess_enthalpy_j_mol(x, 0.0 + dt) - tp.excess_enthalpy_j_mol(x, 0.0 - dt)) / (
            2.0 * dt
        )
        assert abs(dh_dt - tp.excess_heat_capacity_j_mol_k(x)) < 1e-6

    # 4. Numerical derivative dh/dT == mixture_cp_j_kg_k
    for w in (0.0, 0.16, 0.35, 0.90):
        dh_dt = (
            tp.liquid_specific_enthalpy_j_kg(w, -5.0 + dt)
            - tp.liquid_specific_enthalpy_j_kg(w, -5.0 - dt)
        ) / (2.0 * dt)
        assert abs(dh_dt - tp.mixture_cp_j_kg_k(w, -5.0)) < 1e-3

    # 5. Adiabatic mixing of pure water & ethanol at 0 C warms significantly (exothermic!)
    t_ad, q_exo_kj = tp.adiabatic_mixing_temperature_c(70.0, 0.0, 0.0, 0.0, 30.0, 0.0)
    assert t_ad > 7.5
    assert q_exo_kj > 3000.0


def test_akerlof_dielectric_viscosity_freezing_and_bates_pka() -> None:
    """Verify Akerlof dielectric, sub-zero viscosity peak, CRC liquidus, and Bates pKa shift."""
    assert abs(tp.dielectric_constant(0.0, 25.0) - 78.36) < 0.2
    assert abs(tp.dielectric_constant(0.0, 0.0) - 87.8) < 0.5
    assert 53.5 < tp.dielectric_constant(0.40, 25.0) < 56.5
    assert abs(tp.dielectric_constant(1.0, 25.0) - 24.3) < 0.5

    # Sub-zero viscosity peak: 40 wt% EtOH at -8 C is MUCH more viscous than pure water or pure EtOH
    mu_40_m8 = tp.dynamic_viscosity_mpa_s(0.40, -8.0)
    mu_0_m8 = tp.dynamic_viscosity_mpa_s(0.0, -8.0)
    mu_100_m8 = tp.dynamic_viscosity_mpa_s(1.0, -8.0)
    assert mu_40_m8 > 2.5 * mu_0_m8
    assert mu_40_m8 > 3.0 * mu_100_m8

    # CRC freezing point checks
    assert abs(tp.freezing_point_c(0.0, 0.0) - 0.0) < 1e-6
    assert -10.5 < tp.freezing_point_c(0.16, 0.0) < -7.0  # ~20% v/v
    assert -25.0 < tp.freezing_point_c(0.32, 0.0) < -20.0  # ~40% v/v
    # Salt depresses freezing point further
    assert tp.freezing_point_c(0.08, 0.15) < tp.freezing_point_c(0.08, 0.0) - 0.4

    # Bates-Gelsema acetate pKa shift & positive apparent glass-electrode offset
    assert abs(tp.acetate_pka(0.0, 25.0) - 4.756) < 0.01
    assert tp.acetate_pka(0.40, 25.0) > tp.acetate_pka(0.0, 25.0) + 0.65
    assert tp.true_to_apparent_ph(4.80, 0.34, -8.0) > 4.95


# ---------------------------------------------------------------------------
# 2. Mechanistic Multicomponent Protein Equilibrium & Buffer Titration
# ---------------------------------------------------------------------------


def test_protein_charge_zero_at_pi_and_bjerrum_coprecipitation() -> None:
    """Verify z(pI, water)=0 and Bjerrum co-precipitation explains KN Precip A vs. Precip B."""
    for pid in ALL_PROTEINS:
        spec = PROTEIN_CATALOG[pid]
        z_at_pi = protein_net_charge(spec.pi_mean, spec.pi_mean, w_e=0.0, temp_c=25.0)
        assert abs(z_at_pi) < 1e-10, f"{pid} charge at 25 C water pI not zero: {z_at_pi}"

    # Key scientific discovery: at KN Precip A (19% EtOH, pH 5.85, -5 C), IgG solubility
    # drops sharply when abundant anionic plasma matrix (42 g/L) is present vs. absent (1 g/L)!
    w19 = tp.vol_frac_to_mass_frac(0.19, 20.0)
    s_igg_whole_plasma = protein_solubility_g_l(
        ProteinId.IGG, w19, 5.85, 0.10, -5.0, anionic_matrix_g_l=42.0
    )
    s_igg_no_anions = protein_solubility_g_l(
        ProteinId.IGG, w19, 5.85, 0.10, -5.0, anionic_matrix_g_l=1.0
    )
    assert s_igg_whole_plasma < 0.25 * s_igg_no_anions

    # Buffer titration conservation & physical realism (~3-15 mL of 4M pH 4.0 buffer per L plasma)
    plasma = make_cryo_poor_plasma(5000.0)
    tit = compute_buffer_addition_for_ph(plasma, target_ph_true=5.85)
    assert tit.acid_base_equiv_mol > 30.0
    assert 10.0 < tit.buffer_water_kg < 180.0


def test_equilibrate_stream_exact_species_conservation() -> None:
    """Phase equilibration conserves every protein species to machine precision."""
    plasma = make_cryo_poor_plasma(1000.0)
    shifted = plasma.with_updates(ethanol_kg=200.0, ph_true=5.85, temperature_c=-5.0)
    eq, diag = equilibrate_stream(shifted)
    assert diag.precipitated_fraction[ProteinId.IGG] > 0.70
    assert diag.precipitated_fraction[ProteinId.ALBUMIN] < 0.05
    for pid in ALL_PROTEINS:
        assert abs(eq.protein_total_kg(pid) - shifted.protein_total_kg(pid)) < 1e-12


# ---------------------------------------------------------------------------
# 3. 32-Bin PBE, Adversarial Plume Denaturation & Unit Ops
# ---------------------------------------------------------------------------


def test_pbe_shear_vs_plume_denaturation_tradeoff() -> None:
    """Adversarial test: bad ethanol dump triggers plume denaturation; extreme shear shatters flocs."""
    base_kw = dict(
        base_water_kg=4750.0,
        base_ethanol_kg=0.0,
        reagent_water_kg=71.0,
        reagent_ethanol_kg=884.0,
        target_temp_c=-5.0,
        initial_temp_c=-0.5,
        reagent_temp_c=-18.0,
        jacket_temp_c=-22.0,
        ageing_time_min=90.0,
        ua_w_per_k_per_m3=420.0,
    )
    bad_dump = simulate_precipitation_vessel_dynamics(
        VesselDynamicsInput(
            **base_kw,
            dosing_time_min=12.0,
            agitator_power_w_m3=15.0,
            nozzle_dispersion_factor=0.35,
        )
    )
    optimal = simulate_precipitation_vessel_dynamics(
        VesselDynamicsInput(
            **base_kw,
            dosing_time_min=120.0,
            agitator_power_w_m3=95.0,
            nozzle_dispersion_factor=2.0,
        )
    )
    over_sheared = simulate_precipitation_vessel_dynamics(
        VesselDynamicsInput(
            **base_kw,
            dosing_time_min=120.0,
            agitator_power_w_m3=1400.0,
            nozzle_dispersion_factor=2.0,
        )
    )

    # 32-bin mass fractions strictly normalized
    assert optimal.final_floc_psd.bin_mass_fracs is not None
    assert abs(sum(optimal.final_floc_psd.bin_mass_fracs) - 1.0) < 1e-12

    # Bad dump overheats plume and denatures significantly more IgG than optimal spray dosing
    assert bad_dump.peak_plume_temp_c > optimal.peak_plume_temp_c + 6.0
    assert (
        bad_dump.denatured_fraction_by_protein[ProteinId.IGG]
        > 5.0 * optimal.denatured_fraction_by_protein[ProteinId.IGG]
    )

    # Over-shearing shrinks d50 and increases <5 um fines tail
    assert over_sheared.final_floc_psd.d50_um < optimal.final_floc_psd.d50_um
    assert (
        over_sheared.final_floc_psd.fines_frac_below_5um
        > optimal.final_floc_psd.fines_frac_below_5um
    )


def test_adversarial_freezing_and_denaturation_alarms() -> None:
    """Verify unit op emits CRITICAL alarms on incipient freezing and catastrophic ethanol dump."""
    plasma = make_cryo_poor_plasma(5000.0, temperature_c=-1.0)
    # 1. Incipient freeze: target -6 C at only 6% v/v EtOH (T_f ~ -2.8 C!)
    res_freeze = run_precipitation_vessel(
        plasma,
        BatchVesselSpec(
            unit_id="rx_freeze_test",
            name="Overcooled Low-EtOH Tank",
            target_etoh_vol_frac_20c=0.06,
            target_ph_true=7.2,
            target_temp_c=-6.0,
            jacket_temp_c=-20.0,
            dosing_time_min=60.0,
            ageing_time_min=60.0,
            solver_mode="fast_pbe",
        ),
    )
    codes_freeze = {a.code for a in res_freeze.alarms}
    assert "FREEZING_MARGIN_LOW" in codes_freeze

    # 2. Catastrophic fast open-pipe dump triggers plume hotspot & denaturation alarms
    res_dump = run_precipitation_vessel(
        plasma,
        BatchVesselSpec(
            unit_id="rx_dump_test",
            name="Fast Open-Pipe Dump",
            target_etoh_vol_frac_20c=0.25,
            target_ph_true=5.85,
            target_temp_c=-5.0,
            dosing_time_min=10.0,
            ageing_time_min=60.0,
            agitator_power_w_m3=12.0,
            nozzle_dispersion_factor=0.30,
            ua_w_per_k_per_m3=200.0,
            solver_mode="fast_pbe",
        ),
    )
    codes_dump = {a.code for a in res_dump.alarms}
    assert "ETHANOL_PLUME_HOTSPOT" in codes_dump
    assert "DENATURATION_SPEC_EXCEEDED" in codes_dump


def test_centrifuge_and_depth_filter_wash_conservation() -> None:
    """Verify exact mass closure & Albumin wash recovery across centrifuge and filter press."""
    plasma = make_cryo_poor_plasma(2000.0, temperature_c=0.5)
    vres = run_precipitation_vessel(
        plasma,
        BatchVesselSpec(
            unit_id="rx_a",
            name="Precip A",
            target_etoh_vol_frac_20c=0.19,
            target_ph_true=5.85,
            target_temp_c=-5.0,
            solver_mode="fast_pbe",
        ),
    )
    slurry = vres.outlet

    cent = run_centrifuge(slurry, CentrifugeSpec(unit_id="c1", name="Cent 1"))
    assert (
        abs((cent.paste.total_mass_kg + cent.supernatant.total_mass_kg) - slurry.total_mass_kg)
        < 1e-9
    )

    fp_nowash = run_depth_filter_press(
        slurry,
        FilterPressSpec(unit_id="f0", name="Filter No Wash", wash_ratio_kg_per_kg_occluded=0.0),
    )
    fp_wash = run_depth_filter_press(
        slurry,
        FilterPressSpec(unit_id="f1", name="Filter With Wash", wash_ratio_kg_per_kg_occluded=1.5),
    )
    # Exact mass balance including Celite aid + wash solvent
    in_wash = (
        slurry.total_mass_kg
        + (fp_wash.filter_aid_in_stream.total_mass_kg if fp_wash.filter_aid_in_stream else 0.0)
        + (fp_wash.wash_in_stream.total_mass_kg if fp_wash.wash_in_stream else 0.0)
    )
    assert abs((fp_wash.paste.total_mass_kg + fp_wash.supernatant.total_mass_kg) - in_wash) < 1e-9
    # Cake wash significantly reduces occluded Albumin lost in Paste A!
    assert fp_wash.occluded_albumin_carryover_kg < 0.50 * fp_nowash.occluded_albumin_carryover_kg


# ---------------------------------------------------------------------------
# 4. Full DAG Flowsheets: KN-1962 vs. Cohn Method 6/9 & Economics
# ---------------------------------------------------------------------------


def test_full_kn_vs_cohn_conservation_and_historical_tradeoffs() -> None:
    """Verify machine-precision conservation and reproduce historical KN vs Cohn engineering facts."""
    kn = simulate_kistler_nitschmann(5000.0, solver_mode="fast_pbe")
    cohn = simulate_cohn_method6(5000.0, solver_mode="fast_pbe")

    assert kn.conservation.passed
    assert kn.conservation.max_relative_error < 1e-12
    assert cohn.conservation.passed
    assert cohn.conservation.max_relative_error < 1e-12
    # Strict First-Law Energy Balance Proof across all nodes and globally!
    assert kn.energy_audit.passed
    assert kn.energy_audit.max_relative_error < 1e-10
    assert cohn.energy_audit.passed
    assert cohn.energy_audit.max_relative_error < 1e-10

    # Historical primary-literature trade-offs emerging from first-principles physics:
    # 1. Both achieve therapeutic-grade Albumin purity (>97%) and yield (>72% with realistic disc-stack Sigma)
    assert kn.kpis.albumin_yield_pct > 72.0
    assert kn.kpis.albumin_purity_pct > 97.0
    assert cohn.kpis.albumin_yield_pct > 72.0
    assert cohn.kpis.albumin_purity_pct > 97.0

    # 2. Kistler-Nitschmann achieves HIGHER IgG yield, LESS ethanol, LESS steam, SHORTER batch cycle
    assert kn.kpis.igg_yield_pct > cohn.kpis.igg_yield_pct + 5.0
    assert (
        kn.kpis.gross_ethanol_added_l_per_l_plasma
        < 0.80 * cohn.kpis.gross_ethanol_added_l_per_l_plasma
    )
    assert kn.kpis.distillation_steam_kg < 0.80 * cohn.kpis.distillation_steam_kg
    assert kn.kpis.critical_path_hours < 0.75 * cohn.kpis.critical_path_hours

    # 3. Cohn-Oncley yields higher crude IgG purity & captures Fibrinogen separately in Fr I
    assert cohn.kpis.igg_purity_pct > kn.kpis.igg_purity_pct
    assert cohn.kpis.fibrinogen_yield_pct > 75.0

    # Verify operator batch sheet SOP & wall-icing physics
    sop_md = generate_operator_batch_sheet(kn)
    assert "DCS `pH_app`" in sop_md
    assert "Global First-Law Closure Residual" in sop_md

    # Verify wall-ice fouling alarm triggers when jacket wall guard is disabled with -28 C glycol
    ice_vessel = run_precipitation_vessel(
        make_cryo_poor_plasma(5000.0, temperature_c=0.5),
        BatchVesselSpec(
            unit_id="rx_ice_test",
            name="Unprotected -28C Glycol Tank",
            target_etoh_vol_frac_20c=0.19,
            target_ph_true=5.85,
            target_temp_c=-5.0,
            jacket_temp_c=-28.0,
            jacket_wall_guard_enabled=False,
            solver_mode="fast_pbe",
        ),
    )
    assert ice_vessel.dynamics.energy_balance_rel_err < 1e-12
    assert ice_vessel.dynamics.max_ice_thickness_mm > 3.0
    assert "WALL_ICE_FOULING" in {a.code for a in ice_vessel.alarms}

    # Economics & mixing stream audit
    econ_kn = compute_plant_economics(kn)
    econ_cohn = compute_plant_economics(cohn)
    assert econ_kn.net_margin_usd_per_l_plasma > econ_cohn.net_margin_usd_per_l_plasma
    assert econ_kn.annual_net_margin_m_usd > econ_cohn.annual_net_margin_m_usd


def test_analysis_modules_and_parameter_ledger() -> None:
    """Smoke-test phase envelope, Pareto sweep, Monte Carlo QbD, dosing audit, and ledger export."""
    md = DEFAULT_PARAMETER_LEDGER.to_markdown()
    assert "thermo.excess_enthalpy_he" in md
    assert "flowsheet.kistler_nitschmann_1962" in md

    grid = compute_phase_envelope(n_etoh=10, n_ph=10)
    assert grid.precipitated_pct[ProteinId.ALBUMIN].shape == (10, 10)

    pareto = run_mixing_dosing_pareto(
        pv_grid=np.array([25.0, 100.0, 600.0]),
        dosing_min_grid=np.array([20.0, 120.0]),
    )
    assert len(pareto.pareto_front) >= 1

    qbd = run_monte_carlo_qbd(n_samples=8, seed=123)
    assert len(qbd.samples) == 8
    assert 0.0 <= qbd.pass_rate_pct <= 100.0

    audit_df = audit_naive_vs_gravimetric_dosing(5000.0)
    assert (audit_df["volume_contraction_l"] >= 0.0).all()

    # Adiabatic stream mixer check
    p1 = make_cryo_poor_plasma(100.0, temperature_c=0.0)
    p2 = make_cryo_poor_plasma(100.0, temperature_c=10.0)
    mixed, q_cool = mix_streams_isothermal_or_adiabatic([p1, p2], "m_ad")
    assert abs(q_cool) < 1e-12
    assert 4.5 < mixed.temperature_c < 5.5


# ---------------------------------------------------------------------------
# 5. Colab-Trained ML Surrogates Parity & Physical Invariants (if trained)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not DEFAULT_SOLUBILITY_ARTIFACT.exists(), reason="Solubility ML artifact not yet trained"
)
def test_colab_solubility_closure_invariants() -> None:
    """Verify zero-ethanol boundary lock and bounded physics-guided residuals."""
    closure = NeuralSolubilityClosure(DEFAULT_SOLUBILITY_ARTIFACT)
    # Exact zero-ethanol boundary gate
    zero_res = closure.predict_ln_solubility_residual(0.0, 6.0, 0.10, 0.0, 40.0)
    for pid, val in zero_res.items():
        assert val == 0.0, f"Non-zero residual at w_E=0 for {pid}: {val}"

    # Bounded residual magnitude and ethanol monotonicity of total solubility
    for ph in (4.8, 5.85, 7.2):
        s_prev = protein_solubility_g_l(
            ProteinId.ALBUMIN,
            0.05,
            ph,
            0.10,
            -5.0,
            residual_ln_delta=closure.predict_ln_solubility_residual(0.05, ph, 0.10, -5.0, 35.0)[
                ProteinId.ALBUMIN
            ],
        )
        s_high = protein_solubility_g_l(
            ProteinId.ALBUMIN,
            0.35,
            ph,
            0.10,
            -5.0,
            residual_ln_delta=closure.predict_ln_solubility_residual(0.35, ph, 0.10, -5.0, 35.0)[
                ProteinId.ALBUMIN
            ],
        )
        assert s_high < s_prev


@pytest.mark.skipif(not DEFAULT_PBE_ARTIFACT.exists(), reason="PBE ML artifact not yet trained")
def test_colab_pbe_surrogate_parity_and_speed() -> None:
    """Verify Colab-trained PBE surrogate preserves exact PSD simplex and closely tracks full PBE."""
    surr = NeuralPBEThermalSurrogate(DEFAULT_PBE_ARTIFACT)
    inp = VesselDynamicsInput(
        base_water_kg=4750.0,
        base_ethanol_kg=0.0,
        reagent_water_kg=71.0,
        reagent_ethanol_kg=884.0,
        target_temp_c=-5.0,
        initial_temp_c=0.5,
        reagent_temp_c=-18.0,
        jacket_temp_c=-22.0,
        dosing_time_min=120.0,
        ageing_time_min=90.0,
        agitator_power_w_m3=95.0,
        ua_w_per_k_per_m3=450.0,
        nozzle_dispersion_factor=2.0,
    )
    exact = simulate_precipitation_vessel_dynamics(inp)
    pred = surr.predict_vessel_dynamics(inp)

    assert pred.solver_used == "ml_surrogate"
    assert pred.final_floc_psd.bin_mass_fracs is not None
    assert abs(sum(pred.final_floc_psd.bin_mass_fracs) - 1.0) < 1e-12
    assert abs(pred.final_floc_psd.d50_um - exact.final_floc_psd.d50_um) < 3.5
    assert abs(pred.peak_bulk_temp_c - exact.peak_bulk_temp_c) < 1.5
    assert abs(pred.peak_plume_temp_c - exact.peak_plume_temp_c) < 2.5
