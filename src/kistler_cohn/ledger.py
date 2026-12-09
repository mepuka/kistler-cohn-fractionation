"""Auditable parameter provenance ledger for the Kistler-Cohn modeling suite.

Every physical constant, empirical correlation, and model parameter used across
the thermophysical, protein phase-equilibrium, kinetic, and unit-operation
modules is registered here with its value, units, primary literature citation,
validity domain, and derivation category.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DerivationKind(StrEnum):
    """Epistemic classification of a model parameter."""

    FUNDAMENTAL_CONSTANT = "fundamental_constant"
    EXPERIMENTAL_DATA = "experimental_data"
    THERMODYNAMIC_CORRELATION = "thermodynamic_correlation"
    MECHANISTIC_DERIVATION = "mechanistic_derivation"
    SEMI_EMPIRICAL_CALIBRATION = "semi_empirical_calibration"
    ENGINEERING_DEFAULT = "engineering_default"


class ParameterEntry(BaseModel):
    """Single auditable parameter entry in the provenance ledger."""

    model_config = ConfigDict(frozen=True)

    key: str = Field(..., description="Unique dot-namespaced identifier.")
    symbol: str = Field(..., description="Mathematical or engineering symbol.")
    value: float | str = Field(..., description="Nominal value or correlation summary.")
    unit: str = Field(..., description="SI or process-engineering unit.")
    kind: DerivationKind = Field(..., description="Epistemic origin category.")
    source: str = Field(..., description="Primary literature citation or standard.")
    validity: str = Field(..., description="Valid temperature, composition, or scale domain.")
    notes: str = Field(default="", description="Assumptions, caveats, or known residuals.")


class ParameterLedger(BaseModel):
    """Immutable collection of parameter provenance entries with audit exports."""

    model_config = ConfigDict(frozen=True)

    entries: tuple[ParameterEntry, ...]

    def get(self, key: str) -> ParameterEntry:
        """Retrieve a parameter entry by exact key."""
        for entry in self.entries:
            if entry.key == key:
                return entry
        raise KeyError(f"Unknown parameter ledger key: {key!r}")

    def by_prefix(self, prefix: str) -> tuple[ParameterEntry, ...]:
        """Filter entries sharing a namespace prefix (e.g., 'thermo.', 'protein.')."""
        return tuple(e for e in self.entries if e.key.startswith(prefix))

    def to_markdown(self) -> str:
        """Render the full ledger as a GitHub-flavored Markdown audit table."""
        lines = [
            "# Parameter Provenance Ledger",
            "",
            "| Key | Symbol | Value | Unit | Kind | Primary Source | Validity |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for e in self.entries:
            val_str = f"{e.value:.6g}" if isinstance(e.value, float) else str(e.value)
            lines.append(
                f"| `{e.key}` | `{e.symbol}` | {val_str} | {e.unit} | "
                f"`{e.kind.value}` | {e.source} | {e.validity} |"
            )
        return "\n".join(lines) + "\n"


DEFAULT_PARAMETER_LEDGER = ParameterLedger(
    entries=(
        ParameterEntry(
            key="thermo.mw_water",
            symbol="M_w",
            value=18.01528,
            unit="g/mol",
            kind=DerivationKind.FUNDAMENTAL_CONSTANT,
            source="IUPAC Standard Atomic Weights (2021)",
            validity="Universal",
        ),
        ParameterEntry(
            key="thermo.mw_ethanol",
            symbol="M_e",
            value=46.06844,
            unit="g/mol",
            kind=DerivationKind.FUNDAMENTAL_CONSTANT,
            source="IUPAC Standard Atomic Weights (2021)",
            validity="Universal",
        ),
        ParameterEntry(
            key="thermo.density_oiml_r22",
            symbol="rho(w_E, T)",
            value="Redlich-Kister V^E(x_E, T) + pure component densities",
            unit="kg/m^3",
            kind=DerivationKind.THERMODYNAMIC_CORRELATION,
            source=(
                "OIML Recommendation R22 (1975); Kell (1975) J. Chem. Eng. Data 20:97; "
                "CRC Handbook of Chemistry and Physics"
            ),
            validity="w_E in [0, 1], T in [-20, 40] C",
            notes=(
                "Captures negative excess molar volume V^E (~ -1.07 cm^3/mol at 20 C, x_E~0.42), "
                "reproducing ~3.6% volume contraction on mixing."
            ),
        ),
        ParameterEntry(
            key="thermo.excess_enthalpy_he",
            symbol="H^E(x_E, T)",
            value="Larkin (1975) / Boyne-Williamson (1967) RK + Benson-D'Arcy (1982) C_p^E",
            unit="J/mol",
            kind=DerivationKind.THERMODYNAMIC_CORRELATION,
            source=(
                "Boyne & Williamson (1967) J. Chem. Eng. Data 12:318; "
                "Larkin (1975) J. Chem. Thermodyn. 7:137; "
                "Benson & D'Arcy (1982) J. Chem. Eng. Data 27:439"
            ),
            validity="x_E in [0, 1], T in [-15, 40] C (Kirchhoff extrapolation below 0 C)",
            notes=(
                "At 25 C, H^E_min ~ -782 J/mol near x_E=0.175. Because C_p^E > 0 "
                "(~ +12.5 J/(mol*K) peak near x_E=0.15), sub-zero mixing at -5 C is "
                "~45% more exothermic (~ -1150 J/mol) than 25 C calorimetry."
            ),
        ),
        ParameterEntry(
            key="thermo.dielectric_akerlof",
            symbol="eps(w_E, T)",
            value="Akerlof (1932) exponential T-law",
            unit="dimensionless",
            kind=DerivationKind.THERMODYNAMIC_CORRELATION,
            source="Akerlof (1932) J. Am. Chem. Soc. 54:4125-4139",
            validity="w_E in [0, 1], T in [-15, 60] C",
            notes="Water eps(25 C)=78.36, eps(0 C)=87.74; 40 wt% EtOH eps(25 C)~55.0.",
        ),
        ParameterEntry(
            key="thermo.viscosity_subzero",
            symbol="mu(w_E, T)",
            value="VFT pure fluids + Redlich-Kister excess activation viscosity",
            unit="mPa*s",
            kind=DerivationKind.THERMODYNAMIC_CORRELATION,
            source=(
                "CRC Handbook; Khattab et al. (2012) Arab. J. Chem.; "
                "Perry's Chemical Engineers' Handbook (8th ed.)"
            ),
            validity="w_E in [0, 1], T in [-15, 40] C",
            notes=(
                "Reproduces strong sub-zero viscosity peak (~5.2-6.8 mPa*s at 40 wt% EtOH, "
                "-8 to -10 C), a dominant bottleneck in disc-stack centrifugation & filtration."
            ),
        ),
        ParameterEntry(
            key="thermo.freezing_point",
            symbol="T_f(w_E, I)",
            value="CRC aqueous-ethanol liquidus + cryoscopic salt depression (-3.72*I)",
            unit="degC",
            kind=DerivationKind.EXPERIMENTAL_DATA,
            source="CRC Handbook of Chemistry and Physics; Perry's Chemical Engineers' Handbook",
            validity="w_E in [0, 0.65], I in [0, 0.5] M",
        ),
        ParameterEntry(
            key="thermo.acetate_pka_shift",
            symbol="pKa_AcOH(w_E, T)",
            value="4.756 (water, 25 C) + Bates-Gelsema Born-medium shift",
            unit="pH units",
            kind=DerivationKind.EXPERIMENTAL_DATA,
            source=(
                "Bates, Paabo & Robinson (1963) J. Phys. Chem. 67:1833; "
                "Gelsema, de Ligny & Visserman (1968) Recl. Trav. Chim. Pays-Bas 87:134"
            ),
            validity="w_E in [0, 0.50], T in [-10, 35] C",
            notes=(
                "pKa rises from 4.76 (water) to ~5.08 (20 wt% EtOH) and ~5.58 (40 wt% EtOH); "
                "aqueous-calibrated glass electrode reads delta = pH_app - pH_true > 0."
            ),
        ),
        ParameterEntry(
            key="protein.plasma_catalog",
            symbol="C_i,0, MW_i, pI_i",
            value="10 major human plasma proteins (~68.5 g/L total)",
            unit="g/L, kDa, pH",
            kind=DerivationKind.EXPERIMENTAL_DATA,
            source=(
                "Putnam (1975) The Plasma Proteins; Bertolini, Goss & Curling (2012) "
                "Production of Plasma Proteins for Therapeutic Use; Burnouf (2007) Transfus. Med. Rev."
            ),
            validity="Normal pooled adult human cryo-poor plasma (donor pool N >= 1000)",
        ),
        ParameterEntry(
            key="protein.solubility_law",
            symbol="ln S_i(w_E, pH, I, T)",
            value="Cohn-Edsall-Kirkwood dielectric + Debye-Huckel + Hofmeister + charge^2",
            unit="ln(g/L)",
            kind=DerivationKind.SEMI_EMPIRICAL_CALIBRATION,
            source=(
                "Cohn & Edsall (1943) Proteins, Amino Acids and Peptides; "
                "Cohn et al. (1946) JACS 68:459; Kistler & Nitschmann (1962) Vox Sang. 7:414"
            ),
            validity="Ethanol 0-45% v/v, pH 4.2-8.0, I 0.005-0.25 M, T -10 to +10 C",
            notes=(
                "Mechanistic functional form grounded in Kirkwood-Born dielectric depression "
                "and electrostatic double-layer charge repulsion; species constants calibrated "
                "to Cohn Method 6 (1946) & Kistler-Nitschmann (1962) fraction partitions. "
                "Residual non-idealities (hetero-complexation, lipoprotein co-precipitation) "
                "are documented explicitly rather than hidden."
            ),
        ),
        ParameterEntry(
            key="kinetics.floc_bell_hoare_dunnill",
            symbol="d_50(G, t)",
            value="Orthokinetic aggregation + shear breakage d_max ~ C_b * G^(-gamma)",
            unit="um",
            kind=DerivationKind.MECHANISTIC_DERIVATION,
            source=(
                "Bell, Hoare & Dunnill (1983) Adv. Biochem. Eng. Biotechnol. 26:1-72; "
                "Virkar et al. (1982) Biotechnol. Bioeng. 24:871"
            ),
            validity="G in [20, 1500] s^-1, Camp number Gt in [1e4, 2e6]",
            notes="Breakage exponent gamma ~ 0.50 for alcohol-precipitated plasma protein flocs.",
        ),
        ParameterEntry(
            key="kinetics.denaturation_plume",
            symbol="k_d(T, w_E)",
            value="Lumry-Eyring Arrhenius unfolding accelerated by ethanol m-value",
            unit="s^-1",
            kind=DerivationKind.SEMI_EMPIRICAL_CALIBRATION,
            source=(
                "Foster (1994) in Blood Separation and Plasma Fractionation; "
                "More & Harvey (1991); Baldyga & Bourne (1999) Turbulent Mixing"
            ),
            validity="T in [-12, +45] C, w_E in [0, 0.95]",
            notes=(
                "Couples Baldyga-Bourne engulfment micromixing time tau_E = 17.3*(nu/eps)^0.5 "
                "with exothermic ethanol plume temperature spike to predict local denaturation."
            ),
        ),
        ParameterEntry(
            key="unitop.centrifuge_sigma",
            symbol="Q / Sigma",
            value="Ambler (1952) disc-stack / tubular-bowl Sigma-factor + grade efficiency",
            unit="m/s",
            kind=DerivationKind.MECHANISTIC_DERIVATION,
            source="Ambler (1952) Chem. Eng. Prog. 48:150; Bell, Hoare & Dunnill (1983)",
            validity="Laminar disc settling Re_p < 1; cake moisture 55-72 wt%",
        ),
        ParameterEntry(
            key="unitop.depth_filtration",
            symbol="alpha_c(dP)",
            value="Ruth-Tiller compressible cake alpha_0 * (1 + dP/P_c)^s with Celite body-feed",
            unit="m/kg",
            kind=DerivationKind.MECHANISTIC_DERIVATION,
            source=(
                "Tiller & Yeh (1987) AIChE J.; Grace (1953) Chem. Eng. Prog. 49:303; "
                "Bertolini, Goss & Curling (2012) ch. 14"
            ),
            validity="dP in [0.2, 3.0] bar; filter aid 10-50 g/kg paste",
        ),
        ParameterEntry(
            key="flowsheet.kistler_nitschmann_1962",
            symbol="KN-1962",
            value="Precipitate A (19%, pH 5.85, -5 C) -> B/GG & IV/C",
            unit="operating recipe",
            kind=DerivationKind.EXPERIMENTAL_DATA,
            source=(
                "Kistler & Nitschmann (1962) Vox Sang. 7:414-424; "
                "Nitschmann, Kistler & Lergier (1954) Helv. Chim. Acta 37:866"
            ),
            validity="Industrial cryo-poor plasma batches 1,000 - 12,000 L",
        ),
        ParameterEntry(
            key="flowsheet.cohn_method6_oncley9",
            symbol="Cohn-6/9",
            value="Fr I (8%, 7.2, -3 C) -> II+III (25%, 6.9, -5 C) -> IV-1/IV-4 -> V (40%, 4.8, -5 C)",
            unit="operating recipe",
            kind=DerivationKind.EXPERIMENTAL_DATA,
            source=(
                "Cohn et al. (1946) J. Am. Chem. Soc. 68:459-475; "
                "Oncley et al. (1949) J. Am. Chem. Soc. 71:541-550"
            ),
            validity="Industrial cryo-poor plasma batches 1,000 - 12,000 L",
        ),
    )
)
