"""kistler_cohn: ChemE PhD++ mechanistic & physics-informed ML suite for Kistler-Nitschmann & Cohn fractionation."""

from kistler_cohn.analysis import (
    MixingParetoResult,
    PhaseEnvelopeGrid,
    PlantEconomicsAssumptions,
    PlantEconomicsScorecard,
    QbDMonteCarloResult,
    QbDSpecLimits,
    audit_naive_vs_gravimetric_dosing,
    compute_phase_envelope,
    compute_plant_economics,
    generate_operator_batch_sheet,
    run_mixing_dosing_pareto,
    run_monte_carlo_qbd,
)
from kistler_cohn.equilibrium import equilibrate_stream
from kistler_cohn.flowsheet import (
    ConservationAudit,
    EnergyAudit,
    FlowsheetKPIs,
    FlowsheetResult,
    FlowsheetRunner,
    simulate_cohn_method6,
    simulate_kistler_nitschmann,
)
from kistler_cohn.ledger import DEFAULT_PARAMETER_LEDGER, ParameterEntry, ParameterLedger
from kistler_cohn.ml_surrogate import (
    NeuralPBEThermalSurrogate,
    NeuralSolubilityClosure,
    load_default_surrogates,
)
from kistler_cohn.pbe_kinetics import (
    VesselDynamicsInput,
    VesselDynamicsResult,
    simulate_precipitation_vessel_dynamics,
)
from kistler_cohn.plotting import generate_engineering_dossier
from kistler_cohn.proteins import PROTEIN_CATALOG, make_cryo_poor_plasma, protein_solubility_g_l
from kistler_cohn.types import ALL_PROTEINS, FlocPSD, ProcessStream, ProteinId
from kistler_cohn.unit_ops import (
    BatchVesselSpec,
    CentrifugeSpec,
    DistillationSpec,
    FilterPressSpec,
    ResuspensionSpec,
)

__version__ = "0.1.0"

__all__ = [
    "ALL_PROTEINS",
    "DEFAULT_PARAMETER_LEDGER",
    "PROTEIN_CATALOG",
    "BatchVesselSpec",
    "CentrifugeSpec",
    "ConservationAudit",
    "DistillationSpec",
    "EnergyAudit",
    "FilterPressSpec",
    "FlocPSD",
    "FlowsheetKPIs",
    "FlowsheetResult",
    "FlowsheetRunner",
    "MixingParetoResult",
    "NeuralPBEThermalSurrogate",
    "NeuralSolubilityClosure",
    "ParameterEntry",
    "ParameterLedger",
    "PhaseEnvelopeGrid",
    "PlantEconomicsAssumptions",
    "PlantEconomicsScorecard",
    "ProcessStream",
    "ProteinId",
    "QbDMonteCarloResult",
    "QbDSpecLimits",
    "ResuspensionSpec",
    "VesselDynamicsInput",
    "VesselDynamicsResult",
    "__version__",
    "audit_naive_vs_gravimetric_dosing",
    "compute_phase_envelope",
    "compute_plant_economics",
    "equilibrate_stream",
    "generate_engineering_dossier",
    "generate_operator_batch_sheet",
    "load_default_surrogates",
    "make_cryo_poor_plasma",
    "protein_solubility_g_l",
    "run_mixing_dosing_pareto",
    "run_monte_carlo_qbd",
    "simulate_cohn_method6",
    "simulate_kistler_nitschmann",
    "simulate_precipitation_vessel_dynamics",
]
