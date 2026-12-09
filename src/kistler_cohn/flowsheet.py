"""Typed NetworkX DAG process-flowsheet engine, conservation auditor, and industrial presets.

Unifies Kistler-Nitschmann (1962), Cohn-Oncley Method 6/9 (1946/1949), modern hybrid
filter-press + cake-wash plants, and custom process-engineer flowsheets onto ONE
immutable, topologically validated NetworkX DAG with automatic per-node and global
species-wise mass balance closure auditing (< 1e-9 relative error).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import networkx as nx
import pandas as pd
from pydantic import BaseModel, ConfigDict

from kistler_cohn import thermophysics as tp
from kistler_cohn.equilibrium import SolubilityResidualClosure
from kistler_cohn.proteins import make_cryo_poor_plasma
from kistler_cohn.types import (
    ALL_PROTEINS,
    ProcessStream,
    ProteinId,
    mix_streams_isothermal_or_adiabatic,
)
from kistler_cohn.unit_ops import (
    BatchVesselSpec,
    CentrifugeSpec,
    DistillationResult,
    DistillationSpec,
    FilterPressSpec,
    PBEThermalSurrogateProtocol,
    PrecipitationVesselResult,
    ProcessAlarm,
    ResuspensionResult,
    ResuspensionSpec,
    SolidLiquidSepResult,
    run_centrifuge,
    run_depth_filter_press,
    run_ethanol_recovery_distillation,
    run_precipitation_vessel,
    run_resuspension,
)


class ConservationAudit(BaseModel):
    """Per-species & global mass conservation closure audit for a FlowsheetResult."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    max_relative_error: float
    total_mass_in_kg: float
    total_mass_out_kg: float
    water_rel_err: float
    ethanol_rel_err: float
    salt_rel_err: float
    filter_aid_rel_err: float
    protein_rel_err: dict[ProteinId, float]
    node_max_rel_err: dict[str, float]


class EnergyAudit(BaseModel):
    """Strict First-Law of Thermodynamics enthalpy & heat/work closure audit [MJ]."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    max_relative_error: float
    total_stream_enthalpy_in_mj: float
    total_stream_enthalpy_out_mj: float
    total_shaft_work_in_mj: float
    total_reboiler_heat_in_mj: float
    total_refrigeration_out_mj: float
    total_condenser_out_mj: float
    global_residual_mj: float
    node_energy_rel_err: dict[str, float]


class FlowsheetKPIs(BaseModel):
    """Executive process-engineer & plant-manager scorecard for a completed batch."""

    model_config = ConfigDict(frozen=True)

    process_name: str
    plasma_feed_l: float
    albumin_yield_pct: float
    albumin_purity_pct: float
    albumin_denatured_pct: float
    albumin_recovered_kg: float
    igg_yield_pct: float
    igg_purity_pct: float
    igg_denatured_pct: float
    igg_recovered_kg: float
    fibrinogen_yield_pct: float
    aat_fraction_iv_yield_pct: float
    gross_ethanol_added_l_per_l_plasma: float
    net_makeup_ethanol_l_per_l_plasma: float
    ethanol_recovery_pct: float
    total_cooling_duty_mj: float
    peak_cooling_load_kw: float
    peak_cooling_tons_ref: float
    distillation_steam_kg: float
    critical_path_hours: float
    bottleneck_unit_id: str
    bottleneck_hours: float
    albumin_occluded_loss_in_paste_a_kg: float
    max_plume_temp_c: float
    min_freezing_margin_c: float
    max_wall_ice_mm: float
    energy_closure_rel_err: float
    alarm_count_critical: int
    alarm_count_warning: int


@dataclass
class FlowsheetResult:
    """Complete immutable outcome of executing a plasma fractionation DAG."""

    process_name: str
    graph: nx.DiGraph
    feed_stream: ProcessStream
    streams: dict[str, ProcessStream]
    product_streams: dict[str, ProcessStream]
    waste_streams: dict[str, ProcessStream]
    reagent_streams: dict[str, ProcessStream]
    vessel_results: dict[str, PrecipitationVesselResult]
    sep_results: dict[str, SolidLiquidSepResult]
    resusp_results: dict[str, ResuspensionResult]
    distillation_result: DistillationResult | None
    alarms: tuple[ProcessAlarm, ...]
    conservation: ConservationAudit
    energy_audit: EnergyAudit
    kpis: FlowsheetKPIs
    stage_schedule: list[dict[str, Any]]

    def stream_table(self) -> pd.DataFrame:
        """Return a clean process-engineer DataFrame of every stream in the DAG."""
        rows = [s.summary_dict() for s in self.streams.values()]
        return pd.DataFrame(rows)

    def protein_balance_table(self) -> pd.DataFrame:
        """Return component-by-component % distribution across terminal product & waste sinks."""
        rows: list[dict[str, Any]] = []
        sinks = {**self.product_streams, **self.waste_streams}
        for pid in ALL_PROTEINS:
            m_feed = self.feed_stream.protein_total_kg(pid)
            row: dict[str, Any] = {
                "protein": pid.value,
                "feed_kg": round(m_feed, 4),
            }
            tot_out = 0.0
            for sink_name, s in sinks.items():
                m_out = s.protein_total_kg(pid)
                tot_out += m_out
                pct = (100.0 * m_out / m_feed) if m_feed > 1e-12 else 0.0
                row[f"{sink_name}_pct"] = round(pct, 2)
            row["closure_pct"] = round((100.0 * tot_out / m_feed) if m_feed > 1e-12 else 100.0, 4)
            rows.append(row)
        return pd.DataFrame(rows)


class FlowsheetRunner:
    """Ergonomic DAG builder & executor for arbitrary cold-ethanol fractionation flowsheets."""

    def __init__(
        self,
        process_name: str,
        feed_stream: ProcessStream,
        solubility_closure: SolubilityResidualClosure | None = None,
        pbe_surrogate: PBEThermalSurrogateProtocol | None = None,
    ) -> None:
        self.process_name = process_name
        self.feed_stream = feed_stream
        self.solubility_closure = solubility_closure
        self.pbe_surrogate = pbe_surrogate

        self.graph: nx.DiGraph = nx.DiGraph()
        self.streams: dict[str, ProcessStream] = {feed_stream.stream_id: feed_stream}
        self.reagent_streams: dict[str, ProcessStream] = {}
        self.product_streams: dict[str, ProcessStream] = {}
        self.waste_streams: dict[str, ProcessStream] = {}
        self.vessel_results: dict[str, PrecipitationVesselResult] = {}
        self.sep_results: dict[str, SolidLiquidSepResult] = {}
        self.resusp_results: dict[str, ResuspensionResult] = {}
        self.distillation_result: DistillationResult | None = None
        self.alarms: list[ProcessAlarm] = []
        self._node_balances: dict[str, float] = {}
        self._node_energy_err: dict[str, float] = {}
        self._aux_cooling_mj: float = 0.0
        self._stream_producer: dict[str, str] = {feed_stream.stream_id: "feed_plasma"}
        self._node_end_hr: dict[str, float] = {"feed_plasma": 0.0}
        self._schedule: list[dict[str, Any]] = []

        self.graph.add_node(
            "feed_plasma",
            kind="feed",
            label=feed_stream.label,
            duration_hr=0.0,
            temp_c=feed_stream.temperature_c,
        )

    def _audit_node(
        self,
        unit_id: str,
        inlets: list[ProcessStream],
        outlets: list[ProcessStream],
    ) -> None:
        m_in = sum(s.total_mass_kg for s in inlets)
        m_out = sum(s.total_mass_kg for s in outlets)
        rel = abs(m_out - m_in) / max(1e-9, m_in)
        self._node_balances[unit_id] = rel

    def _record_edge(self, src_node: str, dst_node: str, stream: ProcessStream) -> None:
        self.graph.add_edge(
            src_node,
            dst_node,
            stream_id=stream.stream_id,
            label=stream.label,
            mass_kg=stream.total_mass_kg,
            vol_l=stream.slurry_volume_l,
            etoh_vol_pct=stream.ethanol_vol_frac_20c * 100.0,
            ph_true=stream.ph_true,
            temp_c=stream.temperature_c,
            albumin_kg=stream.protein_native_kg(ProteinId.ALBUMIN),
            igg_kg=stream.protein_native_kg(ProteinId.IGG),
        )

    def add_precipitation(
        self,
        feed: ProcessStream,
        spec: BatchVesselSpec,
        out_stream_id: str | None = None,
    ) -> ProcessStream:
        """Execute a precipitation vessel node and register it on the DAG."""
        res = run_precipitation_vessel(
            feed,
            spec,
            solubility_closure=self.solubility_closure,
            pbe_surrogate=self.pbe_surrogate,
        )
        out = res.outlet
        if out_stream_id is not None:
            out = out.with_updates(stream_id=out_stream_id)
            res = res.model_copy(update={"outlet": out})

        self.vessel_results[spec.unit_id] = res
        self.streams[out.stream_id] = out
        if res.reagent_ethanol_stream.total_mass_kg > 0.0:
            self.reagent_streams[res.reagent_ethanol_stream.stream_id] = res.reagent_ethanol_stream
        if res.reagent_buffer_stream.total_mass_kg > 0.0:
            self.reagent_streams[res.reagent_buffer_stream.stream_id] = res.reagent_buffer_stream
        self.alarms.extend(res.alarms)

        self._audit_node(
            spec.unit_id,
            [feed, res.reagent_ethanol_stream, res.reagent_buffer_stream],
            [out],
        )
        self._node_energy_err[spec.unit_id] = res.energy_balance_rel_err

        src = self._stream_producer[feed.stream_id]
        t_start = self._node_end_hr[src]
        t_end = t_start + res.batch_cycle_time_hr
        self._node_end_hr[spec.unit_id] = t_end
        self._schedule.append(
            {
                "unit_id": spec.unit_id,
                "name": spec.name,
                "kind": "precipitation",
                "start_hr": round(t_start, 2),
                "duration_hr": round(res.batch_cycle_time_hr, 2),
                "end_hr": round(t_end, 2),
                "peak_cooling_kw": round(res.dynamics.peak_cooling_kw, 2),
            }
        )

        self.graph.add_node(
            spec.unit_id,
            kind="precipitation",
            label=spec.name,
            duration_hr=res.batch_cycle_time_hr,
            temp_c=spec.target_temp_c,
            etoh_vol_pct=spec.target_etoh_vol_frac_20c * 100.0,
            ph_true=spec.target_ph_true,
        )
        self._record_edge(src, spec.unit_id, feed)
        self._stream_producer[out.stream_id] = spec.unit_id
        return out

    def add_separation(
        self,
        slurry: ProcessStream,
        spec: CentrifugeSpec | FilterPressSpec,
        paste_id: str,
        paste_label: str,
        sup_id: str,
        sup_label: str,
    ) -> tuple[ProcessStream, ProcessStream]:
        """Execute a centrifuge or depth filter press separation node on the DAG."""
        if isinstance(spec, CentrifugeSpec):
            res = run_centrifuge(
                slurry,
                spec,
                paste_id=paste_id,
                paste_label=paste_label,
                sup_id=sup_id,
                sup_label=sup_label,
            )
            node_kind = "centrifuge"
        else:
            res = run_depth_filter_press(
                slurry,
                spec,
                paste_id=paste_id,
                paste_label=paste_label,
                sup_id=sup_id,
                sup_label=sup_label,
            )
            node_kind = "filter_press"

        self.sep_results[spec.unit_id] = res
        self.streams[res.paste.stream_id] = res.paste
        self.streams[res.supernatant.stream_id] = res.supernatant
        inlets = [slurry]
        if res.wash_in_stream is not None:
            self.reagent_streams[res.wash_in_stream.stream_id] = res.wash_in_stream
            inlets.append(res.wash_in_stream)
        if res.filter_aid_in_stream is not None:
            self.reagent_streams[res.filter_aid_in_stream.stream_id] = res.filter_aid_in_stream
            inlets.append(res.filter_aid_in_stream)
        self.alarms.extend(res.alarms)
        self._audit_node(spec.unit_id, inlets, [res.paste, res.supernatant])
        self._node_energy_err[spec.unit_id] = res.energy_balance_rel_err

        src = self._stream_producer[slurry.stream_id]
        t_start = self._node_end_hr[src]
        t_end = t_start + res.processing_time_hr
        self._node_end_hr[spec.unit_id] = t_end
        self._schedule.append(
            {
                "unit_id": spec.unit_id,
                "name": spec.name,
                "kind": node_kind,
                "start_hr": round(t_start, 2),
                "duration_hr": round(res.processing_time_hr, 2),
                "end_hr": round(t_end, 2),
                "capture_pct": round(res.solids_capture_efficiency * 100.0, 2),
            }
        )

        self.graph.add_node(
            spec.unit_id,
            kind=node_kind,
            label=spec.name,
            duration_hr=res.processing_time_hr,
            capture_pct=res.solids_capture_efficiency * 100.0,
        )
        self._record_edge(src, spec.unit_id, slurry)
        self._stream_producer[res.paste.stream_id] = spec.unit_id
        self._stream_producer[res.supernatant.stream_id] = spec.unit_id
        return res.paste, res.supernatant

    def add_resuspension(
        self,
        paste: ProcessStream,
        spec: ResuspensionSpec,
        out_stream_id: str | None = None,
    ) -> ProcessStream:
        """Execute a paste resuspension/extraction node on the DAG."""
        res = run_resuspension(paste, spec, solubility_closure=self.solubility_closure)
        out = res.outlet
        if out_stream_id is not None:
            out = out.with_updates(stream_id=out_stream_id)
            res = res.model_copy(update={"outlet": out})

        self.resusp_results[spec.unit_id] = res
        self.streams[out.stream_id] = out
        self.reagent_streams[res.buffer_in_stream.stream_id] = res.buffer_in_stream
        self._audit_node(spec.unit_id, [paste, res.buffer_in_stream], [out])
        h_in_r = (paste.total_enthalpy_kj + res.buffer_in_stream.total_enthalpy_kj) / 1000.0
        h_out_r = out.total_enthalpy_kj / 1000.0
        self._node_energy_err[spec.unit_id] = abs((h_in_r - res.cooling_duty_mj) - h_out_r) / max(
            1.0, abs(h_in_r) + abs(res.cooling_duty_mj)
        )

        src = self._stream_producer[paste.stream_id]
        t_start = self._node_end_hr[src]
        t_end = t_start + res.batch_cycle_time_hr
        self._node_end_hr[spec.unit_id] = t_end
        self._schedule.append(
            {
                "unit_id": spec.unit_id,
                "name": spec.name,
                "kind": "resuspension",
                "start_hr": round(t_start, 2),
                "duration_hr": round(res.batch_cycle_time_hr, 2),
                "end_hr": round(t_end, 2),
            }
        )

        self.graph.add_node(
            spec.unit_id,
            kind="resuspension",
            label=spec.name,
            duration_hr=res.batch_cycle_time_hr,
            temp_c=spec.target_temp_c,
        )
        self._record_edge(src, spec.unit_id, paste)
        self._stream_producer[out.stream_id] = spec.unit_id
        return out

    def add_ethanol_recovery(
        self,
        spent_streams: list[ProcessStream],
        spec: DistillationSpec | None = None,
    ) -> DistillationResult:
        """Pool spent ethanol supernatants and execute solvent recovery distillation."""
        dspec = spec or DistillationSpec()
        pooled, q_pool_cool_kj = mix_streams_isothermal_or_adiabatic(
            spent_streams,
            stream_id="spent_etoh_pool",
            label="Pooled Spent Supernatants",
            target_temp_c=min(s.temperature_c for s in spent_streams),
        )
        self._aux_cooling_mj += q_pool_cool_kj / 1000.0
        self.streams[pooled.stream_id] = pooled
        res = run_ethanol_recovery_distillation(pooled, dspec)
        self.distillation_result = res
        self.streams[res.recovered_ethanol.stream_id] = res.recovered_ethanol
        self.streams[res.aqueous_bottoms.stream_id] = res.aqueous_bottoms
        self.product_streams["recovered_ethanol"] = res.recovered_ethanol
        self.waste_streams["distillation_bottoms"] = res.aqueous_bottoms
        self._audit_node(dspec.unit_id, spent_streams, [res.recovered_ethanol, res.aqueous_bottoms])
        self._node_energy_err[dspec.unit_id] = res.energy_balance_rel_err

        self.graph.add_node(
            dspec.unit_id,
            kind="distillation",
            label=dspec.name,
            duration_hr=4.0,
        )
        for s in spent_streams:
            src = self._stream_producer[s.stream_id]
            self._record_edge(src, dspec.unit_id, s)
        self._stream_producer[res.recovered_ethanol.stream_id] = dspec.unit_id
        self._stream_producer[res.aqueous_bottoms.stream_id] = dspec.unit_id
        return res

    def mark_product(self, name: str, stream: ProcessStream) -> None:
        self.product_streams[name] = stream
        node_id = f"prod_{name}"
        self.graph.add_node(node_id, kind="product", label=stream.label or name, duration_hr=0.0)
        self._record_edge(self._stream_producer[stream.stream_id], node_id, stream)

    def mark_waste_or_side(self, name: str, stream: ProcessStream) -> None:
        self.waste_streams[name] = stream
        node_id = f"sink_{name}"
        self.graph.add_node(
            node_id, kind="side_fraction", label=stream.label or name, duration_hr=0.0
        )
        self._record_edge(self._stream_producer[stream.stream_id], node_id, stream)

    def finalize(
        self,
        albumin_product_key: str,
        igg_product_key: str,
        fibrinogen_key: str | None = None,
        aat_key: str | None = None,
        paste_a_sep_id: str | None = None,
    ) -> FlowsheetResult:
        """Close all global conservation audits and compute executive plant KPIs."""
        all_in = [self.feed_stream, *self.reagent_streams.values()]
        all_out = [*self.product_streams.values(), *self.waste_streams.values()]

        def _rel(a: float, b: float) -> float:
            return abs(a - b) / max(1e-9, max(abs(a), abs(b)))

        m_in = sum(s.total_mass_kg for s in all_in)
        m_out = sum(s.total_mass_kg for s in all_out)
        w_err = _rel(sum(s.water_kg for s in all_in), sum(s.water_kg for s in all_out))
        e_err = _rel(sum(s.ethanol_kg for s in all_in), sum(s.ethanol_kg for s in all_out))
        nacl_err = _rel(sum(s.salt_nacl_kg for s in all_in), sum(s.salt_nacl_kg for s in all_out))
        aid_err = _rel(sum(s.filter_aid_kg for s in all_in), sum(s.filter_aid_kg for s in all_out))

        prot_err: dict[ProteinId, float] = {}
        for pid in ALL_PROTEINS:
            p_in = sum(s.protein_total_kg(pid) for s in all_in)
            p_out = sum(s.protein_total_kg(pid) for s in all_out)
            prot_err[pid] = _rel(p_in, p_out)

        max_err = max(
            _rel(m_in, m_out),
            w_err,
            e_err,
            nacl_err,
            aid_err,
            *prot_err.values(),
            *self._node_balances.values(),
        )
        audit = ConservationAudit(
            passed=max_err < 1e-7,
            max_relative_error=max_err,
            total_mass_in_kg=m_in,
            total_mass_out_kg=m_out,
            water_rel_err=w_err,
            ethanol_rel_err=e_err,
            salt_rel_err=nacl_err,
            filter_aid_rel_err=aid_err,
            protein_rel_err=prot_err,
            node_max_rel_err=dict(self._node_balances),
        )

        # Executive KPIs
        feed_l = self.feed_stream.liquid_volume_l
        alb_feed = self.feed_stream.protein_native_kg(ProteinId.ALBUMIN)
        igg_feed = self.feed_stream.protein_native_kg(ProteinId.IGG)
        fib_feed = self.feed_stream.protein_native_kg(ProteinId.FIBRINOGEN)
        aat_feed = self.feed_stream.protein_native_kg(ProteinId.ALPHA1_ANTITRYPSIN)

        alb_prod = self.product_streams[albumin_product_key]
        igg_prod = self.product_streams[igg_product_key]

        alb_rec_kg = alb_prod.protein_native_kg(ProteinId.ALBUMIN)
        igg_rec_kg = igg_prod.protein_native_kg(ProteinId.IGG)

        fib_stream = (
            self.product_streams.get(fibrinogen_key) or self.waste_streams.get(fibrinogen_key)
            if fibrinogen_key
            else None
        )
        fib_rec_kg = (
            fib_stream.protein_native_kg(ProteinId.FIBRINOGEN) if fib_stream is not None else 0.0
        )
        aat_stream = (
            self.product_streams.get(aat_key, self.waste_streams.get(aat_key)) if aat_key else None
        )
        aat_rec_kg = (
            aat_stream.protein_native_kg(ProteinId.ALPHA1_ANTITRYPSIN)
            if aat_stream is not None
            else 0.0
        )

        # Gross 95% v/v ethanol added across ALL vessels and wash streams
        total_etoh_added_kg = sum(s.ethanol_kg for s in self.reagent_streams.values())
        w_95 = tp.vol_frac_to_mass_frac(0.95, 20.0)
        rho_95 = tp.ethanol_water_density_kg_m3(w_95, 20.0)
        gross_etoh_95_l = (total_etoh_added_kg / w_95) / rho_95 * 1000.0
        rec_etoh_kg = (
            self.distillation_result.ethanol_recovered_kg if self.distillation_result else 0.0
        )
        net_etoh_95_l = ((total_etoh_added_kg - rec_etoh_kg) / w_95) / rho_95 * 1000.0
        etoh_rec_pct = (
            100.0 * rec_etoh_kg / total_etoh_added_kg if total_etoh_added_kg > 1e-6 else 0.0
        )

        # Independent Global First-Law Energy Conservation Audit [MJ]:
        # H_streams_in + W_shaft_in + Q_reboiler_in - Q_refrigeration_out - Q_condenser_out == H_streams_out
        h_streams_in_mj = sum(s.total_enthalpy_kj for s in all_in) / 1000.0
        h_streams_out_mj = sum(s.total_enthalpy_kj for s in all_out) / 1000.0
        w_shaft_in_mj = sum(v.shaft_work_mj for v in self.vessel_results.values()) + sum(
            s.shaft_work_mj for s in self.sep_results.values()
        )
        q_reboiler_in_mj = (
            self.distillation_result.reboiler_steam_mj if self.distillation_result else 0.0
        )
        q_refrig_net_mj = (
            sum(v.jacket_cooling_duty_mj for v in self.vessel_results.values())
            + sum(s.cooling_duty_mj for s in self.sep_results.values())
            + sum(r.cooling_duty_mj for r in self.resusp_results.values())
            + self._aux_cooling_mj
        )
        q_cond_out_mj = (
            self.distillation_result.condenser_cooling_mj if self.distillation_result else 0.0
        )
        global_e_res_mj = (
            h_streams_in_mj + w_shaft_in_mj + q_reboiler_in_mj - q_refrig_net_mj - q_cond_out_mj
        ) - h_streams_out_mj
        e_denom_mj = max(
            1.0,
            abs(h_streams_in_mj)
            + abs(h_streams_out_mj)
            + abs(q_reboiler_in_mj)
            + abs(q_refrig_net_mj),
        )
        global_e_rel = abs(global_e_res_mj) / e_denom_mj
        max_e_rel = (
            max(global_e_rel, *self._node_energy_err.values())
            if self._node_energy_err
            else global_e_rel
        )
        energy_audit = EnergyAudit(
            passed=max_e_rel < 1e-7,
            max_relative_error=max_e_rel,
            total_stream_enthalpy_in_mj=h_streams_in_mj,
            total_stream_enthalpy_out_mj=h_streams_out_mj,
            total_shaft_work_in_mj=w_shaft_in_mj,
            total_reboiler_heat_in_mj=q_reboiler_in_mj,
            total_refrigeration_out_mj=q_refrig_net_mj,
            total_condenser_out_mj=q_cond_out_mj,
            global_residual_mj=global_e_res_mj,
            node_energy_rel_err=dict(self._node_energy_err),
        )

        # Thermal & bottleneck stats
        tot_cool_mj = (
            sum(max(0.0, v.jacket_cooling_duty_mj) for v in self.vessel_results.values())
            + sum(max(0.0, s.cooling_duty_mj) for s in self.sep_results.values())
            + sum(max(0.0, r.cooling_duty_mj) for r in self.resusp_results.values())
            + max(0.0, self._aux_cooling_mj)
        )
        peak_kw = max(
            (v.dynamics.peak_cooling_kw for v in self.vessel_results.values()), default=0.0
        )
        crit_hr = max((row["end_hr"] for row in self._schedule), default=0.0)
        bn_row: dict[str, Any] = max(
            self._schedule,
            key=lambda r: float(r["duration_hr"]),
            default={"unit_id": "none", "duration_hr": 0.0},
        )

        occ_alb_loss = (
            self.sep_results[paste_a_sep_id].occluded_albumin_carryover_kg
            if paste_a_sep_id and paste_a_sep_id in self.sep_results
            else 0.0
        )
        max_plume = max(
            (v.dynamics.peak_plume_temp_c for v in self.vessel_results.values()), default=0.0
        )
        min_f_margin = min(
            (v.dynamics.min_freezing_margin_c for v in self.vessel_results.values()), default=20.0
        )
        max_ice_mm = max(
            (v.dynamics.max_ice_thickness_mm for v in self.vessel_results.values()), default=0.0
        )

        crit_alarms = sum(1 for a in self.alarms if a.severity.value == "critical")
        warn_alarms = sum(1 for a in self.alarms if a.severity.value == "warning")

        kpis = FlowsheetKPIs(
            process_name=self.process_name,
            plasma_feed_l=feed_l,
            albumin_yield_pct=100.0 * alb_rec_kg / max(1e-9, alb_feed),
            albumin_purity_pct=100.0 * alb_prod.protein_purity_native(ProteinId.ALBUMIN),
            albumin_denatured_pct=100.0 * alb_prod.denaturation_fraction(ProteinId.ALBUMIN),
            albumin_recovered_kg=alb_rec_kg,
            igg_yield_pct=100.0 * igg_rec_kg / max(1e-9, igg_feed),
            igg_purity_pct=100.0 * igg_prod.protein_purity_native(ProteinId.IGG),
            igg_denatured_pct=100.0 * igg_prod.denaturation_fraction(ProteinId.IGG),
            igg_recovered_kg=igg_rec_kg,
            fibrinogen_yield_pct=100.0 * fib_rec_kg / max(1e-9, fib_feed),
            aat_fraction_iv_yield_pct=100.0 * aat_rec_kg / max(1e-9, aat_feed),
            gross_ethanol_added_l_per_l_plasma=gross_etoh_95_l / feed_l,
            net_makeup_ethanol_l_per_l_plasma=net_etoh_95_l / feed_l,
            ethanol_recovery_pct=etoh_rec_pct,
            total_cooling_duty_mj=tot_cool_mj,
            peak_cooling_load_kw=peak_kw,
            peak_cooling_tons_ref=peak_kw / 3.51685,
            distillation_steam_kg=(
                self.distillation_result.reboiler_steam_kg if self.distillation_result else 0.0
            ),
            critical_path_hours=crit_hr,
            bottleneck_unit_id=str(bn_row["unit_id"]),
            bottleneck_hours=float(bn_row["duration_hr"]),
            albumin_occluded_loss_in_paste_a_kg=occ_alb_loss,
            max_plume_temp_c=max_plume,
            min_freezing_margin_c=min_f_margin,
            max_wall_ice_mm=max_ice_mm,
            energy_closure_rel_err=energy_audit.max_relative_error,
            alarm_count_critical=crit_alarms,
            alarm_count_warning=warn_alarms,
        )

        return FlowsheetResult(
            process_name=self.process_name,
            graph=self.graph,
            feed_stream=self.feed_stream,
            streams=self.streams,
            product_streams=self.product_streams,
            waste_streams=self.waste_streams,
            reagent_streams=self.reagent_streams,
            vessel_results=self.vessel_results,
            sep_results=self.sep_results,
            resusp_results=self.resusp_results,
            distillation_result=self.distillation_result,
            alarms=tuple(self.alarms),
            conservation=audit,
            energy_audit=energy_audit,
            kpis=kpis,
            stage_schedule=self._schedule,
        )


# ---------------------------------------------------------------------------
# First-Class Industrial Process Presets
# ---------------------------------------------------------------------------


def simulate_kistler_nitschmann(
    plasma_volume_l: float = 5000.0,
    feed_stream: ProcessStream | None = None,
    separator_mode: Literal["centrifuge", "depth_filter_press"] = "centrifuge",
    paste_a_wash_ratio: float = 0.0,
    agitator_power_w_m3: float = 95.0,
    dosing_time_min: float = 120.0,
    use_naive_volumetric_dosing: bool = False,
    ph_offset_bias: float = 0.0,
    etoh_offset_bias: float = 0.0,
    ua_scale: float = 1.0,
    solver_mode: Literal["full_pbe", "fast_pbe", "ml_surrogate"] = "full_pbe",
    solubility_closure: SolubilityResidualClosure | None = None,
    pbe_surrogate: PBEThermalSurrogateProtocol | None = None,
) -> FlowsheetResult:
    """Execute the complete branched Kistler-Nitschmann (1962) plasma fractionation plant.

    Branches:
      1. Precipitate A (19% v/v, pH 5.85, -5 C) -> Paste A + Supernatant A
      2. IgG line: Paste A -> Resuspension -> Precipitate B (12% v/v, pH 5.10, -3 C, I~0.015)
         -> Supernatant B -> Precipitate GG (25% v/v, pH 7.20, -7 C) -> Paste GG (IgG Bulk)
      3. Albumin line: Supernatant A -> Precipitate IV (40% v/v, pH 5.85, -8 C)
         -> Supernatant IV -> Precipitate C (40% v/v, pH 4.80, -8 C) -> Paste C (HSA Bulk)
      4. Solvent recovery: Supernatant GG + Supernatant C -> 95% v/v Distillation Column
    """
    feed = feed_stream or make_cryo_poor_plasma(volume_l=plasma_volume_l, temperature_c=0.5)
    label = (
        "Kistler-Nitschmann (1962) + Depth Filter & Paste-A Wash"
        if separator_mode == "depth_filter_press" and paste_a_wash_ratio > 0.0
        else f"Kistler-Nitschmann (1962) [{separator_mode}]"
    )
    runner = FlowsheetRunner(
        label, feed, solubility_closure=solubility_closure, pbe_surrogate=pbe_surrogate
    )

    def _sep(
        uid: str,
        name: str,
        flow_scale: float = 1.0,
        area_m2: float = 40.0,
        wash_r: float = 0.0,
    ) -> CentrifugeSpec | FilterPressSpec:
        scale_v = feed.liquid_volume_l / 5000.0
        if separator_mode == "depth_filter_press":
            return FilterPressSpec(
                unit_id=uid,
                name=name,
                filter_area_m2=max(8.0, area_m2 * scale_v),
                operating_dp_bar=1.6,
                filter_aid_kg_per_kg_solid=0.35,
                paste_moisture_frac=0.58,
                wash_ratio_kg_per_kg_occluded=wash_r,
            )
        return CentrifugeSpec(
            unit_id=uid,
            name=name,
            rpm=6200.0,
            n_discs=95,
            r_outer_m=0.165,
            r_inner_m=0.065,
            hydraulic_efficiency=0.38,
            feed_flow_l_hr=max(350.0, 2200.0 * flow_scale * scale_v),
            paste_moisture_frac=0.64,
            parallel_units=1,
        )

    # Stage 1: Precipitate A (19% v/v, pH 5.85, -5 C)
    slurry_a = runner.add_precipitation(
        feed,
        BatchVesselSpec(
            unit_id="rx_precip_a",
            name="Precipitate A Vessel (19% EtOH, pH 5.85, -5 C)",
            target_etoh_vol_frac_20c=max(0.05, 0.19 + etoh_offset_bias),
            target_ph_true=5.85 + ph_offset_bias,
            target_temp_c=-5.0,
            dosing_time_min=dosing_time_min,
            ageing_time_min=90.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=450.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_a",
    )
    paste_a, sup_a = runner.add_separation(
        slurry_a,
        _sep(
            "sep_a",
            "Precipitate A Separation",
            flow_scale=1.0,
            area_m2=45.0,
            wash_r=paste_a_wash_ratio,
        ),
        paste_id="paste_a",
        paste_label="Precipitate A Paste (IgG + Globulins)",
        sup_id="sup_a",
        sup_label="Supernatant A (Albumin-Rich)",
    )

    # IgG Branch: Resuspension A -> Precipitate B (12% v/v, pH 5.10, -3 C) -> Precipitate GG (25%, pH 7.20, -7 C)
    ext_a = runner.add_resuspension(
        paste_a,
        ResuspensionSpec(
            unit_id="resusp_a",
            name="Paste A WFI Extraction (pH 5.10, low I)",
            wfi_kg_per_kg_paste=7.5,
            target_ph_true=5.10 + ph_offset_bias,
            target_temp_c=1.0,
            nacl_buffer_m=0.004,
            extraction_time_hr=2.0,
        ),
        out_stream_id="extract_a",
    )
    slurry_b = runner.add_precipitation(
        ext_a,
        BatchVesselSpec(
            unit_id="rx_precip_b",
            name="Precipitate B Vessel (12% EtOH, pH 5.10, -3 C)",
            target_etoh_vol_frac_20c=max(0.05, 0.12 + etoh_offset_bias),
            target_ph_true=5.10 + ph_offset_bias,
            target_temp_c=-3.0,
            dosing_time_min=max(45.0, 0.6 * dosing_time_min),
            ageing_time_min=60.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=420.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_b",
    )
    paste_b, sup_b = runner.add_separation(
        slurry_b,
        _sep("sep_b", "Precipitate B Clarification", flow_scale=0.8, area_m2=30.0),
        paste_id="paste_b",
        paste_label="Precipitate B (Fibrinogen/IgA/IgM/Lipids)",
        sup_id="sup_b",
        sup_label="Supernatant B (Clarified IgG)",
    )
    runner.mark_waste_or_side("precipitate_b", paste_b)

    slurry_gg = runner.add_precipitation(
        sup_b,
        BatchVesselSpec(
            unit_id="rx_precip_gg",
            name="Precipitate GG Vessel (25% EtOH, pH 7.20, -7 C)",
            target_etoh_vol_frac_20c=max(0.10, 0.25 + etoh_offset_bias),
            target_ph_true=7.20 + ph_offset_bias,
            target_temp_c=-7.0,
            dosing_time_min=max(60.0, 0.75 * dosing_time_min),
            ageing_time_min=90.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=450.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_gg",
    )
    paste_gg, sup_gg = runner.add_separation(
        slurry_gg,
        _sep("sep_gg", "Precipitate GG Harvest", flow_scale=0.8, area_m2=28.0),
        paste_id="paste_gg",
        paste_label="Precipitate GG Paste (Therapeutic IgG Bulk)",
        sup_id="sup_gg",
        sup_label="Supernatant GG (Spent 25% EtOH)",
    )
    runner.mark_product("igg_bulk", paste_gg)

    # Albumin Branch: Supernatant A -> Precipitate IV (40% v/v, pH 5.85, -8 C) -> Precipitate C (40%, pH 4.80, -8 C)
    slurry_iv = runner.add_precipitation(
        sup_a,
        BatchVesselSpec(
            unit_id="rx_precip_iv",
            name="Precipitate IV Vessel (40% EtOH, pH 5.85, -8 C)",
            target_etoh_vol_frac_20c=max(0.25, 0.40 + etoh_offset_bias),
            target_ph_true=5.85 + ph_offset_bias,
            target_temp_c=-8.0,
            dosing_time_min=max(90.0, 1.15 * dosing_time_min),
            ageing_time_min=120.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=480.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_iv",
    )
    paste_iv, sup_iv = runner.add_separation(
        slurry_iv,
        _sep("sep_iv", "Precipitate IV Separation", flow_scale=1.1, area_m2=55.0),
        paste_id="paste_iv",
        paste_label="Precipitate IV (AAT / Transferrin / Alpha-Globulins)",
        sup_id="sup_iv",
        sup_label="Supernatant IV (Purified Albumin)",
    )
    runner.mark_waste_or_side("precipitate_iv", paste_iv)

    slurry_c = runner.add_precipitation(
        sup_iv,
        BatchVesselSpec(
            unit_id="rx_precip_c",
            name="Precipitate C Vessel (40% EtOH, pH 4.80, -8 C)",
            target_etoh_vol_frac_20c=max(0.25, 0.40 + etoh_offset_bias),
            target_ph_true=4.80 + ph_offset_bias,
            target_temp_c=-8.0,
            dosing_time_min=max(45.0, 0.5 * dosing_time_min),
            ageing_time_min=120.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=460.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_c",
    )
    paste_c, sup_c = runner.add_separation(
        slurry_c,
        _sep("sep_c", "Precipitate C (Albumin) Harvest", flow_scale=1.1, area_m2=65.0),
        paste_id="paste_c",
        paste_label="Precipitate C Paste (Therapeutic Albumin Bulk)",
        sup_id="sup_c",
        sup_label="Supernatant C (Spent 40% EtOH)",
    )
    runner.mark_product("albumin_bulk", paste_c)

    # Plant Ethanol Recovery Distillation
    runner.add_ethanol_recovery([sup_gg, sup_c])

    return runner.finalize(
        albumin_product_key="albumin_bulk",
        igg_product_key="igg_bulk",
        fibrinogen_key="precipitate_b",
        aat_key="precipitate_iv",
        paste_a_sep_id="sep_a",
    )


def simulate_cohn_method6(
    plasma_volume_l: float = 5000.0,
    feed_stream: ProcessStream | None = None,
    separator_mode: Literal["centrifuge", "depth_filter_press"] = "centrifuge",
    agitator_power_w_m3: float = 95.0,
    dosing_time_min: float = 120.0,
    use_naive_volumetric_dosing: bool = False,
    ph_offset_bias: float = 0.0,
    etoh_offset_bias: float = 0.0,
    ua_scale: float = 1.0,
    solver_mode: Literal["full_pbe", "fast_pbe", "ml_surrogate"] = "full_pbe",
    solubility_closure: SolubilityResidualClosure | None = None,
    pbe_surrogate: PBEThermalSurrogateProtocol | None = None,
) -> FlowsheetResult:
    """Execute the complete classic Cohn Method 6 (1946) + Oncley Method 9 (1949) flowsheet.

    Stages:
      1. Fraction I (8% v/v, pH 7.20, -3 C) -> Fibrinogen Paste I + Supernatant I
      2. Fraction II+III (25% v/v, pH 6.90, -5 C) -> Paste II+III + Supernatant II+III
      3. Oncley Method 9 IgG line: Paste II+III -> Resuspension -> Fraction III (17%, pH 5.20, -5 C)
         -> Supernatant III -> Fraction II (25%, pH 7.20, -7 C) -> Paste II (IgG Bulk)
      4. Cohn Method 6 Albumin line: Supernatant II+III -> Fraction IV-1 (18% dilution, pH 5.20, -5 C)
         -> Fraction IV-4 (40%, pH 5.80, -5 C) -> Fraction V (40%, pH 4.80, -5 C) -> Paste V (HSA Bulk)
      5. Solvent recovery: Supernatant II + Supernatant V -> 95% v/v Distillation Column
    """
    feed = feed_stream or make_cryo_poor_plasma(volume_l=plasma_volume_l, temperature_c=0.5)
    runner = FlowsheetRunner(
        f"Cohn Method 6 / Oncley 9 [{separator_mode}]",
        feed,
        solubility_closure=solubility_closure,
        pbe_surrogate=pbe_surrogate,
    )

    def _sep(
        uid: str, name: str, flow_scale: float = 1.0, area_m2: float = 40.0
    ) -> CentrifugeSpec | FilterPressSpec:
        scale_v = feed.liquid_volume_l / 5000.0
        if separator_mode == "depth_filter_press":
            return FilterPressSpec(
                unit_id=uid,
                name=name,
                filter_area_m2=max(8.0, area_m2 * scale_v),
                operating_dp_bar=1.6,
                filter_aid_kg_per_kg_solid=0.35,
                paste_moisture_frac=0.58,
            )
        return CentrifugeSpec(
            unit_id=uid,
            name=name,
            rpm=6200.0,
            n_discs=95,
            r_outer_m=0.165,
            r_inner_m=0.065,
            hydraulic_efficiency=0.38,
            feed_flow_l_hr=max(350.0, 2200.0 * flow_scale * scale_v),
            paste_moisture_frac=0.64,
            parallel_units=1,
        )

    # Stage 1: Fraction I (8% v/v, pH 7.20, -3 C)
    slurry_1 = runner.add_precipitation(
        feed,
        BatchVesselSpec(
            unit_id="rx_fr1",
            name="Fraction I Vessel (8% EtOH, pH 7.20, -3 C)",
            target_etoh_vol_frac_20c=max(0.04, 0.08 + etoh_offset_bias),
            target_ph_true=7.20 + ph_offset_bias,
            target_temp_c=-2.8,
            dosing_time_min=max(45.0, 0.5 * dosing_time_min),
            ageing_time_min=60.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=420.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_fr1",
    )
    paste_1, sup_1 = runner.add_separation(
        slurry_1,
        _sep("sep_fr1", "Fraction I Separation", flow_scale=1.1, area_m2=35.0),
        paste_id="paste_fr1",
        paste_label="Fraction I Paste (Fibrinogen)",
        sup_id="sup_fr1",
        sup_label="Supernatant I",
    )
    runner.mark_product("fibrinogen_fr1", paste_1)

    # Stage 2: Fraction II+III (25% v/v, pH 6.90, -5 C)
    slurry_23 = runner.add_precipitation(
        sup_1,
        BatchVesselSpec(
            unit_id="rx_fr23",
            name="Fraction II+III Vessel (25% EtOH, pH 6.90, -5 C)",
            target_etoh_vol_frac_20c=max(0.12, 0.25 + etoh_offset_bias),
            target_ph_true=6.90 + ph_offset_bias,
            target_temp_c=-5.0,
            dosing_time_min=dosing_time_min,
            ageing_time_min=90.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=450.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_fr23",
    )
    paste_23, sup_23 = runner.add_separation(
        slurry_23,
        _sep("sep_fr23", "Fraction II+III Separation", flow_scale=1.0, area_m2=48.0),
        paste_id="paste_fr23",
        paste_label="Fraction II+III Paste",
        sup_id="sup_fr23",
        sup_label="Supernatant II+III",
    )

    # Oncley Method 9 IgG Branch: Resuspension -> Fr III (17%, pH 5.20, -5 C) -> Fr II (25%, pH 7.20, -7 C)
    ext_23 = runner.add_resuspension(
        paste_23,
        ResuspensionSpec(
            unit_id="resusp_fr23",
            name="Fraction II+III Extraction (pH 5.20, low I)",
            wfi_kg_per_kg_paste=7.5,
            target_ph_true=5.20 + ph_offset_bias,
            target_temp_c=1.0,
            nacl_buffer_m=0.004,
            extraction_time_hr=2.0,
        ),
        out_stream_id="extract_fr23",
    )
    slurry_3 = runner.add_precipitation(
        ext_23,
        BatchVesselSpec(
            unit_id="rx_fr3",
            name="Fraction III Vessel (17% EtOH, pH 5.20, -5 C)",
            target_etoh_vol_frac_20c=max(0.08, 0.17 + etoh_offset_bias),
            target_ph_true=5.20 + ph_offset_bias,
            target_temp_c=-5.0,
            dosing_time_min=max(50.0, 0.65 * dosing_time_min),
            ageing_time_min=60.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=420.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_fr3",
    )
    paste_3, sup_3 = runner.add_separation(
        slurry_3,
        _sep("sep_fr3", "Fraction III Clarification", flow_scale=0.8, area_m2=32.0),
        paste_id="paste_fr3",
        paste_label="Fraction III Paste (IgA/IgM/Isoagglutinins)",
        sup_id="sup_fr3",
        sup_label="Supernatant III (IgG)",
    )
    runner.mark_waste_or_side("fraction_iii", paste_3)

    slurry_2 = runner.add_precipitation(
        sup_3,
        BatchVesselSpec(
            unit_id="rx_fr2",
            name="Fraction II Vessel (25% EtOH, pH 7.20, -7 C)",
            target_etoh_vol_frac_20c=max(0.15, 0.25 + etoh_offset_bias),
            target_ph_true=7.20 + ph_offset_bias,
            target_temp_c=-7.0,
            dosing_time_min=max(60.0, 0.70 * dosing_time_min),
            ageing_time_min=90.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=440.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_fr2",
    )
    paste_2, sup_2 = runner.add_separation(
        slurry_2,
        _sep("sep_fr2", "Fraction II (IgG) Harvest", flow_scale=0.8, area_m2=28.0),
        paste_id="paste_fr2",
        paste_label="Fraction II Paste (Therapeutic IgG Bulk)",
        sup_id="sup_fr2",
        sup_label="Supernatant II (Spent 25% EtOH)",
    )
    runner.mark_product("igg_bulk", paste_2)

    # Cohn Method 6 Albumin Line: Dilute Sup II+III from 25% -> 18% (Fr IV-1, pH 5.20) -> Fr IV-4 (40%, pH 5.80) -> Fr V (40%, pH 4.80)
    # Note: Diluting 25% EtOH down to 18% requires cold WFI addition (classic Cohn Method 6 high volume penalty!)
    w_18 = tp.vol_frac_to_mass_frac(0.18, 20.0)
    m_wfi_dil = max(0.0, (sup_23.ethanol_kg / w_18) - sup_23.solvent_mass_kg)
    wfi_dil_stream = ProcessStream(
        stream_id="fr41_dilution_wfi",
        label="Cold WFI Dilution (25% -> 18% EtOH for Fr IV-1)",
        water_kg=m_wfi_dil,
        temperature_c=0.5,
        ph_true=5.2,
    )
    runner.reagent_streams[wfi_dil_stream.stream_id] = wfi_dil_stream
    dil_sup_23, q_dil_cool_kj = mix_streams_isothermal_or_adiabatic(
        [sup_23, wfi_dil_stream],
        stream_id="sup_23_diluted_18",
        label="Diluted Supernatant II+III (18% EtOH)",
        target_temp_c=-4.0,
    )
    runner._aux_cooling_mj += q_dil_cool_kj / 1000.0
    runner.streams[dil_sup_23.stream_id] = dil_sup_23
    runner._stream_producer[dil_sup_23.stream_id] = runner._stream_producer[sup_23.stream_id]

    slurry_41 = runner.add_precipitation(
        dil_sup_23,
        BatchVesselSpec(
            unit_id="rx_fr41",
            name="Fraction IV-1 Vessel (18% EtOH, pH 5.20, -5 C)",
            target_etoh_vol_frac_20c=max(0.14, 0.18 + etoh_offset_bias),
            target_ph_true=5.20 + ph_offset_bias,
            target_temp_c=-5.0,
            dosing_time_min=max(45.0, 0.5 * dosing_time_min),
            ageing_time_min=90.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=420.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_fr41",
    )
    paste_41, sup_41 = runner.add_separation(
        slurry_41,
        _sep("sep_fr41", "Fraction IV-1 Separation", flow_scale=1.2, area_m2=55.0),
        paste_id="paste_fr41",
        paste_label="Fraction IV-1 Paste (AAT-Rich)",
        sup_id="sup_fr41",
        sup_label="Supernatant IV-1",
    )
    runner.mark_waste_or_side("fraction_iv1", paste_41)

    slurry_44 = runner.add_precipitation(
        sup_41,
        BatchVesselSpec(
            unit_id="rx_fr44",
            name="Fraction IV-4 Vessel (40% EtOH, pH 5.80, -5 C)",
            target_etoh_vol_frac_20c=max(0.25, 0.40 + etoh_offset_bias),
            target_ph_true=5.80 + ph_offset_bias,
            target_temp_c=-5.0,
            dosing_time_min=max(100.0, 1.25 * dosing_time_min),
            ageing_time_min=120.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=480.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_fr44",
    )
    paste_44, sup_44 = runner.add_separation(
        slurry_44,
        _sep("sep_fr44", "Fraction IV-4 Separation", flow_scale=1.3, area_m2=65.0),
        paste_id="paste_fr44",
        paste_label="Fraction IV-4 Paste (Transferrin / Alpha-Globulins)",
        sup_id="sup_fr44",
        sup_label="Supernatant IV-4 (Purified Albumin)",
    )
    runner.mark_waste_or_side("fraction_iv4", paste_44)

    slurry_5 = runner.add_precipitation(
        sup_44,
        BatchVesselSpec(
            unit_id="rx_fr5",
            name="Fraction V Vessel (40% EtOH, pH 4.80, -5 C)",
            target_etoh_vol_frac_20c=max(0.25, 0.40 + etoh_offset_bias),
            target_ph_true=4.80 + ph_offset_bias,
            target_temp_c=-5.0,
            dosing_time_min=max(45.0, 0.5 * dosing_time_min),
            ageing_time_min=120.0,
            agitator_power_w_m3=agitator_power_w_m3,
            ua_w_per_k_per_m3=460.0 * ua_scale,
            use_naive_volumetric_dosing=use_naive_volumetric_dosing,
            solver_mode=solver_mode,
        ),
        out_stream_id="slurry_fr5",
    )
    paste_5, sup_5 = runner.add_separation(
        slurry_5,
        _sep("sep_fr5", "Fraction V (Albumin) Harvest", flow_scale=1.3, area_m2=75.0),
        paste_id="paste_fr5",
        paste_label="Fraction V Paste (Therapeutic Albumin Bulk)",
        sup_id="sup_fr5",
        sup_label="Supernatant V (Spent 40% EtOH)",
    )
    runner.mark_product("albumin_bulk", paste_5)

    runner.add_ethanol_recovery([sup_2, sup_5])

    return runner.finalize(
        albumin_product_key="albumin_bulk",
        igg_product_key="igg_bulk",
        fibrinogen_key="fibrinogen_fr1",
        aat_key="fraction_iv1",
        paste_a_sep_id="sep_fr23",
    )
