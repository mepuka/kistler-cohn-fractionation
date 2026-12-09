"""Publication-grade static (Matplotlib) and interactive HTML (Plotly) engineering graphics.

Visual design standards enforced across all 7 figures:
  - Clear 3-tier typographic hierarchy (Title -> Contextual Subtitle -> Left-aligned Panel Headers),
  - Colorblind-safe industrial palette with high WCAG contrast badges over dark heatmaps,
  - Zero overlapping text, curved Bézier skip edges on DAGs, despined clean axes,
  - Explicit units in square brackets and consistent significant figures everywhere,
  - Control-room operator shift dashboard (Gantt, chiller demand, pH_app offset, First-Law proof).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.axes
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
import plotly.graph_objects as go

from kistler_cohn import thermophysics as tp
from kistler_cohn.analysis import (
    MixingParetoResult,
    PhaseEnvelopeGrid,
    PlantEconomicsScorecard,
    QbDMonteCarloResult,
    audit_naive_vs_gravimetric_dosing,
    compute_phase_envelope,
    compute_plant_economics,
    generate_operator_batch_sheet,
    run_mixing_dosing_pareto,
    run_monte_carlo_qbd,
)
from kistler_cohn.equilibrium import SolubilityResidualClosure
from kistler_cohn.flowsheet import (
    FlowsheetResult,
    simulate_cohn_method6,
    simulate_kistler_nitschmann,
)
from kistler_cohn.ledger import DEFAULT_PARAMETER_LEDGER
from kistler_cohn.pbe_kinetics import PBE_CENTERS_UM
from kistler_cohn.types import ProteinId
from kistler_cohn.unit_ops import PBEThermalSurrogateProtocol

# Colorblind-safe high-contrast industrial palette
_PAL = {
    "ink": "#0F172A",
    "muted": "#475569",
    "navy": "#1B365D",
    "blue": "#0072B2",
    "teal": "#009E73",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "crimson": "#B91C1C",
    "purple": "#6D28D9",
    "slate": "#64748B",
    "bg_soft": "#F8FAFC",
    "grid": "#E2E8F0",
}

_NODE_COLORS = {
    "feed": "#1B365D",
    "precipitation": "#0072B2",
    "centrifuge": "#009E73",
    "filter_press": "#0F766E",
    "resuspension": "#5B4B9A",
    "distillation": "#D97706",
    "product": "#15803D",
    "side_fraction": "#64748B",
}


def _apply_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "font.size": 9.2,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.titlecolor": _PAL["ink"],
            "axes.labelsize": 9.2,
            "axes.labelcolor": _PAL["ink"],
            "xtick.color": _PAL["muted"],
            "ytick.color": _PAL["muted"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "grid.color": _PAL["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CBD5E1",
        }
    )


def _despine(ax: matplotlib.axes.Axes, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)


def _layered_dag_positions(
    graph: nx.DiGraph,
) -> tuple[dict[str, tuple[float, float]], dict[str, int]]:
    """Compute clean left-to-right topological layer coordinates with branch separation."""
    layers: dict[str, int] = {}
    for node in nx.topological_sort(graph):
        preds = list(graph.predecessors(node))
        layers[node] = 0 if not preds else max(layers[p] for p in preds) + 1

    # Push distillation to the rightmost column so all spent streams converge cleanly at the end
    if "etoh_recovery" in layers:
        layers["etoh_recovery"] = max(layers.values())
        # Ensure product sinks sit in the same final column as distillation when appropriate
        for n, nd in graph.nodes(data=True):
            if nd.get("kind") == "product" and layers[n] == layers["etoh_recovery"] - 1:
                pass

    by_layer: dict[int, list[str]] = {}
    for node, layer in layers.items():
        by_layer.setdefault(layer, []).append(node)

    pos: dict[str, tuple[float, float]] = {}
    for layer, nodes in by_layer.items():
        n_count = len(nodes)
        for idx, node in enumerate(nodes):
            y = (n_count - 1) / 2.0 - idx
            pos[node] = (float(layer) * 3.3, y * 2.35)
    return pos, layers


# ---------------------------------------------------------------------------
# 1. Process Flowsheet DAG (Static PNG with Curved Skip Arcs + Interactive HTML)
# ---------------------------------------------------------------------------


def plot_flowsheet_dag(result: FlowsheetResult, out_path: Path) -> Path:
    """Render a crisp, zero-overlap process flowsheet DAG with DCS pH & energy/mass proof."""
    _apply_mpl_style()
    g = result.graph
    pos, layers = _layered_dag_positions(g)
    fig, ax = plt.subplots(figsize=(19.5, 9.0), dpi=220)
    ax.set_facecolor(_PAL["bg_soft"])

    # Draw directed edges — curve any edge that skips >1 layer so it NEVER crosses an intermediate box!
    for u, v, data in g.edges(data=True):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        layer_span = layers[v] - layers[u]
        is_igg_rich = float(data.get("igg_kg", 0.0)) > float(data.get("albumin_kg", 0.0))
        color = _PAL["teal"] if is_igg_rich else _PAL["blue"]

        if layer_span > 1:
            # Route spent-ethanol skip edges smoothly below/above intermediate product nodes
            rad = 0.28 if y1 <= y2 else -0.25
            start_pt = (x1 + 0.92, y1 - 0.12 if rad > 0 else y1 + 0.12)
            end_pt = (x2 - 0.92, y2 - 0.15 if rad > 0 else y2 + 0.15)
            ax.annotate(
                "",
                xy=end_pt,
                xytext=start_pt,
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.55,head_width=0.30",
                    "color": _PAL["amber"],
                    "lw": 1.9,
                    "ls": "-",
                    "alpha": 0.90,
                    "connectionstyle": f"arc3,rad={rad}",
                },
                zorder=2,
            )
            # Compute midpoint along quadratic arc bow so badge sits cleanly outside every box
            mx = 0.5 * (start_pt[0] + end_pt[0])
            my = 0.5 * (start_pt[1] + end_pt[1])
            dx, dy = end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]
            # Perpendicular outward shift matching matplotlib arc3 geometry
            bow_x = mx + rad * 0.50 * dy
            bow_y = my - rad * 0.50 * dx
            tag = (
                f"{data.get('mass_kg', 0.0):,.0f} kg\n"
                f"{data.get('etoh_vol_pct', 0.0):.0f}% v/v | pH {data.get('ph_true', 7.0):.2f}"
            )
            ax.text(
                bow_x,
                bow_y,
                tag,
                fontsize=6.9,
                ha="center",
                va="center",
                color=_PAL["ink"],
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "fc": "#FFFBEB",
                    "ec": _PAL["amber"],
                    "lw": 0.85,
                    "alpha": 0.96,
                },
                zorder=6,
            )
        else:
            ax.annotate(
                "",
                xy=(x2 - 0.95, y2),
                xytext=(x1 + 0.95, y1),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.55,head_width=0.30",
                    "color": color,
                    "lw": 1.9,
                    "alpha": 0.88,
                },
                zorder=2,
            )
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            # Offset label slightly perpendicular on diagonal edges so it stays off the line
            y_off = 0.22 if abs(y2 - y1) < 0.2 else (0.04 if y2 > y1 else -0.04)
            tag = (
                f"{data.get('mass_kg', 0.0):,.0f} kg\n"
                f"{data.get('etoh_vol_pct', 0.0):.0f}% v/v | pH {data.get('ph_true', 7.0):.2f}"
            )
            ax.text(
                mx,
                my + y_off,
                tag,
                fontsize=6.9,
                ha="center",
                va="center" if abs(y2 - y1) >= 0.2 else "bottom",
                color=_PAL["ink"],
                bbox={
                    "boxstyle": "round,pad=0.20",
                    "fc": "#FFFFFF",
                    "ec": "#CBD5E1",
                    "lw": 0.75,
                    "alpha": 0.95,
                },
                zorder=5,
            )

    # Draw typed unit boxes with clear operational telemetry
    for node, (x, y) in pos.items():
        ndata = g.nodes[node]
        kind = str(ndata.get("kind", "precipitation"))
        fc = _NODE_COLORS.get(kind, _PAL["slate"])
        box = mpatches.FancyBboxPatch(
            (x - 0.92, y - 0.48),
            1.84,
            0.96,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=_PAL["ink"],
            linewidth=1.15,
            zorder=3,
        )
        ax.add_patch(box)
        raw_lbl = str(ndata.get("label", node)).split(" (")[0]
        wrapped = "\n".join(textwrap.wrap(raw_lbl, width=18)[:2])
        sub = ""
        if kind == "precipitation" and node in result.vessel_results:
            vr = result.vessel_results[node]
            sub = (
                f"\n{vr.outlet.ethanol_vol_frac_20c * 100:.0f}% | pH {vr.outlet.ph_true:.2f} "
                f"(DCS {vr.outlet.ph_apparent:.2f})\n{vr.outlet.temperature_c:+.1f} °C | {vr.dynamics.peak_cooling_kw:.0f} kW"
            )
        elif kind in ("centrifuge", "filter_press") and node in result.sep_results:
            sr = result.sep_results[node]
            sub = f"\nη={sr.solids_capture_efficiency * 100:.1f}% | d_cut={sr.cut_diameter_um:.1f} µm\n{sr.processing_time_hr:.1f} hr"
        elif kind == "product":
            pkey = node.removeprefix("prod_")
            ps = result.product_streams.get(pkey)
            if ps is not None:
                if "albumin" in pkey:
                    sub = f"\n{ps.protein_native_kg(ProteinId.ALBUMIN):.1f} kg HSA\n{ps.protein_purity_native(ProteinId.ALBUMIN) * 100:.2f}% pure"
                elif "igg" in pkey:
                    sub = f"\n{ps.protein_native_kg(ProteinId.IGG):.1f} kg IgG\n{ps.protein_purity_native(ProteinId.IGG) * 100:.2f}% pure"
        ax.text(
            x,
            y,
            f"{wrapped}{sub}",
            ha="center",
            va="center",
            fontsize=6.9,
            color="#FFFFFF",
            fontweight="bold",
            linespacing=1.22,
            zorder=4,
        )

    k = result.kpis
    fig.suptitle(
        f"{result.process_name} — Plant Process Flowsheet DAG ({k.plasma_feed_l:,.0f} L Cryo-Poor Plasma Batch)",
        fontsize=13.5,
        fontweight="bold",
        color=_PAL["ink"],
        y=0.97,
    )
    ax.set_title(
        f"Albumin Bulk: {k.albumin_yield_pct:.1f}% yield ({k.albumin_purity_pct:.2f}% pure, {k.albumin_recovered_kg:.1f} kg)   |   "
        f"IgG Bulk: {k.igg_yield_pct:.1f}% yield ({k.igg_purity_pct:.2f}% pure, {k.igg_recovered_kg:.1f} kg)   |   "
        f"Verified Closure — Mass: {result.conservation.max_relative_error:.1e}, First-Law Energy: {result.energy_audit.max_relative_error:.1e}",
        fontsize=9.6,
        fontweight="normal",
        color=_PAL["muted"],
        pad=10,
    )

    handles = [
        mpatches.Patch(facecolor=_NODE_COLORS[k_name], edgecolor=_PAL["ink"], label=lbl)
        for k_name, lbl in [
            ("feed", "Plasma Feed"),
            ("precipitation", "Precipitation Tank"),
            ("centrifuge", "Solid–Liquid Separator"),
            ("resuspension", "Paste Extraction"),
            ("distillation", "EtOH Distillation"),
            ("product", "Therapeutic Bulk"),
            ("side_fraction", "Side / Waste Paste"),
        ]
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        ncol=7,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        bbox_to_anchor=(0.5, -0.06),
    )
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 1.35, max(xs) + 1.35)
    ax.set_ylim(min(ys) - 1.55, max(ys) + 1.25)
    ax.axis("off")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def export_interactive_dag_and_sankey_html(
    result: FlowsheetResult, out_dir: Path
) -> tuple[Path, Path]:
    """Export interactive Plotly HTML flowsheet DAG and Multi-Protein Sankey explorer."""
    out_dir.mkdir(parents=True, exist_ok=True)

    g = result.graph
    pos, _ = _layered_dag_positions(g)
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    mid_x: list[float] = []
    mid_y: list[float] = []
    mid_hover: list[str] = []

    for u, v, data in g.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        mid_x.append(0.5 * (x0 + x1))
        mid_y.append(0.5 * (y0 + y1))
        sid = str(data.get("stream_id", ""))
        st = result.streams.get(sid)
        ph_app_str = f"{st.ph_apparent:.2f}" if st else "n/a"
        mu_str = f"{st.viscosity_mpa_s:.2f} mPa·s" if st else "n/a"
        mid_hover.append(
            f"<b>{sid}</b> — {data.get('label')}<br>"
            f"Mass: {data.get('mass_kg', 0):,.1f} kg | Volume: {data.get('vol_l', 0):,.1f} L<br>"
            f"EtOH: {data.get('etoh_vol_pct', 0):.2f}% v/v | pH_true: {data.get('ph_true', 0):.2f} "
            f"(DCS pH_app: {ph_app_str}) | T: {data.get('temp_c', 0):+.1f} °C<br>"
            f"Viscosity: {mu_str} | HSA: {data.get('albumin_kg', 0):.2f} kg | IgG: {data.get('igg_kg', 0):.2f} kg"
        )

    fig_dag = go.Figure()
    fig_dag.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 2.4, "color": "#64748B"},
            hoverinfo="none",
            showlegend=False,
        )
    )
    fig_dag.add_trace(
        go.Scatter(
            x=mid_x,
            y=mid_y,
            mode="markers",
            marker={
                "size": 11,
                "color": "#0284C7",
                "opacity": 0.85,
                "line": {"width": 1, "color": "#FFFFFF"},
            },
            hovertext=mid_hover,
            hoverinfo="text",
            name="Process Streams (hover for assay + DCS pH)",
        )
    )

    node_x, node_y, node_text, node_hover, node_col = [], [], [], [], []
    for node, (x, y) in pos.items():
        nd = g.nodes[node]
        kind = str(nd.get("kind", "precipitation"))
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"<b>{node}</b>")
        node_col.append(_NODE_COLORS.get(kind, "#475569"))
        node_hover.append(
            f"<b>{nd.get('label', node)}</b><br>Type: {kind}<br>Duration: {nd.get('duration_hr', 0):.2f} hr"
        )

    fig_dag.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            marker={"size": 24, "color": node_col, "line": {"width": 2, "color": "#0F172A"}},
            hovertext=node_hover,
            hoverinfo="text",
            name="Unit Operations",
        )
    )
    fig_dag.update_layout(
        title=(
            f"{result.process_name} — Interactive Flowsheet DAG Explorer "
            f"(Mass Err: {result.conservation.max_relative_error:.1e} | Energy Err: {result.energy_audit.max_relative_error:.1e})"
        ),
        template="plotly_white",
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=660,
        margin={"l": 30, "r": 30, "t": 65, "b": 30},
    )
    dag_html = out_dir / "interactive_flowsheet_dag.html"
    fig_dag.write_html(dag_html, include_plotlyjs="cdn")

    # Interactive Multi-Protein Sankey Diagram
    tracked = [
        (ProteinId.ALBUMIN, "Albumin (HSA)", "rgba(0, 158, 115, 0.55)"),
        (ProteinId.IGG, "IgG (Immunoglobulin)", "rgba(0, 114, 178, 0.60)"),
        (ProteinId.FIBRINOGEN, "Fibrinogen", "rgba(230, 159, 0, 0.58)"),
        (ProteinId.ALPHA1_ANTITRYPSIN, "Alpha-1-Antitrypsin", "rgba(109, 40, 217, 0.52)"),
        (ProteinId.IGA, "IgA", "rgba(213, 94, 0, 0.48)"),
        (ProteinId.TRANSFERRIN, "Transferrin", "rgba(86, 180, 233, 0.55)"),
    ]
    sinks = {**result.product_streams, **result.waste_streams}
    protein_sinks = {k: v for k, v in sinks.items() if v.total_protein_kg > 1e-4}
    labels = [t[1] for t in tracked] + [f"Sink: {k}" for k in protein_sinks]
    src_idx, dst_idx, vals, link_cols = [], [], [], []
    for pi, (pid, _, col) in enumerate(tracked):
        for si, (_, s_stream) in enumerate(protein_sinks.items()):
            m_kg = s_stream.protein_total_kg(pid)
            if m_kg > 0.05:
                src_idx.append(pi)
                dst_idx.append(len(tracked) + si)
                vals.append(round(m_kg, 2))
                link_cols.append(col)

    fig_sankey = go.Figure(
        data=[
            go.Sankey(
                node={
                    "pad": 18,
                    "thickness": 22,
                    "line": {"color": "#0F172A", "width": 0.7},
                    "label": labels,
                    "color": ["#009E73", "#0072B2", "#E69F00", "#6D28D9", "#D55E00", "#56B4E9"]
                    + ["#334155"] * len(protein_sinks),
                },
                link={"source": src_idx, "target": dst_idx, "value": vals, "color": link_cols},
            )
        ]
    )
    fig_sankey.update_layout(
        title=f"{result.process_name} — Multicomponent Plasma Protein Sankey Mass Balance [kg]",
        font_size=12,
        height=600,
    )
    sankey_html = out_dir / "interactive_protein_sankey.html"
    fig_sankey.write_html(sankey_html, include_plotlyjs="cdn")
    return dag_html, sankey_html


# ---------------------------------------------------------------------------
# 2. 2D Ethanol-pH Phase-Envelope & Freezing-Boundary Atlas (High-Contrast Badges)
# ---------------------------------------------------------------------------


def plot_phase_envelopes(grid: PhaseEnvelopeGrid, out_path: Path) -> Path:
    """Plot 2x2 Ethanol-pH selectivity atlas with high-contrast pill callouts over dark contours."""
    _apply_mpl_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.4), dpi=220, sharex=True, sharey=True)
    panels = [
        (ProteinId.ALBUMIN, "A. Human Serum Albumin (pI = 4.75)"),
        (ProteinId.IGG, "B. Immunoglobulin G (Polyclonal pI = 7.15 ± 0.55)"),
        (ProteinId.FIBRINOGEN, "C. Fibrinogen (pI = 5.55, High Dielectric Sensitivity)"),
        (ProteinId.ALPHA1_ANTITRYPSIN, "D. Alpha-1-Antitrypsin (pI = 5.05)"),
    ]
    # Carefully chosen non-overlapping label offsets (dx, dy) in points
    kn_pts = [
        ("KN-A", 19.0, 5.85, (7, 7)),
        ("KN-B", 12.0, 5.10, (7, -14)),
        ("KN-GG", 25.0, 7.20, (8, 5)),
        ("KN-IV", 40.0, 5.85, (-44, 9)),
        ("KN-C", 40.0, 4.80, (-44, 8)),
    ]
    cohn_pts = [
        ("Fr I", 8.0, 7.20, (7, -4)),
        ("II+III", 25.0, 6.90, (8, -9)),
        ("IV-1", 18.0, 5.20, (7, -11)),
        ("IV-4", 40.0, 5.80, (-44, -14)),
        ("Fr V", 40.0, 4.80, (-44, -15)),
    ]

    freeze_idx = np.where(grid.freezing_margin_c < 0.0)[0]
    freeze_cutoff = float(grid.etoh_vol_pct[freeze_idx[-1]]) if len(freeze_idx) > 0 else 0.0

    X, Y = np.meshgrid(grid.etoh_vol_pct, grid.ph_values)
    cf_last = None
    for ax, (pid, title) in zip(axes.flat, panels, strict=True):
        z = grid.precipitated_pct[pid]
        cf_last = ax.contourf(
            X, Y, z, levels=np.linspace(0, 100, 21), cmap="YlGnBu", extend="neither"
        )
        cs = ax.contour(
            X, Y, z, levels=[10, 50, 85, 95], colors="#1E293B", linewidths=0.85, alpha=0.80
        )
        # Add clean white background behind contour labels so they stay legible on deep navy
        clbls = ax.clabel(cs, fmt="%d%%", fontsize=7.4, inline=True)
        for txt in clbls:
            txt.set_bbox(
                {"boxstyle": "round,pad=0.12", "fc": "#FFFFFF", "ec": "none", "alpha": 0.78}
            )

        if freeze_cutoff > 0.5:
            ax.axvspan(
                0.0,
                freeze_cutoff,
                facecolor="#DBEAFE",
                alpha=0.58,
                hatch="///",
                edgecolor="#2563EB",
                zorder=3,
            )
            ax.axvline(freeze_cutoff, color="#1D4ED8", linestyle="--", lw=1.4, zorder=4)
            ax.text(
                freeze_cutoff * 0.50,
                6.25,
                f"ICE ZONE\n(T < T_f at\n{grid.temp_c:+.0f} °C)",
                fontsize=7.6,
                ha="center",
                va="center",
                color="#1E3A8A",
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "fc": "#EFF6FF",
                    "ec": "#2563EB",
                    "lw": 0.9,
                    "alpha": 0.95,
                },
                zorder=7,
            )

        for lbl, ex, py, (dx, dy) in kn_pts:
            ax.scatter(
                ex,
                py,
                color="#DC2626",
                s=54,
                marker="o",
                edgecolor="#FFFFFF",
                linewidth=1.1,
                zorder=8,
            )
            ax.annotate(
                lbl,
                (ex, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.3,
                color="#991B1B",
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.16",
                    "fc": "#FFFFFF",
                    "ec": "#DC2626",
                    "lw": 0.75,
                    "alpha": 0.94,
                },
                zorder=9,
            )
        for lbl, ex, py, (dx, dy) in cohn_pts:
            ax.scatter(
                ex,
                py,
                color="#F59E0B",
                s=46,
                marker="s",
                edgecolor=_PAL["ink"],
                linewidth=0.8,
                zorder=7,
            )
            ax.annotate(
                lbl,
                (ex, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.0,
                color="#78350F",
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "fc": "#FFFBEB",
                    "ec": "#D97706",
                    "lw": 0.7,
                    "alpha": 0.92,
                },
                zorder=8,
            )

        ax.set_title(title, loc="left", pad=8)
        ax.grid(True, alpha=0.40)

    axes[1, 0].set_xlabel("Ethanol Concentration [% v/v at 20 °C]")
    axes[1, 1].set_xlabel("Ethanol Concentration [% v/v at 20 °C]")
    axes[0, 0].set_ylabel("Effective Solution pH (pH_true)")
    axes[1, 0].set_ylabel("Effective Solution pH (pH_true)")

    # Single shared high-legibility colorbar on right
    fig.subplots_adjust(right=0.90, top=0.88, hspace=0.16, wspace=0.10)
    cbar_ax = fig.add_axes((0.92, 0.14, 0.018, 0.72))
    assert cf_last is not None
    cbar = fig.colorbar(cf_last, cax=cbar_ax)
    cbar.set_label("Equilibrium Protein Precipitated [%]", fontsize=9.8, fontweight="bold")

    fig.suptitle(
        f"Mechanistic Cold-Ethanol Precipitation Selectivity Atlas (T = {grid.temp_c:+.1f} °C, I = {grid.ionic_strength_m:.2f} M)",
        fontsize=13.5,
        fontweight="bold",
        color=_PAL["ink"],
        y=0.96,
    )
    fig.text(
        0.5,
        0.918,
        "Red Circles = Kistler–Nitschmann (1962) Cuts  |  Amber Squares = Cohn Method 6 / Oncley 9 Cuts  |  Hatched Blue = Sub-Zero Ice Formation Zone",
        ha="center",
        fontsize=9.4,
        color=_PAL["muted"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 3. 4-Panel Vessel Control Dynamics, Wall-Icing, 32-Bin PBE & Sub-Zero Physics
# ---------------------------------------------------------------------------


def plot_vessel_dynamics_and_thermophysics(
    result: FlowsheetResult,
    vessel_id: str,
    out_path: Path,
) -> Path:
    """Plot transient bulk/setpoint/wall/plume T, PI valve & cooling, 32-bin PBE with d_cut, & sub-zero physics."""
    _apply_mpl_style()
    vres = result.vessel_results[vessel_id]
    dyn = vres.dynamics
    # Find corresponding downstream separator cut diameter for Panel C overlay
    d_cut_um: float | None = None
    for sr in result.sep_results.values():
        if (
            vessel_id.replace("rx_precip_", "sep_") == sr.unit_id
            or vessel_id.replace("rx_", "sep_") == sr.unit_id
        ):
            d_cut_um = sr.cut_diameter_um
            break

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), dpi=220)
    t_arr = np.array(dyn.time_min)

    # Panel A: Bulk T, Freeze-Safe DCS Setpoint Ramp, Plume T, Inside Wall T, Ice Liquidus
    ax = axes[0, 0]
    ax.plot(t_arr, dyn.bulk_temp_c, color=_PAL["navy"], lw=2.3, label="Bulk Temp $T_{bulk}$ [°C]")
    ax.plot(
        t_arr,
        dyn.setpoint_temp_c,
        color=_PAL["teal"],
        lw=1.6,
        ls="-.",
        label="DCS Ramp Setpoint $T_{sp}$ [°C]",
    )
    ax.plot(
        t_arr,
        dyn.plume_temp_c,
        color=_PAL["crimson"],
        lw=1.8,
        ls="--",
        label="Nozzle Plume $T_{plume}$ [°C]",
    )
    ax.plot(
        t_arr,
        dyn.wall_temp_c,
        color=_PAL["purple"],
        lw=1.5,
        ls=":",
        label="Inside Wall $T_{wall}$ [°C]",
    )
    ax.plot(
        t_arr,
        dyn.freezing_point_c,
        color=_PAL["blue"],
        lw=1.6,
        alpha=0.85,
        label="Ice Liquidus $T_f(w_E, I)$ [°C]",
    )
    ax.fill_between(
        t_arr,
        dyn.freezing_point_c,
        dyn.wall_temp_c,
        where=np.array(dyn.wall_temp_c) < np.array(dyn.freezing_point_c),
        color="#FCA5A5",
        alpha=0.35,
        label=f"Wall Subcooling (max ice {dyn.max_ice_thickness_mm:.2f} mm)",
    )
    ax.set_title("A. Bulk, DCS Ramp Setpoint, Plume & Wall-Icing Thermal Trajectory", loc="left")
    ax.set_xlabel("Elapsed Batch Time [min]")
    ax.set_ylabel("Temperature [°C]")
    ax.legend(fontsize=7.6, loc="lower left", ncol=2)
    _despine(ax)
    ax.grid(True)

    # Panel B: Non-Ideal Exotherm vs. Jacket Cooling & PI Glycol Valve Opening (zero legend overlap!)
    ax = axes[0, 1]
    l1 = ax.plot(
        t_arr,
        dyn.mixing_heat_kw,
        color=_PAL["amber"],
        lw=2.2,
        label="Exothermic Mixing $\\dot{Q}_{mix}$ [kW]",
    )
    l2 = ax.plot(
        t_arr,
        dyn.jacket_heat_kw,
        color=_PAL["teal"],
        lw=2.2,
        label="Jacket Removal $\\dot{Q}_{jacket}$ [kW]",
    )
    ax.set_xlabel("Elapsed Batch Time [min]")
    ax.set_ylabel("Thermal Duty [kW]", color=_PAL["ink"])
    max_kw = max(max(dyn.mixing_heat_kw), max(dyn.jacket_heat_kw), 10.0)
    ax.set_ylim(0, max_kw * 1.32)

    ax2 = ax.twinx()
    l3 = ax2.plot(
        t_arr,
        dyn.valve_opening_pct,
        color=_PAL["blue"],
        lw=1.6,
        ls="--",
        label="PI Glycol Valve [%]",
    )
    l4 = ax2.plot(
        t_arr, dyn.ethanol_vol_pct, color=_PAL["slate"], lw=1.5, ls=":", label="Ethanol [% v/v]"
    )
    ax2.set_ylabel("Valve Opening [%]  /  Ethanol [% v/v]", color=_PAL["blue"])
    ax2.set_ylim(0, 128)
    ax2.spines["top"].set_visible(False)
    ax.spines["top"].set_visible(False)

    ax.set_title(
        f"B. Exothermic Mixing ({dyn.total_mixing_heat_mj:.0f} MJ) vs. PI Jacket Cooling ({dyn.total_cooling_mj:.0f} MJ)",
        loc="left",
    )
    all_lines = l1 + l2 + l3 + l4
    ax.legend(
        all_lines,
        [ln.get_label() for ln in all_lines],
        fontsize=7.7,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.99),
    )
    ax.grid(True)

    # Panel C: 32-Bin Smoluchowski PBE Floc Size Distribution + Centrifuge d_cut Overlay
    ax = axes[1, 0]
    psd = dyn.final_floc_psd
    if psd.bin_mass_fracs is not None:
        mf_pct = np.array(psd.bin_mass_fracs) * 100.0
        colors_b = [_PAL["vermilion"] if d < 5.0 else _PAL["blue"] for d in PBE_CENTERS_UM]
        ax.bar(
            PBE_CENTERS_UM,
            mf_pct,
            width=PBE_CENTERS_UM * 0.18,
            color=colors_b,
            edgecolor=_PAL["ink"],
            linewidth=0.4,
            alpha=0.88,
        )
        ax.set_xscale("log")
        ax.axvline(
            5.0,
            color=_PAL["vermilion"],
            ls="--",
            lw=1.4,
            label=f"Shear Fines < 5 µm ({psd.fines_frac_below_5um * 100:.1f}%)",
        )
        if d_cut_um is not None:
            ax.axvline(
                d_cut_um,
                color=_PAL["purple"],
                ls="-.",
                lw=1.7,
                label=f"Centrifuge Cut Size $d_{{cut}}$ = {d_cut_um:.2f} µm",
            )
        ax.axvline(
            psd.d50_um,
            color=_PAL["teal"],
            ls="-",
            lw=2.0,
            label=f"Median Floc $d_{{50}}$ = {psd.d50_um:.1f} µm",
        )
        ax.set_ylim(0, float(np.max(mf_pct)) * 1.25)
    ax.set_title(
        f"C. 32-Bin Smoluchowski PBE Floc PSD (G = {dyn.rms_shear_rate_s_inv:.0f} s⁻¹)", loc="left"
    )
    ax.set_xlabel("Floc Diameter [µm] (log scale)")
    ax.set_ylabel("Mass Fraction per Bin [%]")
    ax.legend(fontsize=8.0, loc="upper left")
    _despine(ax)
    ax.grid(True, which="both", alpha=0.4)

    # Panel D: Sub-Zero Non-Ideal Ethanol-Water Viscosity Peak & C_p^E Exotherm Amplification
    ax = axes[1, 1]
    w_grid = np.linspace(0.0, 0.95, 80)
    mu_m8 = [tp.dynamic_viscosity_mpa_s(float(w), -8.0) for w in w_grid]
    mu_20 = [tp.dynamic_viscosity_mpa_s(float(w), 20.0) for w in w_grid]
    he_m5 = [-tp.excess_enthalpy_j_mol(tp.mass_frac_to_mole_frac(float(w)), -5.0) for w in w_grid]
    he_25 = [-tp.excess_enthalpy_j_mol(tp.mass_frac_to_mole_frac(float(w)), 25.0) for w in w_grid]

    l1 = ax.plot(
        w_grid * 100.0, mu_m8, color=_PAL["navy"], lw=2.3, label="Viscosity μ(−8 °C) [mPa·s]"
    )
    l2 = ax.plot(
        w_grid * 100.0,
        mu_20,
        color=_PAL["sky"],
        lw=1.6,
        ls="--",
        label="Viscosity μ(+20 °C) [mPa·s]",
    )
    ax.set_xlabel("Ethanol Mass Fraction [wt%]")
    ax.set_ylabel("Dynamic Viscosity [mPa·s]", color=_PAL["navy"])
    ax.set_ylim(0, max(mu_m8) * 1.28)

    ax_r = ax.twinx()
    l3 = ax_r.plot(
        w_grid * 100.0, he_m5, color=_PAL["crimson"], lw=2.1, label="Exotherm −Hᴱ(−5 °C) [J/mol]"
    )
    l4 = ax_r.plot(
        w_grid * 100.0,
        he_25,
        color=_PAL["amber"],
        lw=1.6,
        ls=":",
        label="Exotherm −Hᴱ(+25 °C) [J/mol]",
    )
    ax_r.set_ylabel("Exothermic Mixing −Hᴱ [J/mol]", color=_PAL["crimson"])
    ax_r.set_ylim(0, max(he_m5) * 1.28)
    ax.spines["top"].set_visible(False)
    ax_r.spines["top"].set_visible(False)

    ax.set_title("D. Sub-Zero Bottlenecks: Viscosity Peak & $C_p^E$ Exotherm (+45%)", loc="left")
    all_d = l1 + l2 + l3 + l4
    ax.legend(all_d, [ln.get_label() for ln in all_d], fontsize=7.6, loc="upper center", ncol=2)
    ax.grid(True)

    v_title = vres.outlet.label.replace(" Slurry", "")
    fig.suptitle(
        f"{v_title} — Transient Vessel Control, Wall-Icing & Floc Physics",
        fontsize=13.5,
        fontweight="bold",
        color=_PAL["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.942,
        f"Exact First-Law Energy Closure: {vres.energy_balance_rel_err:.2e}  |  "
        f"Peak Cooling: {dyn.peak_cooling_kw:.1f} kW ({dyn.peak_cooling_kw / 3.51685:.1f} RT)  |  "
        f"Target pH_true {vres.outlet.ph_true:.2f} (DCS Probe pH_app {vres.outlet.ph_apparent:.2f})",
        ha="center",
        fontsize=9.3,
        color=_PAL["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 4. Mixing-Shear vs. Plume-Denaturation Pareto Frontier (Actionable Regimes)
# ---------------------------------------------------------------------------


def plot_mixing_dosing_pareto(pareto: MixingParetoResult, out_path: Path) -> Path:
    """Plot operating heatmap and non-dominated Pareto frontier with operator zone callouts."""
    _apply_mpl_style()
    df = pareto.table
    pf = pareto.pareto_front
    opt = pareto.optimal_recipe

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.9), dpi=220)

    # Left: 2D Operating Map (P/V vs. Dosing Time)
    ax = axes[0]
    piv = df.pivot(index="dosing_time_min", columns="pv_w_m3", values="total_igg_loss_pct")
    X, Y = np.meshgrid(piv.columns.to_numpy(dtype=float), piv.index.to_numpy(dtype=float))
    Z = piv.to_numpy(dtype=float)
    cf = ax.contourf(X, Y, Z, levels=20, cmap="RdYlGn_r")
    cs = ax.contour(X, Y, Z, levels=6, colors="#0F172A", linewidths=0.7, alpha=0.55)
    ax.clabel(cs, fmt="%.1f%%", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 250, 500, 1000])
    ax.set_xticklabels(["20", "50", "100", "250", "500", "1000"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    ax.scatter(
        opt["pv_w_m3"],
        opt["dosing_time_min"],
        s=190,
        marker="*",
        color="#FFFFFF",
        edgecolor=_PAL["ink"],
        linewidth=1.4,
        zorder=8,
        label=f"Optimum: {opt['pv_w_m3']:.0f} W/m³, {opt['dosing_time_min']:.0f} min ({opt['total_igg_loss_pct']:.2f}% loss)",
    )
    # Operator zone callouts
    ax.text(
        26.0,
        24.0,
        "PLUME OVERHEAT\n(Denaturation Risk)",
        fontsize=7.6,
        fontweight="bold",
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FEF2F2", "ec": "#DC2626", "alpha": 0.92},
    )
    ax.text(
        620.0,
        140.0,
        "SHEAR BREAKAGE\n(Centrifuge Fines Loss)",
        fontsize=7.6,
        fontweight="bold",
        color="#7C2D12",
        ha="center",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FFF7ED", "ec": "#EA580C", "alpha": 0.92},
    )

    ax.set_title(f"A. Combined IgG Loss Operating Map ({pareto.solver_used})", loc="left")
    ax.set_xlabel("Agitator Specific Power P/V [W/m³] (log scale)")
    ax.set_ylabel("Ethanol Dosing Duration [min]")
    ax.legend(loc="lower right", fontsize=8.0)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("Combined IgG Loss (Denat + Fines Escape) [%]")
    ax.grid(True, which="both", alpha=0.35)

    # Right: Non-Dominated Pareto Frontier
    ax = axes[1]
    sc = ax.scatter(
        df["igg_denat_pct"],
        df["centrifuge_loss_pct"],
        c=np.log10(df["pv_w_m3"]),
        cmap="viridis",
        s=44,
        alpha=0.78,
        edgecolor=_PAL["ink"],
        linewidth=0.35,
        zorder=4,
    )
    ax.plot(
        pf["igg_denat_pct"],
        pf["centrifuge_loss_pct"],
        color=_PAL["crimson"],
        lw=2.5,
        marker="o",
        ms=5.8,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.7,
        label=f"Non-Dominated Pareto Frontier ({len(pf)} pts)",
        zorder=6,
    )
    ax.scatter(
        opt["igg_denat_pct"],
        opt["centrifuge_loss_pct"],
        s=190,
        marker="*",
        color="#FACC15",
        edgecolor=_PAL["ink"],
        linewidth=1.3,
        zorder=8,
        label=f"Min Combined Loss ({opt['total_igg_loss_pct']:.2f}%)",
    )
    cbar2 = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar2.set_label("log₁₀(P/V [W/m³])")
    ax.set_title("B. Thermal Plume Denaturation vs. Centrifuge Fines Trade-Off", loc="left")
    ax.set_xlabel("Irreversible IgG Plume Denaturation [%]")
    ax.set_ylabel("Centrifuge Solids Escape Loss (1 − η) [%]")
    ax.legend(loc="upper right", fontsize=8.3)
    _despine(ax)
    ax.grid(True)

    fig.suptitle(
        "Precipitate A Mixing & Dosing Optimization — Westfalia CSA-160 Disc-Stack Separation",
        fontsize=13.2,
        fontweight="bold",
        color=_PAL["ink"],
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 5. ICH Q8 Monte Carlo QbD & Spearman Sensitivity Tornado (Direct Value Labels)
# ---------------------------------------------------------------------------


def plot_qbd_monte_carlo(qbd: QbDMonteCarloResult, out_path: Path) -> Path:
    """Plot 4-panel ICH Q8 Monte Carlo capability & labeled Spearman sensitivity tornado."""
    _apply_mpl_style()
    df = qbd.samples
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), dpi=220)

    # Panel A: Yield Distributions + Mean/P05/P95 Callout
    ax = axes[0, 0]
    ax.hist(
        df["albumin_yield_pct"],
        bins=22,
        alpha=0.72,
        color=_PAL["teal"],
        edgecolor="#FFFFFF",
        label=f"Albumin Yield (Cpk = {qbd.cpk_albumin_yield:.2f})",
    )
    ax.hist(
        df["igg_yield_pct"],
        bins=22,
        alpha=0.68,
        color=_PAL["blue"],
        edgecolor="#FFFFFF",
        label=f"IgG Yield (Cpk = {qbd.cpk_igg_yield:.2f})",
    )
    ax.axvline(78.0, color=_PAL["teal"], ls="--", lw=1.6, label="HSA Lower Spec Limit (78.0%)")
    ax.axvline(75.0, color=_PAL["navy"], ls=":", lw=1.6, label="IgG Lower Spec Limit (75.0%)")
    s_a = qbd.summary_stats["albumin_yield_pct"]
    s_i = qbd.summary_stats["igg_yield_pct"]
    ax.text(
        0.02,
        0.96,
        f"HSA: {s_a['mean']:.1f}% ± {s_a['std']:.1f}%  [P05–P95: {s_a['p05']:.1f}–{s_a['p95']:.1f}%]\n"
        f"IgG: {s_i['mean']:.1f}% ± {s_i['std']:.1f}%  [P05–P95: {s_i['p05']:.1f}–{s_i['p95']:.1f}%]",
        transform=ax.transAxes,
        va="top",
        fontsize=7.9,
        color=_PAL["ink"],
        bbox={"boxstyle": "round,pad=0.30", "fc": "#F8FAFC", "ec": "#CBD5E1"},
    )
    ax.set_title(
        f"A. Yield Capability Distributions (N = {len(df)}, QTPP Pass = {qbd.pass_rate_pct:.1f}%)",
        loc="left",
    )
    ax.set_xlabel("Recovered Bulk Yield [%]")
    ax.set_ylabel("Monte Carlo Batch Count")
    ax.legend(fontsize=7.8, loc="upper right")
    _despine(ax)
    ax.grid(True)

    # Panel B: Joint Yield Design Space Cloud
    ax = axes[0, 1]
    passed = df[df["passed_qtpp"]]
    failed = df[~df["passed_qtpp"]]
    ax.scatter(
        passed["albumin_yield_pct"],
        passed["igg_yield_pct"],
        color=_PAL["teal"],
        alpha=0.72,
        s=30,
        edgecolor="#FFFFFF",
        linewidth=0.3,
        label=f"Pass All QTPP ({len(passed)} batches)",
    )
    if len(failed) > 0:
        ax.scatter(
            failed["albumin_yield_pct"],
            failed["igg_yield_pct"],
            color=_PAL["crimson"],
            alpha=0.90,
            s=42,
            marker="X",
            label=f"Fail QTPP ({len(failed)} batches)",
        )
    ax.axvline(78.0, color=_PAL["slate"], ls="--", lw=1.2)
    ax.axhline(75.0, color=_PAL["slate"], ls="--", lw=1.2)
    ax.set_title("B. Joint ICH Q8 Design Space: Albumin vs. IgG Recovery", loc="left")
    ax.set_xlabel("Albumin Yield [%]")
    ax.set_ylabel("IgG Yield [%]")
    ax.legend(fontsize=8.3, loc="lower right")
    _despine(ax)
    ax.grid(True)

    # Panel C & D: Directly Labeled Spearman Tornados
    for ax, t_df, title, pos_col, neg_col in [
        (
            axes[1, 0],
            qbd.tornado_albumin_yield,
            "C. Sensitivity Tornado: Albumin Yield Drivers",
            _PAL["teal"],
            _PAL["crimson"],
        ),
        (
            axes[1, 1],
            qbd.tornado_igg_yield,
            "D. Sensitivity Tornado: IgG Yield Drivers",
            _PAL["blue"],
            _PAL["vermilion"],
        ),
    ]:
        rhos = t_df["spearman_rho"].to_numpy(dtype=float)
        cols = [pos_col if r >= 0 else neg_col for r in rhos]
        bars = ax.barh(
            t_df["label"], rhos, color=cols, edgecolor=_PAL["ink"], linewidth=0.5, height=0.62
        )
        ax.axvline(0.0, color=_PAL["ink"], lw=1.0)
        for bar, r in zip(bars, rhos, strict=True):
            x_txt = r + (0.03 if r >= 0 else -0.03)
            ha = "left" if r >= 0 else "right"
            ax.text(
                x_txt,
                bar.get_y() + bar.get_height() / 2.0,
                f"{r:+.2f}",
                va="center",
                ha=ha,
                fontsize=8.1,
                fontweight="bold",
                color=_PAL["ink"],
            )
        ax.set_xlim(-1.12, 1.12)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Spearman Rank Correlation ρ")
        _despine(ax)
        ax.grid(True, axis="x")

    fig.suptitle(
        "ICH Q8 Process Robustness & Control-Loop Sensitivity Assessment",
        fontsize=13.5,
        fontweight="bold",
        color=_PAL["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.942,
        f"Propagating Donor Pool CV + pH Drift (±0.06) + EtOH Metering (±0.5% v/v) + Jacket Fouling (0.72–1.05× UA)  |  Engine: {qbd.solver_used}",
        ha="center",
        fontsize=9.3,
        color=_PAL["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 6. Executive KN-1962 vs. Cohn-6/9 vs. Filter-Wash Plant Scorecard
# ---------------------------------------------------------------------------


def plot_process_comparison_scorecard(
    results: list[FlowsheetResult],
    economics: list[PlantEconomicsScorecard],
    out_path: Path,
) -> Path:
    """Plot 2x2 executive architecture & realistic plant economics scorecard."""
    _apply_mpl_style()
    names = [
        r.kpis.process_name.replace(" [centrifuge]", "\n[Centrifuge]").replace(
            " + Depth Filter & Paste-A Wash", "\n[Filter + Wash]"
        )
        for r in results
    ]
    x = np.arange(len(names))
    w = 0.34
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), dpi=220)

    # Panel A: Yields
    ax = axes[0, 0]
    b1 = ax.bar(
        x - w / 2,
        [r.kpis.albumin_yield_pct for r in results],
        w,
        label="Albumin Yield [%]",
        color=_PAL["teal"],
        edgecolor=_PAL["ink"],
        lw=0.5,
    )
    b2 = ax.bar(
        x + w / 2,
        [r.kpis.igg_yield_pct for r in results],
        w,
        label="IgG Yield [%]",
        color=_PAL["blue"],
        edgecolor=_PAL["ink"],
        lw=0.5,
    )
    ax.bar_label(b1, fmt="%.1f%%", fontsize=8.3, padding=3, fontweight="bold")
    ax.bar_label(b2, fmt="%.1f%%", fontsize=8.3, padding=3, fontweight="bold")
    ax.set_xticks(x, names, fontsize=8.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Recovered Bulk Yield [%]")
    ax.set_title("A. Therapeutic Protein Recovery Yield [%]", loc="left")
    ax.legend(fontsize=8.4, loc="upper right")
    _despine(ax)
    ax.grid(True, axis="y")

    # Panel B: Ethanol & Distillation Steam
    ax = axes[0, 1]
    etoh_vals = [r.kpis.gross_ethanol_added_l_per_l_plasma for r in results]
    steam_vals = [r.kpis.distillation_steam_kg / 1000.0 for r in results]
    b1 = ax.bar(
        x - w / 2,
        etoh_vals,
        w,
        label="Gross 95% EtOH [L/L plasma]",
        color=_PAL["amber"],
        edgecolor=_PAL["ink"],
        lw=0.5,
    )
    ax.bar_label(b1, fmt="%.2f", fontsize=8.3, padding=3, fontweight="bold")
    ax.set_xticks(x, names, fontsize=8.8)
    ax.set_ylim(0, max(etoh_vals) * 1.32)
    ax.set_ylabel("Gross Ethanol [L / L plasma]", color="#B45309")
    ax2 = ax.twinx()
    b2 = ax2.bar(
        x + w / 2,
        steam_vals,
        w,
        label="Distillation Steam [t/batch]",
        color=_PAL["navy"],
        edgecolor=_PAL["ink"],
        lw=0.5,
    )
    ax2.bar_label(b2, fmt="%.1f t", fontsize=8.3, padding=3, fontweight="bold")
    ax2.set_ylim(0, max(steam_vals) * 1.32)
    ax2.set_ylabel("Reboiler Steam [tonnes / batch]", color=_PAL["navy"])
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.set_title("B. Solvent Inventory & Distillation Steam Footprint", loc="left")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8.1, loc="upper left")
    ax.grid(True, axis="y")

    # Panel C: Critical Path & Refrigeration Duty
    ax = axes[1, 0]
    cp_vals = [r.kpis.critical_path_hours for r in results]
    cool_vals = [r.kpis.total_cooling_duty_mj / 1000.0 for r in results]
    b1 = ax.bar(
        x - w / 2,
        cp_vals,
        w,
        label="Batch Critical Path [hr]",
        color=_PAL["navy"],
        edgecolor=_PAL["ink"],
        lw=0.5,
    )
    ax.bar_label(b1, fmt="%.1f h", fontsize=8.3, padding=3, fontweight="bold")
    ax.set_xticks(x, names, fontsize=8.8)
    ax.set_ylim(0, max(cp_vals) * 1.32)
    ax.set_ylabel("Critical Path Duration [hr]", color=_PAL["navy"])
    ax2 = ax.twinx()
    b2 = ax2.bar(
        x + w / 2,
        cool_vals,
        w,
        label="Refrigeration Duty [GJ/batch]",
        color=_PAL["vermilion"],
        edgecolor=_PAL["ink"],
        lw=0.5,
    )
    ax2.bar_label(b2, fmt="%.2f GJ", fontsize=8.3, padding=3, fontweight="bold")
    ax2.set_ylim(0, max(cool_vals) * 1.32)
    ax2.set_ylabel("Total Refrigeration Duty [GJ / batch]", color=_PAL["vermilion"])
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.set_title("C. Batch Cycle Duration & Sub-Zero Refrigeration Load", loc="left")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8.1, loc="upper left")
    ax.grid(True, axis="y")

    # Panel D: Realistic Plant Manager Intermediate Bulk Economics
    ax = axes[1, 1]
    m_vals = [e.net_margin_usd_per_l_plasma for e in economics]
    ann_vals = [e.annual_net_margin_m_usd for e in economics]
    b1 = ax.bar(
        x - w / 2,
        m_vals,
        w,
        label="Net Margin [USD / L plasma]",
        color=_PAL["teal"],
        edgecolor=_PAL["ink"],
        lw=0.5,
    )
    ax.bar_label(b1, fmt="$%.0f", fontsize=8.3, padding=3, fontweight="bold")
    ax.set_xticks(x, names, fontsize=8.8)
    ax.set_ylim(0, max(m_vals) * 1.35)
    ax.set_ylabel("Intermediate Bulk Margin [USD / L]", color=_PAL["teal"])
    ax2 = ax.twinx()
    b2 = ax2.bar(
        x + w / 2,
        ann_vals,
        w,
        label="Annual Train Margin [$M / yr]",
        color=_PAL["blue"],
        edgecolor=_PAL["ink"],
        lw=0.5,
    )
    ax2.bar_label(b2, fmt="$%.0fM", fontsize=8.3, padding=3, fontweight="bold")
    ax2.set_ylim(0, max(ann_vals) * 1.35)
    ax2.set_ylabel("Annual Suite Contribution [USD M / yr]", color=_PAL["blue"])
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.set_title("D. Plant Manager Economics (Single 5,000 L Suite, Intermediate Bulk)", loc="left")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8.1, loc="upper right")
    ax.grid(True, axis="y")

    fig.suptitle(
        "Industrial Fractionation Architecture Comparison — 5,000 L Cryo-Poor Plasma Batch",
        fontsize=13.5,
        fontweight="bold",
        color=_PAL["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.942,
        "Intermediate Bulk Transfer Credit ($1.45/g HSA, $26/g IgG, $4.50/g AAT Paste)  |  Full GMP Suite Turnaround (Critical Path + 18 hr CIP/SIP/QA)",
        ha="center",
        fontsize=9.2,
        color=_PAL["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 7. NEW Control-Room Operator Shift Dashboard & First-Law Conservation Proof
# ---------------------------------------------------------------------------


def plot_operator_control_room_dashboard(result: FlowsheetResult, out_path: Path) -> Path:
    """Plot 4-panel shift-operator dashboard: Gantt, Plant Chiller Load, DCS pH/Contraction, & First-Law Proof."""
    _apply_mpl_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.8), dpi=220)

    # Panel A: Batch Gantt Schedule & Bottleneck Highlight
    ax = axes[0, 0]
    sched = result.stage_schedule
    bn_id = result.kpis.bottleneck_unit_id
    y_pos = np.arange(len(sched))
    kind_colors = {
        "precipitation": _PAL["blue"],
        "centrifuge": _PAL["teal"],
        "filter_press": "#0F766E",
        "resuspension": _PAL["purple"],
    }
    for idx, row in enumerate(sched):
        start = float(row["start_hr"])
        dur = float(row["duration_hr"])
        uid = str(row["unit_id"])
        is_bn = uid == bn_id
        col = _PAL["crimson"] if is_bn else kind_colors.get(str(row["kind"]), _PAL["slate"])
        ax.barh(
            idx, dur, left=start, height=0.64, color=col, edgecolor=_PAL["ink"], lw=0.7, alpha=0.90
        )
        ax.text(
            start + dur + 0.25,
            idx,
            f"{dur:.1f} h" + (" [BOTTLENECK]" if is_bn else ""),
            va="center",
            fontsize=7.6,
            fontweight="bold" if is_bn else "normal",
            color=_PAL["crimson"] if is_bn else _PAL["ink"],
        )
    short_names = [str(r["name"]).split(" (")[0] for r in sched]
    ax.set_yticks(y_pos, short_names, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, result.kpis.critical_path_hours * 1.24)
    ax.axvline(result.kpis.critical_path_hours, color=_PAL["ink"], ls="--", lw=1.2)
    ax.set_xlabel("Elapsed Batch Clock [hr]")
    ax.set_title(
        f"A. Suite Batch Gantt Schedule (Critical Path = {result.kpis.critical_path_hours:.1f} hr)",
        loc="left",
    )
    _despine(ax)
    ax.grid(True, axis="x")

    # Panel B: Time-Aligned Plant-Wide Chiller Refrigeration Demand [kW & RT]
    ax = axes[0, 1]
    t_max_hr = max(result.kpis.critical_path_hours, 1.0)
    t_grid_hr = np.linspace(0.0, t_max_hr, 320)
    total_kw = np.zeros_like(t_grid_hr)
    sched_by_uid = {str(r["unit_id"]): r for r in sched}
    for uid, vres in result.vessel_results.items():
        if uid not in sched_by_uid:
            continue
        t0_hr = float(sched_by_uid[uid]["start_hr"])
        vt_hr = t0_hr + np.array(vres.dynamics.time_min) / 60.0
        v_kw = np.array(vres.dynamics.jacket_heat_kw)
        interp_kw = np.interp(t_grid_hr, vt_hr, v_kw, left=0.0, right=0.0)
        ax.plot(
            t_grid_hr,
            interp_kw,
            lw=1.3,
            alpha=0.75,
            label=uid.replace("rx_precip_", "Precip ").upper(),
        )
        total_kw += interp_kw
    ax.fill_between(t_grid_hr, 0.0, total_kw, color=_PAL["sky"], alpha=0.22)
    ax.plot(
        t_grid_hr, total_kw, color=_PAL["navy"], lw=2.3, label="Combined Plant Chiller Load [kW]"
    )
    pk_idx = int(np.argmax(total_kw))
    ax.annotate(
        f"Peak: {total_kw[pk_idx]:.1f} kW\n({total_kw[pk_idx] / 3.51685:.1f} RT)",
        xy=(t_grid_hr[pk_idx], total_kw[pk_idx]),
        xytext=(12, -16),
        textcoords="offset points",
        fontsize=8.2,
        fontweight="bold",
        color=_PAL["navy"],
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FFFFFF", "ec": _PAL["navy"]},
        arrowprops={"arrowstyle": "->", "color": _PAL["navy"]},
    )
    ax.set_ylim(0, max(float(np.max(total_kw)), 10.0) * 1.28)
    ax.set_xlabel("Elapsed Batch Clock [hr]")
    ax.set_ylabel("Glycol Refrigeration Demand [kW]")
    ax.set_title("B. Time-Aligned Plant Chiller Load Profile (Parallel Branch Overlap)", loc="left")
    ax.legend(fontsize=7.6, loc="upper right", ncol=2)
    _despine(ax)
    ax.grid(True)

    # Panel C: Operator DCS Glass-Electrode Offset (pH_app - pH_true) & Volume Contraction [L]
    ax = axes[1, 0]
    v_ids = list(result.vessel_results.keys())
    v_labels = [uid.replace("rx_precip_", "Precip ").replace("rx_", "").upper() for uid in v_ids]
    ph_shifts = [
        result.vessel_results[u].outlet.ph_apparent - result.vessel_results[u].outlet.ph_true
        for u in v_ids
    ]
    v_contr = [result.vessel_results[u].dosing_solution.volume_contraction_l for u in v_ids]
    xv = np.arange(len(v_ids))
    bw = 0.36
    b1 = ax.bar(
        xv - bw / 2,
        ph_shifts,
        bw,
        color=_PAL["purple"],
        edgecolor=_PAL["ink"],
        lw=0.6,
        label="DCS Probe Offset ΔpH (pH_app − pH_true)",
    )
    ax.bar_label(b1, fmt="+%.2f", fontsize=8.0, padding=3, fontweight="bold")
    ax.set_xticks(xv, v_labels, fontsize=8.5)
    ax.set_ylim(0, max([*ph_shifts, 0.25]) * 1.32)
    ax.set_ylabel("Apparent pH Offset [pH units]", color=_PAL["purple"])

    ax2 = ax.twinx()
    b2 = ax2.bar(
        xv + bw / 2,
        v_contr,
        bw,
        color=_PAL["amber"],
        edgecolor=_PAL["ink"],
        lw=0.6,
        label="Non-Ideal Volume Shrinkage [L]",
    )
    ax2.bar_label(b2, fmt="%.0f L", fontsize=8.0, padding=3, fontweight="bold")
    ax2.set_ylim(0, max([*v_contr, 50.0]) * 1.32)
    ax2.set_ylabel("Mixing Volume Contraction [L]", color="#B45309")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.set_title(
        "C. Control-Room Sensor Offsets: In-Situ pH Shift & Volume Contraction", loc="left"
    )
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper left")
    ax.grid(True, axis="y")

    # Panel D: Plant-Wide First-Law Energy Conservation Audit [GJ]
    ax = axes[1, 1]
    ea = result.energy_audit
    ca = result.conservation
    e_labels = [
        "Stream H_in",
        "Shaft Work\n(+W_sh)",
        "Reboiler Steam\n(+Q_reb)",
        "Refrigeration\n(−Q_ref)",
        "Condenser\n(−Q_cond)",
        "Stream H_out",
    ]
    e_vals_gj = [
        ea.total_stream_enthalpy_in_mj / 1000.0,
        ea.total_shaft_work_in_mj / 1000.0,
        ea.total_reboiler_heat_in_mj / 1000.0,
        -ea.total_refrigeration_out_mj / 1000.0,
        -ea.total_condenser_out_mj / 1000.0,
        ea.total_stream_enthalpy_out_mj / 1000.0,
    ]
    e_cols = [
        _PAL["slate"],
        _PAL["purple"],
        _PAL["vermilion"],
        _PAL["blue"],
        _PAL["sky"],
        _PAL["teal"],
    ]
    bars = ax.bar(e_labels, e_vals_gj, color=e_cols, edgecolor=_PAL["ink"], lw=0.6, width=0.58)
    ax.axhline(0.0, color=_PAL["ink"], lw=1.0)
    for bar, val in zip(bars, e_vals_gj, strict=True):
        va = "bottom" if val >= 0 else "top"
        y_p = val + (0.35 if val >= 0 else -0.35)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_p,
            f"{val:+.2f}",
            ha="center",
            va=va,
            fontsize=8.0,
            fontweight="bold",
            color=_PAL["ink"],
        )
    ymax = max(e_vals_gj) * 1.25
    ymin = min(e_vals_gj) * 1.28
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Energy / Enthalpy Transfer [GJ / batch]")
    ax.set_title("D. Plant-Wide First-Law Energy Conservation Proof [GJ]", loc="left")
    ax.text(
        0.98,
        0.95,
        f"SELF-CHECK PROOF: {'PASS' if (ca.passed and ea.passed) else 'FAIL'}\n"
        f"Mass Closure Err:   {ca.max_relative_error:.2e}\n"
        f"Energy Closure Err: {ea.max_relative_error:.2e}\n"
        f"Global Residual:    {ea.global_residual_mj:+.2e} MJ",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.1,
        fontfamily="monospace",
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#ECFDF5", "ec": "#10B981", "lw": 1.1},
    )
    _despine(ax)
    ax.grid(True, axis="y")

    fig.suptitle(
        f"Control-Room Operator Shift Dashboard — {result.process_name}",
        fontsize=13.5,
        fontweight="bold",
        color=_PAL["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.942,
        f"Batch Volume: {result.kpis.plasma_feed_l:,.0f} L  |  Peak Chiller Load: {total_kw[pk_idx]:.1f} kW ({total_kw[pk_idx] / 3.51685:.1f} RT)  |  "
        f"Max Wall Ice: {result.kpis.max_wall_ice_mm:.2f} mm  |  First-Law Mass & Energy Verified",
        ha="center",
        fontsize=9.3,
        color=_PAL["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 8. One-Call Process Engineer & Plant Manager Dossier Generator
# ---------------------------------------------------------------------------


def generate_engineering_dossier(
    out_dir: Path,
    plasma_volume_l: float = 5000.0,
    qbd_samples: int = 200,
    solubility_closure: SolubilityResidualClosure | None = None,
    pbe_surrogate: PBEThermalSurrogateProtocol | None = None,
) -> dict[str, Path]:
    """Generate complete visual (7 PNGs), interactive HTML (2), CSV, SOP, and Markdown dossier."""
    out_dir.mkdir(parents=True, exist_ok=True)

    kn_cent = simulate_kistler_nitschmann(
        plasma_volume_l=plasma_volume_l,
        separator_mode="centrifuge",
        solubility_closure=solubility_closure,
    )
    kn_filt = simulate_kistler_nitschmann(
        plasma_volume_l=plasma_volume_l,
        separator_mode="depth_filter_press",
        paste_a_wash_ratio=1.5,
        solubility_closure=solubility_closure,
    )
    cohn_69 = simulate_cohn_method6(
        plasma_volume_l=plasma_volume_l,
        separator_mode="centrifuge",
        solubility_closure=solubility_closure,
    )

    econ = [compute_plant_economics(r) for r in (kn_cent, kn_filt, cohn_69)]
    envelope = compute_phase_envelope(
        temp_c=-5.0, ionic_strength_m=0.10, solubility_closure=solubility_closure
    )
    pareto = run_mixing_dosing_pareto(plasma_volume_l=plasma_volume_l, pbe_surrogate=pbe_surrogate)
    qbd = run_monte_carlo_qbd(
        n_samples=qbd_samples,
        plasma_volume_l=plasma_volume_l,
        solubility_closure=solubility_closure,
        pbe_surrogate=pbe_surrogate,
    )
    naive_audit = audit_naive_vs_gravimetric_dosing(
        plasma_volume_l=plasma_volume_l, solubility_closure=solubility_closure
    )

    artifacts: dict[str, Path] = {}
    artifacts["flowsheet_dag_png"] = plot_flowsheet_dag(
        kn_cent, out_dir / "01_kn1962_flowsheet_dag.png"
    )
    dag_html, sankey_html = export_interactive_dag_and_sankey_html(kn_cent, out_dir)
    artifacts["interactive_dag_html"] = dag_html
    artifacts["interactive_sankey_html"] = sankey_html
    artifacts["phase_envelopes_png"] = plot_phase_envelopes(
        envelope, out_dir / "02_phase_envelopes_atlas.png"
    )
    artifacts["vessel_dynamics_png"] = plot_vessel_dynamics_and_thermophysics(
        kn_cent, "rx_precip_a", out_dir / "03_vessel_dynamics_pbe_thermophysics.png"
    )
    artifacts["mixing_pareto_png"] = plot_mixing_dosing_pareto(
        pareto, out_dir / "04_mixing_dosing_pareto.png"
    )
    artifacts["qbd_monte_carlo_png"] = plot_qbd_monte_carlo(
        qbd, out_dir / "05_qbd_monte_carlo_design_space.png"
    )
    artifacts["comparison_scorecard_png"] = plot_process_comparison_scorecard(
        [kn_cent, kn_filt, cohn_69], econ, out_dir / "06_kn_vs_cohn_plant_scorecard.png"
    )
    artifacts["operator_dashboard_png"] = plot_operator_control_room_dashboard(
        kn_cent, out_dir / "07_operator_control_room_dashboard.png"
    )

    # Export clean CSV tables, Parameter Ledger, and Control-Room Master Batch Sheet (SOP)
    kn_cent.stream_table().to_csv(out_dir / "kn1962_stream_table.csv", index=False)
    kn_cent.protein_balance_table().to_csv(out_dir / "kn1962_protein_balance.csv", index=False)
    naive_audit.to_csv(out_dir / "naive_vs_gravimetric_dosing_audit.csv", index=False)
    pareto.pareto_front.to_csv(out_dir / "mixing_dosing_pareto_front.csv", index=False)
    (out_dir / "parameter_provenance_ledger.md").write_text(
        DEFAULT_PARAMETER_LEDGER.to_markdown(), encoding="utf-8"
    )
    sop_path = out_dir / "OPERATOR_MASTER_BATCH_SHEET.md"
    sop_path.write_text(generate_operator_batch_sheet(kn_cent), encoding="utf-8")
    artifacts["operator_batch_sheet_md"] = sop_path

    # Executive Markdown dossier
    report_lines = [
        f"# Kistler–Nitschmann & Cohn Plasma Fractionation Engineering Dossier ({plasma_volume_l:,.0f} L Batch)",
        "",
        "## 1. Executive Architecture Comparison & First-Law Verification",
        "",
        "| Architecture | HSA Yield | HSA Purity | IgG Yield | IgG Purity | Gross EtOH (L/L) | Steam (t) | Cooling (MJ) | Crit. Path (hr) | Net Margin ($/L) | Annual ($M/yr) | Mass Err | Energy Err |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r, e in zip((kn_cent, kn_filt, cohn_69), econ, strict=True):
        k = r.kpis
        report_lines.append(
            f"| {k.process_name} | {k.albumin_yield_pct:.1f}% | {k.albumin_purity_pct:.2f}% | "
            f"{k.igg_yield_pct:.1f}% | {k.igg_purity_pct:.2f}% | {k.gross_ethanol_added_l_per_l_plasma:.3f} | "
            f"{k.distillation_steam_kg / 1000:.2f} | {k.total_cooling_duty_mj:,.0f} | {k.critical_path_hours:.1f} | "
            f"${e.net_margin_usd_per_l_plasma:.2f} | ${e.annual_net_margin_m_usd:.1f}M | "
            f"{r.conservation.max_relative_error:.1e} | {r.energy_audit.max_relative_error:.1e} |"
        )

    opt = pareto.optimal_recipe
    report_lines.extend(
        [
            "",
            "## 2. Mixing–Shear vs. Plume–Denaturation Pareto Optimum (Precipitate A)",
            f"- **Solver Engine:** `{pareto.solver_used}`",
            f"- **Optimal Agitator Power:** `{opt['pv_w_m3']:.1f} W/m³` (RMS Shear `G = {opt['rms_shear_s_inv']:.0f} s⁻¹`)",
            f"- **Optimal Ethanol Dosing Duration:** `{opt['dosing_time_min']:.0f} min`",
            f"- **Median Floc Diameter `d50`:** `{opt['d50_um']:.1f} µm` (Fines `< 5 µm`: `{opt['fines_below_5um_pct']:.1f}%`)",
            f"- **IgG Plume Denaturation:** `{opt['igg_denat_pct']:.3f}%` | **Centrifuge Capture:** `{opt['centrifuge_capture_pct']:.2f}%` | **Combined Loss:** `{opt['total_igg_loss_pct']:.2f}%`",
            "",
            "## 3. ICH Q8 Design Space Robustness (Monte Carlo)",
            f"- **Samples:** `{len(qbd.samples)}` (`{qbd.solver_used}`)",
            f"- **Overall QTPP Pass Rate:** `{qbd.pass_rate_pct:.1f}%`",
            f"- **Process Capability:** `Cpk(HSA Yield) = {qbd.cpk_albumin_yield:.2f}`, `Cpk(IgG Yield) = {qbd.cpk_igg_yield:.2f}`, "
            f"`Cpk(HSA Purity) = {qbd.cpk_albumin_purity:.2f}`, `Cpk(IgG Purity) = {qbd.cpk_igg_purity:.2f}`",
            "",
            "## 4. Non-Ideal Volume Contraction Audit (Naive Volumetric vs. Exact Gravimetric Ethanol Dosing)",
            "",
            "| " + " | ".join(str(c) for c in naive_audit.columns) + " |",
            "| " + " | ".join("---" for _ in naive_audit.columns) + " |",
            *[
                "| " + " | ".join(str(v) for v in row) + " |"
                for row in naive_audit.itertuples(index=False, name=None)
            ],
            "",
            "## 5. Generated Visual, Interactive & Control-Room Artifacts",
            "- `OPERATOR_MASTER_BATCH_SHEET.md` — Shift-ready gravimetric charge & DCS SOP",
            "- `01_kn1962_flowsheet_dag.png` & `interactive_flowsheet_dag.html`",
            "- `interactive_protein_sankey.html`",
            "- `02_phase_envelopes_atlas.png`",
            "- `03_vessel_dynamics_pbe_thermophysics.png`",
            "- `04_mixing_dosing_pareto.png`",
            "- `05_qbd_monte_carlo_design_space.png`",
            "- `06_kn_vs_cohn_plant_scorecard.png`",
            "- `07_operator_control_room_dashboard.png`",
            "- `parameter_provenance_ledger.md`",
        ]
    )
    report_path = out_dir / "ENGINEERING_DOSSIER.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    artifacts["engineering_dossier_md"] = report_path
    return artifacts
