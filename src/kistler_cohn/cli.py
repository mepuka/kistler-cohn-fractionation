"""Ergonomic process-engineer & plant-manager CLI powered by Typer and Rich."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from kistler_cohn.analysis import (
    audit_naive_vs_gravimetric_dosing,
    compute_plant_economics,
    generate_operator_batch_sheet,
    run_mixing_dosing_pareto,
    run_monte_carlo_qbd,
)
from kistler_cohn.flowsheet import (
    FlowsheetResult,
    simulate_cohn_method6,
    simulate_kistler_nitschmann,
)
from kistler_cohn.ledger import DEFAULT_PARAMETER_LEDGER
from kistler_cohn.ml_surrogate import load_default_surrogates
from kistler_cohn.plotting import generate_engineering_dossier

app = typer.Typer(
    name="kistler-cohn",
    help=(
        "Mechanistic chemical engineering modeling, DAG flowsheet simulation, "
        "ICH Q8 QbD analysis, and Colab-trained ML acceleration for Kistler-Nitschmann "
        "& Cohn cold-ethanol plasma protein fractionation."
    ),
    no_args_is_help=True,
)
console = Console()


def _render_flowsheet_summary(res: FlowsheetResult) -> None:
    k = res.kpis
    c = res.conservation
    econ = compute_plant_economics(res)

    tbl = Table(title=f"{k.process_name} ({k.plasma_feed_l:,.0f} L Plasma Pool)", show_header=True)
    tbl.add_column("Metric", style="bold cyan")
    tbl.add_column("Value", justify="right", style="white")
    tbl.add_column("Engineering Notes", style="dim")

    tbl.add_row(
        "Mass Conservation Closure", f"{c.max_relative_error:.2e}", "PASS" if c.passed else "FAIL"
    )
    ea = res.energy_audit
    tbl.add_row(
        "First-Law Energy Closure",
        f"{ea.max_relative_error:.2e}",
        f"{'PASS' if ea.passed else 'FAIL'} (res {ea.global_residual_mj:+.1e} MJ)",
    )
    tbl.add_row(
        "Albumin (HSA) Yield / Purity",
        f"{k.albumin_yield_pct:.1f}% / {k.albumin_purity_pct:.2f}%",
        f"{k.albumin_recovered_kg:.1f} kg bulk",
    )
    tbl.add_row(
        "IgG Bulk Yield / Purity",
        f"{k.igg_yield_pct:.1f}% / {k.igg_purity_pct:.2f}%",
        f"{k.igg_recovered_kg:.1f} kg bulk",
    )
    tbl.add_row(
        "AAT (Fr IV) / Fibrinogen Capture",
        f"{k.aat_fraction_iv_yield_pct:.1f}% / {k.fibrinogen_yield_pct:.1f}%",
        "Side-fraction recovery",
    )
    tbl.add_row(
        "Occluded Albumin in Paste A/II+III",
        f"{k.albumin_occluded_loss_in_paste_a_kg:.2f} kg",
        "Recoverable via cake wash",
    )
    tbl.add_row(
        "Gross / Net 95% EtOH",
        f"{k.gross_ethanol_added_l_per_l_plasma:.3f} / {k.net_makeup_ethanol_l_per_l_plasma:.3f} L/L",
        f"{k.ethanol_recovery_pct:.1f}% distilled recycle",
    )
    tbl.add_row(
        "Refrigeration Duty / Peak Load",
        f"{k.total_cooling_duty_mj:,.0f} MJ / {k.peak_cooling_load_kw:.1f} kW",
        f"{k.peak_cooling_tons_ref:.1f} refrigeration tons",
    )
    tbl.add_row(
        "Distillation Steam", f"{k.distillation_steam_kg:,.0f} kg/batch", "3-bar saturated steam"
    )
    tbl.add_row(
        "Batch Critical Path / Bottleneck",
        f"{k.critical_path_hours:.1f} hr",
        f"Bottleneck: {k.bottleneck_unit_id} ({k.bottleneck_hours:.1f} hr)",
    )
    tbl.add_row(
        "Thermal Safety (Plume / Freeze)",
        f"{k.max_plume_temp_c:+.1f} °C / {k.min_freezing_margin_c:+.2f} °C",
        f"Alarms: {k.alarm_count_critical} crit, {k.alarm_count_warning} warn",
    )
    tbl.add_row(
        "Net Contribution Margin",
        f"${econ.net_margin_usd_per_l_plasma:.2f} / L plasma",
        f"${econ.annual_net_margin_m_usd:.1f}M/yr ({econ.batches_per_year:.0f} batches/yr)",
    )
    console.print(tbl)


@app.command()
def simulate(
    process: Annotated[
        Literal["kn", "kn-wash", "cohn"],
        typer.Option(
            "--process",
            "-p",
            help="Preset: kn (Kistler-Nitschmann), kn-wash (Filter+Wash), cohn (Method 6/9).",
        ),
    ] = "kn",
    volume_l: Annotated[
        float, typer.Option("--volume-l", "-v", help="Cryo-poor plasma batch volume [L].")
    ] = 5000.0,
    separator: Annotated[
        Literal["centrifuge", "depth_filter_press"],
        typer.Option("--separator", "-s", help="Solid-liquid separation equipment."),
    ] = "centrifuge",
    pv_w_m3: Annotated[
        float, typer.Option("--pv", help="Agitator specific power P/V [W/m^3].")
    ] = 95.0,
    dosing_min: Annotated[
        float, typer.Option("--dosing-min", help="Primary ethanol dosing duration [min].")
    ] = 120.0,
    use_ml: Annotated[
        bool,
        typer.Option(
            "--use-ml",
            help="Enable Colab-trained ML solubility closure & PBE surrogate if installed.",
        ),
    ] = False,
    naive_dosing: Annotated[
        bool,
        typer.Option(
            "--naive-dosing",
            help="Simulate naive volumetric ethanol dosing (ignoring V^E contraction).",
        ),
    ] = False,
) -> None:
    """Run a single full-plant fractionation batch simulation with mass/energy audit."""
    pbe_s, sol_c = load_default_surrogates() if use_ml else (None, None)
    solver_mode: Literal["full_pbe", "ml_surrogate"] = (
        "ml_surrogate" if (use_ml and pbe_s is not None) else "full_pbe"
    )

    if process == "cohn":
        res = simulate_cohn_method6(
            plasma_volume_l=volume_l,
            separator_mode=separator,
            agitator_power_w_m3=pv_w_m3,
            dosing_time_min=dosing_min,
            use_naive_volumetric_dosing=naive_dosing,
            solver_mode=solver_mode,
            solubility_closure=sol_c,
            pbe_surrogate=pbe_s,
        )
    elif process == "kn-wash":
        res = simulate_kistler_nitschmann(
            plasma_volume_l=volume_l,
            separator_mode="depth_filter_press",
            paste_a_wash_ratio=1.5,
            agitator_power_w_m3=pv_w_m3,
            dosing_time_min=dosing_min,
            use_naive_volumetric_dosing=naive_dosing,
            solver_mode=solver_mode,
            solubility_closure=sol_c,
            pbe_surrogate=pbe_s,
        )
    else:
        res = simulate_kistler_nitschmann(
            plasma_volume_l=volume_l,
            separator_mode=separator,
            agitator_power_w_m3=pv_w_m3,
            dosing_time_min=dosing_min,
            use_naive_volumetric_dosing=naive_dosing,
            solver_mode=solver_mode,
            solubility_closure=sol_c,
            pbe_surrogate=pbe_s,
        )

    _render_flowsheet_summary(res)
    if res.alarms:
        for a in res.alarms:
            if a.severity.value in ("warning", "critical"):
                color = "red" if a.severity.value == "critical" else "yellow"
                console.print(
                    f"[{color}][{a.severity.value.upper()}] {a.unit_id} ({a.code}): {a.message}[/{color}]"
                )


@app.command()
def compare(
    volume_l: Annotated[float, typer.Option("--volume-l", "-v")] = 5000.0,
    use_ml: Annotated[bool, typer.Option("--use-ml")] = False,
) -> None:
    """Compare Kistler-Nitschmann (1962), Hybrid Filter+Wash, and Cohn Method 6/9 side-by-side."""
    _, sol_c = load_default_surrogates() if use_ml else (None, None)
    runs = [
        simulate_kistler_nitschmann(
            volume_l, separator_mode="centrifuge", solubility_closure=sol_c
        ),
        simulate_kistler_nitschmann(
            volume_l,
            separator_mode="depth_filter_press",
            paste_a_wash_ratio=1.5,
            solubility_closure=sol_c,
        ),
        simulate_cohn_method6(volume_l, separator_mode="centrifuge", solubility_closure=sol_c),
    ]
    tbl = Table(title=f"Industrial Architecture Comparison ({volume_l:,.0f} L Plasma Pool)")
    for col in (
        "Architecture",
        "HSA Yield",
        "HSA Pure",
        "IgG Yield",
        "IgG Pure",
        "EtOH L/L",
        "Steam t",
        "CritPath",
        "Margin $/L",
        "Annual $M",
    ):
        tbl.add_column(col, justify="right" if col != "Architecture" else "left")

    for r in runs:
        k = r.kpis
        e = compute_plant_economics(r)
        tbl.add_row(
            k.process_name,
            f"{k.albumin_yield_pct:.1f}%",
            f"{k.albumin_purity_pct:.2f}%",
            f"{k.igg_yield_pct:.1f}%",
            f"{k.igg_purity_pct:.2f}%",
            f"{k.gross_ethanol_added_l_per_l_plasma:.3f}",
            f"{k.distillation_steam_kg / 1000:.2f}",
            f"{k.critical_path_hours:.1f}h",
            f"${e.net_margin_usd_per_l_plasma:.2f}",
            f"${e.annual_net_margin_m_usd:.1f}M",
        )
    console.print(tbl)


@app.command("design-space")
def design_space(
    n_samples: Annotated[int, typer.Option("--samples", "-n")] = 150,
    volume_l: Annotated[float, typer.Option("--volume-l", "-v")] = 5000.0,
    use_ml: Annotated[bool, typer.Option("--use-ml")] = True,
) -> None:
    """Run ICH Q8 Monte Carlo QbD robustness & Spearman Tornado sensitivity analysis."""
    pbe_s, sol_c = load_default_surrogates() if use_ml else (None, None)
    qbd = run_monte_carlo_qbd(
        n_samples=n_samples,
        plasma_volume_l=volume_l,
        solubility_closure=sol_c,
        pbe_surrogate=pbe_s,
    )
    console.print(
        Panel.fit(
            f"[bold]QTPP Pass Rate:[/bold] {qbd.pass_rate_pct:.1f}% (N={n_samples}, solver={qbd.solver_used})\n"
            f"[bold]Cpk HSA Yield:[/bold] {qbd.cpk_albumin_yield:.2f} | [bold]Cpk IgG Yield:[/bold] {qbd.cpk_igg_yield:.2f}\n"
            f"[bold]Cpk HSA Purity:[/bold] {qbd.cpk_albumin_purity:.2f} | [bold]Cpk IgG Purity:[/bold] {qbd.cpk_igg_purity:.2f}",
            title="ICH Q8 Design Space Capability",
        )
    )
    tbl = Table(title="Top IgG Yield Sensitivity Drivers (Spearman rho)")
    tbl.add_column("Process Parameter")
    tbl.add_column("Spearman rho", justify="right")
    for _, row in qbd.tornado_igg_yield.iloc[::-1].iterrows():
        tbl.add_row(str(row["label"]), f"{float(row['spearman_rho']):+.3f}")
    console.print(tbl)


@app.command()
def pareto(
    volume_l: Annotated[float, typer.Option("--volume-l", "-v")] = 5000.0,
    use_ml: Annotated[bool, typer.Option("--use-ml")] = True,
) -> None:
    """Optimize Agitator P/V vs. Ethanol Dosing Duration along the denaturation/fines Pareto front."""
    pbe_s, _ = load_default_surrogates() if use_ml else (None, None)
    res = run_mixing_dosing_pareto(plasma_volume_l=volume_l, pbe_surrogate=pbe_s)
    opt = res.optimal_recipe
    console.print(
        Panel.fit(
            f"[bold]Solver:[/bold] {res.solver_used} | [bold]Pareto Points:[/bold] {len(res.pareto_front)}\n"
            f"[bold]Optimal P/V:[/bold] {opt['pv_w_m3']:.1f} W/m³ (G = {opt['rms_shear_s_inv']:.0f} s⁻¹)\n"
            f"[bold]Optimal Dosing Time:[/bold] {opt['dosing_time_min']:.0f} min\n"
            f"[bold]Floc d50:[/bold] {opt['d50_um']:.1f} µm (Fines <5 µm: {opt['fines_below_5um_pct']:.1f}%)\n"
            f"[bold]IgG Plume Denaturation:[/bold] {opt['igg_denat_pct']:.3f}% | [bold]Centrifuge Capture:[/bold] {opt['centrifuge_capture_pct']:.2f}%",
            title="Mixing-Shear vs. Plume-Denaturation Optimum",
        )
    )


@app.command()
def dossier(
    out_dir: Annotated[Path, typer.Option("--out-dir", "-o")] = Path("reports/plant_dossier"),
    volume_l: Annotated[float, typer.Option("--volume-l", "-v")] = 5000.0,
    qbd_samples: Annotated[int, typer.Option("--qbd-samples")] = 160,
    use_ml: Annotated[bool, typer.Option("--use-ml")] = True,
) -> None:
    """Generate the complete visual, interactive HTML, CSV, and Markdown engineering dossier."""
    pbe_s, sol_c = load_default_surrogates() if use_ml else (None, None)
    console.print(f"[bold cyan]Generating complete engineering dossier in {out_dir}...[/bold cyan]")
    artifacts = generate_engineering_dossier(
        out_dir=out_dir,
        plasma_volume_l=volume_l,
        qbd_samples=qbd_samples,
        solubility_closure=sol_c,
        pbe_surrogate=pbe_s,
    )
    tbl = Table(title="Generated Dossier Artifacts")
    tbl.add_column("Artifact Key", style="bold green")
    tbl.add_column("File Path")
    for k, p in artifacts.items():
        tbl.add_row(k, str(p))
    console.print(tbl)


@app.command()
def audit(
    volume_l: Annotated[float, typer.Option("--volume-l", "-v")] = 5000.0,
    show_ledger: Annotated[
        bool, typer.Option("--ledger", help="Print parameter provenance ledger.")
    ] = False,
) -> None:
    """Audit non-ideal ethanol volume contraction dosing bias and print parameter provenance."""
    df = audit_naive_vs_gravimetric_dosing(plasma_volume_l=volume_l)
    tbl = Table(
        title=f"Naive Volumetric vs. Exact Gravimetric Ethanol Dosing Audit ({volume_l:,.0f} L)"
    )
    for col in df.columns:
        tbl.add_column(col, justify="right" if col != "vessel_id" else "left")
    for _, row in df.iterrows():
        tbl.add_row(*[str(v) for v in row.values])
    console.print(tbl)
    if show_ledger:
        console.print(DEFAULT_PARAMETER_LEDGER.to_markdown())


@app.command("batch-sheet")
def batch_sheet(
    process: Annotated[Literal["kn", "kn-wash", "cohn"], typer.Option("--process", "-p")] = "kn",
    volume_l: Annotated[float, typer.Option("--volume-l", "-v")] = 5000.0,
    out_file: Annotated[Path | None, typer.Option("--out", "-o")] = None,
    use_ml: Annotated[bool, typer.Option("--use-ml")] = True,
) -> None:
    """Generate a control-room Master Batch Record (gravimetric charges, DCS pH_app, freeze ramps, First-Law proof)."""
    _, sol_c = load_default_surrogates() if use_ml else (None, None)
    if process == "cohn":
        res = simulate_cohn_method6(volume_l, solubility_closure=sol_c)
    elif process == "kn-wash":
        res = simulate_kistler_nitschmann(
            volume_l,
            separator_mode="depth_filter_press",
            paste_a_wash_ratio=1.5,
            solubility_closure=sol_c,
        )
    else:
        res = simulate_kistler_nitschmann(volume_l, solubility_closure=sol_c)
    md = generate_operator_batch_sheet(res)
    if out_file is not None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(md, encoding="utf-8")
        console.print(f"[bold green]Operator Master Batch Sheet written to {out_file}[/bold green]")
    else:
        console.print(md)


if __name__ == "__main__":
    app()
