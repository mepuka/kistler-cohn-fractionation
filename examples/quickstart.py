"""Process-engineer quickstart showcasing Kistler-Nitschmann vs. Cohn modeling & ML acceleration."""

from __future__ import annotations

from pathlib import Path

from kistler_cohn import (
    audit_naive_vs_gravimetric_dosing,
    compute_plant_economics,
    generate_engineering_dossier,
    load_default_surrogates,
    simulate_cohn_method6,
    simulate_kistler_nitschmann,
)


def main() -> None:
    pbe_surr, sol_closure = load_default_surrogates()
    print(
        f"Loaded ML artifacts -> PBE surrogate: {pbe_surr is not None}, "
        f"Solubility closure: {sol_closure is not None}"
    )

    # 1. Compare 5,000 L Kistler-Nitschmann (1962) vs. Cohn Method 6 / Oncley 9
    kn = simulate_kistler_nitschmann(5000.0, solubility_closure=sol_closure)
    kn_wash = simulate_kistler_nitschmann(
        5000.0,
        separator_mode="depth_filter_press",
        paste_a_wash_ratio=1.5,
        solubility_closure=sol_closure,
    )
    cohn = simulate_cohn_method6(5000.0, solubility_closure=sol_closure)

    for res in (kn, kn_wash, cohn):
        k = res.kpis
        e = compute_plant_economics(res)
        print(
            f"\n=== {k.process_name} ===\n"
            f"  Conservation err : {res.conservation.max_relative_error:.2e}\n"
            f"  Albumin          : {k.albumin_yield_pct:.1f}% yield @ {k.albumin_purity_pct:.2f}% purity ({k.albumin_recovered_kg:.1f} kg)\n"
            f"  IgG              : {k.igg_yield_pct:.1f}% yield @ {k.igg_purity_pct:.2f}% purity ({k.igg_recovered_kg:.1f} kg)\n"
            f"  Gross 95% EtOH   : {k.gross_ethanol_added_l_per_l_plasma:.3f} L/L plasma | Steam: {k.distillation_steam_kg:,.0f} kg\n"
            f"  Cycle & Margin   : {k.critical_path_hours:.1f} hr critical path | ${e.net_margin_usd_per_l_plasma:.2f}/L (${e.annual_net_margin_m_usd:.1f}M/yr)"
        )

    # 2. Audit non-ideal volume contraction dosing error
    print("\n=== Naive Volumetric vs. Exact Gravimetric Ethanol Dosing Audit ===")
    print(
        audit_naive_vs_gravimetric_dosing(5000.0, solubility_closure=sol_closure).to_string(
            index=False
        )
    )

    # 3. Generate complete visual + interactive HTML engineering dossier
    out_dir = Path("reports/plant_dossier")
    artifacts = generate_engineering_dossier(
        out_dir=out_dir,
        plasma_volume_l=5000.0,
        qbd_samples=200,
        solubility_closure=sol_closure,
        pbe_surrogate=pbe_surr,
    )
    print(f"\nGenerated {len(artifacts)} engineering dossier files in {out_dir.resolve()}.")


if __name__ == "__main__":
    main()
