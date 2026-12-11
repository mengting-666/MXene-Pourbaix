#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for candidate in [
    os.path.join(PARENT, "2D-Pourbaix"),
    os.path.join(PARENT, "3D-Pourbaix"),
    PARENT,
]:
    if os.path.isdir(candidate) and candidate not in sys.path:
        sys.path.insert(0, candidate)
if HERE in sys.path:
    sys.path.remove(HERE)
sys.path.insert(0, HERE)

from plot_she_rhe_pourbaix_3d import (  # noqa: E402
    XLSX_FILE,
    NP_H,
    NORMALIZE_Z_PER_SITE,
    T,
    eps0,
    kB_eV,
    ln10,
    read_xlsx_raw,
    extract_params,
    add_g0_to_states,
    find_header_row,
    normalized_state_label,
    pretty_fraction_label,
    to_float,
    legend_to_mn,
    legend_to_oh_count,
    e_from_urhe,
    g_cor,
    assign_group_colors,
    set_plot_style,
    write_g_columns_to_workbook,
)


SOLVATION_VALUES = [0.0, -0.3, -0.5]
OUT_PREFIX = "SHE-RHE-pourbaix-1D-all-species-solvation"
COMBINED_PREFIX = "SHE-RHE-pourbaix-1D-all-species-solvation-combined"
PH_FIXED = 0.0
kBT = kB_eV * T


def solv_tag(value):
    if abs(value) < 1e-12:
        return "0"
    return str(value).replace("-", "minus").replace(".", "p")


def parse_states_1d(raw, params):
    header_row = find_header_row(raw)
    header = raw.iloc[header_row].astype(str).tolist()
    columns = {str(name).strip().lower(): idx for idx, name in enumerate(header)}
    energy_col = columns.get("energy (ev)")
    required = ["state", "energy (ev)", "miu", "alpha", "legend"]
    missing = [name for name in required if name not in columns]
    if missing:
        raise RuntimeError("Unified data table is missing columns: " + ", ".join(missing))

    rows = []
    for _, row in raw.iloc[header_row + 1:].iterrows():
        legend = normalized_state_label(row.iloc[columns["state"]])
        if legend is None:
            continue
        gtot = to_float(row.iloc[energy_col])
        if np.isnan(gtot):
            continue
        miu = to_float(row.iloc[columns["miu"]])
        alpha = to_float(row.iloc[columns["alpha"]])
        rows.append({
            "Legend": legend,
            "Label": pretty_fraction_label(row.iloc[columns["legend"]]),
            "Gtot": gtot,
            "miu": 0.0 if np.isnan(miu) else miu,
            "alpha": 0.0 if np.isnan(alpha) else alpha,
        })

    states = pd.DataFrame(rows).drop_duplicates("Legend").reset_index(drop=True)
    pristine = pd.DataFrame([{"Legend": "Pristine", "Label": "Pristine", "Gtot": params["Eslab"], "miu": 0.0, "alpha": 0.0}])
    return pd.concat([pristine, states], ignore_index=True)


def calculate_all_species_lines(states, params):
    legends = states["Legend"].tolist()
    gtot = states["Gtot"].to_numpy(float)
    miu = states["miu"].to_numpy(float)
    alpha = states["alpha"].to_numpy(float)

    mn = np.array([legend_to_mn(legend) for legend in legends], dtype=float)
    m_arr, n_arr = mn[:, 0], mn[:, 1]
    oh_count_arr = np.array([legend_to_oh_count(legend) for legend in legends], dtype=float)
    q = 2 * m_arr - n_arr

    u = np.linspace(params["U_MIN"], params["U_MAX"], 600)
    base = (
        gtot
        - params["Eslab"]
        - m_arr * params["G_H2O"]
        + oh_count_arr * params["solv_HO"]
    )

    g_she = base[:, None] + q[:, None] * (0.5 * params["G_H2"] - u[None, :])

    g_rhe = base[:, None] + q[:, None] * (0.5 * params["G_H2"] - u[None, :])
    ch_si = params["CH_uF_cm2"] * 1e-6 / 1e-4
    e_rhe = e_from_urhe(u, PH_FIXED, ch_si, params["eps_r"], params["U_PZC"])
    g_rhe = g_cor(g_rhe, miu[:, None], alpha[:, None], e_rhe[None, :])

    if NORMALIZE_Z_PER_SITE:
        g_she = g_she / params["n_sites"]
        g_rhe = g_rhe / params["n_sites"]

    return u, g_she, g_rhe


def contiguous_segments(x, winners):
    segments = []
    start = 0
    for idx in range(1, len(winners)):
        if winners[idx] != winners[start]:
            segments.append((start, idx - 1, int(winners[start])))
            start = idx
    segments.append((start, len(winners) - 1, int(winners[start])))
    return segments


def plot_panel(ax, u, g_stack, colors, title, xlabel, ylabel):
    for idx in range(g_stack.shape[0]):
        ax.plot(u, g_stack[idx], color=colors[idx], lw=1.35, alpha=0.76)

    winners = np.argmin(g_stack, axis=0)
    envelope = np.take_along_axis(g_stack, winners[None, :], axis=0)[0]
    ax.plot(u, envelope, color="#b0b0b0", lw=1.0, alpha=0.70, zorder=5, label=r"Stable (min $\Delta G$)")

    y_min = float(np.nanmin(g_stack))
    y_max = float(np.nanmax(g_stack))
    y_span = max(y_max - y_min, 1e-9)
    marker_y = y_min - 0.045 * y_span
    for start, end, winner in contiguous_segments(u, winners):
        ax.hlines(
            marker_y,
            u[start],
            u[end],
            color=colors[winner],
            lw=5.5,
            alpha=0.95,
            clip_on=False,
        )

    ax.set_title(title, pad=10, fontsize=20)
    ax.set_xlabel(xlabel, fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.set_xlim(u[0], u[-1])
    ax.set_ylim(y_min - 0.10 * y_span, y_max + 0.04 * y_span)
    ax.tick_params(axis="both", labelsize=20)
    ax.grid(False)
    return winners, envelope


def write_profile_csv(path, u, states, g_she, g_rhe, win_she, win_rhe):
    labels = states["Label"].tolist()
    legends = states["Legend"].tolist()
    data = {
        "U_V": u,
        "SHE_stable_legend": [legends[idx] for idx in win_she],
        "SHE_stable_label": [labels[idx] for idx in win_she],
        "SHE_min_G": np.take_along_axis(g_she, win_she[None, :], axis=0)[0],
        "RHE_stable_legend": [legends[idx] for idx in win_rhe],
        "RHE_stable_label": [labels[idx] for idx in win_rhe],
        "RHE_min_G": np.take_along_axis(g_rhe, win_rhe[None, :], axis=0)[0],
    }
    for idx, legend in enumerate(legends):
        safe = legend.replace("+", "plus").replace("-", "_")
        data[f"SHE_G_{safe}"] = g_she[idx]
        data[f"RHE_G_{safe}"] = g_rhe[idx]
    try:
        pd.DataFrame(data).to_csv(path, index=False, encoding="utf-8-sig")
    except PermissionError:
        root, ext = os.path.splitext(path)
        alt_path = f"{root}-updated{ext}"
        pd.DataFrame(data).to_csv(alt_path, index=False, encoding="utf-8-sig")
        print(f"[WARN] {path} is locked; saved as {alt_path}")


def write_summary(path, params, states, win_she, win_rhe):
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()

    def block(name, winners):
        used = sorted(np.unique(winners).astype(int), key=lambda idx: legends[idx])
        lines = [f"[{name}]", f"Appearing stable states along U: {len(used)}"]
        for start, end, winner in contiguous_segments(
            np.linspace(params["U_MIN"], params["U_MAX"], len(winners)), winners
        ):
            lines.append(
                f"  U {params['U_MIN'] + (params['U_MAX'] - params['U_MIN']) * start / (len(winners) - 1): .3f}"
                f" to {params['U_MIN'] + (params['U_MAX'] - params['U_MIN']) * end / (len(winners) - 1): .3f} V:"
                f" {legends[winner]}  {labels[winner]}"
            )
        return lines

    unit = "eV per surface site" if NORMALIZE_Z_PER_SITE else "eV per modeled surface cell"
    lines = [
        "1D all-species Pourbaix free-energy lines",
        "Source workflow = plot_all_species_surfaces_3d.py",
        f"Input workbook = {os.path.join(HERE, XLSX_FILE)}",
        "Input note = 1D can be generated even when miu and alpha are blank; blank values are treated as 0",
        "pH dependence = not included",
        f"fixed pH used only inside the inherited RHE electric-field correction = {PH_FIXED:.2f}",
        f"U range = {params['U_MIN']:.2f} to {params['U_MAX']:.2f} V",
        f"energy normalization = {unit}",
        "colored lines = all parsed surface species",
        "gray line = minimum free-energy envelope at each potential",
        "colored bar below each panel = thermodynamically stable state along U",
        "",
    ]
    lines.extend(block("SHE", win_she))
    lines.append("")
    lines.extend(block("RHE + electric-field correction", win_rhe))
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except PermissionError:
        root, ext = os.path.splitext(path)
        alt_path = f"{root}-updated{ext}"
        with open(alt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[WARN] {path} is locked; saved as {alt_path}")


def write_readme(path):
    lines = [
        "# 1D Pourbaix outputs",
        "",
        "This folder contains a 1D potential-line version derived from `../plot_all_species_surfaces_3d.py`.",
        "The script reads the shared processed workbook `SHE-RHE-pourbaix-diagram-all.xlsx` from the parent folder.",
        "The formulas, SHE/RHE electric-field correction, solvation correction, color grouping, and per-site normalization are kept unchanged.",
        "",
        "`miu` and `alpha` can be left blank for a 1D-only table. Blank values are treated as `0`, so the SHE lines are unaffected and the inherited RHE electric-field correction simply has no dipole/polarizability term for those entries.",
        "pH is not scanned in this 1D plot. The SHE panel uses the pH-independent `G = base + q(0.5G_H2 - U_SHE)` form, matching the older 1D reference script. The RHE panel uses the same electric-field correction inherited from the 3D workflow, with `pH = 0.00` only where the inherited field expression requires a scalar pH.",
        "",
        "Files:",
        "- `plot_all_species_profiles_1d.py`: reproducible plotting script.",
        "- `SHE-RHE-pourbaix-1D-all-species-solvation-0/minus0p3/minus0p5.jpg/.svg`: single solvation-correction figure outputs.",
        "- `SHE-RHE-pourbaix-1D-all-species-solvation-combined.jpg/.svg`: 3-row combined figure.",
        "- `*-data.csv`: potential grid, all species energies, and stable states.",
        "- `*-stable-states.txt`: text summary of stable potential regions.",
        "- `SHE-RHE-pourbaix-diagram-all-with-G-solvation-*.xlsx`: input table copied with computed `G (eV)` and `G/n_sites (eV/site)` columns.",
        "",
    ]
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    except PermissionError:
        root, ext = os.path.splitext(path)
        alt_path = f"{root}-updated{ext}"
        with open(alt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[WARN] {path} is locked; saved as {alt_path}")


def variant_data(raw, base_params, solv_value):
    params = dict(base_params)
    params["solv_HO"] = float(solv_value)
    states = add_g0_to_states(parse_states_1d(raw, params), params)
    legends = states["Legend"].tolist()
    colors = assign_group_colors(legends)
    u, g_she, g_rhe = calculate_all_species_lines(states, params)
    return params, states, colors, u, g_she, g_rhe


def legend_handles(states, colors):
    labels = states["Label"].tolist()
    line_handle = Line2D([0], [0], color="#b0b0b0", lw=1.0, alpha=0.70, label=r"Stable (min $\Delta G$)")
    species_handles = [
        Patch(facecolor=colors[idx], edgecolor="none", alpha=0.76, label=labels[idx])
        for idx in range(len(labels))
    ]
    return [line_handle] + species_handles


def save_figure_all_formats(fig, stem, leg):
    for ext, kwargs in {
        "jpg": {"dpi": 300},
        "svg": {},
    }.items():
        out_path = f"{stem}.{ext}"
        try:
            fig.savefig(out_path, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12, **kwargs)
        except PermissionError:
            alt_path = f"{stem}-updated.{ext}"
            fig.savefig(alt_path, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12, **kwargs)
            print(f"[WARN] {out_path} is locked; saved as {alt_path}")


def save_single_variant(raw, base_params, xlsx_path, solv_value):
    params, states, colors, u, g_she, g_rhe = variant_data(raw, base_params, solv_value)
    unit = "eV/site" if NORMALIZE_Z_PER_SITE else "eV/cell"
    stem = f"{OUT_PREFIX}-{solv_tag(solv_value)}"
    suffix = f"solv(*OH) = {solv_value:g} eV"

    fig, axes = plt.subplots(1, 2, figsize=(24.0, 7.2), sharex=True)
    win_she, _ = plot_panel(
        axes[0],
        u,
        g_she,
        colors,
        f"SHE-dependent, {suffix}",
        r"$U_{\mathrm{SHE}}$ (V)",
        rf"$\Delta G$ ({unit})",
    )
    win_rhe, _ = plot_panel(
        axes[1],
        u,
        g_rhe,
        colors,
        f"RHE-dependent, {suffix}",
        r"$U_{\mathrm{RHE}}$ (V)",
        rf"$\Delta G$ ({unit})",
    )
    axes[0].text(-0.08, 1.00, "(a)", transform=axes[0].transAxes, fontsize=20, va="bottom")
    axes[1].text(-0.08, 1.00, "(b)", transform=axes[1].transAxes, fontsize=20, va="bottom")

    leg = fig.legend(
        handles=legend_handles(states, colors),
        loc="center left",
        bbox_to_anchor=(0.76, 0.5),
        frameon=False,
        fontsize=20,
        labelspacing=0.28,
        ncol=2,
        columnspacing=0.95,
    )

    fig.suptitle(f"1D Pourbaix Free-Energy Lines for All Species, {suffix}", y=0.982, fontsize=20)
    fig.tight_layout(rect=[0.045, 0.0, 0.72, 0.94])
    save_figure_all_formats(fig, stem, leg)
    plt.close(fig)

    write_profile_csv(f"{stem}-data.csv", u, states, g_she, g_rhe, win_she, win_rhe)
    write_summary(f"{stem}-stable-states.txt", params, states, win_she, win_rhe)

    out_xlsx = f"SHE-RHE-pourbaix-diagram-all-with-G-solvation-{solv_tag(solv_value)}.xlsx"
    try:
        write_g_columns_to_workbook(xlsx_path, out_xlsx, states, params)
    except PermissionError:
        root, ext = os.path.splitext(out_xlsx)
        alt_xlsx = f"{root}-updated{ext}"
        write_g_columns_to_workbook(xlsx_path, alt_xlsx, states, params)
        print(f"[WARN] {out_xlsx} is locked; saved as {alt_xlsx}")
        out_xlsx = alt_xlsx
    return stem, out_xlsx


def save_combined(raw, base_params):
    unit = "eV/site" if NORMALIZE_Z_PER_SITE else "eV/cell"
    fig, axes = plt.subplots(3, 2, figsize=(24.0, 18.0), sharex=True)
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    legend_source = None

    for row, solv_value in enumerate(SOLVATION_VALUES):
        params, states, colors, u, g_she, g_rhe = variant_data(raw, base_params, solv_value)
        suffix = f"solv(*OH) = {solv_value:g} eV"
        ax_she = axes[row, 0]
        ax_rhe = axes[row, 1]
        plot_panel(
            ax_she,
            u,
            g_she,
            colors,
            f"SHE-dependent, {suffix}",
            r"$U_{\mathrm{SHE}}$ (V)",
            rf"$\Delta G$ ({unit})",
        )
        plot_panel(
            ax_rhe,
            u,
            g_rhe,
            colors,
            f"RHE-dependent, {suffix}",
            r"$U_{\mathrm{RHE}}$ (V)",
            rf"$\Delta G$ ({unit})",
        )
        ax_she.text(-0.08, 1.00, panel_labels[row * 2], transform=ax_she.transAxes, fontsize=20, va="bottom")
        ax_rhe.text(-0.08, 1.00, panel_labels[row * 2 + 1], transform=ax_rhe.transAxes, fontsize=20, va="bottom")
        if legend_source is None:
            legend_source = (states, colors)

    leg = fig.legend(
        handles=legend_handles(*legend_source),
        loc="center left",
        bbox_to_anchor=(0.76, 0.5),
        frameon=False,
        fontsize=20,
        labelspacing=0.28,
        ncol=2,
        columnspacing=0.95,
    )
    fig.suptitle("1D Pourbaix Free-Energy Lines for All Species with Solvation Correction", y=0.992, fontsize=20)
    fig.tight_layout(rect=[0.045, 0.0, 0.72, 0.98])
    save_figure_all_formats(fig, COMBINED_PREFIX, leg)
    plt.close(fig)
    write_combined_summary(raw, base_params)


def write_combined_summary(raw, base_params):
    lines = [
        "1D all-species Pourbaix solvation variants",
        "Stable-state summary from minimum adsorbate-formation free energy along potential",
        "pH dependence = not included",
        f"fixed pH used only inside inherited RHE electric-field correction = {PH_FIXED:.2f}",
        "",
    ]
    for solv_value in SOLVATION_VALUES:
        params, states, colors, u, g_she, g_rhe = variant_data(raw, base_params, solv_value)
        win_she = np.argmin(g_she, axis=0)
        win_rhe = np.argmin(g_rhe, axis=0)
        tmp_path = f"{COMBINED_PREFIX}-tmp.txt"
        write_summary(tmp_path, params, states, win_she, win_rhe)
        with open(tmp_path, "r", encoding="utf-8") as f:
            summary = f.read().strip()
        os.remove(tmp_path)
        lines.append(f"[solv(*OH) = {solv_value:g} eV]")
        lines.append(summary)
        lines.append("")
    out_path = f"{COMBINED_PREFIX}-stable-states.txt"
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines).rstrip() + "\n")
    except PermissionError:
        alt_path = f"{COMBINED_PREFIX}-stable-states-updated.txt"
        with open(alt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines).rstrip() + "\n")
        print(f"[WARN] {out_path} is locked; saved as {alt_path}")


def main():
    set_plot_style()
    os.chdir(HERE)

    xlsx_path = os.path.join(HERE, XLSX_FILE)
    if not os.path.isfile(xlsx_path):
        raise SystemExit(f"[ERROR] File not found: {xlsx_path}")

    raw = read_xlsx_raw(xlsx_path)
    base_params = extract_params(raw)

    stems = []
    xlsx_outputs = []
    for solv_value in SOLVATION_VALUES:
        stem, out_xlsx = save_single_variant(raw, base_params, xlsx_path, solv_value)
        stems.append(stem)
        xlsx_outputs.append(out_xlsx)
    save_combined(raw, base_params)
    write_readme("README.md")



if __name__ == "__main__":
    main()


