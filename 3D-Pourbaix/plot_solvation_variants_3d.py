#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_she_rhe_pourbaix_3d import (
    XLSX_FILE,
    NORMALIZE_Z_PER_SITE,
    read_xlsx_raw,
    extract_params,
    parse_states,
    add_g0_to_states,
    calculate_grids,
    assign_group_colors,
    set_plot_style,
    write_state_summary,
)


SOLVATION_VALUES = [0.0, -0.3, -0.5]
OUT_PREFIX = "SHE-RHE-pourbaix-3D-solvation"
COMBINED_PREFIX = "SHE-RHE-pourbaix-3D-solvation-combined"


def solv_tag(value):
    if abs(value) < 1e-12:
        return "0"
    return str(value).replace("-", "minus").replace(".", "p")


def add_surface(ax, ph_grid, u_grid, z_grid, winners, colors, title, ylabel, panel_label):
    facecolors = np.array([plt.matplotlib.colors.to_rgba(color) for color in colors])[winners]
    ax.plot_surface(
        ph_grid,
        u_grid,
        z_grid,
        facecolors=facecolors,
        rstride=3,
        cstride=3,
        linewidth=0.18,
        edgecolor=(0.72, 0.72, 0.72, 0.42),
        antialiased=True,
        shade=False,
    )

    z_min = np.nanmin(z_grid)
    z_max = np.nanmax(z_grid)
    z_pad = max(0.08, 0.08 * (z_max - z_min))
    ax.set_xlabel("pH", labelpad=9)
    ax.set_ylabel(ylabel, labelpad=9)
    z_unit = "eV/site" if NORMALIZE_Z_PER_SITE else "eV/cell"
    ax.set_zlabel(r"$\Delta G$" + f" ({z_unit})", labelpad=9)
    ax.set_title(title, pad=14)
    ax.set_xlim(np.nanmin(ph_grid), np.nanmax(ph_grid))
    ax.set_ylim(np.nanmin(u_grid), np.nanmax(u_grid))
    ax.set_zlim(z_min - z_pad, z_max)
    ax.view_init(elev=27, azim=-48)
    ax.tick_params(axis="both", which="major", pad=2)
    ax.text2D(0.02, 1.02, panel_label, transform=ax.transAxes, fontsize=17)


def variant_data(raw, base_params, solv_value):
    params = dict(base_params)
    params["solv_HO"] = float(solv_value)
    states = add_g0_to_states(parse_states(raw, params), params)
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    colors = assign_group_colors(legends)
    ph, u, ph_grid, u_grid, z_she, win_she, z_rhe, win_rhe = calculate_grids(states, params)
    return params, states, labels, colors, ph_grid, u_grid, z_she, win_she, z_rhe, win_rhe


def save_single_variant(raw, base_params, solv_value):
    params, states, labels, colors, ph_grid, u_grid, z_she, win_she, z_rhe, win_rhe = variant_data(
        raw, base_params, solv_value
    )

    fig = plt.figure(figsize=(14.0, 6.6))
    ax_she = fig.add_subplot(1, 2, 1, projection="3d")
    ax_rhe = fig.add_subplot(1, 2, 2, projection="3d")

    suffix = f"solv(*OH) = {solv_value:g} eV"
    add_surface(ax_she, ph_grid, u_grid, z_she, win_she, colors, f"SHE-dependent, {suffix}", r"$U_{\mathrm{SHE}}$ (V)", "(a)")
    add_surface(ax_rhe, ph_grid, u_grid, z_rhe, win_rhe, colors, f"RHE-dependent, {suffix}", r"$U_{\mathrm{RHE}}$ (V)", "(b)")

    used = sorted(set(np.unique(win_she).astype(int)).union(set(np.unique(win_rhe).astype(int))), key=lambda idx: states["Legend"].iloc[idx])
    handles = [Patch(facecolor=colors[idx], edgecolor="none", label=labels[idx]) for idx in used]
    leg = fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.93, 0.5),
        frameon=False,
        fontsize=17,
        labelspacing=0.55,
    )

    fig.suptitle(f"3D Pourbaix Stable Free-Energy Surfaces, {suffix}", y=0.98, fontsize=17)
    fig.tight_layout(rect=[0.0, 0.0, 0.91, 0.96])

    stem = f"{OUT_PREFIX}-{solv_tag(solv_value)}"
    fig.savefig(f"{stem}.jpg", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    fig.savefig(f"{stem}.svg", bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    plt.close(fig)
    write_state_summary(f"{stem}-stable-states.txt", states, win_she, win_rhe)
    return stem


def save_combined(raw, base_params):
    fig = plt.figure(figsize=(14.2, 17.0))
    legend_items = {}
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    label_idx = 0

    for row, solv_value in enumerate(SOLVATION_VALUES):
        params, states, labels, colors, ph_grid, u_grid, z_she, win_she, z_rhe, win_rhe = variant_data(
            raw, base_params, solv_value
        )
        suffix = f"solv(*OH) = {solv_value:g} eV"

        ax_she = fig.add_subplot(3, 2, row * 2 + 1, projection="3d")
        ax_rhe = fig.add_subplot(3, 2, row * 2 + 2, projection="3d")
        add_surface(
            ax_she,
            ph_grid,
            u_grid,
            z_she,
            win_she,
            colors,
            f"SHE-dependent, {suffix}",
            r"$U_{\mathrm{SHE}}$ (V)",
            panel_labels[label_idx],
        )
        label_idx += 1
        add_surface(
            ax_rhe,
            ph_grid,
            u_grid,
            z_rhe,
            win_rhe,
            colors,
            f"RHE-dependent, {suffix}",
            r"$U_{\mathrm{RHE}}$ (V)",
            panel_labels[label_idx],
        )
        label_idx += 1

        used = sorted(
            set(np.unique(win_she).astype(int)).union(set(np.unique(win_rhe).astype(int))),
            key=lambda idx: states["Legend"].iloc[idx],
        )
        for idx in used:
            legend_items[states["Legend"].iloc[idx]] = (colors[idx], labels[idx])

    all_handles = [
        Patch(facecolor=color, edgecolor="none", label=label)
        for _, (color, label) in sorted(legend_items.items(), key=lambda item: item[0])
    ]
    leg = fig.legend(
        handles=all_handles,
        loc="center left",
        bbox_to_anchor=(0.91, 0.5),
        frameon=False,
        fontsize=17,
        labelspacing=0.55,
    )
    fig.suptitle("3D Pourbaix Stable Free-Energy Surfaces with Solvation Correction", y=0.992, fontsize=17)
    fig.tight_layout(rect=[0.0, 0.0, 0.89, 0.985])
    fig.savefig(f"{COMBINED_PREFIX}.jpg", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    fig.savefig(f"{COMBINED_PREFIX}.svg", bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    plt.close(fig)

    lines = [
        "3D stable-surface Pourbaix solvation variants",
        "z-axis = minimum adsorbate-formation free energy at each pH/potential point",
        "z-axis normalization = eV per surface site",
        "surface color = thermodynamically stable surface state",
        "",
    ]
    for solv_value in SOLVATION_VALUES:
        params, states, labels, colors, ph_grid, u_grid, z_she, win_she, z_rhe, win_rhe = variant_data(
            raw, base_params, solv_value
        )
        tmp_path = f"{COMBINED_PREFIX}-tmp.txt"
        write_state_summary(tmp_path, states, win_she, win_rhe)
        with open(tmp_path, "r", encoding="utf-8") as f:
            summary = f.read().strip()
        os.remove(tmp_path)
        lines.append(f"[solv(*OH) = {solv_value:g} eV]")
        lines.append(summary)
        lines.append("")
    with open(f"{COMBINED_PREFIX}-stable-states.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


def main():
    set_plot_style()
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)

    if not os.path.isfile(XLSX_FILE):
        raise SystemExit(f"[ERROR] File not found: {XLSX_FILE}")

    raw = read_xlsx_raw(XLSX_FILE)
    base_params = extract_params(raw)

    stems = []
    for solv_value in SOLVATION_VALUES:
        stems.append(save_single_variant(raw, base_params, solv_value))
    save_combined(raw, base_params)



if __name__ == "__main__":
    main()


