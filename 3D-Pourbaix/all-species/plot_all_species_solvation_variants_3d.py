#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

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
from plot_all_species_surfaces_3d import calculate_all_species_grids


SOLVATION_VALUES = [0.0, -0.3, -0.5]
OUT_PREFIX = "SHE-RHE-pourbaix-3D-all-species-solvation"
COMBINED_PREFIX = "SHE-RHE-pourbaix-3D-all-species-solvation-combined"


def solv_tag(value):
    if abs(value) < 1e-12:
        return "0"
    return str(value).replace("-", "minus").replace(".", "p")


def variant_data(raw, base_params, solv_value):
    params = dict(base_params)
    params["solv_HO"] = float(solv_value)
    states = add_g0_to_states(parse_states(raw, params), params)
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    colors = assign_group_colors(legends)
    ph_grid, u_grid, g_she, g_rhe = calculate_all_species_grids(states, params)
    return params, states, labels, colors, ph_grid, u_grid, g_she, g_rhe


def plot_species_panel(ax, ph_grid, u_grid, g_stack, colors, title, ylabel, panel_label):
    z_min = np.nanmin(g_stack)
    z_max = np.nanmax(g_stack)
    z_pad = max(0.08, 0.04 * (z_max - z_min))

    for idx in range(g_stack.shape[0]):
        ax.plot_surface(
            ph_grid,
            u_grid,
            g_stack[idx],
            rstride=6,
            cstride=6,
            color=colors[idx],
            alpha=0.34,
            linewidth=0.16,
            edgecolor=(0.70, 0.70, 0.70, 0.34),
            antialiased=True,
            shade=False,
        )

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


def save_single_variant(raw, base_params, solv_value):
    params, states, labels, colors, ph_grid, u_grid, g_she, g_rhe = variant_data(raw, base_params, solv_value)

    fig = plt.figure(figsize=(15.2, 6.8))
    ax_she = fig.add_subplot(1, 2, 1, projection="3d")
    ax_rhe = fig.add_subplot(1, 2, 2, projection="3d")

    suffix = f"solv(*OH) = {solv_value:g} eV"
    plot_species_panel(ax_she, ph_grid, u_grid, g_she, colors, f"SHE-dependent, {suffix}", r"$U_{\mathrm{SHE}}$ (V)", "(a)")
    plot_species_panel(ax_rhe, ph_grid, u_grid, g_rhe, colors, f"RHE-dependent, {suffix}", r"$U_{\mathrm{RHE}}$ (V)", "(b)")

    handles = [
        Patch(facecolor=colors[idx], edgecolor="none", alpha=0.70, label=labels[idx])
        for idx in range(len(labels))
    ]
    leg = fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.91, 0.5),
        frameon=False,
        fontsize=17,
        labelspacing=0.38,
        ncol=2,
        columnspacing=0.9,
    )

    fig.suptitle(f"3D Pourbaix Free-Energy Surfaces for All Species, {suffix}", y=0.98, fontsize=17)
    fig.tight_layout(rect=[0.0, 0.0, 0.88, 0.96])
    stem = f"{OUT_PREFIX}-{solv_tag(solv_value)}"
    fig.savefig(f"{stem}.jpg", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    fig.savefig(f"{stem}.svg", bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    plt.close(fig)

    _, _, _, _, _, win_she, _, win_rhe = calculate_grids(states, params)
    write_state_summary(f"{stem}-stable-states.txt", states, win_she, win_rhe)
    return stem


def save_combined(raw, base_params):
    fig = plt.figure(figsize=(15.2, 17.2))
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    label_idx = 0
    legend_handles = None

    for row, solv_value in enumerate(SOLVATION_VALUES):
        params, states, labels, colors, ph_grid, u_grid, g_she, g_rhe = variant_data(raw, base_params, solv_value)
        suffix = f"solv(*OH) = {solv_value:g} eV"

        ax_she = fig.add_subplot(3, 2, row * 2 + 1, projection="3d")
        ax_rhe = fig.add_subplot(3, 2, row * 2 + 2, projection="3d")
        plot_species_panel(
            ax_she,
            ph_grid,
            u_grid,
            g_she,
            colors,
            f"SHE-dependent, {suffix}",
            r"$U_{\mathrm{SHE}}$ (V)",
            panel_labels[label_idx],
        )
        label_idx += 1
        plot_species_panel(
            ax_rhe,
            ph_grid,
            u_grid,
            g_rhe,
            colors,
            f"RHE-dependent, {suffix}",
            r"$U_{\mathrm{RHE}}$ (V)",
            panel_labels[label_idx],
        )
        label_idx += 1

        if legend_handles is None:
            legend_handles = [
                Patch(facecolor=colors[idx], edgecolor="none", alpha=0.70, label=labels[idx])
                for idx in range(len(labels))
            ]

    leg = fig.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0.91, 0.5),
        frameon=False,
        fontsize=17,
        labelspacing=0.38,
        ncol=2,
        columnspacing=0.9,
    )
    fig.suptitle("3D Pourbaix Free-Energy Surfaces for All Species with Solvation Correction", y=0.992, fontsize=17)
    fig.tight_layout(rect=[0.0, 0.0, 0.88, 0.985])
    fig.savefig(f"{COMBINED_PREFIX}.jpg", dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    fig.savefig(f"{COMBINED_PREFIX}.svg", bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    plt.close(fig)
    write_combined_stable_states(raw, base_params)


def write_combined_stable_states(raw, base_params):
    lines = [
        "3D all-species Pourbaix solvation variants",
        "Stable-state summary from minimum adsorbate-formation free energy at each pH/potential point",
        "z-axis normalization = eV per surface site",
        "",
    ]
    for solv_value in SOLVATION_VALUES:
        params, states, labels, colors, ph_grid, u_grid, g_she, g_rhe = variant_data(raw, base_params, solv_value)
        _, _, _, _, _, win_she, _, win_rhe = calculate_grids(states, params)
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

    xlsx_path = os.path.join(PARENT_DIR, XLSX_FILE)
    if not os.path.isfile(xlsx_path):
        raise SystemExit(f"[ERROR] File not found: {xlsx_path}")

    raw = read_xlsx_raw(xlsx_path)
    base_params = extract_params(raw)

    stems = []
    for solv_value in SOLVATION_VALUES:
        stems.append(save_single_variant(raw, base_params, solv_value))
    save_combined(raw, base_params)



if __name__ == "__main__":
    main()


