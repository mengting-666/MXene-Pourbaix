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
    SHEET_NAME,
    NP_H,
    NP_U,
    NORMALIZE_Z_PER_SITE,
    T,
    eps0,
    kB_eV,
    ln10,
    read_xlsx_raw,
    extract_params,
    parse_states,
    add_g0_to_states,
    legend_to_mn,
    legend_to_oh_count,
    e_from_urhe,
    g_cor,
    assign_group_colors,
    set_plot_style,
)


OUT_PNG = "SHE-RHE-pourbaix-3D-all-species-surfaces.png"
OUT_PDF = "SHE-RHE-pourbaix-3D-all-species-surfaces.pdf"
OUT_SVG = "SHE-RHE-pourbaix-3D-all-species-surfaces.svg"

kBT = kB_eV * T


def calculate_all_species_grids(states, params):
    legends = states["Legend"].tolist()
    gtot = states["Gtot"].to_numpy(float)
    miu = states["miu"].to_numpy(float)
    alpha = states["alpha"].to_numpy(float)

    mn = np.array([legend_to_mn(legend) for legend in legends], dtype=float)
    m_arr, n_arr = mn[:, 0], mn[:, 1]
    oh_count_arr = np.array([legend_to_oh_count(legend) for legend in legends], dtype=float)
    q = (2 * m_arr - n_arr)[:, None, None]

    ph = np.linspace(params["PH_MIN"], params["PH_MAX"], NP_H)
    u = np.linspace(params["U_MIN"], params["U_MAX"], NP_U)
    ph_grid, u_grid = np.meshgrid(ph, u, indexing="xy")

    base = (
        gtot[:, None, None]
        - params["Eslab"]
        - m_arr[:, None, None] * params["G_H2O"]
        + oh_count_arr[:, None, None] * params["solv_HO"]
    )

    g_she = base + q * (0.5 * params["G_H2"] - u_grid[None, :, :] - kBT * ln10 * ph_grid[None, :, :])

    g_rhe = base + q * (0.5 * params["G_H2"] - u_grid[None, :, :])
    ch_si = params["CH_uF_cm2"] * 1e-6 / 1e-4
    e_rhe = e_from_urhe(u_grid, ph_grid, ch_si, params["eps_r"], params["U_PZC"])
    g_rhe = g_cor(g_rhe, miu[:, None, None], alpha[:, None, None], e_rhe[None, :, :])

    if NORMALIZE_Z_PER_SITE:
        g_she = g_she / params["n_sites"]
        g_rhe = g_rhe / params["n_sites"]

    return ph_grid, u_grid, g_she, g_rhe


def plot_species_panel(ax, ph_grid, u_grid, g_stack, colors, title, ylabel):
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


def main():
    set_plot_style()
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)

    if not os.path.isfile(XLSX_FILE):
        raise SystemExit(f"[ERROR] File not found: {XLSX_FILE}")

    raw = read_xlsx_raw(XLSX_FILE)
    params = extract_params(raw)
    states = add_g0_to_states(parse_states(raw, params), params)
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    colors = assign_group_colors(legends)

    ph_grid, u_grid, g_she, g_rhe = calculate_all_species_grids(states, params)

    fig = plt.figure(figsize=(15.2, 6.8))
    ax_she = fig.add_subplot(1, 2, 1, projection="3d")
    ax_rhe = fig.add_subplot(1, 2, 2, projection="3d")

    plot_species_panel(ax_she, ph_grid, u_grid, g_she, colors, "SHE-dependent", r"$U_{\mathrm{SHE}}$ (V)")
    plot_species_panel(ax_rhe, ph_grid, u_grid, g_rhe, colors, "RHE-dependent", r"$U_{\mathrm{RHE}}$ (V)")
    ax_she.text2D(0.02, 0.96, "(a)", transform=ax_she.transAxes, fontsize=16, fontweight="bold")
    ax_rhe.text2D(0.02, 0.96, "(b)", transform=ax_rhe.transAxes, fontsize=16, fontweight="bold")

    handles = [
        Patch(facecolor=colors[idx], edgecolor="none", alpha=0.70, label=labels[idx])
        for idx in range(len(labels))
    ]
    leg = fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.91, 0.5),
        frameon=False,
        fontsize=7,
        labelspacing=0.38,
        ncol=2,
        columnspacing=0.9,
    )

    fig.suptitle("3D Pourbaix Free-Energy Surfaces for All Species", y=0.98, fontsize=14)
    fig.tight_layout(rect=[0.0, 0.0, 0.88, 0.96])
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    fig.savefig(OUT_PDF, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    fig.savefig(OUT_SVG, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    plt.close(fig)

    z_unit = "eV/site" if NORMALIZE_Z_PER_SITE else "eV/cell"


if __name__ == "__main__":
    main()
