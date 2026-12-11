#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LinearSegmentedColormap, to_hex
from matplotlib.patches import Patch
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment


HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
MODULE_DIR_CANDIDATES = [
    PARENT,
    os.path.join(PARENT, "3D-Pourbaix"),
    os.path.join(os.path.dirname(PARENT), "3D-Pourbaix"),
    os.path.join(os.path.dirname(PARENT), "3D"),
]
for module_dir in MODULE_DIR_CANDIDATES:
    if os.path.isfile(os.path.join(module_dir, "plot_she_rhe_pourbaix_3d.py")) and module_dir not in sys.path:
        sys.path.insert(0, module_dir)
        break

from plot_she_rhe_pourbaix_3d import (  # noqa: E402
    XLSX_FILE,
    SHEET_NAME,
    NORMALIZE_Z_PER_SITE,
    T,
    kB_eV,
    ln10,
    read_xlsx_raw,
    extract_params,
    find_header_row,
    pretty_fraction_label,
    to_float,
    e_from_urhe,
    g_cor,
    set_plot_style,
)


SOLVATION_VALUES = [0.0, -0.3, -0.5]
NP_H = 901
NP_U = 901
OUT_PREFIX = "SHE-RHE-pourbaix-2D-solvation"
COMBINED_PREFIX = "SHE-RHE-pourbaix-2D-solvation-combined"
OUT_XLSX_PREFIX = "SHE-RHE-pourbaix-diagram-all-with-G-solvation"
SUMMARY_TXT = "SHE-RHE-pourbaix-2D-solvation-stable-summary.txt"
kBT = kB_eV * T

AXIS_LABEL_SIZE = 13
TICK_LABEL_SIZE = 12
TITLE_SIZE = 14
PANEL_LABEL_SIZE = 16
LEGEND_SIZE = 10
SINGLE_SUPTITLE_SIZE = 15
COMBINED_SUPTITLE_SIZE = 16


def solv_tag(value):
    if abs(value) < 1e-12:
        return "0"
    return str(value).replace("-", "minus").replace(".", "p")


def normalized_state_label(code):
    code = str(code).strip()
    match = re.fullmatch(r"(H|O|OH|Ov)(\d+)", code)
    if match:
        return f"{match.group(1)}-{int(match.group(2))}-9"
    for pattern in [
        r"H-(\d+)-O-(\d+)",
        r"H-(\d+)-OH-(\d+)",
        r"O-(\d+)-OH-(\d+)",
    ]:
        match = re.fullmatch(pattern, code)
        if match:
            prefix = pattern.split(r"-(\d+)")[0]
            middle = "OH" if "-OH-" in pattern else "O"
            if prefix == "O":
                return f"O-{int(match.group(1))}-OH-{int(match.group(2))}"
            return f"H-{int(match.group(1))}-{middle}-{int(match.group(2))}"
    return None


def parse_states(raw, params):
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
        miu = to_float(row.iloc[columns["miu"]])
        alpha = to_float(row.iloc[columns["alpha"]])
        if np.isnan(gtot) or np.isnan(miu) or np.isnan(alpha):
            continue
        rows.append({
            "Legend": legend,
            "Label": pretty_fraction_label(row.iloc[columns["legend"]]),
            "Gtot": gtot,
            "miu": miu,
            "alpha": alpha,
        })

    states = pd.DataFrame(rows).drop_duplicates("Legend").reset_index(drop=True)
    pristine = pd.DataFrame(
        [{"Legend": "Pristine", "Label": "Pristine", "Gtot": params["Eslab"], "miu": 0.0, "alpha": 0.0}]
    )
    return pd.concat([pristine, states], ignore_index=True)


def legend_to_mn(legend):
    if legend == "Pristine":
        return 0.0, 0.0
    match = re.fullmatch(r"(H|O|OH|Ov)-(\d+)-(\d+)", legend)
    if match:
        state_type, count = match.group(1), float(match.group(2))
        if state_type == "H":
            return 0.0, count
        if state_type == "O":
            return count, 0.0
        if state_type == "OH":
            return count, count
        return 0.0, 0.0
    match = re.fullmatch(r"H-(\d+)-O-(\d+)", legend)
    if match:
        return float(match.group(2)), float(match.group(1))
    match = re.fullmatch(r"H-(\d+)-OH-(\d+)", legend)
    if match:
        h_count, oh_count = map(float, match.groups())
        return oh_count, h_count + oh_count
    match = re.fullmatch(r"O-(\d+)-OH-(\d+)", legend)
    if match:
        o_count, oh_count = map(float, match.groups())
        return o_count + oh_count, oh_count
    return 0.0, 0.0


def legend_to_oh_count(legend):
    match = re.fullmatch(r"OH-(\d+)-\d+", legend)
    if match:
        return float(match.group(1))
    match = re.fullmatch(r"(?:H|O)-\d+-OH-(\d+)", legend)
    return float(match.group(1)) if match else 0.0



FIGURE2_COLORS = [
    "#c7d9ad",
    "#62aa7a",
    "#3f8f57",
    "#6ec8c9",
    "#fb9a99",
    "#f9b238",
    "#e47a1f",
    "#c96413",
    "#a75510",
]

GROUP_GRADIENTS = {
    "H": LinearSegmentedColormap.from_list("h_gradient_2d", ["#e4f0e4", "#a8d2b2", "#62aa7a"]),
    "O": LinearSegmentedColormap.from_list("o_gradient_2d", ["#fff0cf", "#ffd27a", "#f9b238"]),
    "OH": LinearSegmentedColormap.from_list("oh_gradient_2d", ["#e3f4f4", "#a8dedd", "#6ec8c9"]),
    "H+O": LinearSegmentedColormap.from_list("h_o_gradient_2d", ["#e9e2f3", "#b7a2d5", "#8064a2"]),
    "H+OH": LinearSegmentedColormap.from_list("h_oh_gradient_2d", ["#e4edf7", "#9db9d5", "#4f81bd"]),
    "O+OH": LinearSegmentedColormap.from_list("o_oh_gradient_2d", ["#ffe0dd", "#ffbbb5", "#fb9a99"]),
    "Ov": LinearSegmentedColormap.from_list("ov_gradient_2d", FIGURE2_COLORS[0:9]),
}


def gradient_colors_for_group(n, cmap):
    if n <= 0:
        return []
    if n == 1:
        return [to_hex(cmap(0.5))]
    return [to_hex(cmap(x)) for x in np.linspace(0.0, 1.0, n)]


def assign_group_colors(legends):
    """
    Use the same colour rule as the 3D script:
        Pristine : black
        H        : custom green gradient
        O        : custom orange gradient
        OH       : custom cyan gradient
        H+O      : custom purple gradient
        H+OH     : custom blue gradient
        O+OH     : custom red gradient
        Ov       : custom grey/figure gradient
    """
    groups = {"H": [], "O": [], "OH": [], "H+O": [], "H+OH": [], "O+OH": [], "Ov": []}
    for idx, legend in enumerate(legends):
        if re.match(r"^H-\d+-O-\d+$", legend):
            groups["H+O"].append(idx)
        elif re.match(r"^H-\d+-OH-\d+$", legend):
            groups["H+OH"].append(idx)
        elif re.match(r"^O-\d+-OH-\d+$", legend):
            groups["O+OH"].append(idx)
        else:
            for group in ["H", "O", "OH", "Ov"]:
                if legend.startswith(group + "-"):
                    groups[group].append(idx)
                    break

    colors = [None] * len(legends)
    for idx, legend in enumerate(legends):
        if legend == "Pristine":
            colors[idx] = "#222222"

    for group, idx_list in groups.items():
        for idx, color in zip(idx_list, gradient_colors_for_group(len(idx_list), GROUP_GRADIENTS[group])):
            colors[idx] = color

    return [color if color is not None else "#999999" for color in colors]

def calculate_winner_grids(states, params):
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
    win_she = np.argmin(g_she, axis=0).astype(int)
    min_she = np.take_along_axis(g_she, win_she[None, :, :], axis=0)[0]

    g_rhe = base + q * (0.5 * params["G_H2"] - u_grid[None, :, :])
    ch_si = params["CH_uF_cm2"] * 1e-6 / 1e-4
    e_rhe = e_from_urhe(u_grid, ph_grid, ch_si, params["eps_r"], params["U_PZC"])
    g_rhe = g_cor(g_rhe, miu[:, None, None], alpha[:, None, None], e_rhe[None, :, :])
    win_rhe = np.argmin(g_rhe, axis=0).astype(int)
    min_rhe = np.take_along_axis(g_rhe, win_rhe[None, :, :], axis=0)[0]

    if NORMALIZE_Z_PER_SITE:
        min_she = min_she / params["n_sites"]
        min_rhe = min_rhe / params["n_sites"]

    return ph, u, win_she, win_rhe, min_she, min_rhe


def build_legend_handles(states, colors, win_she, win_rhe):
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    used = sorted(
        set(np.unique(win_she).astype(int)).union(set(np.unique(win_rhe).astype(int))),
        key=lambda idx: legends[idx],
    )
    return [Patch(facecolor=colors[idx], edgecolor="none", label=labels[idx]) for idx in used]


def style_panel(ax, params, ylabel, title):
    ax.set_xlim(params["PH_MIN"], params["PH_MAX"])
    ax.set_ylim(params["U_MIN"], params["U_MAX"])
    ax.set_xticks(np.arange(params["PH_MIN"], params["PH_MAX"] + 1e-9, 2))
    ax.set_xlabel("pH", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE)
    ax.set_title(title, pad=8, fontsize=TITLE_SIZE)
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(True)
    ax.tick_params(
        direction="in",
        bottom=True,
        left=True,
        top=False,
        right=False,
        labelbottom=True,
        labelleft=True,
        labelsize=TICK_LABEL_SIZE,
        length=4,
        width=1,
    )


def plot_panel(ax, ph, u, winners, params, cmap, norm, ylabel, title):
    ax.pcolormesh(ph, u, winners, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    style_panel(ax, params, ylabel, title)


def contiguous_segments(values, winners_1d):
    segments = []
    start = 0
    for idx in range(1, len(winners_1d)):
        if winners_1d[idx] != winners_1d[start]:
            segments.append((start, idx - 1, int(winners_1d[start])))
            start = idx
    segments.append((start, len(winners_1d) - 1, int(winners_1d[start])))
    return [(values[a], values[b], winner) for a, b, winner in segments]


def summarize_panel(panel_name, ph, u, winners, min_g, states):
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    used = sorted(np.unique(winners).astype(int), key=lambda idx: legends[idx])

    lines = [f"[{panel_name}]", f"Appearing stable states: {len(used)}"]
    for idx in used:
        mask = winners == idx
        ph_idx = np.where(mask.any(axis=0))[0]
        u_idx = np.where(mask.any(axis=1))[0]
        lines.append(
            f"  {legends[idx]:<12s} {labels[idx]:<24s} "
            f"pH [{ph[ph_idx[0]]:6.3f}, {ph[ph_idx[-1]]:6.3f}], "
            f"U [{u[u_idx[0]]:7.3f}, {u[u_idx[-1]]:7.3f}] V"
        )

    lines.append("")
    lines.append("Vertical slices:")
    for target_ph in [0.0, 7.0, 14.0]:
        j = int(np.argmin(np.abs(ph - target_ph)))
        lines.append(f"  pH = {ph[j]:.3f}")
        for u0, u1, winner in contiguous_segments(u, winners[:, j]):
            lines.append(f"    U [{u0:7.3f}, {u1:7.3f}] V -> {legends[winner]}  {labels[winner]}")

    unit = "eV/site" if NORMALIZE_Z_PER_SITE else "eV/cell"
    lines.append("")
    lines.append(f"Minimum stable Delta G range: [{np.nanmin(min_g):.6f}, {np.nanmax(min_g):.6f}] {unit}")
    return lines


def write_summary(path, params, states, ph, u, win_she, win_rhe, min_she, min_rhe):
    lines = [
        "2D SHE/RHE Pourbaix diagram",
        "Formula convention: adsorbate-formation free energy; the stable state is the minimum.",
        "SHE: G = Gtot - Eslab - m*G_H2O + solv(*OH)*N_OH + (2m-n)*(0.5*G_H2 - U_SHE - kBT*ln(10)*pH)",
        "RHE: G = Gtot - Eslab - m*G_H2O + solv(*OH)*N_OH + (2m-n)*(0.5*G_H2 - U_RHE) + electric-field correction",
        f"Axis ranges: pH [{params['PH_MIN']:.3f}, {params['PH_MAX']:.3f}], U [{params['U_MIN']:.3f}, {params['U_MAX']:.3f}] V",
        f"Parameters: U_PZC={params['U_PZC']:.6f} V, eps_r={params['eps_r']:.6g}, C_H={params['CH_uF_cm2']:.6g} uF/cm^2, solv(*OH)={params['solv_HO']:.6g} eV",
        f"Energy normalization for reported minima: {'eV per surface site' if NORMALIZE_Z_PER_SITE else 'eV per modeled surface cell'}",
        "",
    ]
    lines.extend(summarize_panel("SHE-dependent", ph, u, win_she, min_she, states))
    lines.append("")
    lines.extend(summarize_panel("RHE-dependent + electric-field correction", ph, u, win_rhe, min_rhe, states))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_stable_grid_csv(path, ph, u, states, win_she, win_rhe, min_she, min_rhe):
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("pH,U,SHE_stable_legend,SHE_stable_label,SHE_min_G,RHE_stable_legend,RHE_stable_label,RHE_min_G\n")
        for iu, u_value in enumerate(u):
            for iph, ph_value in enumerate(ph):
                she_idx = int(win_she[iu, iph])
                rhe_idx = int(win_rhe[iu, iph])
                f.write(
                    f"{ph_value:.6f},{u_value:.6f},{legends[she_idx]},{labels[she_idx]},"
                    f"{min_she[iu, iph]:.9f},{legends[rhe_idx]},{labels[rhe_idx]},{min_rhe[iu, iph]:.9f}\n"
                )



def add_g0_to_states(states, params):
    """
    Add U=0, pH=0 adsorbate-formation free energies.
    G is written per modelled surface cell, and G/n_sites is also written for comparison.
    """
    mn = np.array([legend_to_mn(legend) for legend in states["Legend"]], dtype=float)
    m_arr, n_arr = mn[:, 0], mn[:, 1]
    oh_count_arr = np.array([legend_to_oh_count(legend) for legend in states["Legend"]], dtype=float)
    q = 2.0 * m_arr - n_arr
    g0 = (
        states["Gtot"].to_numpy(float)
        - params["Eslab"]
        - m_arr * params["G_H2O"]
        + q * (0.5 * params["G_H2"])
        + oh_count_arr * params["solv_HO"]
    )
    out = states.copy()
    out["G"] = g0
    out["G_per_site"] = g0 / params["n_sites"]
    return out


def write_table(ws, start_row, start_col, headers, rows, header_fill=True):
    for j, header in enumerate(headers, start_col):
        cell = ws.cell(start_row, j, header)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(rows, start_row + 1):
        for j, value in enumerate(row, start_col):
            ws.cell(i, j, value)
    for col in range(start_col, start_col + len(headers)):
        letter = ws.cell(start_row, col).column_letter
        ws.column_dimensions[letter].width = min(max(len(str(headers[col - start_col])) + 2, 12), 36)
    return start_row + len(rows) + 2


def make_summary_lines(params, states, ph, u, win_she, win_rhe, min_she, min_rhe):
    lines = [
        "2D SHE/RHE Pourbaix diagram",
        "Formula convention: adsorbate-formation free energy; the stable state is the minimum.",
        "SHE: G = Gtot - Eslab - m*G_H2O + solv(*OH)*N_OH + (2m-n)*(0.5*G_H2 - U_SHE - kBT*ln(10)*pH)",
        "RHE: G = Gtot - Eslab - m*G_H2O + solv(*OH)*N_OH + (2m-n)*(0.5*G_H2 - U_RHE) + electric-field correction",
        f"Axis ranges: pH [{params['PH_MIN']:.3f}, {params['PH_MAX']:.3f}], U [{params['U_MIN']:.3f}, {params['U_MAX']:.3f}] V",
        f"Parameters: U_PZC={params['U_PZC']:.6f} V, eps_r={params['eps_r']:.6g}, C_H={params['CH_uF_cm2']:.6g} uF/cm^2, solv(*OH)={params['solv_HO']:.6g} eV",
        f"Energy normalization for reported minima: {'eV per surface site' if NORMALIZE_Z_PER_SITE else 'eV per modeled surface cell'}",
        "",
    ]
    lines.extend(summarize_panel("SHE-dependent", ph, u, win_she, min_she, states))
    lines.append("")
    lines.extend(summarize_panel("RHE-dependent + electric-field correction", ph, u, win_rhe, min_rhe, states))
    return lines


def collect_stable_ranges(solv_value, panel_name, ph, u, winners, states):
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    rows = []
    used = sorted(np.unique(winners).astype(int), key=lambda idx: legends[idx])
    for idx in used:
        mask = winners == idx
        ph_idx = np.where(mask.any(axis=0))[0]
        u_idx = np.where(mask.any(axis=1))[0]
        rows.append([
            float(solv_value),
            panel_name,
            legends[idx],
            labels[idx],
            float(ph[ph_idx[0]]),
            float(ph[ph_idx[-1]]),
            float(u[u_idx[0]]),
            float(u[u_idx[-1]]),
        ])
    return rows


def collect_vertical_slices(solv_value, panel_name, ph, u, winners, states):
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    rows = []
    for target_ph in [0.0, 7.0, 14.0]:
        j = int(np.argmin(np.abs(ph - target_ph)))
        for u0, u1, winner in contiguous_segments(u, winners[:, j]):
            rows.append([
                float(solv_value),
                panel_name,
                float(ph[j]),
                float(u0),
                float(u1),
                legends[winner],
                labels[winner],
            ])
    return rows


def collect_min_g_rows(solv_value, min_she, min_rhe):
    unit = "eV/site" if NORMALIZE_Z_PER_SITE else "eV/cell"
    return [
        [float(solv_value), "SHE-dependent", float(np.nanmin(min_she)), float(np.nanmax(min_she)), unit],
        [float(solv_value), "RHE-dependent + electric-field correction", float(np.nanmin(min_rhe)), float(np.nanmax(min_rhe)), unit],
    ]


def append_stable_summary_sheets(wb, params, states, ph, u, win_she, win_rhe, min_she, min_rhe):
    for name in ["stable_summary", "stable_ranges", "vertical_slices", "min_G_ranges"]:
        if name in wb.sheetnames:
            del wb[name]

    ws = wb.create_sheet("stable_summary")
    ws.cell(1, 1, "2D SHE/RHE Pourbaix solvation variants")
    ws.cell(1, 1).font = Font(bold=True, size=13)
    ws.cell(2, 1, "Stable-state summary from minimum adsorbate-formation free energy at each pH/potential point.")
    ws.cell(4, 1, f"[solv(*OH) = {params['solv_HO']:g} eV]")
    ws.cell(4, 1).font = Font(bold=True)
    row = 5
    for line in make_summary_lines(params, states, ph, u, win_she, win_rhe, min_she, min_rhe):
        ws.cell(row, 1, line)
        row += 1
    ws.column_dimensions["A"].width = 130

    ws = wb.create_sheet("stable_ranges")
    rows = []
    rows.extend(collect_stable_ranges(params["solv_HO"], "SHE-dependent", ph, u, win_she, states))
    rows.extend(collect_stable_ranges(params["solv_HO"], "RHE-dependent + electric-field correction", ph, u, win_rhe, states))
    write_table(ws, 1, 1, ["solv_OH_eV", "panel", "legend", "label", "pH_min", "pH_max", "U_min_V", "U_max_V"], rows)

    ws = wb.create_sheet("vertical_slices")
    rows = []
    rows.extend(collect_vertical_slices(params["solv_HO"], "SHE-dependent", ph, u, win_she, states))
    rows.extend(collect_vertical_slices(params["solv_HO"], "RHE-dependent + electric-field correction", ph, u, win_rhe, states))
    write_table(ws, 1, 1, ["solv_OH_eV", "panel", "pH", "U_start_V", "U_end_V", "legend", "label"], rows)

    ws = wb.create_sheet("min_G_ranges")
    write_table(ws, 1, 1, ["solv_OH_eV", "panel", "min_Delta_G", "max_Delta_G", "unit"], collect_min_g_rows(params["solv_HO"], min_she, min_rhe))


def write_g_columns_to_workbook(input_path, output_path, states_with_g, params, ph, u, win_she, win_rhe, min_she, min_rhe):
    """Create one Excel workbook for one solvation correction."""
    g_by_legend = dict(zip(states_with_g["Legend"], states_with_g["G"]))
    g_per_site_by_legend = dict(zip(states_with_g["Legend"], states_with_g["G_per_site"]))

    wb = load_workbook(input_path)
    ws = wb[SHEET_NAME] if "SHEET_NAME" in globals() and SHEET_NAME in wb.sheetnames else wb.active

    header_row = find_header_row(read_xlsx_raw(input_path)) + 1
    headers = {str(ws.cell(header_row, col).value or "").strip().lower(): col
               for col in range(1, ws.max_column + 1)}
    if "coverage type" in headers and "state" in headers:
        state_col = headers["state"]
        g_col = headers["legend"] + 1
        if str(ws.cell(header_row, g_col).value or "").strip() != "G (eV)":
            ws.insert_cols(g_col, 2)
        ws.cell(header_row, g_col).value = "G (eV)"
        ws.cell(header_row, g_col + 1).value = "G/n_sites (eV/site)"
        ws.column_dimensions[ws.cell(header_row, g_col).column_letter].width = 13
        ws.column_dimensions[ws.cell(header_row, g_col + 1).column_letter].width = 20
        for row in range(header_row + 1, ws.max_row + 1):
            legend = normalized_state_label(ws.cell(row, state_col).value)
            first = g_by_legend.get(legend)
            second = g_per_site_by_legend.get(legend)
            ws.cell(row, g_col).value = None if first is None else float(first)
            ws.cell(row, g_col + 1).value = None if second is None else float(second)
        wb.save(output_path)
        return

    header_row = None
    for row in range(1, min(ws.max_row, 250) + 1):
        values = [str(ws.cell(row, col).value or "") for col in range(1, ws.max_column + 1)]
        joined = " | ".join(values)
        if "Energy (eV)" in joined and "Legend" in joined:
            header_row = row
            break
    if header_row is None:
        raise RuntimeError("Header row not found in workbook.")

    block_starts = [
        col
        for col in range(1, ws.max_column + 1)
        if str(ws.cell(header_row, col).value or "").strip().startswith("Energy for")
    ]

    for block_start in reversed(block_starts):
        next_block = ws.max_column + 1
        for candidate in block_starts:
            if candidate > block_start:
                next_block = candidate
                break

        energy_col = None
        for col in range(block_start + 1, next_block):
            if str(ws.cell(header_row, col).value or "").strip() == "Energy (eV)":
                energy_col = col
                break
        if energy_col is None:
            continue

        g_col = energy_col + 1
        if str(ws.cell(header_row, g_col).value or "").strip() != "G (eV)":
            ws.insert_cols(g_col)
        ws.cell(header_row, g_col).value = "G (eV)"
        ws.cell(header_row, g_col).font = Font(bold=True)
        ws.column_dimensions[ws.cell(header_row, g_col).column_letter].width = 13

        g_per_site_col = g_col + 1
        if str(ws.cell(header_row, g_per_site_col).value or "").strip() != "G/n_sites (eV/site)":
            ws.insert_cols(g_per_site_col)
        ws.cell(header_row, g_per_site_col).value = "G/n_sites (eV/site)"
        ws.cell(header_row, g_per_site_col).font = Font(bold=True)
        ws.column_dimensions[ws.cell(header_row, g_per_site_col).column_letter].width = 20

        for row in range(header_row + 1, ws.max_row + 1):
            legend = normalized_state_label(ws.cell(row, block_start).value)
            if legend is None:
                ws.cell(row, g_col).value = None
                ws.cell(row, g_per_site_col).value = None
                continue
            g_value = g_by_legend.get(legend)
            g_per_site_value = g_per_site_by_legend.get(legend)
            ws.cell(row, g_col).value = None if g_value is None else float(g_value)
            ws.cell(row, g_col).number_format = "0.000000"
            ws.cell(row, g_per_site_col).value = None if g_per_site_value is None else float(g_per_site_value)
            ws.cell(row, g_per_site_col).number_format = "0.000000"

    wb.save(output_path)


def write_single_summary_txt(path, params, states, ph, u, win_she, win_rhe, min_she, min_rhe):
    """Write one solvation stable-state summary as plain text."""
    lines = [
        "2D SHE/RHE Pourbaix solvation variants",
        "Stable-state summary from minimum adsorbate-formation free energy at each pH/potential point.",
        "",
        f"[solv(*OH) = {params['solv_HO']:g} eV]",
    ]
    lines.extend(make_summary_lines(params, states, ph, u, win_she, win_rhe, min_she, min_rhe))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_combined_summary_txt(path, variant_records):
    """Write all solvation stable-state summaries as one plain text file."""
    lines = [
        "2D SHE/RHE Pourbaix solvation variants",
        "Stable-state summary from minimum adsorbate-formation free energy at each pH/potential point.",
        "",
    ]
    for record in variant_records:
        solv_value = record["params"]["solv_HO"]
        lines.append(f"[solv(*OH) = {solv_value:g} eV]")
        lines.extend(make_summary_lines(
            record["params"],
            record["states"],
            record["ph"],
            record["u"],
            record["win_she"],
            record["win_rhe"],
            record["min_she"],
            record["min_rhe"],
        ))
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


def save_figure_all_formats(fig, stem, legend):
    for ext, kwargs in {
        "jpg": {"dpi": 300},
        "svg": {},
    }.items():
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", bbox_extra_artists=[legend], pad_inches=0.10, **kwargs)


def variant_data(raw, base_params, solv_value):
    params = dict(base_params)
    params["solv_HO"] = float(solv_value)
    states = add_g0_to_states(parse_states(raw, params), params)
    colors = assign_group_colors(states["Legend"].tolist())
    ph, u, win_she, win_rhe, min_she, min_rhe = calculate_winner_grids(states, params)
    return params, states, colors, ph, u, win_she, win_rhe, min_she, min_rhe


def save_single_variant(raw, base_params, solv_value):
    params, states, colors, ph, u, win_she, win_rhe, min_she, min_rhe = variant_data(raw, base_params, solv_value)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, len(colors) + 0.5, 1), len(colors))
    suffix = f"solv(*OH) = {solv_value:g} eV"

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), sharex=False, sharey=False)
    plot_panel(axes[0], ph, u, win_she, params, cmap, norm, r"$U_{\mathrm{SHE}}$ (V)", f"SHE-dependent, {suffix}")
    plot_panel(
        axes[1],
        ph,
        u,
        win_rhe,
        params,
        cmap,
        norm,
        r"$U_{\mathrm{RHE}}$ (V)",
        f"RHE-dependent, {suffix}",
    )
    axes[0].text(-0.14, 1.02, "(a)", transform=axes[0].transAxes, fontsize=PANEL_LABEL_SIZE)
    axes[1].text(-0.18, 1.04, "(b)", transform=axes[1].transAxes, fontsize=PANEL_LABEL_SIZE)

    handles = build_legend_handles(states, colors, win_she, win_rhe)
    legend = fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.91, 0.5),
        frameon=False,
        fontsize=LEGEND_SIZE,
        labelspacing=0.52,
    )
    fig.suptitle(f"2D Pourbaix Stable Surface Regions, {suffix}", y=0.99, fontsize=SINGLE_SUPTITLE_SIZE)
    fig.tight_layout(rect=[0.0, 0.0, 0.89, 0.96])

    stem = f"{OUT_PREFIX}-{solv_tag(solv_value)}"
    save_figure_all_formats(fig, stem, legend)
    plt.close(fig)

    xlsx_path = f"{OUT_XLSX_PREFIX}-{solv_tag(solv_value)}.xlsx"
    input_path = os.path.join(HERE, XLSX_FILE)
    write_g_columns_to_workbook(input_path, xlsx_path, states, params, ph, u, win_she, win_rhe, min_she, min_rhe)

    summary_txt_path = f"{OUT_PREFIX}-{solv_tag(solv_value)}-stable-summary.txt"
    write_single_summary_txt(summary_txt_path, params, states, ph, u, win_she, win_rhe, min_she, min_rhe)

    return {
        "stem": stem,
        "xlsx": xlsx_path,
        "summary_txt": summary_txt_path,
        "params": params,
        "states": states,
        "ph": ph,
        "u": u,
        "win_she": win_she,
        "win_rhe": win_rhe,
        "min_she": min_she,
        "min_rhe": min_rhe,
    }


def save_combined(raw, base_params):
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 12.2), sharex=False, sharey=False)
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    legend_items = {}
    for row, solv_value in enumerate(SOLVATION_VALUES):
        params, states, colors, ph, u, win_she, win_rhe, min_she, min_rhe = variant_data(raw, base_params, solv_value)
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(np.arange(-0.5, len(colors) + 0.5, 1), len(colors))
        suffix = f"solv(*OH) = {solv_value:g} eV"

        ax_she = axes[row, 0]
        ax_rhe = axes[row, 1]
        plot_panel(ax_she, ph, u, win_she, params, cmap, norm, r"$U_{\mathrm{SHE}}$ (V)", f"SHE-dependent, {suffix}")
        plot_panel(ax_rhe, ph, u, win_rhe, params, cmap, norm, r"$U_{\mathrm{RHE}}$ (V)", f"RHE-dependent, {suffix}")
        ax_she.text(-0.14, 1.02, panel_labels[row * 2], transform=ax_she.transAxes, fontsize=PANEL_LABEL_SIZE)
        ax_rhe.text(-0.18, 1.04, panel_labels[row * 2 + 1], transform=ax_rhe.transAxes, fontsize=PANEL_LABEL_SIZE)

        legends = states["Legend"].tolist()
        labels = states["Label"].tolist()
        used = sorted(set(np.unique(win_she).astype(int)).union(set(np.unique(win_rhe).astype(int))), key=lambda idx: legends[idx])
        for idx in used:
            legend_items[legends[idx]] = (colors[idx], labels[idx])

    handles = [
        Patch(facecolor=color, edgecolor="none", label=label)
        for _, (color, label) in sorted(legend_items.items(), key=lambda item: item[0])
    ]
    legend = fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.91, 0.5),
        frameon=False,
        fontsize=LEGEND_SIZE,
        labelspacing=0.52,
    )
    fig.suptitle("2D Pourbaix Stable Surface Regions with Solvation Correction", y=0.994, fontsize=COMBINED_SUPTITLE_SIZE)
    fig.tight_layout(rect=[0.0, 0.0, 0.89, 0.982])
    save_figure_all_formats(fig, COMBINED_PREFIX, legend)
    plt.close(fig)

def main():
    set_plot_style()
    os.chdir(HERE)

    xlsx_path = os.path.join(HERE, XLSX_FILE)
    if not os.path.isfile(xlsx_path):
        raise SystemExit(f"[ERROR] File not found: {xlsx_path}")

    raw = read_xlsx_raw(xlsx_path)
    base_params = extract_params(raw)

    variant_records = []
    for solv_value in SOLVATION_VALUES:
        variant_records.append(save_single_variant(raw, base_params, solv_value))
    save_combined(raw, base_params)
    write_combined_summary_txt(SUMMARY_TXT, variant_records)



if __name__ == "__main__":
    main()

