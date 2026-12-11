#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.patches import Patch
from openpyxl import load_workbook


XLSX_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "SHE-RHE-pourbaix-diagram-all.xlsx"))
OUT_XLSX = "SHE-RHE-pourbaix-diagram-all-with-G.xlsx"
SHEET_NAME = "SHE-RHE-pourbaix-diagram-all"

NP_H = 181
NP_U = 181

OUT_PNG = "SHE-RHE-pourbaix-3D-stable-surface-per-site.png"
OUT_PDF = "SHE-RHE-pourbaix-3D-stable-surface-per-site.pdf"
OUT_SVG = "SHE-RHE-pourbaix-3D-stable-surface-per-site.svg"
OUT_STATES = "SHE-RHE-pourbaix-3D-stable-states.txt"

# The Pourbaix formulas below produce the total formation free energy for the
# modeled surface cell. For plotting, show the value per surface site so the
# z-axis is physically readable for 1/9 ... 1 ML coverage series.
NORMALIZE_Z_PER_SITE = True

# Keep the plotted z-axis on the same sign convention as the calculated G
# values, but normalize by surface site to avoid large supercell totals.
PLOT_RELATIVE_Z = False

T = 298.15
eps0 = 8.8541878128e-12
kB_eV = 8.617333262145e-5
kBT = kB_eV * T
ln10 = np.log(10.0)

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
    "H": LinearSegmentedColormap.from_list("h_gradient_3d", ["#e4f0e4", "#a8d2b2", "#62aa7a"]),
    "O": LinearSegmentedColormap.from_list("o_gradient_3d", ["#fff0cf", "#ffd27a", "#f9b238"]),
    "OH": LinearSegmentedColormap.from_list("oh_gradient_3d", ["#e3f4f4", "#a8dedd", "#6ec8c9"]),
    "H+O": LinearSegmentedColormap.from_list("h_o_gradient_3d", ["#e9e2f3", "#b7a2d5", "#8064a2"]),
    "H+OH": LinearSegmentedColormap.from_list("h_oh_gradient_3d", ["#e4edf7", "#9db9d5", "#4f81bd"]),
    "O+OH": LinearSegmentedColormap.from_list("o_oh_gradient_3d", ["#ffe0dd", "#ffbbb5", "#fb9a99"]),
    "Ov": LinearSegmentedColormap.from_list("ov_gradient_3d", FIGURE2_COLORS[0:9]),
}


def set_plot_style():
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 17
    plt.rcParams["axes.labelsize"] = 17
    plt.rcParams["axes.titlesize"] = 17
    plt.rcParams["xtick.labelsize"] = 17
    plt.rcParams["ytick.labelsize"] = 17
    plt.rcParams["legend.fontsize"] = 17


def read_xlsx_raw(path):
    return pd.read_excel(path, sheet_name=SHEET_NAME, header=None, dtype=str).fillna("")


def to_float(value):
    try:
        text = str(value).strip().replace("×", "e").replace(" ", "")
        text = text.replace("10-12", "10e-12")
        if text == "" or text.lower() == "nan":
            return np.nan
        return float(text)
    except Exception:
        return np.nan


def get_first_value(raw, key, default=None):
    for i in range(len(raw)):
        if str(raw.iloc[i, 0]).strip() == key:
            val = str(raw.iloc[i, 1]).strip()
            if val:
                return val
    return default


def extract_params(raw):
    e_slab = float(get_first_value(raw, "Eslab:"))
    e_h2 = float(get_first_value(raw, "E[H2]"))
    e_h2o = float(get_first_value(raw, "E[H2O]"))

    zpe_h2 = to_float(get_first_value(raw, "ZPE[H2]", 0.0))
    ts_h2 = to_float(get_first_value(raw, "TS[H2]", 0.0))
    zpe_h2o = to_float(get_first_value(raw, "ZPE[H2O]", 0.0))
    ts_h2o = to_float(get_first_value(raw, "TS[H2O]", 0.0))

    g_h2 = e_h2 + zpe_h2 - ts_h2
    g_h2o = e_h2o + zpe_h2o - ts_h2o

    solv_ho = to_float(get_first_value(raw, "Solvation correction for HO:", 0.0))
    n_sites = to_float(get_first_value(raw, "Number of surface sites:", 1.0))
    if np.isnan(n_sites) or n_sites <= 0:
        n_sites = 1.0
    u_pzc = -0.95  # Fixed PZC (V) for this parameter-variation folder.
    eps_r = 2.0
    ch_uf_cm2 = 25.0

    for i in range(len(raw)):
        key = str(raw.iloc[i, 0]).strip().lower()
        val = str(raw.iloc[i, 1]).strip()
        if not val:
            continue
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", val)
        if "dielectric constant" in key and nums:
            eps_r = float(nums[0])
        if (("c_h" in key) or ("helmholtz" in key)) and nums:
            ch_uf_cm2 = float(nums[0])

    ph_min, ph_max = 0.0, 14.0
    u_min, u_max = -2.0, 2.0

    def read_range_block(title):
        start = None
        for i in range(len(raw)):
            if str(raw.iloc[i, 0]).strip().lower() == title.lower():
                start = i
                break
        if start is None:
            return None, None

        vmin, vmax = None, None
        for j in range(start + 1, min(start + 25, len(raw))):
            key = str(raw.iloc[j, 0]).strip()
            if key == "Minimum:" and vmin is None:
                vmin = to_float(raw.iloc[j, 1])
            if key == "Maximum:" and vmax is None:
                vmax = to_float(raw.iloc[j, 1])
        return vmin, vmax

    x1, x2 = read_range_block("X-axis range")
    y1, y2 = read_range_block("Y-axis range")
    if x1 is not None and not np.isnan(x1):
        ph_min = float(x1)
    if x2 is not None and not np.isnan(x2):
        ph_max = float(x2)
    if y1 is not None and not np.isnan(y1):
        u_min = float(y1)
    if y2 is not None and not np.isnan(y2):
        u_max = float(y2)

    return {
        "Eslab": e_slab,
        "G_H2": g_h2,
        "G_H2O": g_h2o,
        "solv_HO": solv_ho,
        "n_sites": n_sites,
        "U_PZC": u_pzc,
        "eps_r": eps_r,
        "CH_uF_cm2": ch_uf_cm2,
        "PH_MIN": ph_min,
        "PH_MAX": ph_max,
        "U_MIN": u_min,
        "U_MAX": u_max,
    }


def find_header_row(raw):
    for i in range(min(250, len(raw))):
        joined = " | ".join(raw.iloc[i].astype(str).tolist())
        if ("Energy (eV)" in joined) and ("Legend" in joined):
            return i
    raise RuntimeError("Header row not found.")


def normalized_state_label(code):
    code = str(code).strip()
    m = re.fullmatch(r"(H|O|OH|Ov)(\d+)", code)
    if m:
        return f"{m.group(1)}-{int(m.group(2))}-9"
    m = re.fullmatch(r"O-(\d+)-OH-(\d+)", code)
    if m:
        return f"O-{int(m.group(1))}-OH-{int(m.group(2))}"
    m = re.fullmatch(r"H-(\d+)-(O|OH)-(\d+)", code)
    if m:
        return f"H-{int(m.group(1))}-{m.group(2)}-{int(m.group(3))}"
    return None


def pretty_fraction_label(label):
    return str(label).strip().replace("9/9 ML", "1 ML")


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
    if True:
        fit_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "updated-fit-parameters.csv")
        fit = pd.read_csv(fit_path).set_index("Legend")
        for field in ("miu", "alpha"):
            states[field] = states["Legend"].map(fit[field])
        if states[["miu", "alpha"]].isna().any().any():
            raise ValueError("Missing updated fit parameters")
    if False:
        pristine = pd.DataFrame([{"Legend": "Pristine", "Label": "Pristine", "Gtot": params["Eslab"], "miu": 0.0, "alpha": 0.0}])
        states = pd.concat([pristine, states], ignore_index=True)
    return states


def legend_to_mn(legend):
    if legend == "Pristine":
        return 0.0, 0.0
    m = re.match(r"^(H|O|OH|Ov)-(\d+)-(\d+)$", legend)
    if m:
        state_type, count = m.group(1), int(m.group(2))
        if state_type == "H":
            return 0.0, float(count)
        if state_type == "O":
            return float(count), 0.0
        if state_type == "OH":
            return float(count), float(count)
        return 0.0, 0.0
    m = re.match(r"^O-(\d+)-OH-(\d+)$", legend)
    if m:
        o_count = int(m.group(1))
        oh_count = int(m.group(2))
        return float(o_count + oh_count), float(oh_count)
    m = re.match(r"^H-(\d+)-O-(\d+)$", legend)
    if m:
        h_count = int(m.group(1))
        o_count = int(m.group(2))
        return float(o_count), float(h_count)
    m = re.match(r"^H-(\d+)-OH-(\d+)$", legend)
    if m:
        h_count = int(m.group(1))
        oh_count = int(m.group(2))
        return float(oh_count), float(h_count + oh_count)
    return 0.0, 0.0


def legend_to_oh_count(legend):
    if legend.startswith("OH-"):
        m = re.match(r"^OH-(\d+)-", legend)
        return float(int(m.group(1))) if m else 0.0
    m = re.match(r"^O-(\d+)-OH-(\d+)$", legend)
    if m:
        return float(int(m.group(2)))
    m = re.match(r"^H-(\d+)-OH-(\d+)$", legend)
    if m:
        return float(int(m.group(2)))
    return 0.0


def e_from_urhe(urhe, ph, ch_si, eps_r, u_pzc):
    e_vm = ch_si * (urhe - kBT * ln10 * ph - u_pzc) / (eps_r * eps0)
    return e_vm * 1e-10


def g_cor(gsp, miu, alpha, e_field):
    return gsp + miu * e_field - 0.5 * alpha * (e_field**2)


def add_g0_to_states(states, params):
    mn = np.array([legend_to_mn(legend) for legend in states["Legend"]], dtype=float)
    m_arr, n_arr = mn[:, 0], mn[:, 1]
    oh_count_arr = np.array([legend_to_oh_count(legend) for legend in states["Legend"]], dtype=float)
    q = 2 * m_arr - n_arr
    g0 = (
        states["Gtot"].to_numpy(float)
        - params["Eslab"]
        - m_arr * params["G_H2O"]
        + q * (0.5 * params["G_H2"])
        + oh_count_arr * params["solv_HO"]
    )
    states = states.copy()
    states["G"] = g0
    return states


def write_g_columns_to_workbook(input_path, output_path, states, params):
    g_by_legend = dict(zip(states["Legend"], states["G"]))
    g_per_site_by_legend = dict(zip(states["Legend"], states["G"] / params["n_sites"]))
    wb = load_workbook(input_path)
    ws = wb[SHEET_NAME] if SHEET_NAME in wb.sheetnames else wb.active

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
        ws.column_dimensions[ws.cell(header_row, g_col).column_letter].width = 13

        g_per_site_col = g_col + 1
        if str(ws.cell(header_row, g_per_site_col).value or "").strip() != "G/n_sites (eV/site)":
            ws.insert_cols(g_per_site_col)
        ws.cell(header_row, g_per_site_col).value = "G/n_sites (eV/site)"
        ws.column_dimensions[ws.cell(header_row, g_per_site_col).column_letter].width = 18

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


def gradient_colors_for_group(n, cmap):
    if n <= 0:
        return []
    if n == 1:
        return [to_hex(cmap(0.5))]
    return [to_hex(cmap(x)) for x in np.linspace(0.0, 1.0, n)]


def assign_group_colors(legends):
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

    colors = [None] * len(legends)
    for idx, legend in enumerate(legends):
        if legend == "Pristine":
            colors[idx] = "#222222"

    for group, idx_list in groups.items():
        for idx, color in zip(idx_list, gradient_colors_for_group(len(idx_list), GROUP_GRADIENTS[group])):
            colors[idx] = color

    return [color if color is not None else "#999999" for color in colors]


def calculate_grids(states, params):
    legends = states["Legend"].tolist()
    gtot = states["Gtot"].to_numpy(float)
    miu = states["miu"].to_numpy(float)
    alpha = states["alpha"].to_numpy(float)
    mn = np.array([legend_to_mn(legend) for legend in legends], dtype=float)
    m_arr, n_arr = mn[:, 0], mn[:, 1]
    oh_count_arr = np.array([legend_to_oh_count(legend) for legend in legends], dtype=float)

    ph = np.linspace(params["PH_MIN"], params["PH_MAX"], NP_H)
    u = np.linspace(params["U_MIN"], params["U_MAX"], NP_U)
    ph_grid, u_grid = np.meshgrid(ph, u, indexing="xy")

    q = (2 * m_arr - n_arr)[:, None, None]
    base = (
        gtot[:, None, None]
        - params["Eslab"]
        - m_arr[:, None, None] * params["G_H2O"]
        + oh_count_arr[:, None, None] * params["solv_HO"]
    )

    g_she = base + q * (0.5 * params["G_H2"] - u_grid[None, :, :] - kBT * ln10 * ph_grid[None, :, :])
    win_she = np.argmin(g_she, axis=0)
    z_she = np.take_along_axis(g_she, win_she[None, :, :], axis=0)[0]

    g_rhe = base + q * (0.5 * params["G_H2"] - u_grid[None, :, :])
    ch_si = params["CH_uF_cm2"] * 1e-6 / 1e-4
    e_rhe = e_from_urhe(u_grid, ph_grid, ch_si, params["eps_r"], params["U_PZC"])
    g_rhe = g_cor(g_rhe, miu[:, None, None], alpha[:, None, None], e_rhe[None, :, :])
    win_rhe = np.argmin(g_rhe, axis=0)
    z_rhe = np.take_along_axis(g_rhe, win_rhe[None, :, :], axis=0)[0]

    if NORMALIZE_Z_PER_SITE:
        z_she = z_she / params["n_sites"]
        z_rhe = z_rhe / params["n_sites"]

    if PLOT_RELATIVE_Z:
        z_she = z_she - np.nanmin(z_she)
        z_rhe = z_rhe - np.nanmin(z_rhe)

    return ph, u, ph_grid, u_grid, z_she, win_she, z_rhe, win_rhe


def facecolors_from_winners(winners, color_list):
    rgb = np.array([plt.matplotlib.colors.to_rgba(color) for color in color_list])
    return rgb[winners]


def add_surface(ax, ph_grid, u_grid, z_grid, winners, colors, title, ylabel, panel_label):
    facecolors = facecolors_from_winners(winners, colors)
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
    z_pad = max(0.08, 0.08 * (np.nanmax(z_grid) - np.nanmin(z_grid)))
    ax.set_xlabel("pH", labelpad=9)
    ax.set_ylabel(ylabel, labelpad=9)
    if NORMALIZE_Z_PER_SITE:
        z_label = r"$\Delta G$ (eV/site)"
    else:
        z_label = r"$\Delta G$ (eV/cell)"
    ax.set_zlabel(z_label, labelpad=9)
    ax.set_title(title, pad=14)
    ax.set_xlim(np.nanmin(ph_grid), np.nanmax(ph_grid))
    ax.set_ylim(np.nanmin(u_grid), np.nanmax(u_grid))
    ax.set_zlim(np.nanmin(z_grid) - z_pad, np.nanmax(z_grid))
    ax.view_init(elev=27, azim=-48)
    ax.tick_params(axis="both", which="major", pad=2)
    ax.text2D(0.02, 0.96, panel_label, transform=ax.transAxes, fontsize=17)


def write_state_summary(path, states, win_she, win_rhe):
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()

    def lines_for(name, winners):
        used = sorted(np.unique(winners).astype(int), key=lambda idx: legends[idx])
        lines = [f"[{name}]", f"Appearing stable states: {len(used)}"]
        for idx in used:
            lines.append(f"  {legends[idx]:<12s} {labels[idx]}")
        return lines

    lines = [
        "3D stable-surface Pourbaix plot",
        "z-axis = minimum adsorbate-formation free energy at each pH/potential point",
        f"z-axis normalization = {'eV per surface site' if NORMALIZE_Z_PER_SITE else 'eV per modeled surface cell'}",
        f"z-axis offset = {'each panel shifted so its minimum is 0' if PLOT_RELATIVE_Z else 'absolute values are shown'}",
        "surface color = thermodynamically stable surface state",
        "",
    ]
    lines.extend(lines_for("SHE", win_she))
    lines.append("")
    lines.extend(lines_for("RHE + electric-field correction", win_rhe))

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    set_plot_style()
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)

    if not os.path.isfile(XLSX_FILE):
        raise SystemExit(f"[ERROR] File not found: {XLSX_FILE}")

    raw = read_xlsx_raw(XLSX_FILE)
    params = extract_params(raw)
    states = add_g0_to_states(parse_states(raw, params), params)
    write_g_columns_to_workbook(XLSX_FILE, OUT_XLSX, states, params)
    legends = states["Legend"].tolist()
    labels = states["Label"].tolist()
    colors = assign_group_colors(legends)

    ph, u, ph_grid, u_grid, z_she, win_she, z_rhe, win_rhe = calculate_grids(states, params)

    fig = plt.figure(figsize=(14.0, 6.6))
    ax_she = fig.add_subplot(1, 2, 1, projection="3d")
    ax_rhe = fig.add_subplot(1, 2, 2, projection="3d")

    add_surface(ax_she, ph_grid, u_grid, z_she, win_she, colors, "SHE-dependent", r"$U_{\mathrm{SHE}}$ (V)", "(a)")
    add_surface(ax_rhe, ph_grid, u_grid, z_rhe, win_rhe, colors, "RHE-dependent", r"$U_{\mathrm{RHE}}$ (V)", "(b)")

    used = sorted(set(np.unique(win_she).astype(int)).union(set(np.unique(win_rhe).astype(int))), key=lambda idx: legends[idx])
    handles = [
        Patch(facecolor=colors[idx], edgecolor="none", label=labels[idx])
        for idx in used
    ]
    leg = fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.93, 0.5),
        frameon=False,
        fontsize=17,
        labelspacing=0.55,
    )

    fig.suptitle("3D Pourbaix Stable Free-Energy Surfaces", y=0.98, fontsize=17)
    fig.tight_layout(rect=[0.0, 0.0, 0.91, 0.96])
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    fig.savefig(OUT_PDF, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    fig.savefig(OUT_SVG, bbox_inches="tight", bbox_extra_artists=[leg], pad_inches=0.12)
    plt.close(fig)

    write_state_summary(OUT_STATES, states, win_she, win_rhe)

    z_unit = "relative eV/site" if PLOT_RELATIVE_Z else ("eV/site" if NORMALIZE_Z_PER_SITE else "eV/cell")


if __name__ == "__main__":
    main()


