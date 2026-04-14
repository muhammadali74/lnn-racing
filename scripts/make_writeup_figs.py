"""Figures for the two task write-ups (quadruped and racing reports). Reads existing results only.

    python scripts/make_writeup_figs.py [e1] [e2]

Palette (validated with the dataviz validator, light mode: all checks pass; orange/aqua are below 3:1 contrast
on white, so every chart carries direct labels and the reports carry the tables):
    GRU #257de0 (blue) · CfC #f47230 (orange) · third model #00b894 (aqua) · MLP #191919 (ink) · context #b3b3b3
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
FIG = os.path.join(ROOT, "results", "figures")
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, INK, CTX = "#257de0", "#f47230", "#00b894", "#191919", "#b3b3b3"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.titlelocation": "left",
                     "figure.facecolor": SURF, "axes.facecolor": SURF})


def style(ax, ygrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    print("wrote", p)


def label_end(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", color=color, fontsize=9.5,
                va="center", fontweight="bold")


def tb_scalar(run, tag):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    ev = ea.Scalars(tag)
    return np.array([e.step for e in ev]), np.array([e.value for e in ev])


def smooth(y, k=25):
    if len(y) < k:
        return y
    c = np.convolve(y, np.ones(k) / k, mode="valid")
    return np.r_[np.full(k - 1, np.nan), c]


# ================================================================================================ Go2
E1 = os.path.join(ROOT, "logs", "rsl_rl")
E1_TIMING = {v: f"{E1}/go2_blind_timing/{d}" for v, d in {
    "gru": "2026-03-12_21-50-09_gru", "cfc": "2026-03-12_22-26-28_cfc", "gru_dt": "2026-03-12_23-08-25_gru_dt",
    "cfc_const": "2026-03-13_00-37-08_cfc_const", "mlp": "2026-03-13_01-28-16_mlp",
    "lstm_dt": "2026-03-13_02-05-00_lstm_dt", "ncp_cfc": "2026-03-13_02-41-26_ncp_cfc",
    "mlp_hist": "2026-03-13_03-33-31_mlp_hist"}.items()}
E1_STYLE = {  # label, colour, linestyle, linewidth
    "mlp": ("MLP (no memory)", INK, "-", 2.0), "gru": ("GRU", BLUE, "-", 2.0), "cfc": ("CfC (real Δt)", ORANGE, "-", 2.0),
    "gru_dt": ("GRU + Δt input", AQUA, "-", 2.0), "cfc_const": ("CfC, constant Δt", ORANGE, (0, (4, 2)), 1.6),
    "lstm_dt": ("LSTM + Δt input", CTX, "-", 1.2), "ncp_cfc": ("NCP-CfC", CTX, (0, (1, 1.5)), 1.2),
    "mlp_hist": ("MLP, 5-frame window", CTX, (0, (4, 2)), 1.2),
}


def fixed_terrain(run):
    with open(os.path.join(run, "eval_fixed_terrain.json")) as f:
        d = json.load(f)
    lv = sorted(d["levels"], key=int)
    return [int(x) for x in lv], [d["levels"][x]["survival"] for x in lv], [d["levels"][x]["err_xy"] for x in lv]


def e1_nominal():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    a = {"mlp": "2026-03-12_18-22-35_mlp", "gru": "2026-03-12_17-43-08_gru", "cfc": "2026-03-12_18-01-23_cfc"}
    b = {"gru": "2026-03-12_21-10-15_t_gru_norm", "cfc": "2026-03-12_20-23-44_t_cfc_norm"}
    for ax, runs, title in ((axs[0], a, "a) Nominal task, 1500 it, no obs. normalization"),
                            (axs[1], b, "b) Nominal task, 3000 it, with obs. normalization")):
        for v, d in runs.items():
            lv, s, _ = fixed_terrain(f"{E1}/go2_blind_rough/{d}")
            lab, col, ls, lw = E1_STYLE[v]
            ax.plot(lv, s, color=col, ls=ls, lw=lw, marker="o", ms=5, mec=SURF, mew=1.2)
            label_end(ax, lv[-1], s[-1], lab.split(" (")[0], col)
        ax.set_title(title)
        ax.set_xticks([0, 3, 6, 9])
        ax.set_xlabel("terrain difficulty level (0 = flat-ish, 9 = hardest)")
        ax.set_xlim(-0.3, 11.2)
        style(ax)
    axs[0].set_ylabel("survival (fraction of 4000 robots, 20 s)")
    axs[0].set_ylim(0.75, 1.0)
    save(fig, "e1_nominal_survival.png")


def e1_training():
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    order = ["lstm_dt", "ncp_cfc", "mlp_hist", "cfc_const", "gru_dt", "cfc", "gru", "mlp"]
    for v in order:
        it, r = tb_scalar(E1_TIMING[v], "Train/mean_reward")
        lab, col, ls, lw = E1_STYLE[v]
        ys = smooth(r, 40)
        ax.plot(it, ys, color=col, ls=ls, lw=lw, zorder=3 if col != CTX else 1, label=lab)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Training reward, timing task, seed 0 (40-iteration moving average)")
    ax.set_xlabel("PPO iteration (4096 robots × 24 steps each)")
    ax.set_ylabel("mean episode reward")
    ax.set_xlim(0, 3000)
    style(ax)
    save(fig, "e1_training_reward.png")


def stress(run):
    with open(os.path.join(run, "stress_eval.json")) as f:
        return json.load(f)["results"]


def e1_stress_heatmap():
    axes = ["control_rate", "control_jitter", "proprio_dropout", "action_latency", "obs_noise", "friction",
            "payload", "motor_strength"]
    names = ["control\nrate", "control\njitter", "sensor\ndropout", "action\nlatency", "sensor\nnoise", "friction",
             "payload", "motor\nstrength"]
    order = ["mlp", "mlp_hist", "gru", "gru_dt", "lstm_dt", "cfc", "cfc_const", "ncp_cfc"]
    m = np.zeros((len(order), len(axes)))
    for i, v in enumerate(order):
        s = stress(E1_TIMING[v])
        for j, a in enumerate(axes):
            m[i, j] = np.mean([r["survival"] for r in s[a]])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    im = ax.imshow(m, cmap="Blues", vmin=0.3, vmax=1.0, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            best = m[i, j] >= m[:, j].max() - 1e-9
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color=SURF if m[i, j] > 0.75 else TEXT, fontweight="bold" if best else "normal")
    ax.set_xticks(range(len(axes)), names, fontsize=9)
    ax.set_yticks(range(len(order)), [E1_STYLE[v][0] for v in order])
    ax.set_title("Stress tests: mean survival over each axis's levels (bold = best per column), seed 0")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
    cb.set_label("survival", color=TEXT2)
    cb.outline.set_visible(False)
    save(fig, "e1_stress_heatmap.png")


def e1_dt():
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    order = ["lstm_dt", "cfc_const", "gru_dt", "cfc", "gru", "mlp"]
    rate_lab = [100, 67, 50, 33, 25, 20]
    jit_lab = [0, 4.1, 7.1, 10.0, 14.4]
    for v in order:
        s = stress(E1_TIMING[v])
        lab, col, ls, lw = E1_STYLE[v]
        for ax, axis, xl in ((axs[0], "control_rate", rate_lab), (axs[1], "control_jitter", jit_lab)):
            y = [r["survival"] for r in s[axis]]
            x = np.arange(len(y))
            ax.plot(x, y, color=col, ls=ls, lw=lw, marker="o", ms=4.5, mec=SURF, mew=1.0,
                    zorder=3 if col != CTX else 1)
            if axis == "control_rate":
                label_end(ax, x[-1], y[-1], lab, col if col != CTX else TEXT2,
                          dy={"gru_dt": -5, "lstm_dt": 5, "cfc": -1, "cfc_const": -10, "gru": 8}.get(v, 0))
    axs[0].axvspan(0.75, 2.25, color="#f2f2f2", zorder=0)
    axs[0].text(1.5, 0.05, "training\nrange", ha="center", color=TEXT2, fontsize=8.5)
    axs[0].set_xticks(range(6), [str(x) for x in rate_lab])
    axs[0].set_xlabel("fixed control rate, Hz (nominal 50; trained on 40–67)")
    axs[0].set_title("a) Off-nominal control rate")
    axs[0].set_xlim(-0.3, 7.6)
    axs[1].set_xticks(range(5), [str(x) for x in jit_lab])
    axs[1].set_xlabel("control-period jitter, std in ms (around 20 ms)")
    axs[1].set_title("b) Control-period jitter")
    axs[0].set_ylabel("survival")
    axs[0].set_ylim(0, 1.02)
    for ax in axs:
        style(ax)
    save(fig, "e1_timing_dt_handling.png")


def e1_latency():
    order = ["mlp", "mlp_hist", "gru", "gru_dt", "lstm_dt", "cfc", "cfc_const", "ncp_cfc"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.1
    for k, v in enumerate(order):
        s = stress(E1_TIMING[v])["action_latency"]
        y = [r["survival"] for r in s[:3]]
        lab, col, ls, _ = E1_STYLE[v]
        x = np.arange(3) + (k - 3.5) * w
        bars = ax.bar(x, y, width=w - 0.015, color=col, zorder=2, label=lab,
                      hatch="///" if ls != "-" else None, edgecolor=SURF if ls == "-" else col, linewidth=0)
        if ls != "-":
            for b in bars:
                b.set_facecolor(SURF); b.set_edgecolor(col); b.set_linewidth(1.0)  # noqa: E702
        ax.text(x[1], y[1] + 0.012, f"{y[1]:.2f}", ha="center", fontsize=7.5, color=TEXT, rotation=90)
    ax.set_xticks(range(3), ["0 ms (nominal)", "20 ms (1 step)", "40 ms (2 steps)"])
    ax.set_xlabel("unannounced action latency (never seen in training)")
    ax.set_ylabel("survival")
    ax.set_ylim(0, 1.05)
    ax.set_title("Action latency: the one axis where every memory model beats the MLP (at 20 ms)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5)
    style(ax)
    save(fig, "e1_latency.png")


def e1_memory_gate():
    rounds = [("a) Memory task v0, 1500 it", "go2_blind_memory", {"mlp": "2026-03-13_07-31-26_mlp", "gru": "2026-03-13_07-32-56_gru"}),
              ("b) Memory task v0, 3000 it", "go2_blind_memory", {"mlp": "2026-03-13_08-23-35_mlp", "gru": "2026-03-13_08-25-06_gru"}),
              ("c) Memory task v1 (eased), 2000 it", "go2_blind_memory_v1", {"mlp": "2026-03-13_09-11-38_mlp", "gru": "2026-03-13_09-13-08_gru"})]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, sharex=True)
    for ax, (title, exp, runs) in zip(axs, rounds):
        for v, d in runs.items():
            lv, s, e = fixed_terrain(f"{E1}/{exp}/{d}")
            lab, col, _, _ = E1_STYLE[v]
            ax.plot(e, s, color=col, lw=1.5, marker="o", ms=6, mec=SURF, mew=1.2)
            for l, xx, yy in zip(lv, e, s):
                ax.annotate(f"L{l}", (xx, yy), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=TEXT2)
            ax.lines[-1].set_label(lab)
        ax.set_title(title)
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
    axs[0].set_ylabel("survival")
    axs[0].set_xlim(0.15, 0.85)
    axs[0].set_ylim(0.78, 1.0)
    axs[0].annotate("GRU stands / turns in place:\nhigh survival, ignores the command", (0.75, 0.934), xytext=(0.585, 0.87),
                    fontsize=8, color=TEXT2, arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8})
    axs[0].legend(frameon=False, loc="upper left")
    fig.supxlabel("velocity-tracking error, m/s (lower = follows the commanded velocity); labels = terrain level",
                  color=TEXT2, fontsize=10)
    save(fig, "e1_memory_gate.png")


# ================================================================================================ racing
RACE = os.path.join(ROOT, "logs", "rsl_rl")
E2_RUNS = {
    "teacher": f"{RACE}/racing_teacher/2026-03-20_10-53-29_teacher",
    "teacher_margin": f"{RACE}/racing_teacher/2026-03-20_11-32-11_teacher_margin",
    "rl/mlp": f"{RACE}/racing_gate_rl/2026-03-20_11-30-10_mlp",
    "rl/mlp_hist": f"{RACE}/racing_gate_rl/2026-03-20_11-30-25_mlp_hist",
    "rl/gru": f"{RACE}/racing_gate_rl/2026-03-20_11-30-40_gru",
    "d1/mlp": f"{RACE}/racing_gate/2026-03-20_11-11-29_mlp",
    "d1/mlp_hist": f"{RACE}/racing_gate/2026-03-20_11-29-55_mlp_hist",
    "d1/gru": f"{RACE}/racing_gate/2026-03-20_11-12-09_gru",
    "d2/mlp": f"{RACE}/racing_gate_m/2026-03-20_12-20-01_mlp",
    "d2/mlp_hist": f"{RACE}/racing_gate_m/2026-03-20_12-20-21_mlp_hist",
    "d2/gru": f"{RACE}/racing_gate_m/2026-03-20_12-20-41_gru",
}
E2_STYLE = {"teacher": ("Teacher (sees hidden physics)", "#8c8c8c", (0, (4, 2))), "mlp": ("MLP (no memory)", INK, "-"),
            "mlp_hist": ("MLP, 10-frame window", AQUA, "-"), "gru": ("GRU", BLUE, "-")}


def eval_json(run):
    with open(os.path.join(run, "eval_racing.json")) as f:
        return json.load(f)["results"]


def e2_tracks():
    from lnn_robotics.vehicle.tracks import TrackBank

    bank = TrackBank(12, 0, "cpu")
    fig, axs = plt.subplots(2, 6, figsize=(12, 4.4))
    for i, ax in enumerate(axs.flat):
        n = int(bank.n_pts[i])
        xy = bank.xy[i, :n].numpy()
        h = bank.heading[i, :n].numpy()
        hw = float(bank.half_width[i])
        nrm = np.stack([-np.sin(h), np.cos(h)], 1)
        l, r = xy + hw * nrm, xy - hw * nrm
        ax.fill(np.r_[l[:, 0], r[::-1, 0]], np.r_[l[:, 1], r[::-1, 1]], color="#f2f2f2")
        ax.plot(*np.r_[l, l[:1]].T, color="#999999", lw=0.8)
        ax.plot(*np.r_[r, r[:1]].T, color="#999999", lw=0.8)
        ax.plot(*xy[0], marker="|", ms=10, color=TEXT, mew=1.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{n * 0.05:.0f} m, width {2 * hw:.1f} m", fontsize=8.5, color=TEXT2)
    fig.suptitle("Random training tracks (bank seed 0); evaluation uses a disjoint bank (seed 1000)", x=0.01,
                 ha="left", color=TEXT, fontsize=11)
    save(fig, "e2_tracks.png")


def e2_gate():
    conds = ["nominal", "low_mu", "high_mu", "dt20", "dt80"]
    cl = ["train.\ncond.", "low\ngrip", "high\ngrip", "fixed\n20 ms", "fixed\n80 ms"]
    panels = [("a) RL students (PPO)", "rl", "teacher"),
              ("b) Distilled (DAgger)", "d1", "teacher"),
              ("c) Distilled, edge-margin teacher", "d2", "teacher_margin")]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9), sharey=True)
    w = 0.2
    for ax, (title, pre, teacher) in zip(axs, panels):
        models = [("teacher", E2_RUNS[teacher]), ("mlp", E2_RUNS[f"{pre}/mlp"]), ("mlp_hist", E2_RUNS[f"{pre}/mlp_hist"]),
                  ("gru", E2_RUNS[f"{pre}/gru"])]
        for k, (m, run) in enumerate(models):
            res = eval_json(run)
            y = [res[c]["completion"] for c in conds]
            x = np.arange(len(conds)) + (k - 1.5) * w
            lab, col, _ = E2_STYLE[m]
            ax.bar(x, y, width=w - 0.03, color=col, label=lab, zorder=2)
        ax.set_xticks(range(len(conds)), cl, fontsize=8.5)
        ax.set_title(title)
        style(ax)
    axs[0].set_ylabel("completion (30 s without crashing)")
    axs[0].set_ylim(0, 1.0)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.6, 1.25), ncol=4, frameon=False)
    save(fig, "e2_gate_completion.png")


def e2_training():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.7))
    for ax, (pre, title) in zip(axs, (("rl", "a) RL students (PPO)"), ("d1", "b) Distilled students"))):
        if pre == "rl":
            it, y = tb_scalar(E2_RUNS["teacher"], "/racing/offtrack_or_stuck")
            ax.plot(it, smooth(y, 25), color=E2_STYLE["teacher"][1], ls=E2_STYLE["teacher"][2], lw=1.5,
                    label=E2_STYLE["teacher"][0])
        for m in ("mlp", "mlp_hist", "gru"):
            it, y = tb_scalar(E2_RUNS[f"{pre}/{m}"], "/racing/offtrack_or_stuck")
            ys = smooth(y, 25)
            ax.plot(it, ys, color=E2_STYLE[m][1], lw=1.8, label=E2_STYLE[m][0])
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.set_ylim(0, 1)
        style(ax)
    axs[0].set_ylabel("share of finished episodes that crashed\n(training rollouts, 25-it moving avg.)")
    axs[0].set_xlim(0, 1500)
    axs[1].set_xlim(0, 1000)
    axs[0].legend(frameon=False, loc="upper right")
    save(fig, "e2_training_crash_rate.png")


def load_analysis(run):
    p = os.path.join(run, "analysis_racing.npz")
    return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None


def e2_friction_bins():
    bins = np.linspace(0.35, 1.05, 8)
    mid = 0.5 * (bins[1:] + bins[:-1])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, run in (("teacher", E2_RUNS["teacher"]), ("mlp", E2_RUNS["rl/mlp"]), ("mlp_hist", E2_RUNS["rl/mlp_hist"]),
                   ("gru", E2_RUNS["rl/gru"])):
        a = load_analysis(run)
        if a is None:
            continue
        b = np.digitize(a["mu_base"], bins) - 1
        comp = [1 - a["crashed"][b == i].mean() for i in range(len(mid))]
        spd = [a["speed"][b == i].mean() for i in range(len(mid))]
        lab, col, ls = E2_STYLE[m]
        for ax, y in ((axs[0], comp), (axs[1], spd)):
            ax.plot(mid, y, color=col, ls=ls, lw=1.8, marker="o", ms=4.5, mec=SURF, mew=1.0)
        label_end(axs[1], mid[-1], spd[-1], lab.split(" (")[0], col, dy={"mlp": 5, "gru": -5}.get(m, 0))
    axs[0].set_title("a) Completion vs hidden road friction")
    axs[0].set_ylabel("completion")
    axs[0].set_ylim(0.6, 1.0)
    axs[1].set_title("b) Mean speed vs hidden road friction")
    axs[1].set_ylabel("mean speed, m/s")
    axs[1].set_xlim(0.33, 1.25)
    for ax in axs:
        ax.set_xlabel("episode friction coefficient (never observed by students)")
        style(ax)
    fig.supxlabel("RL students and teacher, held-out tracks, 8192 cars each; friction binned in 0.1 steps",
                  fontsize=9, color=TEXT2)
    save(fig, "e2_friction_adaptation.png")


def e2_patch_profile():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (title, rows) in zip(axs, (("a) First pass over the wet patch (lap 1)", 0),
                                       ("b) Later passes (laps 2+): the patch is where it was", 1))):
        ax.axvspan(0, 6.5, color="#dbeaff", zorder=0)
        ax.text(0.3, 0.3, "wet patch\n(3–10 m long)", color=TEXT2, fontsize=8.5, transform=ax.get_xaxis_transform())
        for m, run in (("teacher", E2_RUNS["teacher"]), ("mlp", E2_RUNS["rl/mlp"]), ("gru", E2_RUNS["rl/gru"])):
            a = load_analysis(run)
            if a is None:
                continue
            e = a["profile_edges"]
            x = 0.5 * (e[1:] + e[:-1])
            s, c = a["profile_sum"], a["profile_cnt"]
            v = s[rows] / np.maximum(c[rows], 1)
            ctrl = s[2] / np.maximum(c[2], 1)
            lab, col, ls = E2_STYLE[m]
            ax.plot(x, v / np.nanmean(ctrl), color=col, ls=ls, lw=1.8, label=lab)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_title(title)
        style(ax)
    fig.supxlabel("distance to the start of the wet patch, m (negative = still approaching)", color=TEXT2, fontsize=10)
    axs[0].set_ylabel("speed / same policy's speed\non tracks without a patch")
    axs[1].legend(frameon=False, loc="lower left")
    save(fig, "e2_patch_speed_profile.png")


def e2_ceiling():
    conds = ["nominal", "low_mu", "high_mu"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    t = eval_json(E2_RUNS["teacher"])
    rows = [("RL MLP", "rl/mlp", INK), ("RL window MLP", "rl/mlp_hist", AQUA), ("RL GRU", "rl/gru", BLUE)]
    for k, (lab, key, col) in enumerate(rows):
        r = eval_json(E2_RUNS[key])
        gap = [t[c]["completion"] - r[c]["completion"] for c in conds]
        x = np.arange(len(conds)) + (k - 1) * 0.25
        ax.bar(x, gap, width=0.22, color=col, label=lab, zorder=2)
        for xi, g in zip(x, gap):
            ax.text(xi, g + 0.003, f"{g * 100:.0f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(3), ["training conditions", "low grip", "high grip"])
    ax.set_ylabel("teacher − student completion")
    ax.set_title("How much is left for memory to recover? (points of completion)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    style(ax)
    save(fig, "e2_ceiling.png")


def main():
    which = sys.argv[1:] or ["e1", "e2"]
    if "e1" in which:
        e1_nominal(); e1_training(); e1_stress_heatmap(); e1_dt(); e1_latency(); e1_memory_gate()  # noqa: E702
    if "e2" in which:
        e2_tracks(); e2_gate(); e2_training(); e2_ceiling(); e2_friction_bins(); e2_patch_profile()  # noqa: E702


if __name__ == "__main__":
    main()
