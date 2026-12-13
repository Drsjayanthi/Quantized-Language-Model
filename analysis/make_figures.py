"""Journal figures for the manuscript, rebuilt from outputs_v2 (checkpoint + CSVs). No model is re-run.
Run:  python make_figures.py   (writes PDF + 600-dpi PNG into ../figures)"""
import os
REPO = os.environ.get("STUDY_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(REPO, "outputs_v2"); FIG = os.path.join(REPO, "figures")
d = pickle.load(open(OUT + "/ckpt_full.pkl", "rb")); RUN = d["RUN"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
FACT = ["S0 Closed", "S1 Closed+V", "S2 FT", "S3 FT+V", "S4 RAG", "S5 RAG+V", "S6 RAG+FT", "S7 RAG+FT+V"]
SHORT = {"S0 Closed": "S0 (base)", "S1 Closed+V": "S1 (V)", "S2 FT": "S2 (F)", "S3 FT+V": "S3 (F+V)", "S4 RAG": "S4 (R)",
         "S5 RAG+V": "S5 (R+V)", "S6 RAG+FT": "S6 (R+F)", "S7 RAG+FT+V": "S7 (R+F+V)"}
COL = {n: C[i] for i, n in enumerate(FACT)}                       # colour = entity, fixed order
LS = {n: ("--" if n.endswith("V") else "-") for n in FACT}          # secondary encoding: dashed = verifier on
MK = {n: m for n, m in zip(FACT, ["o", "o", "s", "s", "^", "^", "D", "D"])}
DS = ["HaluEval-QA", "TriviaQA", "NQ-Open"]

def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf"); fig.savefig(f"{FIG}/{name}.png", dpi=600); plt.close(fig)

def seeds(n, ds): return sorted({k[1] for k in RUN if k[0] == n and k[2] == ds})
def final_abst(r):
    a = r["mab"].copy()
    if r.get("thr") is not None: a = a | (np.asarray(r["conf"], float) < r["thr"])
    return a
def prep_conf(r):
    c = np.asarray(r["conf"], float).copy(); m = r["mab"]; lo = c[~m].min() if (~m).any() else 0.0; c[m] = lo - 1.0
    return c + np.random.default_rng(0).uniform(0, 1e-9, len(c))
def risk_curve(r):
    h = np.asarray(r["hit"], float)[np.argsort(-prep_conf(r), kind="stable")]; return 1 - np.cumsum(h) / np.arange(1, len(h) + 1)

# ---------- Fig. 1: study design / pipeline ----------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.16, 2.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off"); ax.grid(False)
    def box(x, y, w, h, txt, fc="#ffffff", ec=AXIS, bold=False, fs=7, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.9, ls=ls))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal", linespacing=1.2)
    def arr(x1, y1, x2, y2, ls="-", conn="arc3"):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK2, linestyle=ls, shrinkA=0, shrinkB=0,
                                                         connectionstyle=conn))
    def lab(x, y, t, ha="center", va="center"):
        ax.text(x, y, t, fontsize=6.5, color=INK2, ha=ha, va=va, linespacing=1.15,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    # boxes
    box(0.3, 15, 9, 7, "Question $q$", bold=True)
    box(12.5, 27.5, 21.5, 9.5, "R: dense retrieval\nbge-small-en-v1.5, top-3 of\n1.50M Wikipedia passages", fc="#cce3fd", ec=C[0], fs=6.5)
    box(38, 13, 29.5, 11, "Generator\nQwen2.5-3B-Instruct (4-bit NF4, greedy);\nthe prompt offers a refusal sentence", fc="#fde3d6", ec=C[1], fs=6.5)
    box(38, 0.8, 29.5, 7.2, "F (offline): QLoRA fine-tuning on grounded\nQA, abstention, and summaries (3 seeds)", fc="#fdf1e9", ec=C[1], ls="--", fs=6.2)
    box(71.5, 25, 28, 12, "V: NLI verifier\n(q, answer) rewritten as a claim;\nDeBERTa-v3-base entailment per\npassage; conf = max over passages", fc="#ccf1e9", ec=C[2], fs=6.5)
    box(71.5, 1.5, 12.5, 9, "Answer", fc="#ffffff", bold=True)
    box(86.5, 1.5, 12.5, 9, "Abstain\n(model refusal\nor rejected)", fc="#ffffff")
    # question paths
    arr(9.5, 20.5, 12.3, 28)                         # q -> retrieval
    arr(9.5, 17.5, 37.8, 17)                           # q -> generator (always)
    lab(22, 17.25, "question (always)")
    arr(34.2, 29, 37.8, 22.5)                         # passages -> generator if R=1
    lab(33.8, 22.6, "R = 1: 3 passages\nin the prompt", ha="right")
    # retrieval always feeds the verifier
    ax.plot([23.25, 23.25, 85.5], [37.25, 39, 39], color=INK2, lw=0.9)
    arr(85.5, 39, 85.5, 37.2)
    lab(55, 39, "passages for V (always, also when R = 0)")
    # adapter
    arr(52.75, 8.2, 52.75, 12.8, "--"); lab(53.4, 10.5, "F = 1: adapter", ha="left")
    # generator -> verifier / answer
    arr(67.7, 21.5, 71.3, 27); lab(69.0, 26.2, "V = 1", ha="right")
    arr(67.7, 15, 71.3, 8.5); lab(70.0, 13.2, "V = 0", ha="left")
    # verifier decisions
    arr(78.5, 24.8, 77.75, 10.7, "--"); lab(78.6, 17.5, "conf $\\geq\\tau$", ha="left")
    arr(92, 24.8, 92.8, 10.7, "--"); lab(93.0, 17.5, "conf $<\\tau$", ha="left")
    save(fig, "fig1_pipeline")

# ---------- Fig. 2: risk-coverage curves ----------
def fig_rc():
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.55), sharey=True)
    for ax, ds in zip(axs, DS):
        for n in FACT:
            r = RUN[(n, seeds(n, ds)[0], ds)]; y = risk_curve(r); x = np.arange(1, len(y) + 1) / len(y)
            k = max(1, int(0.02 * len(y)))                                  # hide the unstable first 2% (n<20 answers)
            ax.plot(x[k:], y[k:], color=COL[n], ls=LS[n], lw=1.2, label=SHORT[n])
            ab = final_abst(r); cov = 1 - ab.mean(); risk = 1 - r["hit"][~ab].mean()
            ax.plot([cov], [risk], marker=MK[n], ms=4.5, color=COL[n], mec="#ffffff", mew=0.7, ls="none", zorder=5)
        ax.set_title(ds, color=INK); ax.set_xlabel("Coverage"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axs[0].set_ylabel("Risk (error rate among answered)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "fig2_risk_coverage")

# ---------- Fig. 3: hallucination vs coverage at operating points ----------
def fig_tradeoff():
    R = pd.read_csv(OUT + "/results_rows.csv")
    g = R.groupby(["dataset", "system"])[["coverage", "halluc", "sel_acc"]].agg(["mean", "std"]).fillna(0)
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
    for ax, ds in zip(axs, DS):
        for acc in (0.3, 0.5, 0.7):                                         # iso-selective-accuracy guides: halluc = (1-acc)*cov
            xx = np.linspace(0, 1, 50); ax.plot(xx, (1 - acc) * xx, color=GRID, lw=0.8, zorder=0)
            ax.text(0.99, (1 - acc) * 0.99, f"SA={acc:.1f}", fontsize=5.5, color=INK2, ha="right", va="bottom")
        for n in FACT:
            m = g.loc[(ds, n)]
            ax.errorbar(m[("coverage", "mean")], m[("halluc", "mean")], xerr=m[("coverage", "std")], yerr=m[("halluc", "std")],
                        fmt=MK[n], ms=5, color=COL[n], mec="#ffffff", mew=0.6, elinewidth=0.7, capsize=1.5, label=SHORT[n], zorder=4)
        for n, mk in (("A1 RAG+FT(no-abst)", "X"), ("A2 RAG+FT(no-abst)+V", "P")):
            m = g.loc[(ds, n)]; ax.plot(m[("coverage", "mean")], m[("halluc", "mean")], mk, ms=5.5, color="#666666", mec="#ffffff", mew=0.6,
                                         label={"X": "A1 (R+F, no abst.)", "P": "A2 (R+F+V, no abst.)"}[mk], zorder=4)
        ax.set_title(ds, color=INK); ax.set_xlim(0, 1.03); ax.set_ylim(0, 0.82); ax.set_xlabel("Coverage (answered fraction)")
    axs[0].set_ylabel("Hallucination rate\n(answered and wrong, over all)")
    h, l = axs[0].get_legend_handles_labels(); o = [l.index(SHORT[n]) for n in FACT] + [l.index("A1 (R+F, no abst.)"), l.index("A2 (R+F+V, no abst.)")]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02), columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, "fig3_tradeoff")

# ---------- Fig. 4: factorial effects (3 outcomes) ----------
def fig_effects():
    FE = pd.read_csv(OUT + "/factorial_effects.csv")
    outs = [("halluc", "Hallucination rate (pp)"), ("correct", "Correct-answer rate (pp)"), ("AURCx100", "AURC (10$^{-2}$)")]
    effs = ["R", "F", "V", "RxF", "RxV", "FxV", "RxFxV"]; lab = ["R", "F", "V", "R$\\times$F", "R$\\times$V", "F$\\times$V", "R$\\times$F$\\times$V"]
    dcol = {"HaluEval-QA": C[0], "TriviaQA": C[1], "NQ-Open": C[2]}; dmk = {"HaluEval-QA": "o", "TriviaQA": "s", "NQ-Open": "^"}
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.7), sharey=True)
    for ax, (o, t) in zip(axs, outs):
        for i, ds in enumerate(DS):
            q = FE[(FE.outcome == o) & (FE.dataset == ds)].set_index("effect").loc[effs]
            y = np.arange(len(effs)) + (i - 1) * 0.24
            ax.errorbar(q.est_pp, y, xerr=[q.est_pp - q.lo, q.hi - q.est_pp], fmt=dmk[ds], ms=3.5, color=dcol[ds], mec="#ffffff", mew=0.5,
                        elinewidth=0.9, capsize=1.5, label=ds)
        ax.axvline(0, color=INK2, lw=0.7); ax.set_title(t, color=INK); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(effs))); axs[0].set_yticklabels(lab); axs[0].invert_yaxis()
    axs[0].text(0.02, -0.17, "negative = fewer hallucinations", transform=axs[0].transAxes, fontsize=6, color=INK2)
    axs[1].text(0.02, -0.17, "positive = more correct answers", transform=axs[1].transAxes, fontsize=6, color=INK2)
    axs[2].text(0.02, -0.17, "negative = better risk-coverage", transform=axs[2].transAxes, fontsize=6, color=INK2)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "fig4_factorial_effects")

# ---------- Fig. 5: error taxonomy ----------
def fig_taxonomy():
    T = pd.read_csv(OUT + "/error_taxonomy.csv")
    cats = list(T.columns[2:])
    short = ["Answered, correct", "Wrong, no evidence", "Wrong, evidence present", "Abstained, no evidence",
             "Abstained, evidence present", "Rejected by V, wrong", "Rejected by V, correct"]
    cc = ["#008a17", "#ec4647", "#f47230", "#84b9f3", "#1757ac", "#00b894", "#f2a600"]
    hatch = ["", "////", "\\\\\\\\", "", "....", "", "xxxx"]
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.35), sharey=True)
    systems = ["S4 RAG", "S5 RAG+V", "S6 RAG+FT", "S7 RAG+FT+V"]
    for ax, ds in zip(axs, DS):
        q = T[T.dataset == ds].set_index("system").loc[systems]; left = np.zeros(len(systems))
        for c, s, col, ht in zip(cats, short, cc, hatch):
            v = q[c].values
            ax.barh(range(len(systems)), v, left=left, color=col, edgecolor="#ffffff", linewidth=0.8, hatch=ht, label=s, height=0.72)
            for j, (lv, vv) in enumerate(zip(left, v)):
                if vv >= 0.09 and not ht: ax.text(lv + vv / 2, j, f"{vv*100:.0f}", ha="center", va="center", fontsize=5.8,
                                        color="#0b0b0b" if col in ("#f2a600", "#84b9f3", "#00b894") else "#ffffff")
            left += v
        ax.set_title(ds, color=INK); ax.set_xlim(0, 1); ax.set_xlabel("Share of questions"); ax.grid(False)
    axs[0].set_yticks(range(len(systems))); axs[0].set_yticklabels([SHORT[s] for s in systems]); axs[0].invert_yaxis()
    plt.rcParams["hatch.color"] = "#ffffff"
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, "fig5_taxonomy")

if __name__ == "__main__":
    plt.rcParams["hatch.color"] = "#ffffff"; plt.rcParams["hatch.linewidth"] = 0.5
    fig_pipeline(); fig_rc(); fig_tradeoff(); fig_effects(); fig_taxonomy(); print("figures written to", FIG)
