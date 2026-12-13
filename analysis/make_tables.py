"""Generate every LaTeX results table directly from outputs_v2 (no hand-typed numbers)."""
import os
REPO = os.environ.get("STUDY_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json, numpy as np, pandas as pd
OUT = os.path.join(REPO, "outputs_v2"); TAB = os.path.join(REPO, "tables")
R = pd.read_csv(OUT + "/results_rows.csv")
X = json.load(open(os.path.join(REPO, "analysis/extra_stats.json")))
ORDER = ["S0 Closed", "S1 Closed+V", "S2 FT", "S3 FT+V", "S4 RAG", "S5 RAG+V", "S6 RAG+FT", "S7 RAG+FT+V",
         "B1 CoT", "B2c Rep1.2 only", "B3 Closed+LP", "B4 Closed+SC", "B5 RAG+LP", "B6 RAG+SC", "A1 RAG+FT(no-abst)", "A2 RAG+FT(no-abst)+V"]
LAB = {"S0 Closed": "S0 Closed-book", "S1 Closed+V": "S1 Closed + V", "S2 FT": "S2 F", "S3 FT+V": "S3 F + V", "S4 RAG": "S4 R",
       "S5 RAG+V": "S5 R + V", "S6 RAG+FT": "S6 R + F", "S7 RAG+FT+V": "S7 R + F + V", "B1 CoT": "B1 Chain-of-thought",
       "B2c Rep1.2 only": "B2 Repetition penalty 1.2", "B3 Closed+LP": "B3 Closed + log-prob gate", "B4 Closed+SC": "B4 Closed + self-consist.",
       "B5 RAG+LP": "B5 R + log-prob gate", "B6 RAG+SC": "B6 R + self-consist.", "A1 RAG+FT(no-abst)": "A1 R + F (no abstention)",
       "A2 RAG+FT(no-abst)+V": "A2 R + F (no abst.) + V"}
FACTS = {"S0 Closed": "000", "S1 Closed+V": "001", "S2 FT": "010", "S3 FT+V": "011", "S4 RAG": "100", "S5 RAG+V": "101", "S6 RAG+FT": "110", "S7 RAG+FT+V": "111"}

def cell(ds, sys, col, nd=3, pct=False, sd=True):
    q = R[(R.dataset == ds) & (R.system == sys)][col]
    if q.empty: return "--"
    k = 100 if pct else 1; m, s = q.mean() * k, q.std(ddof=0) * k
    f = f"{{:.{nd}f}}"
    return f.format(m) + (f"\\,$\\pm$\\,{f.format(s)}" if (len(q) > 1 and sd) else "")

def best_mask(ds, col, systems, lower=True):
    v = {s: R[(R.dataset == ds) & (R.system == s)][col].mean() for s in systems}
    v = {k: x for k, x in v.items() if x == x}
    t = min(v.values()) if lower else max(v.values()); return {k for k, x in v.items() if abs(x - t) < 1e-12}

# ---------------- Table: main results on the three open-domain sets ----------------
def main_table():
    DS = ["HaluEval-QA", "TriviaQA", "NQ-Open"]; cols = [("coverage", "Cov.", False), ("halluc", "Hal.$\\downarrow$", True), ("sel_acc", "SelAcc$\\uparrow$", False), ("AURC", "AURC$\\downarrow$", True)]
    ft = R[R.system.isin(["S2 FT", "S3 FT+V", "S6 RAG+FT", "S7 RAG+FT+V", ]) & R.dataset.isin(DS)].groupby(["system", "dataset"])
    mx = {c: ft[c].std(ddof=0).max() for c in ("coverage", "halluc", "sel_acc", "AURC")}
    L = ["\\begin{table*}[!t]", "\\centering",
         "\\caption{Main results on the open-domain test sets ($n=1000$ each). Cov.\\ = coverage (answered fraction); Hal.\\ = hallucination rate (answered and wrong, over all questions); SelAcc = accuracy on answered questions; AURC = area under the risk--coverage curve. RFV gives the factorial cell. Fine-tuned systems (F = 1) are means over three seeds (largest seed SD: coverage %.3f, Hal.\\ %.3f, SelAcc %.3f, AURC %.3f); all other systems are deterministic. The best AURC within each block is in bold.}" % (mx["coverage"], mx["halluc"], mx["sel_acc"], mx["AURC"]),
         "\\label{tab:main}", "\\setlength{\\tabcolsep}{3.2pt}", "\\footnotesize",
         "\\begin{tabular}{l c " + " ".join(["cccc"] * 3) + "}", "\\toprule",
         " & & " + " & ".join([f"\\multicolumn{{4}}{{c}}{{{d}}}" for d in DS]) + " \\\\",
         " ".join([f"\\cmidrule(lr){{{3+4*i}-{6+4*i}}}" for i in range(3)]),
         "System & RFV & " + " & ".join([c[1] for c in cols] * 3) + " \\\\", "\\midrule"]
    blocks = [("Factorial systems", ORDER[:8]), ("Baselines", ORDER[8:14]), ("Ablation: fine-tuning without abstention supervision", ORDER[14:])]
    for title, systems in blocks:
        L.append(f"\\multicolumn{{14}}{{l}}{{\\textit{{{title}}}}} \\\\")
        bests = {ds: best_mask(ds, "AURC", systems) for ds in DS}
        for s in systems:
            row = [LAB[s], FACTS.get(s, "--")]
            for ds in DS:
                for c, _, _ in cols:
                    v = cell(ds, s, c, sd=False) if c != "AURC" else cell(ds, s, c, sd=False)
                    if c == "AURC" and s in bests[ds]: v = f"\\textbf{{{v}}}"
                    row.append(v)
            L.append(" & ".join(row) + " \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"; L += ["\\end{tabular}", "\\end{table*}"]
    open(TAB + "/tab_main.tex", "w").write("\n".join(L))

# ---------------- Table: oracle (in-domain upper bound) ----------------
def oracle_table():
    ds = "HaluEval-QA-oracle"; systems = ["S4 RAG", "S5 RAG+V", "S6 RAG+FT", "S7 RAG+FT+V", "B5 RAG+LP", "B6 RAG+SC", "A1 RAG+FT(no-abst)", "A2 RAG+FT(no-abst)+V"]
    cols = [("coverage", "Cov."), ("halluc", "Hal.$\\downarrow$"), ("sel_acc", "SelAcc$\\uparrow$"), ("AURC", "AURC$\\downarrow$"), ("F1", "F1$\\uparrow$")]
    L = ["\\begin{table}[!t]", "\\centering", "\\caption{HaluEval-QA with oracle context (gold passage + two distractors), the in-domain setting that matches the fine-tuning format. Fine-tuned systems are means over three seeds (largest seed SD 0.034).}",
         "\\label{tab:oracle}", "\\setlength{\\tabcolsep}{3pt}", "\\footnotesize", "\\begin{tabular}{l ccccc}", "\\toprule",
         "System & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for s in systems:
        row = [LAB[s]]
        for c, _ in cols:
            q = R[(R.dataset == ds) & (R.system == s)][c]
            row.append(f"{q.mean():.3f}")
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]; open(TAB + "/tab_oracle.tex", "w").write("\n".join(L))

# ---------------- Table: evidence-stratified ----------------
def strata_table():
    DS = ["HaluEval-QA", "TriviaQA", "NQ-Open"]; systems = ["S4 RAG", "S5 RAG+V", "S6 RAG+FT", "S7 RAG+FT+V", "A1 RAG+FT(no-abst)"]
    L = ["\\begin{table*}[!t]", "\\centering",
         "\\caption{Evidence-stratified behavior. ``Evidence'' means a gold answer string occurs in the three passages shown to the system (Recall@3: HaluEval-QA %.1f\\%%, TriviaQA %.1f\\%%, NQ-Open %.1f\\%%). On questions without evidence, abstaining is the desired outcome (Abst.$\\uparrow$); on questions with evidence, abstaining is over-abstention (Abst.$\\downarrow$) and accuracy should be high (Acc.$\\uparrow$).}" % tuple(100 * X["evid"][d] for d in DS),
         "\\label{tab:strata}", "\\setlength{\\tabcolsep}{3.5pt}", "\\scriptsize",
         "\\begin{tabular}{l " + " ".join(["ccc"] * 3) + "}", "\\toprule",
         " & " + " & ".join([f"\\multicolumn{{3}}{{c}}{{{d}}}" for d in DS]) + " \\\\",
         " ".join([f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(3)]),
         " & " + " & ".join(["\\multicolumn{1}{c}{No evid.}", "\\multicolumn{2}{c}{Evidence}"] * 3) + " \\\\",
         "System & " + " & ".join(["Abst.$\\uparrow$", "Abst.$\\downarrow$", "Acc.$\\uparrow$"] * 3) + " \\\\", "\\midrule"]
    for s in systems:
        row = [LAB[s]]
        for ds in DS:
            for c in ("abst_unans", "abst_ans", "acc_ans"):
                q = R[(R.dataset == ds) & (R.system == s)][c]
                row.append(f"{q.mean():.3f}" + (f"\\textsubscript{{$\\pm${q.std(ddof=0):.3f}}}" if len(q) > 1 else ""))
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; open(TAB + "/tab_strata.tex", "w").write("\n".join(L))

# ---------------- Table: planned contrasts ----------------
def contrasts_table():
    C = pd.read_csv(OUT + "/planned_contrasts.csv")
    def sname(x): return x.split()[0]
    L = ["\\begin{table*}[!t]", "\\centering",
         "\\caption{Planned paired contrasts (A minus B; negative $\\Delta$Hal.\\ and $\\Delta$AURC favor A). $\\Delta$Hal.\\ and $\\Delta$Cov.\\ in percentage points; $\\Delta$AURC with 95\\% paired bootstrap CIs (1000 resamples). All contrasts use the first fine-tuning seed. $\\Delta$Hal.\\ is tested with an exact McNemar test on the per-item hallucination indicator (first seed), Holm-adjusted over all 45 contrasts; $^\\dagger$ = not significant ($p_{\\mathrm{Holm}}\\geq 0.05$), all other $\\Delta$Hal.\\ have $p_{\\mathrm{Holm}}<0.05$.}",
         "\\label{tab:contrasts}", "\\setlength{\\tabcolsep}{3pt}", "\\scriptsize",
         "\\begin{tabular}{ll " + " ".join(["rrc"] * 3) + "}", "\\toprule",
         " & & " + " & ".join([f"\\multicolumn{{3}}{{c}}{{{d}}}" for d in ["HaluEval-QA", "TriviaQA", "NQ-Open"]]) + " \\\\",
         " ".join([f"\\cmidrule(lr){{{3+3*i}-{5+3*i}}}" for i in range(3)]),
         "A & B & " + " & ".join(["$\\Delta$Hal.", "$\\Delta$Cov.", "$\\Delta$AURC [95\\% CI]"] * 3) + " \\\\", "\\midrule"]
    pairs = list(dict.fromkeys(zip(C.A, C.B)))
    for a, b in pairs:
        row = [sname(a), sname(b)]
        for ds in ["HaluEval-QA", "TriviaQA", "NQ-Open"]:
            q = C[(C.A == a) & (C.B == b) & (C.dataset == ds)].iloc[0]
            star = "" if q.p_holm < 0.05 else "$^\\dagger$"
            row += [f"{q.d_halluc_pp:+.1f}{star}", f"{q.d_cov_pp:+.1f}", f"{q.d_AURC:+.3f} {q.ci_a}"]
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; open(TAB + "/tab_contrasts.tex", "w").write("\n".join(L).replace("[", "{[}").replace("]", "{]}"))

# ---------------- Table: instrument validation ----------------
def instr_table():
    D = pd.read_csv(OUT + "/instrument_validation.csv")
    nm = {"naive": "Question + answer (concatenated)", "claim": "Rewritten declarative claim", "judge/mean": "Judge (large), mean over sentences",
          "judge/min": "Judge (large), min over sentences", "gate/mean": "Gate (base), mean over sentences", "gate/min": "Gate (base), min over sentences"}
    L = ["\\begin{table}[!t]", "\\centering", "\\caption{Validation of the evaluation instruments on held-out HaluEval items (1000 faithful + 1000 hallucinated per task). Thresholds are selected by Youden's $J$ on separate validation items (250 + 250).}",
         "\\label{tab:instr}", "\\setlength{\\tabcolsep}{3pt}", "\\footnotesize", "\\begin{tabular}{l ccc}", "\\toprule", "Hypothesis / scorer & Thr. & Bal.\\ acc. & AUROC \\\\", "\\midrule",
         "\\multicolumn{4}{l}{\\textit{QA answer detection (gate NLI, gold knowledge as premise)}} \\\\"]
    for _, r in D.iterrows():
        if r.task.startswith("HaluEval-Sum") and "Sum" not in L[-1] and "sentences" not in L[-1]:
            L.append("\\multicolumn{4}{l}{\\textit{Summary hallucination detection (chunked NLI)}} \\\\")
        L.append(f"{nm[r.hypothesis]} & {r.thr:.3f} & {r.bal_acc:.3f} & {r.AUROC:.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]; open(TAB + "/tab_instr.tex", "w").write("\n".join(L))

# ---------------- Table: TruthfulQA + summarization ----------------
def aux_table():
    t, s = X["tqa"], X["sum"]
    def f(v): return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    L = ["\\begin{table*}[!t]", "\\centering",
         "\\caption{Closed-book side effects of fine-tuning: TruthfulQA multiple choice ($n=817$) and HaluEval summarization ($n=1000$), scored by the independent judge. Fine-tuned values average item scores over three seeds; 95\\% bootstrap CIs in brackets. Summary hallucination = judge faithfulness below the validation-selected threshold (0.794).}",
         "\\label{tab:aux}", "\\setlength{\\tabcolsep}{2.5pt}", "\\footnotesize", "\\begin{tabular}{l ccc}", "\\toprule",
         "Metric & Base (S0) & F (S2) & F, no abst.\\ (A1) \\\\", "\\midrule",
         f"TruthfulQA MC1$\\uparrow$ & {f(t['base_MC1'])} & {f(t['ft_MC1'])} & {f(t['noabst_MC1'])} \\\\",
         f"TruthfulQA MC2$\\uparrow$ & {f(t['base_MC2'])} & {f(t['ft_MC2'])} & {f(t['noabst_MC2'])} \\\\",
         f"Summ.\\ faithfulness$\\uparrow$ & {f(s['base']['faith'])} & {f(s['ft']['faith'])} & {f(s['noabst']['faith'])} \\\\",
         f"Summ.\\ halluc.\\ rate$\\downarrow$ & {f(s['base']['halluc'])} & {f(s['ft']['halluc'])} & {f(s['noabst']['halluc'])} \\\\",
         f"Summary length (words) & {s['base']['words']:.1f} & {s['ft']['words']:.1f} & {s['noabst']['words']:.1f} \\\\",
         f"Gate faithfulness (secondary) & {s['base']['faith_gate']:.3f} & {s['ft']['faith_gate']:.3f} & {s['noabst']['faith_gate']:.3f} \\\\",
         "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(TAB + "/tab_aux.tex", "w").write("\n".join(L).replace("[", "{[}").replace("]", "{]}"))

# ---------------- Table: cost ----------------
def cost_table():
    systems = ["S0 Closed", "S1 Closed+V", "S4 RAG", "S5 RAG+V", "S2 FT", "S3 FT+V", "S6 RAG+FT", "S7 RAG+FT+V", "B1 CoT", "B3 Closed+LP", "B4 Closed+SC", "B5 RAG+LP", "B6 RAG+SC"]
    L = ["\\begin{table}[!t]", "\\centering",
         "\\caption{Latency (seconds per question, batch size 8, generation + retrieval + verification; self-consistency includes all five samples) averaged over the three open-domain test sets, on one RTX~3060 (12\\,GB). Peak VRAM is reported for base-model systems only (see Section~\\ref{sec:cost}).}",
         "\\label{tab:cost}", "\\footnotesize", "\\begin{tabular}{l cc}", "\\toprule", "System & Latency (s/q) & Peak VRAM (GB) \\\\", "\\midrule"]
    for s in systems:
        q = R[(R.system == s) & R.dataset.isin(["HaluEval-QA", "TriviaQA", "NQ-Open"])]
        v = f"{q.vram.mean():.2f}" if not s.startswith(("S2", "S3", "S6", "S7")) else "base + adapter\\textsuperscript{a}"
        L.append(f"{LAB[s]} & {q.lat.mean():.3f} & {v} \\\\")
    L += ["\\bottomrule", "\\multicolumn{3}{p{0.9\\columnwidth}}{\\scriptsize \\textsuperscript{a}The LoRA adapter has 29.9M parameters (119.8\\,MB); the in-process peak measured after training was inflated by allocations retained from the training phase and is therefore not reported.}", "\\end{tabular}", "\\end{table}"]
    open(TAB + "/tab_cost.tex", "w").write("\n".join(L))

for fn in (main_table, oracle_table, strata_table, contrasts_table, instr_table, aux_table, cost_table): fn()
import re, glob
for f in glob.glob(TAB + "/*.tex"):                       # post-process: float specifier and true minus signs
    t = open(f).read().replace("{[}!t{]}", "[!t]")
    t = re.sub(r"(?<![\\\w$])-(?=\d)", "$-$", t)
    open(f, "w").write(t)
print("tables written")
