"""Claim vs plain (question+answer) NLI hypothesis: paired comparison per verified system and dataset.
Inputs: outputs_v2/ckpt_full.pkl and naive_rescore.pkl (from rescore_naive.py).
Outputs: naive_summary.csv, naive_summary.json and ../tables/tab_naive.tex
Paired item bootstrap (B=2000): items are resampled jointly for both hypotheses and all seeds; the statistic is the
seed-averaged difference naive - claim."""
import os
REPO = os.environ.get("STUDY_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json, pickle, numpy as np, pandas as pd
NB = os.path.join(REPO, "halluc_study_v2_final.ipynb")
cells = [''.join(c['source']) for c in json.load(open(NB, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
# only the pure-python metric helpers of cell 4 are needed; give it the names it expects from cell 1
G = dict(np=np, pd=pd, re=__import__("re"), string=__import__("string"), random=__import__("random"), SEED=42,
         MAX_ANS_WORDS=32, THR_RULE="risk", TARGET_RISK=0.20)
exec("import numpy as np, pandas as pd, re, string, random, json, os, time\n" + cells[4], G)
summarize, aurc, auroc, prep_conf = G["summarize"], G["aurc"], G["auroc"], G["prep_conf"]

ck = pickle.load(open(os.path.join(REPO, "outputs_v2/ckpt_full.pkl"), "rb")); RUN = ck["RUN"]
NV = pickle.load(open(os.path.join(REPO, "analysis/naive_rescore.pkl"), "rb"))

ORDER = ["S1 Closed+V", "S3 FT+V", "S5 RAG+V", "S7 RAG+FT+V", "A2 RAG+FT(no-abst)+V"]
DSO = ["HaluEval-QA", "HaluEval-QA-oracle", "TriviaQA", "NQ-Open"]
rng = np.random.default_rng(0); B = 2000
def stats(r, conf, thr):
    x = dict(r); x["conf"] = conf; x["thr"] = thr; return summarize(x)
rows = []
for name in ORDER:
    seeds = sorted({s for (n, s) in NV["scores"] if n == name})
    for ds in DSO:
        if (name, seeds[0], ds) not in RUN: continue
        runs = [RUN[(name, s, ds)] for s in seeds]
        nconf = [NV["scores"][(name, s)][ds] for s in seeds]
        nthr = [NV["thr"][(name, s)]["thr"] for s in seeds]
        rules = [NV["thr"][(name, s)]["rule"] for s in seeds]
        sc = [summarize(r) for r in runs]; sn = [stats(r, c, t) for r, c, t in zip(runs, nconf, nthr)]
        mean = lambda L, k: float(np.nanmean([d[k] for d in L]))
        n = len(runs[0]["hit"])
        # paired bootstrap of AURC and AUROC_ans differences (threshold-free ranking quality)
        dA, dR = [], []
        for _ in range(B):
            idx = rng.integers(0, n, n)
            a_c = np.mean([aurc(prep_conf(G["sub"](r, idx)), r["hit"][idx].astype(bool)) for r in runs])
            a_n = np.mean([aurc(prep_conf(G["sub"](dict(r, conf=c), idx)), r["hit"][idx].astype(bool)) for r, c in zip(runs, nconf)])
            dA.append(a_n - a_c)
        row = dict(system=name, dataset=ds, seeds=len(seeds),
                   rule_naive=";".join(sorted(set(r.split(" ")[0] for r in rules))),
                   **{f"{k}_claim": mean(sc, k) for k in ("coverage", "halluc", "sel_acc", "AURC", "AUROC_ans")},
                   **{f"{k}_naive": mean(sn, k) for k in ("coverage", "halluc", "sel_acc", "AURC", "AUROC_ans")})
        row["dAURC"] = row["AURC_naive"] - row["AURC_claim"]; row["dAURC_lo"], row["dAURC_hi"] = np.percentile(dA, [2.5, 97.5])
        row["dAUROC_ans"] = row["AUROC_ans_naive"] - row["AUROC_ans_claim"]
        rows.append(row); print(name, ds, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(REPO, "analysis/naive_summary.csv"), index=False)
thr = {f"{n}|{s}": v for (n, s), v in NV["thr"].items()}
json.dump(dict(rows=rows, thr=thr, check2=max(NV["check2"].values())), open(os.path.join(REPO, "analysis/naive_summary.json"), "w"), indent=1, default=float)

# ---- LaTeX table ----
SHORT = {"S1 Closed+V": "S1", "S3 FT+V": "S3", "S5 RAG+V": "S5", "S7 RAG+FT+V": "S7", "A2 RAG+FT(no-abst)+V": "A2"}
DSN = {"HaluEval-QA": "HaluEval", "HaluEval-QA-oracle": "Oracle", "TriviaQA": "TriviaQA", "NQ-Open": "NQ-Open"}
f = lambda x: f"{x:.3f}".replace("-", "$-$")
L = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{Verifier hypothesis ablation: LLM-rewritten claim (as in all main results) versus the plain ``question answer'' concatenation, scored by the same gate on the same answers and passages. The threshold of each variant is tuned on the same validation sets with the same rule. AURC and AUROC$_{\mathrm{ans}}$ are threshold-free; $\Delta$AURC $=$ plain $-$ claim with 95\% paired bootstrap CI (negative favors the plain hypothesis); bold marks CIs that exclude zero. Fine-tuned systems are averaged over three seeds.}",
     r"\label{tab:naive}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular}{llcccccccc}", r"\toprule",
     r" & & \multicolumn{2}{c}{Coverage} & \multicolumn{2}{c}{Hal.\ rate} & \multicolumn{2}{c}{AUROC$_{\mathrm{ans}}$} & \multicolumn{2}{c}{AURC} \\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
     r"Sys. & Dataset & claim & plain & claim & plain & claim & plain & claim & plain\,/\,$\Delta$ [95\% CI] \\", r"\midrule"]
prev = None
for r in rows:
    if prev and prev != r["system"]: L.append(r"\midrule")
    sig = r["dAURC_hi"] < 0 or r["dAURC_lo"] > 0
    d = f"{f(r['dAURC'])} [{f(r['dAURC_lo'])}, {f(r['dAURC_hi'])}]"
    if sig: d = r"\textbf{" + d + "}"
    L.append(f"{SHORT[r['system']] if prev != r['system'] else ''} & {DSN[r['dataset']]} & {f(r['coverage_claim'])} & {f(r['coverage_naive'])} & "
             f"{f(r['halluc_claim'])} & {f(r['halluc_naive'])} & {f(r['AUROC_ans_claim'])} & {f(r['AUROC_ans_naive'])} & "
             f"{f(r['AURC_claim'])} & {f(r['AURC_naive'])}\\,/\\,{d} \\\\")
    prev = r["system"]
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(os.path.join(REPO, "tables/tab_naive.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("written tab_naive.tex")
