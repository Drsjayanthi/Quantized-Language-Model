"""Re-score the NLI verifier with the plain hypothesis "<question> <answer>" instead of the
LLM-rewritten claim, for every verified system (S1, S3, S5, S7, A2), every seed and dataset.

Reuses the notebook's own code cells (config, data, metrics, retrieval) so contexts, splits and
metrics are identical. Generations come from outputs_v2/ckpt_full.pkl; nothing is regenerated.
The threshold is re-tuned on the same validation sets with the same rule (risk 0.20, Youden fallback).

Sanity checks before any new number is trusted:
  1. evidence rates of the rebuilt contexts equal the stored ones;
  2. re-scoring with the stored claims reproduces the stored NLI scores;
  3. summarize() on the stored runs reproduces the stored metrics.
Run with the 'halluc' conda env:  python -I rescore_naive.py
"""
import os
REPO = os.environ.get("STUDY_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json, os, pickle, sys, time, faulthandler
_FH = open(os.path.join(REPO, "analysis/rescore_stack.txt"), "w"); faulthandler.dump_traceback_later(240, repeat=True, file=_FH)
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["HF_DATASETS_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"

NB = os.path.join(REPO, "halluc_study_v2_final.ipynb")
OUTF = os.path.join(REPO, "analysis/naive_rescore.pkl")
cells = [''.join(c['source']) for c in json.load(open(NB, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
G = globals()
exec(cells[1], G)                       # config
G["HAVE_FEVER"] = False                 # FEVER was not part of the reported run
exec(cells[3], G)                       # data + splits
exec(cells[4], G)                       # metrics / utils
# cell 6 without the generator-dependent claim maker and without the judge model
c6 = cells[6]
c6 = c6.replace('try: JUDGE, JUDGE_INDEPENDENT = load_nli(JUDGE_MODEL), True\nexcept Exception as e: JUDGE, JUDGE_INDEPENDENT = GATE, False; print("[warn] judge model unavailable, falling back to gate (evaluation is then circular):", str(e)[:120])',
                'JUDGE, JUDGE_INDEPENDENT = GATE, False')
assert 'JUDGE, JUDGE_INDEPENDENT = GATE, False' in c6
exec("from transformers import AutoTokenizer", G); exec(c6, G)
t0 = time.time(); exec(cells[8], G); print(f"contexts rebuilt in {time.time()-t0:.0f}s", flush=True)

ck = pickle.load(open(os.path.join(REPO, "outputs_v2/ckpt_full.pkl"), "rb"))
GEN, NLI_C, THR, RUN, ROWS, CLAIMS = ck["GEN"], ck["NLI_C"], ck["THR"], ck["RUN"], ck["ROWS"], ck["CLAIM"]

# ---- check 1: evidence flags ----
for (name, seed, ds), r in RUN.items():
    if ds in ANSW: assert (np.asarray(r["evid"], bool) == ANSW[ds]).all(), f"evidence mismatch {name} {ds}"
print("check 1 ok: contexts match the stored evidence flags", flush=True)

# ---- check 3: summarize reproduces stored metrics ----
mx = 0.0
for k, r in RUN.items():
    s = summarize(r)
    for m in ("coverage", "halluc", "sel_acc", "AURC"):
        if np.isfinite(s[m]): mx = max(mx, abs(s[m] - ROWS[k][m]))
print(f"check 3: max |summarize - stored| = {mx:.2e}", flush=True)

NLI_SYS = {"S1 Closed+V": "closed", "S5 RAG+V": "rag", "S3 FT+V": "closed", "S7 RAG+FT+V": "rag", "A2 RAG+FT(no-abst)+V": "rag"}
def tag_of(name, seed):
    if name.startswith("A2"): return f"noabst{seed}"
    return "base" if seed == 0 else f"ft{seed}"

def naive_scores(tag, mode, ds):
    pred = GEN[(tag, mode, ds)]["pred"]; qs = [x["question"] for x in ALL[ds]]
    e = ent_multi(GATE, CTX[ds], [f"{q} {a}" for q, a in zip(qs, pred)])
    return np.where([is_abstain(p) for p in pred], 0.0, e)
def claim_scores(tag, mode, ds):     # stored claims -> must reproduce NLI_C
    pred = GEN[(tag, mode, ds)]["pred"]; qs = [x["question"] for x in ALL[ds]]
    cl = [CLAIMS.get((q, a[:200]), f"{q} {a}") for q, a in zip(qs, pred)]
    e = ent_multi(GATE, CTX[ds], cl)
    return np.where([is_abstain(p) for p in pred], 0.0, e)

combos = sorted({(n, s) for (n, s, d) in RUN if n in NLI_SYS})
OUT = dict(rows=[], thr={}, scores={}, check2={})
for name, seed in combos:
    tag, mode = tag_of(name, seed), NLI_SYS[name]
    # check 2 on one evaluation dataset per combo
    dchk = [d for (n, s, d) in RUN if n == name and s == seed][0]
    old = NLI_C[(tag, mode, dchk)]["score"]; new = claim_scores(tag, mode, dchk)
    OUT["check2"][(name, seed)] = float(np.abs(old - new).max())
    # naive scores on validation + evaluation sets
    sc = {ds: naive_scores(tag, mode, ds) for ds in list(VAL) + [d for (n, s, d) in RUN if n == name and s == seed]}
    OUT["scores"][(name, seed)] = sc
    # threshold: same rule as get_thr
    rs = []
    for ds in VAL:
        g = GEN[(tag, mode, ds)]; mab, hit, _, _ = score_items(ALL[ds], g["pred"]); rs.append((sc[ds], hit, mab))
    conf, hit, mab = (np.concatenate([x[i] for x in rs]) for i in range(3)); k = ~mab
    t, rule = pick_thr(conf[k], hit[k]) if k.sum() > 10 and 0 < hit[k].mean() < 1 else (float(np.median(conf)), "median-fallback")
    acc = k & (conf >= t)
    OUT["thr"][(name, seed)] = dict(thr=t, rule=rule, val_coverage=float(acc.sum() / len(conf)), val_risk=float(1 - hit[acc].mean()) if acc.any() else float("nan"),
                                    old_thr=THR[(tag, mode, "nli")])
    for ds in sc:
        if ds in VAL: continue
        r = dict(RUN[(name, seed, ds)]); r["conf"] = sc[ds]; r["thr"] = t
        OUT["rows"].append(dict(system=name, seed=seed, dataset=ds, hyp="naive", **summarize(r)))
        OUT["rows"].append(dict(system=name, seed=seed, dataset=ds, hyp="claim", **summarize(RUN[(name, seed, ds)])))
    print(f"{name:22s} s{seed}: check2 max|diff|={OUT['check2'][(name, seed)]:.1e}  thr {THR[(tag, mode, 'nli')]:.3f} -> {t:.3f} ({rule})", flush=True)
    pickle.dump(OUT, open(OUTF, "wb"))

import pandas as pd
df = pd.DataFrame(OUT["rows"]); df.to_csv(OUTF.replace(".pkl", ".csv"), index=False)
print(df.groupby(["system", "dataset", "hyp"])[["coverage", "halluc", "sel_acc", "AURC", "AUROC", "AUROC_ans"]].mean().round(3).to_string())
