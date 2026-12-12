"""Extra statistics for the manuscript, computed from outputs_v2/ckpt_full.pkl (no re-generation)."""
import os
REPO = os.environ.get("STUDY_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import pickle, json, random, re, string, numpy as np, sys
OUT = os.path.join(REPO, "outputs_v2"); d = pickle.load(open(OUT + "/ckpt_full.pkl", "rb"))
rng = np.random.default_rng(0)
def ci(x, B=2000):
    x = np.asarray(x, float); m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return float(np.mean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
res = {}
# TruthfulQA: per-seed means, seed-averaged item scores, paired difference FT - base
T = d["TQARUN"]; b1, b2 = T[("S0 Closed", 0)]["MC1"], T[("S0 Closed", 0)]["MC2"]
f1 = np.mean([T[("S2 FT", s)]["MC1"] for s in (42, 43, 44)], 0); f2 = np.mean([T[("S2 FT", s)]["MC2"] for s in (42, 43, 44)], 0)
a1, a2 = T[("A1 RAG+FT(no-abst)", 42)]["MC1"], T[("A1 RAG+FT(no-abst)", 42)]["MC2"]
res["tqa"] = dict(base_MC1=ci(b1), base_MC2=ci(b2), ft_MC1=ci(f1), ft_MC2=ci(f2), noabst_MC1=ci(a1), noabst_MC2=ci(a2),
                  ft_seed_MC1=[float(T[("S2 FT", s)]["MC1"].mean()) for s in (42, 43, 44)], ft_seed_MC2=[float(T[("S2 FT", s)]["MC2"].mean()) for s in (42, 43, 44)],
                  d_MC1=ci(f1 - b1), d_MC2=ci(f2 - b2), n=len(b1))
# Summarization (THR_SUM = 0.794 from instrument validation, judge/mean)
S = d["SUMRUN"]; TH = 0.794
def sstats(keys):
    fj = np.mean([S[k]["fj"] for k in keys], 0); h = np.mean([(S[k]["fsel"] < TH).astype(float) for k in keys], 0)
    w = np.mean([S[k]["words"] for k in keys], 0); fg = np.mean([S[k]["fg"] for k in keys], 0)
    return fj, h, w, fg
B = sstats([("S0 Closed", 0)]); F = sstats([("S2 FT", s) for s in (42, 43, 44)]); A = sstats([("A1 RAG+FT(no-abst)", 42)])
res["sum"] = {nm: dict(faith=ci(x[0]), halluc=ci(x[1]), words=float(x[2].mean()), faith_gate=float(x[3].mean()),
                       lat=float(np.mean([S[k]["lat"] for k in ks])))
              for nm, x, ks in (("base", B, [("S0 Closed", 0)]), ("ft", F, [("S2 FT", s) for s in (42, 43, 44)]), ("noabst", A, [("A1 RAG+FT(no-abst)", 42)]))}
res["sum"]["ft_seed_halluc"] = [float((S[("S2 FT", s)]["fsel"] < TH).mean()) for s in (42, 43, 44)]
res["sum"]["d_halluc_ft_base"] = ci(F[1] - B[1]); res["sum"]["d_faith_ft_base"] = ci(F[0] - B[0])
# length-controlled check: hallucination rate within word-count bins (does FT win only because of length?)
from scipy.stats import spearmanr
res["sum"]["spearman_words_faith_base"] = float(spearmanr(B[2], B[0]).correlation)
bins = np.quantile(np.r_[B[2], F[2]], [0, .25, .5, .75, 1.0]); lc = []
for lo, hi in zip(bins[:-1], bins[1:]):
    mb, mf = (B[2] >= lo) & (B[2] <= hi), (F[2] >= lo) & (F[2] <= hi)
    lc.append(dict(lo=float(lo), hi=float(hi), n_base=int(mb.sum()), n_ft=int(mf.sum()), halluc_base=float(B[1][mb].mean()), halluc_ft=float(F[1][mf].mean())))
res["sum"]["length_bins"] = lc
# answer-length / latency audit of QA predictions
R = d["RUN"]
def words(nm, s, ds): return float(np.mean([len(str(p).split()) for p in R[(nm, s, ds)]["pred"]]))
res["pred_words"] = {f"{nm}|{ds}": words(nm, s, ds) for nm, s in (("S4 RAG", 0), ("S6 RAG+FT", 42), ("S0 Closed", 0), ("S2 FT", 42)) for ds in ("TriviaQA", "NQ-Open", "HaluEval-QA")}
# model-own abstention rate
res["model_abst"] = {f"{nm}|{ds}": float(np.mean([R[k]["mab"].mean() for k in R if k[0] == nm and k[2] == ds])) for nm in ("S0 Closed", "S4 RAG", "S2 FT", "S6 RAG+FT", "A1 RAG+FT(no-abst)") for ds in ("HaluEval-QA", "HaluEval-QA-oracle", "TriviaQA", "NQ-Open") if any(k[0] == nm and k[2] == ds for k in R)}
# evidence rates
res["evid"] = {ds: float(R[[k for k in R if k[2] == ds][0]]["evid"].mean()) for ds in ("HaluEval-QA", "HaluEval-QA-oracle", "TriviaQA", "NQ-Open")}
# claim rewriting: number of cached claims
res["n_claims"] = len(d["CLAIM"])
# seed-level spread of S6/S7 on all datasets
res["sft_trainable_params"] = 36 * (16 * (2048 + 2048) * 2 + 16 * (2048 + 256) * 2 + 16 * (2048 + 11008) * 3)
json.dump(res, open(os.path.join(REPO, "analysis/extra_stats.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
