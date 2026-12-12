"""Tests for the pure (no-GPU) logic of the study notebook and precheck.py.
Run: python -m pytest -q test_study_logic.py   (or: python test_study_logic.py)
The notebook's own utility cell is executed directly, so the tests exercise the code that will run."""
import json, math, os, sys, tempfile, gzip, importlib
from functools import wraps
from pathlib import Path
import numpy as np

NB = Path(os.environ.get("NOTEBOOK", "/home/claude/outputs/halluc_study_v3.ipynb"))
PRECHECK_DIR = Path(os.environ.get("PRECHECK_DIR", "/home/claude/outputs"))

def notebook_cell(marker):
    nb = json.loads(NB.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and marker in src:
            return src
    raise KeyError(marker)

# ---- execute the notebook's utility cell (metrics, selective prediction, statistics) ----
MAX_ANS_WORDS = 32
_ns = {"np": np, "__name__": "nb_utils", "MAX_ANS_WORDS": MAX_ANS_WORDS}
import re, string, math as _m, time as _t
from collections import Counter
_ns.update(re=re, string=string, Counter=Counter, math=_m, time=_t)
exec(notebook_cell("# ---- 1. TEXT NORMALISATION"), _ns)
norm, hit_fn, auroc, youden, holm = (_ns[k] for k in ("norm", "hit_fn", "auroc", "youden", "holm"))
aurc, aurc_opt, sel_acc_at, prep_conf, t_ci = (_ns[k] for k in ("aurc", "aurc_opt", "sel_acc_at", "prep_conf", "t_ci"))

def test_norm():
    assert norm("The Quick, Brown!") == "quick brown"

def test_hit_rules():
    assert hit_fn("Paris", ["Paris"]) == 1
    assert hit_fn("The Paris", ["Paris"]) == 1
    assert hit_fn("Paris or Lyon", ["Paris"]) == 0
    assert hit_fn("not Paris", ["Paris"]) == 0
    assert hit_fn("I think it is Paris, probably in France", ["Paris"]) == 0
    assert hit_fn("", ["Paris"]) == 0
    assert hit_fn("x " * 40, ["x"]) == 0          # answer stuffing is never a hit

def test_auroc_and_youden():
    assert abs(auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) - 1.0) < 1e-12
    assert abs(auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1])) < 1e-12
    t = youden([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert 0.2 < t <= 0.8

def test_holm_hand_calculation():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

def test_risk_coverage_perfect_ranking():
    conf = np.array([0.9, 0.8, 0.1, 0.0]); hit = np.array([1, 1, 0, 0])
    assert abs(aurc(conf, hit) - aurc_opt(hit)) < 1e-12   # perfect ranking attains the optimal AURC
    assert sel_acc_at(conf, hit, 0.5) == 1.0

def test_refusals_rank_last():
    conf = np.array([0.9, 0.1]); mab = np.array([False, True])
    c = prep_conf(conf, mab, noise=False)
    assert c[1] < c[0]

def test_t_ci_known_values():
    m, lo, hi = t_ci([1.0, 2.0, 3.0])
    assert abs(m - 2.0) < 1e-12 and abs(hi - lo - 2 * 4.302652729911275 / math.sqrt(3) * 1.0) < 1e-3

def test_factorial_sign_recovers_main_effects():
    # 2^3 design: a linear model with known effects must be recovered exactly
    CONFIGS = [(r, f, v) for r in (0, 1) for f in (0, 1) for v in (0, 1)]
    Y = np.array([10 * r + 3 * f - 2 * v for r, f, v in CONFIGS], float)
    EFF = {"R": [0], "F": [1], "V": [2], "RxF": [0, 1]}
    SIGN = np.array([[np.prod([1 if c[i] else -1 for i in idx]) for c in CONFIGS] for idx in EFF.values()], float)
    est = SIGN @ Y / 4
    assert np.allclose(est, [10, 3, -2, 0])

# ---- precheck.py data rules, on synthetic files ----
def _write_fixture(root):
    qa_dir = root / "HaluEval-main" / "data"; qa_dir.mkdir(parents=True)
    qa = [{"knowledge": f"passage {i} about entity {i}", "question": f"Q{i}?",
           "right_answer": f"answer{i}", "hallucinated_answer": "wrong"} for i in range(10000)]
    qa[5] = dict(qa[5], right_answer='""')                        # no content after normalisation
    with open(qa_dir / "qa_data.json", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in qa)
    sm = [{"document": " ".join(["w"] * (50 + i % 400)) + f" doc{i}", "right_summary": "s", "hallucinated_summary": "h"}
          for i in range(10000)]
    with open(qa_dir / "summarization_data.json", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in sm)
    wiki = root / "data" / "wiki"; wiki.mkdir(parents=True)
    with gzip.open(wiki / "psgs_w100.tsv.gz", "wt", encoding="utf-8") as f:
        f.write("id\ttext\ttitle\n")
        for i in range(1000): f.write(f"{i}\ttext {i}\ttitle {i}\n")


def keep_env(fn):
    """Restore HALLUC_* variables after a test, so the kernel's settings are not changed."""
    @wraps(fn)
    def wrapper():
        saved = {k: os.environ.get(k) for k in ("HALLUC_ROOT", "HALLUC_OUT")}
        try:
            return fn()
        finally:
            for k, v in saved.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
    return wrapper

@keep_env
def test_precheck_data_rules():
    tmp = Path(tempfile.mkdtemp())
    _write_fixture(tmp)
    os.environ["HALLUC_ROOT"] = str(tmp); os.environ["HALLUC_OUT"] = str(tmp / "out")
    sys.path.insert(0, str(PRECHECK_DIR))
    import precheck; importlib.reload(precheck)
    precheck.RESULTS.clear()
    precheck.section_qa(); precheck.section_sum(); precheck.section_wiki()
    res = {n: s for s, n, _ in precheck.RESULTS}
    assert res["QA: 10000 rows"] == "PASS"
    assert res["QA: empty gold answers (excluded by notebook)"] == "WARN"
    assert res["QA: enough unique usable questions for the split"] == "PASS"
    assert res["summaries: enough documents <= 350 words"] == "PASS"
    assert res["wiki: header is id, text, title"] == "PASS"
    assert res["wiki: first 1000 rows have 3 fields"] == "PASS"
    assert all(s != "FAIL" for s, _, _ in precheck.RESULTS)

@keep_env
def test_precheck_detects_bad_wiki_header():
    tmp = Path(tempfile.mkdtemp())
    _write_fixture(tmp)
    with gzip.open(tmp / "data" / "wiki" / "psgs_w100.tsv.gz", "wt", encoding="utf-8") as f:
        f.write("text\tid\n1\t2\n")
    os.environ["HALLUC_ROOT"] = str(tmp)
    sys.path.insert(0, str(PRECHECK_DIR))
    import precheck; importlib.reload(precheck)
    precheck.RESULTS.clear(); precheck.section_wiki()
    assert any(s == "FAIL" for s, n, _ in precheck.RESULTS if n.startswith("wiki: header"))

if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:
                failed += 1; print("FAIL", name, repr(e))
    print("ALL TESTS PASSED" if not failed else f"{failed} TEST(S) FAILED")
    sys.exit(1 if failed else 0)
