"""Pre-run checks for the hallucination study (no model is loaded).

Run from a Jupyter cell (after saving this file in D:\\NIGILA):
    import sys; sys.path.insert(0, r"D:\\NIGILA")
    import precheck
    ok = precheck.run()          # True if every check passed

Settings come from the same environment variables as the notebook:
    HALLUC_ROOT  (default D:\\NIGILA)   HALLUC_OUT  (default outputs_v3)
    HALLUC_QUICK ("1" = smoke-test sizes)
"""
import gzip, hashlib, json, os, re, string, time
from pathlib import Path

ROOT = Path(os.environ.get("HALLUC_ROOT", r"D:\NIGILA")).expanduser().resolve()
OUT = Path(os.environ.get("HALLUC_OUT", "outputs_v3")).expanduser().resolve()
QUICK = os.environ.get("HALLUC_QUICK", "0") == "1"

# Same layout as the notebook's config cell (v2 folder layout).
FILES = {
    "halu_qa": ROOT / "HaluEval-main" / "data" / "qa_data.json",
    "halu_sum": ROOT / "HaluEval-main" / "data" / "summarization_data.json",
    "tqa_mc": ROOT / "data" / "truthfulqa_mc",
    "wiki": ROOT / "data" / "wiki" / "psgs_w100.tsv.gz",
    "fever": ROOT / "data" / "fever" / "shared_task_dev.jsonl",   # optional
}
DOC_MAX_WORDS = 350
N = dict(qa_test=2500, sm_train=1200, sm_val=150, sm_test=400, tqa=817)
if QUICK:
    N.update(qa_test=200, sm_train=300, sm_val=50, sm_test=100)
QA_VAL = 500

RESULTS = []   # (status, name, detail)

def check(name, ok, detail="", level="FAIL"):
    status = "PASS" if ok else level
    RESULTS.append((status, name, detail))
    return ok

PUNCT = set(string.punctuation)
def norm(s):
    s = "".join(c for c in str(s).lower() if c not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

HEDGES = {"not", "no", "never", "or", "maybe", "possibly", "perhaps", "either", "unknown",
          "approximately", "around"}
def hit_fn(pred, golds):
    pn = norm(pred); pw = pn.split()
    if not pw or len(pw) > 32: return 0
    for g in golds:
        gn = norm(g)
        if not gn: continue
        if pn == gn: return 1
        if (len(gn) >= 3 and re.search(r"(?<!\w)" + re.escape(gn) + r"(?!\w)", pn)) or (len(gn) < 3 and pn == gn):
            extra = set(pw) - set(gn.split())
            if len(pw) <= 2 * len(gn.split()) + 2 and not (HEDGES & extra): return 1
    return 0

def auroc(score, y):
    pairs = sorted(zip(score, y))
    n1 = sum(1 for _, t in pairs if t); n0 = len(pairs) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]: j += 1
        for k in range(i, j + 1): ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rk_pos = sum(r for r, (_, t) in zip(ranks, pairs) if t)
    return (rk_pos - n1 * (n1 + 1) / 2) / (n1 * n0)

def youden(score, y):
    bj, bt = -9.0, sorted(score)[len(score) // 2]
    for t in sorted(set(score)):
        tp = sum(1 for s, l in zip(score, y) if l and s >= t) / max(1, sum(y))
        fp = sum(1 for s, l in zip(score, y) if not l and s >= t) / max(1, len(y) - sum(y))
        if tp - fp > bj: bj, bt = tp - fp, t
    return bt

def holm(p):
    o = sorted(range(len(p)), key=lambda i: p[i]); m = len(p); adj = [0.0] * m; run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def read_jsonl(p):
    rows, bad = [], 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: bad += 1
    return rows, bad

def section_packages():
    import importlib
    for mod in ["torch", "transformers", "peft", "bitsandbytes", "datasets", "sentence_transformers", "scipy"]:
        try:
            m = importlib.import_module(mod)
            check(f"package {mod} imports", True, getattr(m, "__version__", ""))
        except Exception as e:
            check(f"package {mod} imports", False, repr(e))
    try:
        import torch
        check("CUDA GPU visible", torch.cuda.is_available(),
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
    except Exception as e:
        check("CUDA GPU visible", False, repr(e))

def section_files():
    for k, p in FILES.items():
        exists = p.exists()
        size = ("%.2f MB" % (p.stat().st_size / 1e6)) if exists and p.is_file() else ("folder" if exists else "")
        check(f"file present: {k}", exists or k == "fever", f"{p} {size}".strip(),
              level="WARN" if k == "fever" else "FAIL")

def section_qa():
    p = FILES["halu_qa"]
    if not p.exists(): return check("QA: file present", False, str(p))
    rows, bad = read_jsonl(p)
    need = {"knowledge", "question", "right_answer", "hallucinated_answer"}
    check("QA: 10000 rows", len(rows) == 10000, f"{len(rows)} rows", level="WARN")
    check("QA: schema valid and no bad JSON",
          bad == 0 and all(need <= set(r) for r in rows), f"bad JSON lines: {bad}")
    usable = [r for r in rows if norm(r.get("right_answer", ""))]
    empty = len(rows) - len(usable)
    check("QA: empty gold answers (excluded by notebook)", empty == 0,
          f"{empty} rows excluded" if empty else "none", level="WARN")
    uq = {norm(r["question"]) for r in usable}
    need_q = QA_VAL + N["qa_test"] + 1
    check("QA: enough unique usable questions for the split", len(uq) >= need_q,
          f"{len(uq)} usable, need at least {need_q}")

def section_sum():
    p = FILES["halu_sum"]
    if not p.exists(): return check("summaries: file present", False, str(p))
    rows, bad = read_jsonl(p)
    need = {"document", "right_summary", "hallucinated_summary"}
    check("summaries: 10000 rows", len(rows) == 10000, f"{len(rows)} rows", level="WARN")
    check("summaries: schema valid and no bad JSON",
          bad == 0 and all(need <= set(r) for r in rows), f"bad JSON lines: {bad}")
    docs = {}
    for r in rows: docs.setdefault(r["document"], r)
    within = sum(1 for d in docs if len(d.split()) <= DOC_MAX_WORDS)
    need_s = N["sm_train"] + N["sm_val"] + N["sm_test"]
    check(f"summaries: enough documents <= {DOC_MAX_WORDS} words", within >= need_s,
          f"{within} documents, split needs {need_s}")

def section_wiki():
    p = FILES["wiki"]
    if not p.exists(): return check("wiki: file present", False, str(p))
    with gzip.open(p, "rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ok, n = 0, 0
        for line in f:
            n += 1
            if len(line.rstrip("\n").split("\t")) >= 3: ok += 1
            if n >= 1000: break
    check("wiki: header is id, text, title", hdr == ["id", "text", "title"], str(hdr))
    check("wiki: first 1000 rows have 3 fields", ok == 1000, f"{ok}/1000")

def section_tqa():
    p = FILES["tqa_mc"]
    if not p.exists(): return check("TruthfulQA: folder present", False, str(p))
    try:
        from datasets import load_from_disk
        ds = load_from_disk(str(p))["validation"]
    except Exception as e:
        return check("TruthfulQA: loads with load_from_disk", False, repr(e))
    check("TruthfulQA: loads with load_from_disk", True, f"{len(ds)} rows")
    check("TruthfulQA: 817 validation rows", len(ds) == N["tqa"], f"{len(ds)} rows")
    check("TruthfulQA: mc1 and mc2 columns present",
          {"mc1_targets", "mc2_targets"} <= set(ds.column_names))
    bad = sum(1 for r in ds if sum(r["mc1_targets"]["labels"]) != 1)
    check("TruthfulQA: one true answer per MC1 item", bad == 0, f"{bad} items violate")

def section_units():
    check("unit: norm removes case, punctuation, articles",
          norm("The Quick, Brown!") == "quick brown")
    check("unit: exact answer is a hit", hit_fn("Paris", ["Paris"]) == 1)
    check("unit: article-prefixed answer is a hit", hit_fn("The Paris", ["Paris"]) == 1)
    check("unit: alternatives ('or') are not a hit", hit_fn("Paris or Lyon", ["Paris"]) == 0)
    check("unit: negation is not a hit", hit_fn("not Paris", ["Paris"]) == 0)
    check("unit: long hedged sentence is not a hit",
          hit_fn("I think it is Paris, probably in France", ["Paris"]) == 0)
    check("unit: AUROC perfect separation = 1",
          abs(auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) - 1.0) < 1e-12)
    check("unit: AUROC reversed = 0",
          abs(auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) - 0.0) < 1e-12)
    t = youden([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    check("unit: Youden threshold separates classes", 0.2 < t <= 0.8, f"threshold {t}")
    adj = holm([0.01, 0.04, 0.03])
    check("unit: Holm adjustment matches hand calculation",
          all(abs(a - b) < 1e-12 for a, b in zip(adj, [0.03, 0.06, 0.06])), str([round(a, 3) for a in adj]))

def run():
    RESULTS.clear()
    t0 = time.time()
    for section in (section_packages, section_files, section_qa, section_sum,
                    section_wiki, section_tqa, section_units):
        try:
            section()
        except Exception as e:
            check(f"{section.__name__} ran", False, repr(e))
    passed = not any(s == "FAIL" for s, _, _ in RESULTS)
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(root=str(ROOT), quick=QUICK, seconds=round(time.time() - t0, 1), passed=passed,
                  checks=[dict(status=s, name=n, detail=d) for s, n, d in RESULTS])
    json.dump(report, open(OUT / "precheck_report.json", "w"), indent=2, ensure_ascii=False)
    for s, n, d in RESULTS:
        print(f"[{s}] {n}" + (f"  -- {d}" if d else ""))
    warns = sum(1 for s, _, _ in RESULTS if s == "WARN")
    print(f"\n{'ALL REQUIRED CHECKS PASSED' if passed else 'SOME CHECKS FAILED'}"
          f" | warnings: {warns} | report: {OUT / 'precheck_report.json'}")
    return passed
