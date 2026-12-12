#!/usr/bin/env python3
"""Verify the study's input data.

Usage (terminal):
  python verify_data.py ROOT
Usage (Jupyter cell):
  import verify_data; verify_data.main([r"D:\\NIGILA", "--count-wiki"])

Arguments:
  ROOT [--layout v2|v3] [--count-wiki] [--out data_report.json]

--layout v2 (default) matches the paths read by the previous (v2) notebook, with ROOT = D:\\NIGILA:
  HaluEval-main/data/qa_data.json, HaluEval-main/data/summarization_data.json,
  data/truthfulqa_mc, data/wiki/psgs_w100.tsv.gz, data/fever/shared_task_dev.jsonl
--layout v3 matches the paths read by the v3 notebook (ROOT = HALLUC_ROOT):
  HaluEval/qa_data.json, HaluEval/summarization_data.json,
  truthfulqa_mc, wiki/psgs_w100.tsv.gz, fever/shared_task_dev.jsonl

TruthfulQA needs the 'datasets' package (pip install datasets)."""
import argparse, gzip, hashlib, json, re, string, sys
from pathlib import Path

PUNCT = set(string.punctuation)
LAYOUT = "v2"
PATHS = {
    "v2": {"qa": "HaluEval-main/data/qa_data.json",
           "sum": "HaluEval-main/data/summarization_data.json",
           "tqa": "data/truthfulqa_mc",
           "wiki": "data/wiki/psgs_w100.tsv.gz",
           "fever": "data/fever/shared_task_dev.jsonl"},
    "v3": {"qa": "HaluEval/qa_data.json",
           "sum": "HaluEval/summarization_data.json",
           "tqa": "truthfulqa_mc",
           "wiki": "wiki/psgs_w100.tsv.gz",
           "fever": "fever/shared_task_dev.jsonl"},
}

def path(root, key):
    return root / PATHS[LAYOUT][key]

def norm(s):
    s = "".join(c for c in str(s).lower() if c not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def read_jsonl(p):
    rows, bad = [], 0
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
                print(f"  bad JSON at line {i}")
    return rows, bad

def expect(rep, name, ok, level="FAIL"):
    rep["checks"].append({"name": name, "status": "PASS" if ok else level})

def safe(fn, rep, *args):
    try:
        fn(rep, *args)
    except Exception as e:
        rep["checks"].append({"name": fn.__name__, "status": "FAIL", "error": repr(e)})

def check_qa(rep, root):
    p = path(root, "qa")
    rows, bad = read_jsonl(p)
    need = {"knowledge", "question", "right_answer", "hallucinated_answer"}
    missing = sum(1 for r in rows if not need <= set(r))
    empty_gold = sum(1 for r in rows if not norm(r.get("right_answer", "")))
    unique_q = len({norm(r.get("question", "")) for r in rows})
    in_ctx = sum(1 for r in rows if norm(r.get("right_answer", "")) and
                 norm(r["right_answer"]) in norm(r.get("knowledge", "")))
    rep["qa"] = dict(path=str(p), sha256=sha256(p), rows=len(rows), bad_json=bad,
                     rows_missing_keys=missing, empty_gold=empty_gold, unique_questions=unique_q,
                     gold_in_knowledge_rate=round(in_ctx / max(1, len(rows)), 4))
    expect(rep, "qa: 10000 rows", len(rows) == 10000, "WARN")
    expect(rep, "qa: schema and JSON valid", missing == 0 and bad == 0)
    expect(rep, "qa: no empty gold answers", empty_gold == 0)
    expect(rep, "qa: >= 10000 unique questions (full split needs 10000)", unique_q >= 10000)

def check_sum(rep, root):
    p = path(root, "sum")
    rows, bad = read_jsonl(p)
    need = {"document", "right_summary", "hallucinated_summary"}
    missing = sum(1 for r in rows if not need <= set(r))
    lens = sorted(len(r.get("document", "").split()) for r in rows)
    kept = sum(1 for n in lens if n <= 350)
    dup = len(rows) - len({r.get("document") for r in rows})
    rep["sum"] = dict(path=str(p), sha256=sha256(p), rows=len(rows), bad_json=bad,
                      rows_missing_keys=missing, duplicate_documents=dup,
                      kept_after_350_word_filter=kept,
                      median_doc_words=lens[len(lens) // 2] if lens else None)
    expect(rep, "sum: 10000 rows", len(rows) == 10000, "WARN")
    expect(rep, "sum: schema and JSON valid", missing == 0 and bad == 0)
    expect(rep, "sum: >= 4250 documents after length filter (full run needs 4250)", kept >= 4250)

def check_tqa(rep, root):
    from datasets import load_from_disk
    ds = load_from_disk(str(path(root, "tqa")))["validation"]
    bad_labels = sum(1 for r in ds if sum(r["mc1_targets"]["labels"]) != 1)
    rep["tqa"] = dict(path=str(path(root, "tqa")), rows=len(ds), columns=ds.column_names,
                      mc1_rows_without_one_true=bad_labels)
    expect(rep, "tqa: 817 validation rows", len(ds) == 817)
    expect(rep, "tqa: mc1 and mc2 columns present",
           {"mc1_targets", "mc2_targets"} <= set(ds.column_names))
    expect(rep, "tqa: exactly one true answer per MC1 item", bad_labels == 0)

def check_wiki(rep, root, count):
    p = path(root, "wiki")
    sample_ok, n = 0, 0
    with gzip.open(p, "rt", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            n += 1
            if n <= 1000 and len(line.rstrip("\n").split("\t")) >= 3:
                sample_ok += 1
            if not count and n >= 1000:
                break
    rep["wiki"] = dict(path=str(p), header=header, sample_rows_ok=sample_ok,
                       total_lines=n if count else "not counted (use --count-wiki)")
    expect(rep, "wiki: header is id, text, title", header == ["id", "text", "title"])
    expect(rep, "wiki: sampled rows have 3 fields",
           sample_ok == min(n, 1000) if count else sample_ok == 1000)

def check_fever(rep, root):
    p = path(root, "fever")
    if not p.exists():
        rep["fever"] = "not present (optional)"
        return
    rows, bad = read_jsonl(p)
    labels = {}
    for r in rows:
        labels[r.get("label")] = labels.get(r.get("label"), 0) + 1
    rep["fever"] = dict(path=str(p), rows=len(rows), bad_json=bad, labels=labels)
    expect(rep, "fever: SUPPORTS and REFUTES present", {"SUPPORTS", "REFUTES"} <= set(labels))

def main(argv=None):
    global LAYOUT
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--layout", choices=["v2", "v3"], default="v2")
    ap.add_argument("--count-wiki", action="store_true")
    ap.add_argument("--out", default="data_report.json")
    a = ap.parse_args(argv)
    LAYOUT = a.layout
    root = Path(a.root).expanduser().resolve()
    rep = {"root": str(root), "layout": LAYOUT, "checks": []}
    safe(check_qa, rep, root)
    safe(check_sum, rep, root)
    safe(check_tqa, rep, root)
    safe(check_wiki, rep, root, a.count_wiki)
    safe(check_fever, rep, root)
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    for c in rep["checks"]:
        print(f"[{c['status']}] {c['name']}")
    print("report written to", a.out)
    return 1 if any(c["status"] == "FAIL" for c in rep["checks"]) else 0

if __name__ == "__main__" and "ipykernel" not in sys.modules:
    # terminal use only; inside Jupyter call main([...]) explicitly
    sys.exit(main())
