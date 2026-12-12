# Hallucination reduction under a fixed budget: Retrieval × Abstention-Tuning × NLI Verification

Code and results for a controlled 2×2×2 factorial study on a single 3B, 4-bit generator
(Qwen2.5-3B-Instruct, one RTX 3060). The three factors are:

- **R**: retrieval-augmented generation (bge-small-en-v1.5 over a 1-in-14 subset of the DPR Wikipedia passages, top-3)
- **F**: QLoRA fine-tuning for grounded answers and abstention (seeds 42, 43, 44)
- **V**: a post-hoc NLI gate (DeBERTa-v3-base) that withholds answers not entailed by the evidence

The eight systems S0–S7 cover every combination. Evaluation uses HaluEval-QA (open-domain and an oracle-passage
variant), TriviaQA and NQ-Open, reporting coverage, hallucination rate, selective accuracy, AURC and AUROC.
An independent DeBERTa-v3-large NLI judge is used only for evaluation.

## Repository layout

| Path | Contents |
|---|---|
| `halluc_study_v2_final.ipynb` | The full study, exactly as run for the reported results (data, models, fine-tuning, all systems, analysis, figures). |
| `precheck.py`, `verify_data.py`, `test_study_logic.py` | Input and metric checks, data verification, and unit tests for the metric code (`pytest test_study_logic.py`). |
| `outputs_v2/` | All results of the reported run: per-system/per-seed metrics (`results_*.csv`), factorial effects, planned contrasts, thresholds, evidence strata, error taxonomy, human-audit sheets, figures, and `ckpt_full.pkl` (every generation, score and label). |
| `analysis/` | Scripts that build the paper's tables, figures and extra statistics from `outputs_v2/` without re-running any model, plus the verifier-hypothesis ablation and its outputs. |
| `figures/`, `tables/` | The figures (PDF/PNG) and LaTeX tables produced by `analysis/`. |
| `outputs_v2/env.json` | Exact package versions, GPU, sample sizes and configuration of the reported run. |

## Reproducing the paper's tables and figures (no GPU needed)

```bash
pip install numpy pandas scipy matplotlib
python analysis/extra_stats.py      # bootstrap CIs and extra statistics -> analysis/extra_stats.json
python analysis/make_tables.py      # -> tables/*.tex
python analysis/make_figures.py     # -> figures/*.pdf, *.png
python analysis/naive_analysis.py   # verifier-hypothesis ablation table -> tables/tab_naive.tex
```

Scripts locate files relative to the repository root; set `STUDY_ROOT` to use another folder.
Running `make_tables.py` on the committed results reproduces every file in `tables/` byte for byte.

## Re-running the full study (GPU)

1. Create an environment with the versions in `outputs_v2/env.json` (Python 3.11, PyTorch with CUDA, transformers,
   peft, bitsandbytes, datasets, sentence-transformers); `requirements.txt` lists them. Install PyTorch first
   from https://pytorch.org for your CUDA version.
2. Download the data (it is not redistributed here; respect each dataset's licence):
   - HaluEval: https://github.com/RUCAIBox/HaluEval, placed as `HaluEval-main/data/`
   - DPR Wikipedia passages `psgs_w100.tsv.gz` (from the DPR repository, https://github.com/facebookresearch/DPR), placed in `data/wiki/`
   - TruthfulQA multiple-choice (Hugging Face `truthful_qa`, saved with `save_to_disk` to `data/truthfulqa_mc`)
   - TriviaQA (`mandarjoshi/trivia_qa`, `rc.nocontext`) and NQ-Open (`google-research-datasets/nq_open`) are downloaded by the notebook.
3. Open the notebook, set `ROOT` in the **0. CONFIG** cell to your folder, and run all cells.
   `QUICK = True` gives a short smoke test whose numbers are not reportable.
   Models are downloaded from Hugging Face on first use; the trained QLoRA adapters are not included and are
   re-created by the fine-tuning cell.

`analysis/rescore_naive.py` (the verifier-hypothesis ablation) re-uses the notebook's own code cells, so it needs
the data, the models and the same `ROOT` setting as the notebook. It re-scores stored generations only and checks
that it reproduces the stored scores and metrics exactly before computing anything new.

## Citation

If you use this code, please cite the accompanying article (details will be added on publication).
