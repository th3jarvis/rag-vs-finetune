<div align="center">

<h1>RAG or fine-tune for financial documents?</h1>

<p><b>Knowledge in the prompt or in the weights, measured on the same 17 held-out questions with the same judge across seven conditions.</b></p>

<p>
  <a href="#result-17-held-out-finance-questions-judged-by-gpt-54-mini"><img src="https://img.shields.io/badge/Result-seven%20conditions-257de0?style=for-the-badge" alt="Result: seven conditions"></a>
  <a href="#the-behavioural-test-where-fine-tuning-was-supposed-to-win"><img src="https://img.shields.io/badge/Behavioural-test-f47230?style=for-the-badge" alt="Behavioural: test"></a>
  <a href="posts/"><img src="https://img.shields.io/badge/Write--ups-posts-000000?style=for-the-badge&logo=medium&logoColor=white" alt="Write-ups: posts"></a>
  <a href="https://github.com/th3jarvis/rag-bake-off"><img src="https://img.shields.io/badge/Companion-rag--bake--off-6e7781?style=for-the-badge&logo=github&logoColor=white" alt="Companion: rag-bake-off"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="python: 3.11+"></a>
  <a href="#what-it-does"><img src="https://img.shields.io/badge/open%20model-Qwen2.5--7B-f47230?style=flat-square" alt="open model: Qwen2.5-7B"></a>
  <a href="#what-it-does"><img src="https://img.shields.io/badge/judge-gpt--5.4--mini-6e7781?style=flat-square" alt="judge: gpt-5.4-mini"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/deps-uv-DE5FE9?style=flat-square&logo=uv&logoColor=white" alt="deps: uv"></a>
</p>

</div>

<p align="center"><img src="assets/banner.png" width="100%" alt="rag-vs-finetune banner"></p>

A measured head-to-head: if you need a model to answer questions about your financial documents, is it better to put that knowledge into the model's **weights** (fine-tune) or into its **prompt** (RAG)? Same questions, same judge, every condition.

This is the experiment behind the write-up. The retrieval pipelines it compares against come from the [rag-bake-off](https://github.com/th3jarvis/rag-bake-off) study; the slice of that data this experiment needs (questions, the tuned RAG scored runs, the chunk stores) is vendored under `bakeoff/`, so this repo runs on its own.

- **RAG lifted every model on the same context.** gpt-5.4-mini 41% to 94%, Claude Haiku 4.5 12% to 88%, Qwen2.5-7B 6% to 65%.
- **Fine-tuning could not close the gap.** Qwen2.5-7B trained closed-book on 513 question/answer pairs from the same chunks reached 24%, and its faithfulness fell from 88% to 29%.
- **The behavioural win did not appear either.** A prompt alone gave 100% strict-JSON adherence; fine-tuning for the schema lowered it to 94%.
- **One judge, one question set.** All seven conditions answer the same 17 held-out questions, graded by gpt-5.4-mini on correctness and faithfulness.
- **The lesson:** fine-tune for behaviour and format, retrieve for what the model needs to know, and prove a prompt fails before you train.

## Architecture

```mermaid
flowchart LR
    A["Bake-off chunks<br>and questions"]:::data --> B["Retrieve<br>tuned RAG context"]:::train
    B --> C["gpt-5.4-mini, Claude Haiku 4.5<br>Qwen2.5-7B, with context"]:::train
    A --> D["513 synthetic<br>question/answer pairs"]:::data
    D --> E["LoRA fine-tune<br>Qwen2.5-7B"]:::train
    E --> F["Closed-book answers"]:::train
    A --> G["Closed-book<br>base models"]:::train
    C --> H["gpt-5.4-mini judge<br>correct, faithful"]:::score
    F --> H
    G --> H
    classDef data fill:#e8f1fd,stroke:#257de0,color:#0b1020
    classDef train fill:#fff1e8,stroke:#f47230,color:#0b1020
    classDef azure fill:#0078d4,stroke:#004e8c,color:#ffffff
    classDef score fill:#e9f8ef,stroke:#2ea043,color:#0b1020
```

<p align="center"><em>Three ways to get the knowledge to the model, scored on the same 17 held-out questions.</em></p>

## Contents

- [Architecture](#architecture)
- [Result (17 held-out finance questions, judged by gpt-5.4-mini)](#result-17-held-out-finance-questions-judged-by-gpt-54-mini)
- [The behavioural test (where fine-tuning was supposed to win)](#the-behavioural-test-where-fine-tuning-was-supposed-to-win)
- [What it does](#what-it-does)
- [Files](#files)
- [Run order](#run-order)
- [Citation](#citation)

## Result (17 held-out finance questions, judged by gpt-5.4-mini)

![retrieve into context vs fine-tune into weights](./images/experiment_results.png)

| Condition | Correct | Faithful |
|---|---|---|
| gpt-5.4-mini + RAG | 94% | 100% |
| Claude Haiku 4.5 + RAG | 88% | 76% |
| Qwen2.5-7B + RAG | 65% | 88% |
| gpt-5.4-mini, closed-book | 41% | 71% |
| Claude Haiku 4.5, closed-book | 12% | 82% |
| Qwen2.5-7B, closed-book | 6% | 88% |
| Qwen2.5-7B, fine-tuned, closed-book | 24% | 29% |

Read-out:

- RAG lifts every model on the same retrieved context: gpt-5.4-mini 41 to 94, Claude 12 to 88, and the open Qwen2.5-7B 6 to 65. The knowledge was never in the weights; it was in the documents.
- Fine-tuning the open model closed-book on the documents **could not close the gap**: even given a fair shot (513 question/answer pairs drawn from the same document chunks RAG retrieves from, trained to learn rather than memorise), it reached only 24% correct while its faithfulness collapsed from 88% to 29%, fabricating confidently on held-out questions. That is the failure Gekhman et al. (arxiv 2405.05904) describe. The same model with RAG: 65%.
- There is no fine-tuned-Claude row because Anthropic does not offer fine-tuning of Claude. For Claude, RAG is the only knowledge lever.

The fine-tune got a genuine, well-resourced attempt and still lost to retrieval by a wide margin on the same model. Fine-tune for behaviour and format; retrieve for what the model needs to know.

## The behavioural test (where fine-tuning was supposed to win)

To check the other half of the thesis, I ran a strict-output-format task: the same model answering with RAG context but forced to emit a rigid JSON schema, scored on adherence (strict parse, exact keys) and correctness.

| Condition | Schema adherence | Correctness |
|---|---|---|
| Qwen2.5-7B + RAG, prompt-only | 100% | 88% |
| Qwen2.5-7B + RAG, fine-tuned for the schema | 94% | 71% |

The expected win did not appear: a capable instruct model already hit 100% strict-JSON adherence from a prompt, and fine-tuning slightly lowered both metrics. The lesson is the gate, not a fine-tune: prove a prompt cannot do the job before you train. Fine-tuning's behavioural edge is real, but it lives at harder targets than clean JSON on a strong model. Scripts: `make_format_data.py`, `train_format.py`, `eval_format.py`; result in `work/format_results.json`.

## What it does

The fine-tune trains the open model closed-book (question to ground-truth answer, no context) on 513 question/answer pairs generated from the document chunks (see `make_synthetic_data.py`), then scores the 17 held-out questions across seven conditions, all graded by the same gpt-5.4-mini judge on correctness and faithfulness. RAG uses the same retrieved context the bake-off's tuned pipeline used, so any model's RAG condition is directly comparable, and both fine-tuning and RAG draw on the same document content. The open model is Qwen2.5-7B-Instruct, run locally (LoRA fine-tune and inference) via MLX on Apple Silicon; the hosted models go through Azure OpenAI (judge and gpt-5.4-mini) and OpenRouter (Claude).

## Files

- `config.py` base models, deployment, paths, closed-book prompt
- `load_questions.py` load all 54 questions from the vendored `bakeoff/`
- `build_data.py` stratified train/test split (defines the held-out 17)
- `make_synthetic_data.py` generate the 513-pair training corpus from document chunks (Azure)
- `train_local.py` local LoRA fine-tune via MLX (Apple Silicon)
- `azure_client.py` Azure OpenAI client (endpoint/key from `~/.secrets`)
- `eval_all.py` score conditions (rag, base/ft local, base/ft azure)
- `claude_conditions.py` Claude closed-book + Claude+RAG via OpenRouter
- `make_report.py` render `work/report.md` and `images/experiment_results.png`
- `bakeoff/` vendored slice of the bake-off (questions, tuned runs, chunk stores)
- `work/` splits, results.json, report.md

## Run order

```bash
uv sync
uv run python build_data.py
uv run python make_synthetic_data.py     # 513 grounded Q/A from the chunks
uv run python train_local.py             # LoRA fine-tune on that corpus
uv run python eval_all.py --conditions rag,base_azure,base_local,local_rag,ft_local
uv run python claude_conditions.py
uv run python make_report.py
```

Hosted calls expect Azure OpenAI (`AZURE_OPENAI_ENDPOINT`/`AZURE_OPENAI_API_KEY`, deployment `gpt-5.4-mini`) and an OpenRouter key at `~/.secrets/openrouter_api_key`. The local fine-tune needs Apple Silicon (MLX).

## Citation

If this work is useful to you, please cite the repository:

```bibtex
@misc{saikia2026_rag_vs_finetune,
  author       = {Bhaskar Saikia},
  title        = {RAG or fine-tune for financial documents?},
  year         = {2026},
  howpublished = {\url{https://github.com/th3jarvis/rag-vs-finetune}}
}
```
