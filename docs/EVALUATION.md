# EvidenceRAG evaluation

## V1 local run on 24 questions

The following figures come from the console summary of the run named `qwen3-8b-verified`. The run name is a label. The exact model and verification flags have not been confirmed against the raw report. External judges and MLflow were disabled.

| Metric | Result |
|---|---:|
| Abstention accuracy | 90.5% |
| Answer fact coverage | 68.6% |
| Citation correctness | 75.6% |
| Citation coverage | 80.0% |
| Conflict accuracy | 33.3% |
| Retrieval precision | 47.2% |
| Retrieval recall | 78.9% |
| MRR | 0.675 |
| Within-list nDCG | 0.707 |
| Expected paper coverage | 70.0% |
| Paraphrase consistency | 50.0% |
| False abstention rate | 12.5% |
| Unsafe answer rate on five unanswerable questions | 0.0% |
| Pipeline error rate | 0.0% |
| Mean latency | 18.591 s |

The system abstained on all five explicitly unanswerable questions. It missed both intended contradictions and incorrectly attributed AdamW to the original Transformer. Fact coverage checks expected terms and can miss additional false claims. The small sample limits generalization.

## Reference retrieval experiment

The benchmark used the 19 cases with at least one labeled evidence group. All methods returned at most five chunks. Recall is the mean fraction of required evidence groups found per question. MRR scores the first matching chunk. Labels are phrase-based and incomplete by nature. The five cases without positive evidence were excluded from these retrieval metrics.

| Method | Mean recall at 5 | MRR at 5 |
|---|---:|---:|
| BM25 | 0.816 | 0.702 |
| BGE dense | 0.763 | 0.645 |
| Default hybrid, 20 candidates and paper context | 0.789 | 0.675 |
| Compact hybrid, 6 candidates without paper context | 0.605 | 0.658 |

BM25 led on this small, keyword-heavy collection. The hybrid system applies a threshold that can remove even a highly ranked passage. The compact experiment changed two settings at once, so it cannot establish which caused the difference. The project retains the original hybrid defaults. Avoid tuning them exclusively on these 19 cases.

See reports/default.json and reports/compact.json for individual group ranks. reports/baselines.json is an independent rerun of the two baselines. Recorded CPU timings include variable machine load and exclude model initialization. To reproduce the compact run in a new PowerShell session, set EVIDENCERAG_RERANK_CANDIDATES to 6 and EVIDENCERAG_RERANK_PAPER_CONTEXT to false as environment variables before running scripts.benchmark --hybrid. The default model identifiers are BAAI/bge-base-en-v1.5 and BAAI/bge-reranker-base.

## Real generation smoke check

I tested the publicly available Qwen2.5-0.5B-Instruct Q4_K_M GGUF on CPU, with llama-cpp-python 0.3.38, five rerank candidates, paper context enabled, three final passages and no semantic judge. The model produced irrelevant or overly broad paragraphs in both answerable cases before the fix. I repeated the same questions after the fix.

| Case | Final outcome |
|---|---|
| direct-optimizer | Adam with the source hyperparameters, Transformer paper page 7. Removed an unrelated LoRA paragraph. |
| direct-hardware | One machine with eight NVIDIA P100 GPUs, Transformer paper page 7. Removed an unsupported paragraph. |
| none-carbon | Abstained because no passage cleared the relevance threshold. |

The summaries in reports/generation-before.json and reports/generation-after.json cover only these three cases. They are regression checks on the examples used to refine the verifier. Do not report these as a full model benchmark. The hardware and optimizer examples both demonstrate how a literal quote can coexist with an unsupported claim.

## Boundaries and remaining validation

- The reference experiments used Linux and Python 3.12 on CPU.
- Live model judging and a 100-paper scale trial remain unverified.
- The model proposes conflicts. Code checks citation provenance and source diversity. It cannot establish scientific comparability or detect every disagreement. Single-sentence checking is heuristic. It can drop useful prose, and a misleading single sentence can still pass.
- No OCR, robust table reconstruction, public hosting, authentication or multi-user isolation. Trust only local users and PDFs. The offline mode is for exploration. The English keyword tokenizer is limited on non-English documents.
- For larger experiments, first label more papers and questions, split development and test sets, and measure both retrieval failures and unsupported claims with human review.
