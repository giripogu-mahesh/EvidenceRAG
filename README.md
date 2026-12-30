# EvidenceRAG

Ask questions about research PDFs, inspect the exact passages used, and compare retrieval methods. Start with the fictional papers to see how citations work. Use full mode for model-generated answers.

## Start in Windows

Extract the ZIP into a new folder. Keep your old project as a backup. Use Python 3.12 for this release. Double-click **Start-Demo.cmd** from the extracted folder or open PowerShell in the folder containing this README.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lite.txt
.\.venv\Scripts\python.exe -m scripts.launch
```

Open [the app](http://127.0.0.1:8501) if it does not open automatically. Click **Find excerpts** on the prefilled question. Compare the 3.1% increase with the 4.2% decrease. Both papers are fictional and use different model sizes. A difference in results alone cannot establish a contradiction.

Use **Search passages** to see the chunks. **Index selection** replaces the entire running session's collection with the selected PDFs. Include every paper you want to compare in one upload. Restart to return to the original collection. Stop with Ctrl+C. The launcher needs ports 8501 and 8765 available.

| Launcher mode | Initial papers | Answer method |
|---|---|---|
| demo (default) | Three fictional articles | BM25 keyword search and original sentences |
| offline | Empty, ready for upload | Same excerpt mode, no model downloads |
| full | Saved CLI index if present, otherwise empty | BGE, Qdrant, BM25, reranking, LLM and verification |

Offline excerpts can match the topic without answering a question. They never generate claims or judge contradictions. They use word counts instead of model tokens.

## Full setup

All remaining commands assume the project folder and a Python 3.12 virtual environment. In each new PowerShell terminal, run the first line. This uses the project environment without changing PowerShell's execution policy.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
ollama pull qwen2.5:7b
& $py -m scripts.launch --mode full
```

Install [Ollama](https://ollama.com/) and start its local server first. The Python client alone cannot run the model. BGE embedding and reranking weights download on first indexing. Allow disk space and network access. The app opens even without Ollama if the default client is configured. Search can work while generation is unavailable. An HTTP 502 indicates generation failure.

For a persistent reference library, stop the app and run these commands. The optional first command downloads the two evaluation papers from arXiv, checks their hashes and preserves existing files. For your own library, put text PDFs directly in data/raw_pdfs and omit that command.

```powershell
& $py -m scripts.sample_papers
& $py -m scripts.ingest
& $py -m scripts.build_index
& $py -m scripts.search "What optimizer was used to train the Transformer?"
& $py -m scripts.ask "What optimizer was used to train the Transformer?" --json
& $py -m scripts.smoke
& $py -m scripts.launch --mode full
```

Run each command only after the previous one succeeds. The smoke check expects Adam on physical page 7 of the reference Transformer paper. Inspect data/processed/manifest.json for metadata and errors. If a title is wrong, add data/raw_pdfs/metadata.json, then ingest and rebuild. Repeat both steps after changing your PDF collection. Only one process may open an embedded Qdrant folder at a time.

```json
{"1706.03762.pdf": {"title": "Attention Is All You Need", "year": 2017}}
```

## Choose a configuration

Copy .env.example to .env and adjust only what you need. Restart after changes. The complete field list is in src/config.py. Never commit .env or private PDFs.

- EVIDENCERAG_EMBEDDING_BATCH_SIZE=8 lowers indexing memory. An 8 GB GPU may still be tight with a 7B model and both encoders. To leave GPU space for Ollama, set `$env:CUDA_VISIBLE_DEVICES="-1"` in the Python terminal while Ollama runs separately. CPU inference takes longer.
- EVIDENCERAG_MIN_RERANK_SCORE=0.3 is an uncalibrated gate. Lowering it admits more evidence and can increase irrelevant context. EVIDENCERAG_FINAL_TOP_K=5 limits accepted results.
- EVIDENCERAG_QUERY_REWRITE=true uses an additional model call before retrieval. EVIDENCERAG_VERIFY_CLAIMS=true checks semantic support and relevance after literal verification. Both are off by default.
- An optional CPU model can run in process. Install llama-cpp-python (tested with 0.3.38), set EVIDENCERAG_LLM_PROVIDER=gguf and EVIDENCERAG_GGUF_PATH to a local instruction-tuned GGUF. The context setting is shared with Ollama. No weights are included.
- For an OpenAI-compatible server, set EVIDENCERAG_LLM_PROVIDER=openai, EVIDENCERAG_OPENAI_MODEL, EVIDENCERAG_OPENAI_API_KEY and optionally EVIDENCERAG_OPENAI_BASE_URL. It must accept strict JSON schemas. This sends the question and passages to the configured provider. Use only approved documents.

## Test and evaluate

```powershell
& $py -m pytest -q
& $py -m pip install -r requirements-eval.txt
& $py -m pytest -q
& $py -m scripts.build_synthetic_corpus
& $py -m scripts.validate_dataset
& $py -m scripts.benchmark --hybrid
& $py -m scripts.run_eval --judge none --no-mlflow
```

The base suite skips optional judge and tracking integrations when unavailable. The second installation includes them. requirements-tested.txt records direct versions for comparison and can serve as optional pip constraints. It is not a full transitive lock. The reference evaluation requires both real PDFs and the separate synthetic corpus. The launcher must be stopped during indexing and evaluation.

- **Retrieval only** runs without generation. Use scripts.benchmark alone for BM25, --dense to add BGE and --hybrid for all three. It evaluates cases with gold evidence only and disables query rewriting for a model-free comparison of retrieval stages.
- **Full evaluation** still uses a generator when --judge none is set. Detailed JSON appears in data/eval/runs. For a quick check add --limit 3. For RAGAS and DeepEval, use --judge both with a running Ollama judge. Omit --no-mlflow to track runs. Inspect the SQLite tracking store with `.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///data/eval/mlflow.db`.
- **Rescoring** uses `& $py -m scripts.rescore --run-name NAME` for an existing MLflow run. Rerun generation when a question changes.

## API and privacy

[Interactive API](http://127.0.0.1:8765/docs) is available while the launcher runs. For API alone use `& $py -m uvicorn src.api:app --host 127.0.0.1 --port 8765` (full mode). Use one worker. This is a local single-user tool. All tabs share one session. Do not expose the unauthenticated server on a network.

| Route | Request | Result |
|---|---|---|
| GET /health | None | Corpus readiness, titles, mode and chunk count. This does not probe Ollama. |
| POST /papers | Multipart files under files, header X-Evidence-Upload set to replace | Replace session after successful ingestion, up to 100 PDFs and 100 MiB combined |
| POST /search | JSON with question | Accepted and rejected passages |
| POST /ask | JSON with question | Answer, citations and passages or an abstention reason |

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8765/ask -Method Post -ContentType "application/json" -Body '{"question":"How did dropout affect validation perplexity?"}'
```

Use trusted PDFs. Uploaded names are ignored. Session files use a temporary directory cleaned up on normal shutdown or replacement. Forced process termination may leave files behind. Saved indexes, logs, debug output and evaluation artifacts can contain paper text. Keep them private.

## Learn and evaluate

- [Walk through a question](docs/WALKTHROUGH.md)
- [Evaluation results and limitations](docs/EVALUATION.md)
- [Reference benchmark reports](reports/)

The repository includes the evaluation dataset. Local PDFs, indexes, environment settings and raw evaluation runs stay outside version control.
