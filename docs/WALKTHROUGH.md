# Learn EvidenceRAG one question at a time

Start with “What optimizer was used to train the Transformer?” Keep a PDF viewer open at physical page 7 of *Attention Is All You Need*. First check the evidence yourself. The passage says “We used the Adam optimizer”. The LoRA paper also discusses optimizers, so the word “optimizer” alone cannot identify the correct experiment.

## 1. Follow the data

Open src/schemas.py and read just Chunk, RetrievedPassage, Citation, Claim and RAGResponse. These are the objects passed between modules.

| Object | What it carries | Why it exists |
|---|---|---|
| Chunk | Paper ID, title, physical page, section, text | A passage has one source location. |
| RetrievedPassage | Chunk plus ranks and scores | You can tell how the passage reached the model. |
| LLMAnswer | Draft sentences, short labels and copied quotes | Model output still needs checking. |
| Claim | One accepted sentence and one or more citations | Every sentence has inspectable evidence. |
| RAGResponse | Claims, conflicts, passages, timing or a reason for abstaining | The CLI and web app use the same answer format. |

Exercise: run scripts.ingest and look at data/processed/manifest.json. Then search data/processed/chunks.jsonl for “Adam optimizer”. Check the title, page and chunk ID. If the phrase is missing here, changing the prompt cannot recover it.

## 2. Build the library once

Read src/ingestion/pipeline.py from ingest_directory to ingest_pdf. PyMuPDF extracts blocks, spans and page coordinates. metadata.py looks for a manual override, a first-page title, embedded metadata and finally a filename. cleaner.py removes repeated page furniture and reconnects broken words. chunker.py groups by page and section, then fits sentences into a token budget. An overlap of up to 60 tokens helps preserve local context within a section.

The reference run produced 39 chunks from the Transformer paper and 93 from LoRA. A PDF revision, different tokenizer or new cleaner can change those counts. Identical files share a content ID and are indexed once.

Read scripts/build_index.py next. BGE embeds the paper title, section and text together. Qdrant stores vectors and IDs. The actual text stays in chunks.jsonl. A fingerprint ties the index to its input file and embedding model. Changing the chunks or model makes a rebuild necessary.

## 3. See what search actually found

Run scripts.search before scripts.ask. Look at src/retrieval/retriever.py in this order.

1. _candidates retrieves up to 30 dense and 30 keyword hits. Dense retrieval uses vector similarity. BM25 scores exact terms, which helps with identifiers such as GPT-3.
2. Reciprocal rank fusion adds 1/(60 + rank) for each ranking containing a chunk. A first-place hit in both lists scores 2/61, approximately 0.0328. A first-place hit in just one list scores about 0.0164. No raw BM25 score needs to be compared with a cosine similarity.
3. _rerank scores the top 20 fused candidates against the question. By default it also considers a short sentence from the paper abstract. The highest individual score controls acceptance. Fused ranking order can differ from descending score order.
4. retrieve discards candidates below 0.3 and returns up to five accepted chunks. Empty results trigger abstention. The threshold is a model score, not a probability that the answer is correct.

In the default optimizer search the correct passage ranked first in both initial lists but third after reranking. Its best rerank score was approximately 0.793. Two LoRA chunks came before it. This is a useful example of why to inspect intermediate rankings.

## 4. Watch the generator and verifier

Run scripts.ask with --debug on public documents. The prompt labels each block E1, E2 and so on. These labels are temporary and can change on the next question. The generator returns structured JSON. Here is a minimal illustrative draft when the optimizer passage is E3.

```json
{
  "claims": [{
    "evidence": [{"source_id": "E3", "quote": "We used the Adam optimizer"}],
    "text": "The Transformer used Adam."
  }],
  "conflicts": [],
  "insufficient_evidence": false
}
```

In src/generation/citation_verifier.py, locate_quote tolerates whitespace, capitalization and punctuation differences, then takes the source wording. If the label is wrong, it searches the other retrieved passages. The code builds the marker from the matching chunk. A quote from a different page cannot supply the citation metadata.

The number check compares quantities against surviving quotes. For example, if a chunk contains “12 trials” in one sentence and “93 trials” elsewhere, quoting the first sentence alone cannot support a claim containing both values. Digit-bearing names like GPT-3 are checked separately against context and the question. Spelled quantities, unit conversions and mathematical meaning need additional review.

A genuine quote can still be irrelevant. For example, “Adam was used” does not prove “Adam was faster than SGD”. The optional claim checker asks a separate support and relevance question. It can also make mistakes. Flagged conflicts must retain at least two positions and span at least two papers. Review whether the experimental settings match.

## 5. Trace the UI request

Read app.py, src/api.py and src/service.py. The Streamlit form submits JSON to /ask. FastAPI validates it. Library holds a reusable retriever and model for the session. An upload builds a separate temporary corpus before switching. The lock serializes local requests. The CLI instead opens its own disk index and closes it after each command.

If the model refuses, the response contains an abstention reason. If Ollama is unreachable, the API returns a generation error. Treating a service failure as an abstention would distort the evaluation.

## 6. Measure one change

Run the reference benchmark. Open the JSON and find direct-optimizer under each method. group_ranks lists the first rank containing each gold evidence group. A null means the evidence was missing in the returned set. For two required groups with ranks [2, null], recall is 1/2 and reciprocal rank is 1/2. A first-place answer with one missing group would score 1 for reciprocal rank and still only 1/2 for recall.

Next inspect src/evaluation/harness.py, metrics.py and report.py. The suite separates missed evidence, an unnecessary refusal, an unsafe answer on an unanswerable question and a pipeline error. Citation correctness matches cited chunks against labels. Answer correctness checks required phrases. Neither measures every hallucination. The nDCG metric measures ordering within the returned set using binary relevance. Read it alongside recall.

For a first experiment, keep all settings fixed except RERANK_PAPER_CONTEXT and compare two reports with different --out paths. Focus on which questions changed, then inspect those passages. Choose a threshold on a development set before claiming performance on a larger held-out collection.
