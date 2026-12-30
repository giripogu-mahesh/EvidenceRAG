"""Streamlit client for the local EvidenceRAG API."""
import json
import os

import httpx
import streamlit as st

API = "http://127.0.0.1:" + os.getenv("EVIDENCERAG_PORT", "8765")
st.set_page_config(page_title="EvidenceRAG", page_icon="📖", layout="centered")


def request(path, **kwargs):
    try:
        with httpx.Client(timeout=900, trust_env=False) as client:
            response = client.request("POST" if kwargs else "GET", API + path, **kwargs)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as exc:
        st.error(str(exc.response.json().get("detail", "Request failed.")))
    except httpx.RequestError:
        st.error("The local API is unavailable. Check the launcher terminal and refresh this page.")
    st.stop()


st.title("EvidenceRAG")
status = request("/health")
with st.sidebar:
    st.header("Paper library")
    st.caption(f"Papers {len(status['papers'])} · {status['chunks']} passages · {status['origin']}")
    for title in status["papers"]:
        st.text(title)
    st.divider()
    files = st.file_uploader("Select text PDFs", type=["pdf"], accept_multiple_files=True)
    st.caption("Replace the session library with this selection. Original files stay on disk. 100 MiB total.")
    if st.button("Index selection", disabled=not files):
        with st.spinner("Reading PDFs and preparing passages…"):
            request("/papers", files=[("files", (f.name, f.getvalue(), "application/pdf")) for f in files],
                    headers={"X-Evidence-Upload": "replace"})
        st.session_state.pop("result", None)
        st.rerun()
    st.link_button("API documentation", API + "/docs")

if status["mode"] != "full":
    st.info("Offline excerpts · BM25 keyword matches and original sentences. No LLM or conflict judgment.")
else:
    st.caption("Hybrid retrieval · Cross-encoder reranking · Cited answers")
if not status["ready"]:
    st.write("Select papers in the sidebar to start.")
    st.stop()
sample = "How did dropout affect validation perplexity?" if status["origin"] == "synthetic" else ""
with st.form("query"):
    question = st.text_area("Ask about the papers", value=sample, max_chars=2000)
    a, b = st.columns(2)
    ask = a.form_submit_button("Answer" if status["mode"] == "full" else "Find excerpts", type="primary")
    search = b.form_submit_button("Search passages")
if (ask or search) and question.strip():
    with st.spinner("Checking the papers…"):
        st.session_state.result = request("/search" if search else "/ask", json={"question": question})
if "result" in st.session_state:
    result = st.session_state.result
    st.subheader("Results")
    st.text(result.get("question", result.get("query")))
    if result.get("abstention_reason"):
        st.warning("Insufficient evidence · " + result["abstention_reason"].replace("_", " "))
    elif "answer" in result:
        if result["conflicts"]:
            st.warning("The model flagged disagreement. Compare the experimental conditions below.")
        st.text(result["answer"])
        st.caption(f"{result['latency_ms']/1000:.2f} s · {result['dropped_claims']} claims dropped")
        for c in result["citations"]:
            with st.container(border=True):
                st.text(c["marker"])
                st.text(c["snippet"])
    with st.expander(f"Retrieved passages ({len(result['passages'])})", expanded="query" in result):
        for p in result["passages"]:
            c = p["chunk"]
            st.text(f"{c['paper_title']} · p. {c['page_number']}")
            st.caption(f"Dense rank {p['dense_rank']} · BM25 rank {p['sparse_rank']} · Rerank {p['rerank_score']}")
            st.text(c["text"])
    st.download_button("Save result JSON", json.dumps(result, ensure_ascii=False, indent=2),
                       "evidence.json", "application/json")
