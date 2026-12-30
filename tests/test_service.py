from fastapi.testclient import TestClient
import pytest

from src.api import create_app
from src.evaluation.synthetic import write_corpus
from src.generation.citation_verifier import verify
from src.schemas import LLMAnswer, RAGResponse
from tests.generation.test_generation import passage


def test_demo_api():
    with TestClient(create_app("demo")) as client:
        assert len(client.get("/health").json()["papers"]) == 3
        payload = {"question": "How did dropout affect validation perplexity?"}
        result = RAGResponse.model_validate(client.post("/ask", json=payload).json())
        assert "4.2 percent" in result.answer and "3.1 percent" in result.answer
        assert len(result.citations) == 2
        assert client.post("/search", json=payload).json()["passages"]
        assert client.post("/ask", json={"question": "   "}).status_code == 422
        assert client.post("/ask", json={"question": "Neptune orbit?"}).json()["insufficient_evidence"]


def test_session_isolation_and_rollback(tmp_path):
    app = create_app("offline")
    with TestClient(app) as client:
        assert client.post("/ask", json={"question": "Adam?"}).status_code == 409
        files = [("files", ("../abc.pdf", p.read_bytes())) for p in write_corpus(tmp_path)]
        assert client.post("/papers", files=files).status_code == 422
        headers = {"X-Evidence-Upload": "replace"}
        response = client.post("/papers", files=files + files[:1], headers=headers)
        assert len(response.json()["papers"]) == 3
        folder = app.state.library.temp.name
        assert client.post("/papers", files={"files": ("x.pdf", b"%PDF-bad")}, headers=headers).status_code == 422
        assert client.get("/health").json() == response.json()
        assert client.post("/papers", files=files[:1], headers=headers).json()["origin"] == "upload"
        from pathlib import Path
        assert not Path(folder).exists()
        last = app.state.library.temp.name
    assert not Path(last).exists()


@pytest.mark.parametrize("claim,source,quote", [
    ("The scores were 12 and 93.", "The scores were 12 and 14. Another run scored 93.", "The scores were 12 and 14"),
    ("The delta was 4.2.", "The delta was -4.2 percent.", "The delta was -4.2 percent"),
    ("The model was GPT-3.", "The model was GPT-35.", "The model was GPT-35"),
])
def test_unbacked_number_or_identifier(claim, source, quote):
    answer = LLMAnswer(claims=[dict(text=claim, evidence=[dict(source_id="E1", quote=quote)])],
                       conflicts=[], insufficient_evidence=False)
    assert verify(answer, [passage("A", 1, source)]).dropped == 1


def test_single_position_citing_two_papers_is_not_a_conflict():
    source = "Both systems used the same optimizer."
    position = dict(text=source, evidence=[dict(source_id=e, quote=source) for e in ("E1", "E2")])
    draft = LLMAnswer(claims=[], conflicts=[dict(topic="training", positions=[position])],
                      insufficient_evidence=False)
    checked = verify(draft, [passage("A", 1, source), passage("B", 1, source)])
    assert not checked.conflicts and len(checked.claims) == 1


def test_full_upload_through_verified_answer(tmp_path, monkeypatch):
    from src import service
    from src.config import Settings
    from src.retrieval import embedder, retriever
    from tests.retrieval.test_retrieval import FakeEmbedder, FakeReranker
    from tests.generation.test_generation import FakeLLM, claim, output
    from src.generation.llm_client import GenerationError

    cfg = Settings(_env_file=None, qdrant_path=tmp_path / "unused" / "qdrant",
                   verify_claims=False, query_rewrite=False, min_rerank_score=0.1)
    monkeypatch.setattr(service, "Settings", lambda: cfg)
    monkeypatch.setattr(service, "huggingface_token_counter", lambda _: lambda s: len(s.split()))
    monkeypatch.setattr(embedder, "SentenceTransformerEmbedder", lambda *args: FakeEmbedder())
    monkeypatch.setattr(retriever, "CrossEncoderReranker", lambda *args: FakeReranker())
    llm = FakeLLM(output(claim("AdamW was used.", "with the AdamW optimizer and a batch size of 64")))
    monkeypatch.setattr(service, "create_llm_client", lambda _: llm)
    app = create_app("full")
    with TestClient(app) as client:
        paper = write_corpus(tmp_path)[0]
        response = client.post("/papers", files={"files": ("a.pdf", paper.read_bytes())},
                               headers={"X-Evidence-Upload": "replace"})
        assert response.status_code == 200
        query = {"question": "AdamW optimizer batch size"}
        response = client.post("/ask", json=query)
        assert response.status_code == 200
        assert response.json()["citations"][0]["page_number"] == 1
        def fail(*args):
            raise GenerationError("unavailable")
        monkeypatch.setattr(llm, "generate", fail)
        assert client.post("/ask", json=query).status_code == 502


def test_offline_unsupported_format(tmp_path):
    with TestClient(create_app("offline")) as client:
        rejected = client.post("/papers", files={"files": ("fake.pdf", b"hello")},
                               headers={"X-Evidence-Upload": "replace"})
        assert rejected.status_code == 422
        assert not client.get("/health").json()["ready"]


def test_gguf_requires_local_model(tmp_path):
    from src.config import Settings
    from src.generation.llm_client import create_llm_client, GenerationError
    with pytest.raises(GenerationError, match="GGUF_PATH"):
        create_llm_client(Settings(llm_provider="gguf", gguf_path=tmp_path / "missing.gguf"))


def test_dropped_paragraph_does_not_displace_verified_sentence():
    from tests.generation.test_generation import FakeLLM, claim, output, ask
    text = "The optimizer was Adam. We also used warmup."
    llm = FakeLLM(output(claim("The optimizer was Adam.", text), claim(text, text)))
    result = ask([passage("A", 7, text)], llm)
    assert len(result.claims) == 1 and result.dropped_claims == 1
    assert result.answer == "The optimizer was Adam [Paper A, p. 7]."
    assert llm.calls == 1
