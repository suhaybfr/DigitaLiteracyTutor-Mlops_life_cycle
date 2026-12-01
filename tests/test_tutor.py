"""Offline unit tests for the Phase 3 digital literacy tutor (``app/tutor.py``).

No network access or real ``GOOGLE_API_KEY`` is required:
  * Gemini is replaced by an in-process fake LLM (``tutor._get_llm`` is patched).
  * Embeddings use LlamaIndex ``MockEmbedding`` (no ONNX model download).
  * ChromaDB persists to a per-test ``tmp_path`` directory.
"""

from __future__ import annotations

from io import BytesIO

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("llama_index.core")
pytest.importorskip("llama_index.vector_stores.chroma")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from llama_index.core.embeddings import MockEmbedding  # noqa: E402
from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole  # noqa: E402

import app.tutor as tutor  # noqa: E402
from src.storage import reset_storage  # noqa: E402


class FakeLLM:
    """Records prompts and returns a deterministic Socratic reply."""

    def __init__(self, reply: str = "What clues in the sender address look unusual? [1]"):
        self.reply = reply
        self.calls: list[list[ChatMessage]] = []

    def chat(self, messages, **kwargs):
        self.calls.append(list(messages))
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=self.reply))


class ExplodingLLM:
    def chat(self, messages, **kwargs):
        raise RuntimeError("upstream 503")


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def tutor_client(tmp_path, monkeypatch, fake_llm):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setenv("TUTOR_COLLECTION", "test_digital_literacy")
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    monkeypatch.setattr(tutor, "_get_embed_model", lambda: MockEmbedding(embed_dim=384))
    monkeypatch.setattr(tutor, "_get_llm", lambda api_key: fake_llm)
    # Isolate the local storage backend (quiz items) and never call Gemini for quiz framing
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("LIVE_INTERACTIONS_PATH", str(tmp_path / "live" / "interactions.csv"))
    monkeypatch.setattr(
        "src.pdf_quiz_generator.generate_quiz_items_from_pdf", lambda **kwargs: []
    )
    reset_storage()
    tutor.reset_store()

    app = FastAPI()
    app.include_router(tutor.router)
    with TestClient(app) as client:
        yield client
    tutor.reset_store()
    reset_storage()


STRUGGLING_CONTEXT = {
    "skill_name": "phishing_cyber_hygiene",
    "attempt_count": 5,
    "hint_count": 3,
    "bottom_hint": 1,
    "needs_intervention": True,
}


def test_ask_returns_grounded_socratic_answer(tutor_client, fake_llm):
    resp = tutor_client.post(
        "/tutor/ask",
        json={
            "question": "How do I spot a phishing email?",
            "student_context": STRUGGLING_CONTEXT,
            "top_k": 2,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["answer"] == fake_llm.reply
    assert body["model_version"].startswith(f"{tutor.TUTOR_VERSION}/")
    assert len(body["sources"]) == 2
    assert all(s["source"].startswith("builtin://digital_literacy/") for s in body["sources"])

    system_msg, user_msg = fake_llm.calls[0]
    assert system_msg.role == MessageRole.SYSTEM
    assert "NEVER give away the direct answer" in system_msg.content
    assert "COURSE CONTEXT" in user_msg.content
    assert "STRUGGLING" in user_msg.content  # intervention-aware scaffolding
    assert "skill_name: phishing_cyber_hygiene" in user_msg.content


def test_auto_seeds_empty_collection(tutor_client):
    store = tutor._get_store()
    assert store.collection.count() > 0
    first = store.collection.count()
    tutor.reset_store()
    # Re-opening a populated collection must not duplicate the seed curriculum.
    assert tutor._get_store().collection.count() == first


def test_missing_api_key_is_hard_500(tutor_client, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    resp = tutor_client.post("/tutor/ask", json={"question": "What is MFA?"})
    assert resp.status_code == 500
    assert resp.json()["detail"] == "GOOGLE_API_KEY environment variable is not configured"


def test_gemini_failure_is_hard_500(tutor_client, monkeypatch):
    monkeypatch.setattr(tutor, "_get_llm", lambda api_key: ExplodingLLM())
    resp = tutor_client.post("/tutor/ask", json={"question": "What is MFA?"})
    assert resp.status_code == 500
    assert "Gemini generation failed" in resp.json()["detail"]


def test_empty_gemini_answer_is_hard_500(tutor_client, monkeypatch):
    monkeypatch.setattr(tutor, "_get_llm", lambda api_key: FakeLLM(reply="   "))
    resp = tutor_client.post("/tutor/ask", json={"question": "What is MFA?"})
    assert resp.status_code == 500


def test_vector_store_failure_is_hard_500(tutor_client, monkeypatch):
    def broken_store():
        raise RuntimeError("chroma unavailable")

    monkeypatch.setattr(tutor, "_get_store", broken_store)
    resp = tutor_client.post("/tutor/ask", json={"question": "What is MFA?"})
    assert resp.status_code == 500
    assert "Vector store retrieval failed" in resp.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "ok", "top_k": 0}, {"question": "ok", "top_k": 11}, {}],
)
def test_ask_validation(tutor_client, payload):
    assert tutor_client.post("/tutor/ask", json=payload).status_code == 422


def test_index_directory_is_idempotent(tutor_client, tmp_path, monkeypatch):
    docs = tmp_path / "course_docs"
    (docs / "nested").mkdir(parents=True)
    (docs / "passwords.md").write_text("# Passphrases\nUse long unique passphrases and MFA.")
    (docs / "nested" / "search.txt").write_text("Use quotation marks for exact phrase search.")
    (docs / "ignored.pdf").write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(tutor, "REPO_ROOT", tmp_path)

    first = tutor_client.post("/tutor/index", json={"directory": str(docs)})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["documents_indexed"] == 2
    assert sorted(body["files"]) == ["course_docs/nested/search.txt", "course_docs/passwords.md"]

    second = tutor_client.post("/tutor/index", json={"directory": str(docs)}).json()
    assert second["collection_size"] == body["collection_size"]


def test_index_rejects_paths_outside_project(tutor_client, tmp_path, monkeypatch):
    monkeypatch.setattr(tutor, "REPO_ROOT", tmp_path / "project")
    resp = tutor_client.post("/tutor/index", json={"directory": "/etc"})
    assert resp.status_code == 400


def test_index_missing_directory_404(tutor_client, tmp_path, monkeypatch):
    monkeypatch.setattr(tutor, "REPO_ROOT", tmp_path)
    resp = tutor_client.post("/tutor/index", json={"directory": str(tmp_path / "nope")})
    assert resp.status_code == 404


def test_cli_index(tutor_client, tmp_path, monkeypatch, capsys):
    docs = tmp_path / "cli_docs"
    docs.mkdir()
    (docs / "privacy.md").write_text("# Privacy\nReview app permissions regularly.")
    monkeypatch.setattr(tutor, "REPO_ROOT", tmp_path)
    assert tutor.main(["--index", str(docs)]) == 0
    assert "Indexed 1 document(s)" in capsys.readouterr().out


def test_instructional_plan_adapts_to_telemetry():
    assert "STRUGGLING" in tutor._instructional_plan(STRUGGLING_CONTEXT)
    progressing = tutor._instructional_plan({"attempt_count": 1, "hint_count": 0})
    assert "progressing" in progressing
    assert "No telemetry" in tutor._instructional_plan({})


def course_pdf(*pages, password=None):
    """Generate a real PDF, including blank pages, without a fixture binary."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=400, height=400)
        if text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 20 350 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def upload(client, data, filename="lecture.pdf"):
    return client.post(
        "/tutor/documents",
        params={"filename": filename},
        content=data,
        headers={"content-type": "application/pdf"},
    )


def test_pdf_library_to_grounded_answer_preserves_socratic_prompt(tutor_client, fake_llm):
    data = course_pdf("", "Chlorophyll absorbs light during photosynthesis.")
    first = upload(tutor_client, data)
    assert first.status_code == 200, first.text
    book = first.json()
    assert (book["pages"], book["pages_indexed"], book["chunks"]) == (2, 1, 1)
    assert upload(tutor_client, data, "renamed.pdf").json() == book

    other = upload(tutor_client, course_pdf("A separate geometry lecture."))
    assert other.json()["id"] != book["id"]
    tutor.reset_store()
    assert len(tutor_client.get("/tutor/documents").json()) == 2

    res = tutor_client.post(
        "/tutor/ask",
        json={
            "document_id": book["id"],
            "question": "What absorbs light?",
            "student_context": STRUGGLING_CONTEXT,
            "history": [
                {"question": "What is a pigment?", "answer": "Think about leaf colour."}
            ],
        },
    )
    assert res.status_code == 200, res.text
    (src,) = res.json()["sources"]
    assert (src["page"], src["source"]) == (2, "lecture.pdf")
    assert "Chlorophyll" in src["text"]

    # System prompt MUST retain core Socratic anti-answer-leakage rules even for PDFs
    system_msg = fake_llm.calls[-1][0].content
    assert "NEVER give away the direct answer" in system_msg
    assert "selected course PDF" in system_msg

    prompt = fake_llm.calls[-1][-1].content
    assert "Chlorophyll" in prompt and "page 2" in prompt and "geometry" not in prompt
    assert "STRUGGLING" in prompt
    assert fake_llm.calls[-1][1].content == "What is a pigment?"
    assert (
        tutor_client.post("/tutor/ask", json={"question": "Test", "document_id": "a" * 64})
        .status_code
        == 404
    )


def test_upload_rejects_unusable_and_unsafe_filenames(tutor_client, monkeypatch):
    assert upload(tutor_client, b"hello").status_code == 415
    assert upload(tutor_client, b"%PDF-unreadable").status_code == 422
    assert upload(tutor_client, course_pdf("")).status_code == 422
    assert upload(tutor_client, course_pdf("Text", password="test")).status_code == 422
    assert upload(tutor_client, course_pdf("Safe"), filename=".pdf").status_code == 415
    assert upload(tutor_client, course_pdf("Safe"), filename="../.pdf").status_code == 415
    monkeypatch.setattr(tutor, "MAX_BYTES", 20)
    assert upload(tutor_client, b"%PDF-" + b"x" * 20).status_code == 413
    assert tutor_client.get("/tutor/documents").json() == []


def test_upload_retry_after_embedding_failure_is_hard_500(tutor_client, monkeypatch):
    with monkeypatch.context() as patch:
        def failed_embedding():
            raise RuntimeError("Embedding weights unavailable")

        patch.setattr(tutor, "_get_embed_model", failed_embedding)
        data = course_pdf("Course notes about acceleration.")
        # Internal embedding/Chroma failures MUST surface as hard HTTP 500
        assert upload(tutor_client, data).status_code == 500
    assert tutor_client.get("/tutor/documents").json() == []
    assert upload(tutor_client, data).status_code == 200


def test_tutor_ui_assets_and_closed_loop_elements(tutor_client):
    html = tutor_client.get("/tutor/").text
    assert "Study room" in html
    assert "Practice &amp; Tutor" in html and "Course Library" in html
    # Operator tooling lives in the separate MLOps Console, not in the student app
    assert "Drift &amp; Retraining" not in html and "Manual Inspector" not in html
    assert 'href="/console/"' in html
    assert tutor_client.get("/tutor/assets/study.css").status_code == 200
    assert tutor_client.get("/tutor/assets/study.js").status_code == 200
    assert tutor_client.get("/tutor/assets/../tutor.py").status_code == 404


def test_pdf_upload_frames_quiz_counts_survive_reload_and_delete_cleans_up(
    tutor_client, monkeypatch
):
    from src.pdf_quiz_generator import _validate_generated_items
    from src.storage import get_storage

    calls = []

    def _fake_generate(document_id, filename, pages_text, num_questions=4):
        calls.append(document_id)
        raw = [
            {
                "prompt": f"Question {i} about chlorophyll?",
                "options": [f"Right {i}", f"Wrong {i}a", f"Wrong {i}b", f"Wrong {i}c"],
                "correct_answer": f"Right {i}",
                "hints": ["Think about light.", "Which pigment is green?"],
                "bottom_hint_text": "Chlorophyll is the pigment that absorbs light.",
            }
            for i in range(num_questions)
        ]
        return _validate_generated_items(raw, document_id, filename, max_items=num_questions)

    monkeypatch.setattr("src.pdf_quiz_generator.generate_quiz_items_from_pdf", _fake_generate)
    data = course_pdf("Chlorophyll absorbs light during photosynthesis.")
    book = upload(tutor_client, data).json()
    assert book["generated_questions"] == 4

    # Page reload: list endpoint must still report the quiz (not reset to 0)
    (listed,) = tutor_client.get("/tutor/documents").json()
    assert listed["generated_questions"] == 4

    # Duplicate upload reuses the existing quiz without another LLM call
    assert upload(tutor_client, data).json()["generated_questions"] == 4
    assert len(calls) == 1

    skill = "pdf:" + book["id"][:12]
    assert len(get_storage().list_assessment_items(skill_name=skill)) == 4
    deleted = tutor_client.delete(f"/tutor/documents/{book['id']}").json()
    assert deleted["removed_quiz_items"] == 4
    assert get_storage().list_assessment_items(skill_name=skill) == []


def test_internal_prompt_labels_are_stripped_and_quiz_question_reaches_prompt(
    tutor_client, fake_llm
):
    from app.tutor import _strip_internal_labels

    leaked = "I can't give the answer [Rule 1]. Let's go step by step [INSTRUCTIONAL PLAN]. See [1]."
    assert _strip_internal_labels(leaked) == "I can't give the answer. Let's go step by step. See [1]."

    fake_llm.reply = "Think about where the link really points [Rule 3]. What could you check? [1]"
    res = tutor_client.post("/tutor/ask", json={
        "question": "give me the answer to the q pls",
        "student_context": {"skill_name": "phishing_cyber_hygiene",
                            "current_question": "What quick check reveals a link's real URL?"},
    })
    assert res.status_code == 200, res.text
    assert "[Rule" not in res.json()["answer"]
    prompt = fake_llm.calls[-1][-1].content
    assert "CURRENT QUIZ QUESTION" in prompt and "real URL" in prompt
    assert "Never mention or label them" in fake_llm.calls[-1][0].content


def test_student_model_badge_comes_from_backend_not_a_constant(tutor_client, client, monkeypatch):
    """The header badge must show the serving model reported by /health, never a baked-in name."""
    import re

    import app.main as main

    page = tutor_client.get("/tutor/").text
    badge = re.search(r'<span id="live-pill"[^>]*>([^<]*)</span>', page).group(1)
    assert "random_forest" not in badge  # placeholder only; filled at runtime

    js = tutor_client.get("/tutor/assets/study.js").text
    assert 'apiFetch("/health", { cache: "no-store" })' in js
    assert "showModelVersion(health.model_version)" in js
    assert "showModelVersion(res.model_version)" in js  # each quiz submit refreshes it
    assert "visibilitychange" in js

    # /health is the source of truth and follows the in-memory active model (e.g. after a
    # promotion) with no frontend change.
    monkeypatch.setattr(main, "_model_version", "random_forest_retrained_v42")
    health = client.get("/health")
    assert health.json()["model_version"] == "random_forest_retrained_v42"


def test_personal_details_are_scrubbed_before_gemini(tutor_client, fake_llm):
    res = tutor_client.post("/tutor/ask", json={
        "question": "my email is riya.k@gmail.com and phone +91 98450 12345, is this phishing?",
        "history": [{"question": "reach me on riya.k@gmail.com", "answer": "ok"}],
    })
    assert res.status_code == 200, res.text
    sent = " ".join(m.content for m in fake_llm.calls[-1])
    assert "riya.k@gmail.com" not in sent and "98450" not in sent
    assert "[email removed]" in sent


def test_student_app_shows_gemini_data_notice(tutor_client):
    assert "sent to Google Gemini" in tutor_client.get("/tutor/").text
