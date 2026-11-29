from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient
import pytest

from backend.routers import auth as auth_routes
from backend.routers import chat as chat_routes
from backend.routers import documents as document_routes
from backend.routers import study_materials as study_material_routes
from backend.rag.study_materials import NoStudyContextError, StudyMaterialGenerationError
from backend.schemas import (
	Flashcard,
	FlashcardsResponse,
	QuizQuestion,
	QuizResponse,
	SourceAttribution,
)

pytestmark = pytest.mark.feature


def test_health_endpoint_is_public(api_client: TestClient) -> None:
    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_authenticated_user_can_upload_document(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    captured: dict[str, Any] = {}

    def fake_ingest_user_document(*, file_path: Any, user_id: str) -> dict[str, Any]:
        captured["file_name"] = file_path.name
        captured["content"] = file_path.read_bytes()
        captured["user_id"] = user_id
        return {
            "id_document": "document-1",
            "id_user": user_id,
            "file_name": file_path.name,
            "chunk_count": 2,
        }

    monkeypatch.setattr(document_routes, "ingest_user_document", fake_ingest_user_document)

    response = authenticated_client.post(
        "/documents/upload",
        files={"file": ("lesson.pdf", b"pdf content", "application/pdf")},
    )

    assert response.status_code == 201
    assert response.json() == {
        "id_document": "document-1",
        "id_user": "test-user",
        "file_name": "lesson.pdf",
        "chunk_count": 2,
    }
    assert captured == {
        "file_name": "lesson.pdf",
        "content": b"pdf content",
        "user_id": "test-user",
    }


def test_document_upload_rejects_anonymous_user(
    api_client: TestClient,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(
        document_routes,
        "ingest_user_document",
        lambda **_: pytest.fail("Anonymous uploads must not enter ingestion."),
    )

    response = api_client.post(
        "/documents/upload",
        files={"file": ("lesson.pdf", b"pdf content", "application/pdf")},
    )

    assert response.status_code == 401


def test_document_upload_rejects_unsupported_and_oversized_files(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(
        document_routes,
        "ingest_user_document",
        lambda **_: pytest.fail("Invalid uploads must not enter ingestion."),
    )

    unsupported = authenticated_client.post(
        "/documents/upload",
        files={"file": ("slides.docx", b"content", "application/octet-stream")},
    )
    monkeypatch.setattr(document_routes, "MAX_USER_DOCUMENT_BYTES", 3)
    oversized = authenticated_client.post(
        "/documents/upload",
        files={"file": ("lesson.pdf", b"four", "application/pdf")},
    )

    assert unsupported.status_code == 415
    assert oversized.status_code == 413


def test_protected_chat_endpoint_rejects_anonymous_request(api_client: TestClient) -> None:
    response = api_client.get("/chat/sessions")

    assert response.status_code == 401


def test_quiz_and_flashcard_endpoints_return_grounded_results(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    calls: list[tuple[str, tuple[Any, ...]]] = []
    source = SourceAttribution(
        source_id=1,
        course="Statistics",
        section="Mean",
        source_file="statistics.pdf",
        chunk_id="chunk-2",
    )

    def fake_quiz(subject: str, number_quizzes: int, number_options: int) -> QuizResponse:
        calls.append(("quiz", (subject, number_quizzes, number_options)))
        return QuizResponse(
            topic=subject,
            nb_questions=number_quizzes,
            quizz=[
                QuizQuestion(
                    question="What is the mean? [1]",
                    options=["Average", "Mode"],
                    correct="Average",
                )
            ],
            sources=[source],
        )

    def fake_flashcards(topic: str, number_flashcards: int) -> FlashcardsResponse:
        calls.append(("flashcards", (topic, number_flashcards)))
        return FlashcardsResponse(
            topic=topic,
            flashcards=[Flashcard(front="What is the mean?", back="The average. [1]")],
            sources=[source],
        )

    monkeypatch.setattr(study_material_routes, "generate_quiz", fake_quiz)
    monkeypatch.setattr(study_material_routes, "generate_flashcards", fake_flashcards)

    quiz = authenticated_client.post(
        "/quizz/",
        json={"subject": " Mean ", "number_quizzes": 1, "number_options": 2},
    )
    flashcards = authenticated_client.post(
        "/flashcard/",
        json={"topic": " Mean ", "number_flashcards": 1},
    )

    assert quiz.status_code == 200
    assert quiz.json()["quizz"][0]["correct"] == "Average"
    assert quiz.json()["sources"][0]["source_file"] == "statistics.pdf"
    assert flashcards.status_code == 200
    assert flashcards.json()["flashcards"][0]["back"] == "The average. [1]"
    assert flashcards.json()["sources"][0]["chunk_id"] == "chunk-2"
    assert calls == [
        ("quiz", ("Mean", 1, 2)),
        ("flashcards", ("Mean", 1)),
    ]


def test_study_material_endpoints_require_authentication(api_client: TestClient) -> None:
    quiz = api_client.post("/quizz/", json={"subject": "Mean"})
    flashcards = api_client.post("/flashcard/", json={"topic": "Mean"})

    assert quiz.status_code == 401
    assert flashcards.status_code == 401


def test_study_material_errors_have_explicit_http_statuses(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(
        study_material_routes,
        "generate_quiz",
        lambda *_: (_ for _ in ()).throw(NoStudyContextError("No matching course chunks.")),
    )
    monkeypatch.setattr(
        study_material_routes,
        "generate_flashcards",
        lambda *_: (_ for _ in ()).throw(
            StudyMaterialGenerationError("The model returned invalid cards.")
        ),
    )

    quiz = authenticated_client.post("/quizz/", json={"subject": "Mean"})
    flashcards = authenticated_client.post("/flashcard/", json={"topic": "Mean"})

    assert quiz.status_code == 422
    assert quiz.json()["detail"] == "No matching course chunks."
    assert flashcards.status_code == 502
    assert flashcards.json()["detail"] == "The model returned invalid cards."


def test_registration_validates_email_before_database_access(api_client: TestClient) -> None:
    response = api_client.post(
        "/auth/register",
        json={"username": "student", "email": "not-an-email", "password": "valid-pass"},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("username", "password"),
    [("s", "valid-pass"), ("student", "short")],
)
def test_registration_rejects_short_credentials_before_database_access(
    api_client: TestClient,
    monkeypatch: Any,
    username: str,
    password: str,
) -> None:
    monkeypatch.setattr(
        auth_routes,
        "_register_user_or_raise",
        lambda **_: pytest.fail("Invalid registration data must not access the database."),
    )

    response = api_client.post(
        "/auth/register",
        json={"username": username, "email": "student@example.test", "password": password},
    )

    assert response.status_code == 422


def test_user_cannot_read_another_session(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(chat_routes, "_get_sessions_or_raise", lambda **_: [{"session_id": "owned-session"}])
    monkeypatch.setattr(
        chat_routes,
        "_get_messages_or_raise",
        lambda **_: (_ for _ in ()).throw(AssertionError("Unowned session must not be queried.")),
    )

    response = authenticated_client.get("/chat/session/other-session/messages")

    assert response.status_code == 404


def test_user_cannot_delete_another_users_session(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(chat_routes, "_get_sessions_or_raise", lambda **_: [{"session_id": "owned-session"}])
    monkeypatch.setattr(
        chat_routes,
        "_delete_session_or_raise",
        lambda **_: pytest.fail("Unowned sessions must not be deleted."),
    )

    response = authenticated_client.delete("/chat/session/other-session")

    assert response.status_code == 404


def test_user_can_delete_owned_session(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    deleted_sessions: list[str] = []
    monkeypatch.setattr(chat_routes, "_get_sessions_or_raise", lambda **_: [{"session_id": "owned-session"}])
    monkeypatch.setattr(
        chat_routes,
        "_delete_session_or_raise",
        lambda *, session_id: deleted_sessions.append(session_id),
    )
    authenticated_client.cookies.set(chat_routes.CHAT_SESSION_COOKIE_NAME, "owned-session")

    response = authenticated_client.delete("/chat/session/owned-session")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Session deleted",
        "session_id": "owned-session",
    }
    assert deleted_sessions == ["owned-session"]
    assert f"{chat_routes.CHAT_SESSION_COOKIE_NAME}=" in response.headers["set-cookie"]
    assert "max-age=0" in response.headers["set-cookie"].lower()


def test_chat_endpoint_streams_and_persists_response(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    stored_messages: list[tuple[str, str]] = []
    observed_inputs: list[dict[str, str]] = []
    observed_configs: list[dict[str, Any]] = []
    langfuse_handler = object()

    class GenerationChain:
        async def astream(self, payload: dict[str, str], *, config: dict[str, Any]):
            observed_inputs.append(payload)
            observed_configs.append(config)
            yield "Mean is "
            yield "the average. [1]"

    monkeypatch.setattr(chat_routes, "_resolve_or_create_session_id", lambda **_: "session-1")
    monkeypatch.setattr(chat_routes, "_get_session_message_count", lambda **_: 0)
    monkeypatch.setattr(
        chat_routes,
        "_store_message_or_raise",
        lambda *, content, role, **_: stored_messages.append((role, content)),
    )
    monkeypatch.setattr(chat_routes, "_set_session_title_after_response", lambda **_: "Mean")
    monkeypatch.setattr(
        chat_routes,
        "compile_prompt_with_orchestrator",
        lambda **_: {
            "status": "ok",
            "route": "rag",
            "chat_llm": object(),
            "memory_summary": "No prior conversation summary.",
            "context": "[1] source=statistics.pdf\nMean is the average.",
            "conversation_memory": None,
        },
    )
    monkeypatch.setattr(chat_routes, "build_generation_chain", lambda _: GenerationChain())
    monkeypatch.setattr(chat_routes, "get_langfuse_handler", lambda: langfuse_handler)

    response = authenticated_client.post("/ask/stream", json={"prompt": "What is the mean?"})
    events = [
        json.loads(event.removeprefix("data: "))
        for event in response.text.strip().split("\n\n")
        if event.startswith("data: ")
    ]

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert [event["token"] for event in events if event["type"] == "token"] == [
        "Mean is ",
        "the average. [1]",
    ]
    assert events[-1] == {"type": "done", "session_title": "Mean"}
    assert observed_inputs[0]["context"].startswith("[1] source=statistics.pdf")
    assert observed_configs[0]["callbacks"] == [langfuse_handler]
    assert stored_messages == [
        ("user", "What is the mean?"),
        ("assistant", "Mean is the average. [1]"),
    ]


def test_authentication_endpoints_return_bearer_tokens(
    api_client: TestClient,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(auth_routes, "_register_user_or_raise", lambda **_: "registered-user")
    monkeypatch.setattr(auth_routes, "_verify_login_or_raise", lambda **_: "registered-user")
    monkeypatch.setattr(auth_routes, "_create_access_token", lambda **_: "signed-test-token")

    registered = api_client.post(
        "/auth/register",
        json={
            "username": " Student ",
            "email": "STUDENT@example.com",
            "password": "password-123",
        },
    )
    logged_in = api_client.post(
        "/auth/login",
        data={"username": "student@example.com", "password": "password-123"},
    )
    logged_out = api_client.post("/auth/logout")

    assert registered.status_code == 201
    assert registered.json()["user_id"] == "registered-user"
    assert registered.json()["token"] == "signed-test-token"
    assert logged_in.status_code == 200
    assert logged_in.json()["token"] == "signed-test-token"
    assert logged_out.status_code == 200


def test_session_routes_return_only_the_current_users_sessions(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(chat_routes, "_create_session_or_raise", lambda **_: "new-session")
    monkeypatch.setattr(
        chat_routes,
        "_get_sessions_or_raise",
        lambda **_: [{"session_id": "owned-session", "title": "Statistics"}],
    )
    monkeypatch.setattr(
        chat_routes,
        "_get_messages_or_raise",
        lambda **_: [{"content": "hello", "role": "user"}],
    )

    created = authenticated_client.post("/chat/session/new")
    sessions = authenticated_client.get("/chat/sessions")
    messages = authenticated_client.get("/chat/session/owned-session/messages")

    assert created.status_code == 200
    assert created.json()["session_id"] == "new-session"
    assert sessions.json()["sessions"] == [{"session_id": "owned-session", "title": "Statistics"}]
    assert messages.json()["messages"] == [{"content": "hello", "role": "user"}]


def test_stream_endpoint_handles_guard_stop_without_calling_generation(
    authenticated_client: TestClient,
    monkeypatch: Any,
) -> None:
    saved_messages: list[tuple[str, str]] = []
    monkeypatch.setattr(chat_routes, "_resolve_or_create_session_id", lambda **_: "session-guarded")
    monkeypatch.setattr(chat_routes, "_get_session_message_count", lambda **_: 0)
    monkeypatch.setattr(
        chat_routes,
        "_store_message_or_raise",
        lambda *, content, role, **_: saved_messages.append((role, content)),
    )
    monkeypatch.setattr(chat_routes, "_set_session_title_after_response", lambda **_: None)
    monkeypatch.setattr(
        chat_routes,
        "compile_prompt_with_orchestrator",
        lambda **_: {"status": "stop", "message": "Please narrow the question."},
    )
    monkeypatch.setattr(
        chat_routes,
        "build_generation_chain",
        lambda *_: (_ for _ in ()).throw(AssertionError("Stopped requests must not generate.")),
    )

    response = authenticated_client.post("/ask/stream", json={"prompt": "everything"})
    events = [
        json.loads(event.removeprefix("data: "))
        for event in response.text.strip().split("\n\n")
        if event.startswith("data: ")
    ]

    assert response.status_code == 200
    assert events[0] == {"type": "token", "token": "Please narrow the question."}
    assert events[-1]["type"] == "done"
    assert saved_messages[-1] == ("assistant", "Please narrow the question.")
