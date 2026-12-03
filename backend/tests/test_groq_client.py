from types import SimpleNamespace
import asyncio
import json
import threading

import groq
import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.security import Workspace
from documentation_generation import full_documentation_generator as generator
from llm import groq_client
from rag import llm_generator


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(groq_client, "dotenv_values", lambda _path: {})
    monkeypatch.setenv("GROQ_API_KEY", "test-secret-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("GROQ_GENERATION_DEADLINE_SECONDS", "300")
    monkeypatch.setenv("GROQ_MAX_COMPLETION_TOKENS", "1024")
    monkeypatch.setattr(groq_client.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(groq_client.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setattr(groq_client, "_capacity_until", 0.0)


def fake_client(monkeypatch, response=None, failure=None):
    captured = {}

    class Client:
        def __init__(self, **kwargs):
            captured["config"] = kwargs
            self.chat = SimpleNamespace(completions=self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def create(self, **kwargs):
            captured["request"] = kwargs
            if failure:
                raise failure
            return response

    monkeypatch.setattr(groq_client.groq, "Groq", Client)
    return captured


def completion(content="documentation", reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=reason)],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7),
    )


def status_error(cls, status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.test"))
    return cls("test-secret-key provider detail", response=response, body={"error": {"code": "model_not_found"}})


def test_groq_chat_configuration_and_prompt(monkeypatch, caplog):
    captured = fake_client(monkeypatch, completion())
    with caplog.at_level("INFO", logger="docguard.timing"):
        assert groq_client.generate_response("private source") == "documentation"
    assert captured["config"] == {"api_key": "test-secret-key", "timeout": 120.0, "max_retries": 0}
    assert captured["request"] == {
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "private source"}],
        "max_completion_tokens": 1024,
        "reasoning_effort": "low",
    }
    assert "test-secret-key" not in caplog.text
    assert "private source" not in caplog.text
    assert "tokens_prompt=5" in caplog.text


def test_scoped_completion_budget_respects_configuration_and_is_restored(monkeypatch):
    captured = fake_client(monkeypatch, completion())
    with groq_client.completion_budget(400):
        groq_client.generate_response("prompt")
        assert captured["request"]["max_completion_tokens"] == 400
    groq_client.generate_response("prompt")
    assert captured["request"]["max_completion_tokens"] == 1024
    with groq_client.completion_budget(2048):
        groq_client.generate_response("prompt")
        assert captured["request"]["max_completion_tokens"] == 1024


def test_single_symbol_retries_truncated_response_at_configured_limit(monkeypatch):
    budgets = []

    class Client:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def create(self, **kwargs):
            budgets.append(kwargs["max_completion_tokens"])
            return completion("Class description.", "length" if len(budgets) == 1 else "stop")

    monkeypatch.setattr(groq_client.groq, "Groq", Client)
    monkeypatch.setattr(generator, "generate_response", groq_client.generate_response)
    text, error = generator._call_model("prompt", "class_generation")
    assert error is None
    assert text == "Class description."
    assert budgets == [384, 1024]


@pytest.mark.parametrize(
    "failure, category",
    [
        (status_error(groq.AuthenticationError, 401), "authentication"),
        (status_error(groq.RateLimitError, 429), "rate_limit"),
        (status_error(groq.NotFoundError, 404), "model_unavailable"),
        (status_error(groq.BadRequestError, 400), "model_unavailable"),
        (status_error(groq.InternalServerError, 500), "http"),
        (groq.APITimeoutError(request=httpx.Request("POST", "https://example.test")), "timeout"),
        (groq.APIConnectionError(request=httpx.Request("POST", "https://example.test")), "connection"),
    ]
)
def test_error_classification_is_secret_safe(monkeypatch, failure, category):
    fake_client(monkeypatch, failure=failure)
    with pytest.raises(groq_client.GroqClientError) as error:
        groq_client.generate_response("prompt")
    assert error.value.category == category
    assert "test-secret-key" not in str(error.value)


@pytest.mark.parametrize("response", [completion(" "), completion(None), SimpleNamespace(choices=[], usage=None)])
def test_empty_response_is_rejected(monkeypatch, response):
    fake_client(monkeypatch, response=response)
    with pytest.raises(groq_client.GroqClientError, match="empty response"):
        groq_client.generate_response("prompt")


def test_truncated_response_is_rejected(monkeypatch):
    fake_client(monkeypatch, completion("partial", "length"))
    with pytest.raises(groq_client.GroqClientError, match="incomplete"):
        groq_client.generate_response("prompt")


def test_missing_key_and_invalid_timeout(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(groq_client.GroqClientError, match="not configured"):
        groq_client.generate_response("prompt")
    monkeypatch.setenv("GROQ_API_KEY", "test-secret-key")
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "nan")
    with pytest.raises(groq_client.GroqClientError, match="positive number"):
        groq_client.generate_response("prompt")


def test_analysis_succeeds_without_key_or_network(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    (tmp_path / "A.java").write_text("class A { int a() { return 1; } }", encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Analysis must not invoke Groq.")

    monkeypatch.setattr(groq_client, "generate_response", forbidden)
    monkeypatch.setattr(groq_client.groq, "Groq", forbidden)
    response = TestClient(main.app).post("/analyze/full", json={"repository_path": str(tmp_path)})
    assert response.status_code == 200
    assert response.json()["summary"]["method_count"] == 1


@pytest.mark.parametrize("status, expected_calls", [(503, 1), (429, 4), (401, 1)])
def test_sdk_retry_policy_is_bounded(monkeypatch, status, expected_calls):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, json={"error": {"message": "provider failure"}}, request=request)

    real_groq = groq.Groq

    def build_client(**kwargs):
        return real_groq(
            **kwargs,
            http_client=httpx.Client(transport=httpx.MockTransport(handle))
        )

    monkeypatch.setattr(groq_client.groq, "Groq", build_client)
    with pytest.raises(groq_client.GroqClientError):
        groq_client.generate_response("private source")
    assert len(calls) == expected_calls


def rate_error(message, headers=None):
    response = httpx.Response(429, headers=headers, request=httpx.Request("POST", "https://example.test"))
    return groq.RateLimitError("private provider details", response=response, body={"error": {"message": message}})


def test_retry_after_then_success(monkeypatch, caplog):
    calls = []
    waits = []
    error = rate_error("Rate limit reached for tokens per minute", {
        "retry-after": "3",
        "x-ratelimit-remaining-tokens": "10",
        "x-ratelimit-remaining-requests": "999",
        "x-ratelimit-reset-tokens": "3.5s",
    })
    fake_client(monkeypatch, failure=error)
    class Client:
        def __init__(self, **kwargs):
            assert kwargs["max_retries"] == 0
            self.chat = SimpleNamespace(completions=self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise error
            return completion()
    monkeypatch.setattr(groq_client.groq, "Groq", Client)
    monkeypatch.setattr(groq_client.time, "sleep", waits.append)
    with caplog.at_level("INFO", logger="docguard.timing"):
        assert groq_client.generate_response("private source") == "documentation"
    assert waits == pytest.approx([3], abs=0.1)
    assert len(calls) == 2
    assert "tokens_per_minute" in caplog.text
    assert "remaining_tokens=10" in caplog.text
    assert "private source" not in caplog.text
    assert "test-secret-key" not in caplog.text


def test_no_retry_after_uses_bounded_exponential_backoff(monkeypatch):
    fake_client(monkeypatch, failure=rate_error("rate limited"))
    waits = []
    monkeypatch.setattr(groq_client.random, "uniform", lambda _a, _b: 0.5)
    monkeypatch.setattr(groq_client.time, "sleep", waits.append)
    with pytest.raises(groq_client.GroqClientError, match="temporarily rate-limited"):
        groq_client.generate_response("prompt")
    assert waits == pytest.approx([1.5, 2.5, 4.5], abs=0.1)


@pytest.mark.parametrize("limit", ["tokens per day", "requests per day"])
def test_daily_limit_never_retries(monkeypatch, limit):
    fake_client(monkeypatch, failure=rate_error(limit, {"retry-after": "10"}))
    waits = []
    monkeypatch.setattr(groq_client.time, "sleep", waits.append)
    with pytest.raises(groq_client.GroqClientError, match="daily quota") as error:
        groq_client.generate_response("prompt")
    assert error.value.category == "daily_quota"
    assert waits == []


def test_retry_after_exceeding_deadline_is_returned(monkeypatch):
    fake_client(monkeypatch, failure=rate_error("requests per minute", {"retry-after": "350"}))
    waits = []
    monkeypatch.setattr(groq_client.time, "sleep", waits.append)
    with pytest.raises(groq_client.GroqClientError, match="350 seconds"):
        groq_client.generate_response("prompt")
    assert waits == []


def test_oversized_request_is_actionable(monkeypatch):
    response = httpx.Response(413, request=httpx.Request("POST", "https://example.test"))
    error = groq.APIStatusError("private", response=response, body={})
    fake_client(monkeypatch, failure=error)
    with pytest.raises(groq_client.GroqClientError, match="too large") as result:
        groq_client.generate_response("prompt")
    assert result.value.category == "request_too_large"


def test_oversized_429_does_not_retry(monkeypatch):
    fake_client(monkeypatch, failure=rate_error("Request too large for model", {"retry-after": "5"}))
    waits = []
    monkeypatch.setattr(groq_client.time, "sleep", waits.append)
    with pytest.raises(groq_client.GroqClientError, match="too large"):
        groq_client.generate_response("prompt")
    assert waits == []


def test_oversized_requested_tokens_exceed_minute_limit(monkeypatch):
    error = rate_error(
        "tokens per minute: Limit 6,000, Used 0, Requested 7,000",
        {"x-ratelimit-limit-tokens": "6000", "retry-after": "5"}
    )
    fake_client(monkeypatch, failure=error)
    waits = []
    monkeypatch.setattr(groq_client.time, "sleep", waits.append)
    with pytest.raises(groq_client.GroqClientError) as result:
        groq_client.generate_response("prompt")
    assert result.value.category == "request_too_large"
    assert not waits


def test_token_reset_is_used_when_remaining_capacity_is_insufficient(monkeypatch):
    headers = {
        "x-ratelimit-remaining-tokens": "265",
        "x-ratelimit-reset-tokens": "58s",
    }
    assert groq_client._capacity_delay(headers, "tokens_per_minute", "Requested 1200", 1024, 0) == 58
    headers["retry-after"] = "3"
    assert groq_client._capacity_delay(headers, "tokens_per_minute", "Requested 1200", 1024, 0) == 3
    headers["x-ratelimit-remaining-tokens"] = "1500"
    assert groq_client._capacity_delay(headers, "tokens_per_minute", "Requested 1200", 1024, 0) == 3
    assert groq_client._reset_seconds("1m2.5s") == 62.5


def test_wait_for_other_request_respects_generation_deadline():
    groq_client._capacity_lock.acquire()
    token = groq_client._deadline.set(groq_client.time.perf_counter() + 0.01)
    try:
        with pytest.raises(groq_client.GroqClientError) as error:
            groq_client.generate_response("prompt")
        assert error.value.category == "deadline"
    finally:
        groq_client._deadline.reset(token)
        groq_client._capacity_lock.release()


def test_concurrent_calls_share_capacity_wait(monkeypatch):
    entered_wait = threading.Event()
    release_wait = threading.Event()
    second_started = threading.Event()
    second_entered = threading.Event()
    calls = []
    failures = []
    error = rate_error("tokens per minute", {"retry-after": "1"})

    class Client:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def create(self, **_kwargs):
            if threading.current_thread().name == "second":
                second_entered.set()
            calls.append(threading.current_thread().name)
            if len(calls) == 1:
                raise error
            return completion()

    def wait(_seconds):
        entered_wait.set()
        assert release_wait.wait(3)

    def generate():
        try:
            if threading.current_thread().name == "second":
                second_started.set()
            groq_client.generate_response("prompt")
        except Exception as error:
            failures.append(error)

    monkeypatch.setattr(groq_client.groq, "Groq", Client)
    monkeypatch.setattr(groq_client.time, "sleep", wait)
    first = threading.Thread(target=generate, name="first")
    second = threading.Thread(target=generate, name="second")
    first.start()
    try:
        assert entered_wait.wait(3)
        assert groq_client.capacity_waiting()
        second.start()
        assert second_started.wait(3)
        assert not second_entered.wait(0.1)
        assert calls == ["first"]
    finally:
        release_wait.set()
        first.join(3)
        if second.ident is not None:
            second.join(3)
    assert not first.is_alive() and not second.is_alive()
    assert not failures
    assert calls == ["first", "first", "second"]


def test_capacity_endpoint_remains_responsive_while_generation_waits(tmp_path, monkeypatch):
    entered_wait = threading.Event()
    release_wait = threading.Event()
    calls = []
    error = rate_error("tokens per minute", {"retry-after": "1"})

    class Client:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def create(self, **_kwargs):
            calls.append(True)
            if len(calls) == 1:
                raise error
            return completion()

    def wait(_seconds):
        entered_wait.set()
        assert release_wait.wait(3)

    def generate(**_kwargs):
        groq_client.generate_response("prompt")
        return {"generation_status": "failed", "generated_markdown": None}

    monkeypatch.setattr(groq_client.groq, "Groq", Client)
    monkeypatch.setattr(groq_client.time, "sleep", wait)
    monkeypatch.setattr(main, "generate_full_documentation", generate)

    async def run():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            task = asyncio.create_task(client.post("/documentation/generate/full", json={
                "repository_path": str(tmp_path)
            }))
            try:
                assert await asyncio.to_thread(entered_wait.wait, 3)
                response = await asyncio.wait_for(client.get("/documentation/generation/capacity"), 1)
                assert response.json() == {"waiting": True}
                assert response.headers["cache-control"] == "no-store"
            finally:
                release_wait.set()
            assert (await asyncio.wait_for(task, 3)).status_code == 200

    asyncio.run(run())


def test_generation_context_is_bounded_and_uses_one_retrieved_chunk(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(generator, "index_repository_documentation", lambda _path: {})
    monkeypatch.setattr(generator, "retrieve_repository_context", lambda **kwargs: (
        seen.append(kwargs) or {
            "available": True, "documents": ["x" * 4000],
            "metadatas": [{"documentation_file": "API.md", "section_heading": "A"}]
        }
    ))
    state = {
        "indexing": None, "query_count": 0, "errors": [], "retrieved_chunks": 0,
        "vector_store_used": False, "fallback_used": False, "fallback_count": 0
    }
    context = generator._generation_documentation_context(tmp_path, "A method", "", state)
    assert seen[0]["top_k"] == 1
    assert len(context) <= 2000


def test_expired_generation_deadline_skips_network(monkeypatch):
    monkeypatch.setattr(groq_client.groq, "Groq", lambda **_kwargs: pytest.fail("No network call expected"))
    token = groq_client._deadline.set(groq_client.time.perf_counter() - 1)
    try:
        with pytest.raises(groq_client.GroqClientError, match="deadline"):
            groq_client.generate_response("prompt")
    finally:
        groq_client._deadline.reset(token)


def test_change_suggestion_uses_groq_and_preserves_prompt(monkeypatch):
    prompts = []
    monkeypatch.setattr(llm_generator, "generate_response", lambda prompt: prompts.append(prompt) or " result ")
    assert llm_generator.generate_documentation_suggestion(
        "Example", "value", "method_added", "int value() { return 1; }", "Existing"
    ) == "result"
    assert "int value() { return 1; }" in prompts[0]
    assert "Existing" in prompts[0]


def test_suggestion_rejects_source_traversal_before_provider_call(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "outside.java").write_text("class Secret {}", encoding="utf-8")
    monkeypatch.setattr(main, "generate_update_for_change", lambda **_kwargs: pytest.fail("Groq must not be called"))
    response = TestClient(main.app).post("/suggest", json={
        "repository_path": str(repo),
        "file_path": "../outside.java",
        "class_name": "Secret",
        "method_name": "x",
        "change_type": "method_added",
    })
    assert response.status_code == 200
    assert "repository-relative" in response.json()["error"]


@pytest.mark.parametrize(
    ("category", "message"),
    [
        ("authentication", "Groq authentication failed."),
        ("rate_limit", "Groq is temporarily rate-limited. Please retry in approximately 35 seconds."),
    ],
)
def test_partial_provider_failure_never_persists_preview(tmp_path, monkeypatch, category, message):
    (tmp_path / "A.java").write_text("class A { int a() { return 1; } int b() { return 2; } int c() { return 3; } }", encoding="utf-8")
    (tmp_path / "API.md").write_text("## A\n", encoding="utf-8")
    store = tmp_path / "generation.sqlite3"
    monkeypatch.setattr(main, "GENERATION_STORE_PATH", store)
    monkeypatch.setattr(generator, "index_repository_documentation", lambda _path: {})
    monkeypatch.setattr(generator, "retrieve_repository_context", lambda **_kwargs: {"available": True, "documents": [], "metadatas": []})
    calls = []

    def generate(prompt):
        calls.append(True)
        if len(calls) == 1:
            batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
            return json.dumps({"symbols": [{
                "id": batch["symbols"][0]["id"],
                "documentation": "**Purpose and behavior**\nReturns 1.\n**Parameters**\nNone.\n**Returns**\n1.\n**Behavior**\nReturns 1."
            }]})
        raise groq_client.GroqClientError(category, message)

    monkeypatch.setattr(generator, "generate_response", generate)
    response = TestClient(main.app).post("/documentation/generate/full", json={
        "repository_path": str(tmp_path),
        "target_documentation_file": "API.md",
        "include_repository_overview": False,
        "max_methods": 3,
    })
    assert response.status_code == 200
    assert response.json()["generation_status"] == "partial"
    assert response.json()["generation_id"] is None
    assert response.json()["approval_status"] == "unavailable"
    assert response.json()["provider_error"] == {"category": category, "message": message}
    assert response.json()["generated_classes"] or response.json()["generated_methods"]
    assert len(calls) == 2
    assert not store.exists()
    assert (tmp_path / "API.md").read_text(encoding="utf-8") == "## A\n"
    assert message in response.text
    assert "test-secret-key" not in response.text


def test_retry_preserves_prior_generated_sections(tmp_path, monkeypatch):
    (tmp_path / "A.java").write_text(
        "class A { int a() { return 1; } int b() { return 2; } }",
        encoding="utf-8"
    )
    (tmp_path / "API.md").write_text("## A\n\nManual class description.\n", encoding="utf-8")
    monkeypatch.setattr(main, "GENERATION_STORE_PATH", tmp_path / "generation.sqlite3")
    monkeypatch.setattr(generator, "index_repository_documentation", lambda _path: {})
    monkeypatch.setattr(generator, "retrieve_repository_context", lambda **_kwargs: {
        "available": True, "documents": [], "metadatas": []
    })
    monkeypatch.setattr(generator, "generate_response", groq_client.generate_response)
    calls = []
    model_output = (
        "**Purpose and behavior**\nReturns a value.\n"
        "**Parameters**\nNone.\n**Returns**\nAn integer.\n**Behavior**\nReturns a value."
    )

    class Client:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def create(self, **kwargs):
            calls.append(True)
            if len(calls) == 2:
                raise rate_error("tokens per minute", {"retry-after": "1"})
            prompt = kwargs["messages"][0]["content"]
            batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
            symbols = batch["symbols"][:1] if len(calls) == 1 else batch["symbols"]
            return completion(json.dumps({"symbols": [
                {"id": item["id"], "documentation": model_output} for item in symbols
            ]}))

    monkeypatch.setattr(groq_client.groq, "Groq", Client)
    response = TestClient(main.app).post("/documentation/generate/full", json={
        "repository_path": str(tmp_path), "target_documentation_file": "API.md",
        "include_repository_overview": False
    })
    result = response.json()
    assert response.status_code == 200
    assert result["generation_status"] == "complete", result["errors"]
    assert {item["signature"] for item in result["generated_methods"]} == {"a()", "b()"}
    assert result["preview_format"] == "merged_v1"
    assert len(calls) == 3


def test_hosted_response_retains_safe_provider_error(tmp_path):
    message = "Groq is temporarily rate-limited. Please retry in approximately 35 seconds."
    result = main._public_workspace_result({
        "provider_error": {"category": "rate_limit", "message": message},
        "errors": [{"stage": "method_generation", "message": "private source details"}]
    }, Workspace(repository_id="workspace", path=tmp_path))
    assert result["provider_error"]["message"] == message
    assert result["errors"][0]["message"] == "Repository operation failed."
