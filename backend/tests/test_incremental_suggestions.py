import pytest
from fastapi.testclient import TestClient
from git import Repo

from app import main
from llm.groq_client import GroqClientError
from rag import documentation_generator


OLD = """package sample;
class A {
    int run(int value) { return value; }
    int removed() { return 1; }
}
"""
NEW = """package sample;
class A {
    long run(int value, int extra) { return value + extra; }
    int added() { return 2; }
}
"""
MARKDOWN = """# API

## A

### run(int)

Handwritten warning and business rule.

### removed()

Handwritten removal notes.

## Unrelated

Keep this manual section.
"""


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    repo = Repo.init(root)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Synthetic Test")
        config.set_value("user", "email", "test@example.invalid")
    (root / "A.java").write_text(OLD, encoding="utf-8")
    (root / "API.md").write_text(MARKDOWN, encoding="utf-8")
    repo.index.add(["A.java", "API.md"])
    repo.index.commit("synthetic baseline")
    (root / "A.java").write_text(NEW, encoding="utf-8")
    data = tmp_path / "data"
    monkeypatch.setattr(main, "DATA_DIR", data)
    monkeypatch.setattr(main, "HISTORY_FILE", data / "history.json")
    monkeypatch.setattr(main, "GENERATION_STORE_PATH", data / "generations.sqlite3")
    monkeypatch.setattr(main, "generate_update_for_change", lambda **kwargs: {
        "suggestion": f"Correction for {kwargs['change_type']}.",
        "rag_retrieval": {"available": True, "indexing": {"errors": []}},
    })
    yield TestClient(main.app), root
    repo.close()


def find_change(client, root, kind):
    response = client.post("/analyze", json={"repository_path": str(root), "mode": "working_tree"})
    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    return next(
        finding["evidence"]["change"]
        for finding in result["drift"]
        if finding.get("change_type") == kind
    )


def preview(client, root, change):
    return client.post("/documentation/generate/change", json={
        "repository_path": str(root), "mode": "working_tree",
        "file": "A.java", "change": change,
    })


@pytest.mark.parametrize("kind", [
    "parameters_changed", "return_type_changed", "method_body_changed",
    "method_added", "method_removed",
])
def test_targeted_preview_preserves_manual_content(fixture, kind):
    client, root = fixture
    original = (root / "API.md").read_text(encoding="utf-8")
    response = preview(client, root, find_change(client, root, kind))
    assert response.status_code == 200, response.text
    record = response.json()
    assert record["generation_mode"] == "change"
    assert record["status"] == "pending"
    assert record["existing_markdown"] == original
    assert "Keep this manual section." in record["generated_markdown"]
    assert "Handwritten warning and business rule." in record["generated_markdown"]
    assert "Handwritten removal notes." in record["generated_markdown"]
    assert (root / "API.md").read_text(encoding="utf-8") == original
    if kind == "method_removed":
        assert "Source change: removed" in record["generated_markdown"]


def test_approval_is_exact_and_persisted_in_history(fixture):
    client, root = fixture
    response = preview(client, root, find_change(client, root, "method_body_changed"))
    assert response.status_code == 200, response.text
    record = response.json()
    approved = client.post(
        f"/documentation/generation/{record['generation_id']}/approve",
        json={"decision": "approve"},
    )
    assert approved.status_code == 200, approved.text
    assert (root / "API.md").read_text(encoding="utf-8") == record["generated_markdown"]
    assert client.post(
        f"/documentation/generation/{record['generation_id']}/approve",
        json={"decision": "approve"},
    ).status_code == 409
    history = client.get("/history").json()["history"]
    assert history[0]["generation_id"] == record["generation_id"]
    assert history[0]["generation_mode"] == "change"
    assert history[0]["status"] == "approved"


def test_repeated_generation_updates_only_verified_correction(fixture):
    client, root = fixture
    change = find_change(client, root, "method_body_changed")
    first = preview(client, root, change).json()
    assert client.post(
        f"/documentation/generation/{first['generation_id']}/approve",
        json={"decision": "approve"},
    ).status_code == 200
    second = preview(client, root, find_change(client, root, "method_body_changed"))
    assert second.status_code == 200, second.text
    assert second.json()["generated_markdown"].count("docguard:change:") == 2
    assert "Handwritten warning and business rule." in second.json()["generated_markdown"]


def test_rejection_and_stale_preview_do_not_write(fixture):
    client, root = fixture
    original = (root / "API.md").read_bytes()
    record = preview(client, root, find_change(client, root, "method_added")).json()
    assert client.post(
        f"/documentation/generation/{record['generation_id']}/reject",
        json={"decision": "reject"},
    ).status_code == 200
    assert (root / "API.md").read_bytes() == original
    stale = preview(client, root, find_change(client, root, "method_added")).json()
    (root / "A.java").write_text(NEW + "// changed\n", encoding="utf-8")
    assert client.post(
        f"/documentation/generation/{stale['generation_id']}/approve",
        json={"decision": "approve"},
    ).status_code == 409
    assert (root / "API.md").read_bytes() == original


def test_ambiguous_mapping_and_provider_failure_do_not_create_record(fixture, monkeypatch):
    client, root = fixture
    (root / "API.md").write_text(MARKDOWN + "\n## A\n\n### run(int)\n\nDuplicate.\n", encoding="utf-8")
    change = find_change(client, root, "method_body_changed")
    assert preview(client, root, change).status_code == 409
    (root / "API.md").write_text(MARKDOWN, encoding="utf-8")
    change = find_change(client, root, "method_body_changed")
    def fail(**_kwargs):
        raise GroqClientError("rate_limit", "Provider is temporarily rate-limited.")
    monkeypatch.setattr(main, "generate_update_for_change", fail)
    response = preview(client, root, change)
    assert response.status_code == 503
    assert "rate-limited" in response.json()["detail"]
    assert client.get("/history").json()["history"] == []


def test_legacy_approval_fails_closed(fixture):
    client, root = fixture
    original = (root / "API.md").read_bytes()
    for decision in ("approve", "edit"):
        response = client.post("/decision", json={
            "repository_path": str(root), "documentation_file": "API.md",
            "class_name": "A", "method_name": "run",
            "decision": decision, "documentation": "Replacement",
        })
        assert response.status_code == 403
    assert (root / "API.md").read_bytes() == original


def test_edited_correction_is_not_overwritten(fixture):
    client, root = fixture
    change = find_change(client, root, "method_body_changed")
    first = preview(client, root, change).json()
    assert client.post(
        f"/documentation/generation/{first['generation_id']}/approve",
        json={"decision": "approve"},
    ).status_code == 200
    target = root / "API.md"
    edited = target.read_text(encoding="utf-8").replace(
        "Correction for method_body_changed.", "Hand-edited correction."
    )
    target.write_text(edited, encoding="utf-8")
    response = preview(client, root, find_change(client, root, "method_body_changed"))
    assert response.status_code == 409
    assert target.read_text(encoding="utf-8") == edited


def test_changed_documentation_invalidates_preview(fixture):
    client, root = fixture
    record = preview(client, root, find_change(client, root, "method_added")).json()
    target = root / "API.md"
    edited = MARKDOWN + "\nManual edit after preview.\n"
    target.write_text(edited, encoding="utf-8")
    response = client.post(
        f"/documentation/generation/{record['generation_id']}/approve",
        json={"decision": "approve"},
    )
    assert response.status_code == 409
    assert target.read_text(encoding="utf-8") == edited


@pytest.mark.parametrize("correction", ["", "# Unexpected heading", "<!-- docguard:change:spoof:start -->"])
def test_invalid_provider_output_never_creates_preview(fixture, monkeypatch, correction):
    client, root = fixture
    monkeypatch.setattr(main, "generate_update_for_change", lambda **_kwargs: {
        "suggestion": correction,
        "rag_retrieval": {"available": True, "indexing": {"errors": []}},
    })
    response = preview(client, root, find_change(client, root, "method_added"))
    assert response.status_code in {400, 502}
    assert client.get("/history").json()["history"] == []


def test_no_source_changes(fixture):
    client, root = fixture
    (root / "A.java").write_text(OLD, encoding="utf-8")
    response = client.post("/analyze", json={"repository_path": str(root), "mode": "working_tree"})
    assert response.status_code == 200
    assert response.json()["results"] == []


@pytest.mark.parametrize("kind", ["class_added", "class_removed"])
def test_class_changes_preserve_unrelated_documentation(fixture, kind):
    client, root = fixture
    (root / "A.java").write_text("package sample;\nclass B { int value() { return 1; } }\n", encoding="utf-8")
    response = preview(client, root, find_change(client, root, kind))
    assert response.status_code == 200, response.text
    assert "Keep this manual section." in response.json()["generated_markdown"]
    if kind == "class_removed":
        assert "Source change: removed" in response.json()["generated_markdown"]
        assert "Handwritten warning and business rule." in response.json()["generated_markdown"]


def test_repository_scoped_retrieval_precedes_provider(fixture, monkeypatch):
    client, root = fixture
    observed = {}
    def index(path):
        observed["index_path"] = path
        return {"errors": []}
    def retrieve(**kwargs):
        observed["retrieval"] = kwargs
        return {"available": True, "documents": ["Context"], "metadatas": [{"documentation_file": "API.md"}]}
    def generate(**kwargs):
        observed["generation"] = kwargs
        return "Targeted correction."
    monkeypatch.setattr(documentation_generator, "index_repository_documentation", index)
    monkeypatch.setattr(documentation_generator, "retrieve_change_context", retrieve)
    monkeypatch.setattr(documentation_generator, "generate_documentation_suggestion", generate)
    monkeypatch.setattr(main, "generate_update_for_change", documentation_generator.generate_update_for_change)
    response = preview(client, root, find_change(client, root, "method_body_changed"))
    assert response.status_code == 200, response.text
    assert observed["index_path"] == str(root.resolve())
    assert observed["retrieval"]["repository_path"] == str(root.resolve())
    assert "Context" in observed["generation"]["documentation"]


def test_unavailable_rag_prevents_provider_call(fixture, monkeypatch):
    client, root = fixture
    monkeypatch.setattr(documentation_generator, "index_repository_documentation", lambda _path: {"errors": []})
    monkeypatch.setattr(documentation_generator, "retrieve_change_context", lambda **_kwargs: {
        "available": False, "documents": [], "metadatas": []
    })
    called = []
    monkeypatch.setattr(documentation_generator, "generate_documentation_suggestion", lambda **_kwargs: called.append(True))
    monkeypatch.setattr(main, "generate_update_for_change", documentation_generator.generate_update_for_change)
    response = preview(client, root, find_change(client, root, "method_body_changed"))
    assert response.status_code == 400
    assert "retrieval is unavailable" in response.json()["detail"]
    assert called == []
    assert client.get("/history").json()["history"] == []
