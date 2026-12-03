import sys
import re
import json
from pathlib import Path

import pytest
import requests
from conftest import batch_response
from git import Repo
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main as app_module
from documentation_generation import full_documentation_generator as generator
from llm import ollama_client


@pytest.fixture
def client():
    return TestClient(app_module.app)


@pytest.fixture(autouse=True)
def mock_repository_rag(monkeypatch, tmp_path):
    monkeypatch.setattr(
        app_module,
        "GENERATION_STORE_PATH",
        tmp_path / "generations.sqlite3"
    )
    monkeypatch.setattr(
        generator,
        "index_repository_documentation",
        lambda _repository_path: {
            "indexed_files": [],
            "skipped_files": [],
            "deleted_files": [],
            "indexed_chunks": 0,
            "errors": []
        }
    )
    monkeypatch.setattr(
        generator,
        "retrieve_repository_context",
        lambda repository_path, query, top_k=3: {
            "query": query,
            "repository_id": "test-repository",
            "available": True,
            "error": None,
            "documents": [],
            "metadatas": [],
            "distances": [],
            "context_characters": 0
        }
    )


def write_file(root, relative_path, content):
    target = root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def valid_method_markdown():
    return (
        "**Purpose and behavior**\n"
        "Returns the supplied value.\n\n"
        "**Parameters**\n"
        "- value: input value.\n\n"
        "**Returns**\n"
        "- The supplied integer.\n\n"
        "**Behavior**\n"
        "- Returns the input without modification."
    )


def mock_model(monkeypatch, response=None):
    prompts = []

    def single_response(prompt):
        if response is not None:
            return response(prompt) if callable(response) else response
        if "repository overview" in prompt:
            return "The repository provides the analyzed Java services."
        if "Java class" in prompt:
            return "Implements the source-backed operations listed below."
        return valid_method_markdown()

    def generate(prompt):
        prompts.append(prompt)
        return batch_response(prompt, single_response)

    monkeypatch.setattr(generator, "generate_response", generate)
    return prompts


def generate(root, **kwargs):
    return generator.generate_full_documentation(
        str(root),
        include_repository_overview=False,
        **kwargs
    )


def test_generates_one_undocumented_method_from_actual_source(
    tmp_path,
    monkeypatch
):
    write_file(
        tmp_path,
        "src/A.java",
        "package sample;\n"
        "class A {\n"
        "    int value(int input) {\n"
        "        return input + 1;\n"
        "    }\n"
        "}\n"
    )
    write_file(tmp_path, "API.md", "## A\n\nExisting class description.\n")
    prompts = mock_model(monkeypatch)

    result = generate(tmp_path)

    assert result["generation_status"] == "complete", result["errors"]
    assert len(result["generated_methods"]) == 1
    assert result["generated_methods"][0]["signature"] == "value(int)"
    assert "return input + 1;" in prompts[0]
    assert "sample.A" in prompts[0]
    assert "Source line range: 3–5" in prompts[0]
    assert result["generated_markdown"].startswith("# Repository Documentation")


def test_generates_multiple_methods(tmp_path, monkeypatch):
    write_file(
        tmp_path,
        "A.java",
        "class A {\n"
        "    int first() { return 1; }\n"
        "    int second() { return 2; }\n"
        "}\n"
    )
    write_file(tmp_path, "API.md", "## A\n")
    mock_model(monkeypatch)

    result = generate(tmp_path)

    assert [item["method"] for item in result["generated_methods"]] == [
        "first",
        "second"
    ]


@pytest.mark.parametrize("include_overview", [False, True])
def test_generation_without_retrieval_does_not_index(tmp_path, monkeypatch, include_overview):
    monkeypatch.setattr(
        generator,
        "index_repository_documentation",
        lambda _path: pytest.fail("No vector context is needed"),
    )
    result = generator.generate_full_documentation(
        str(tmp_path),
        target_documentation_file="API.md",
        include_repository_overview=include_overview,
    )
    assert result["retrieval"]["indexing"] is None
    assert result["retrieval"]["query_count"] == 0


def test_empty_generation_does_not_require_provider_budget_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_MAX_COMPLETION_TOKENS", "invalid")
    result = generate(tmp_path)
    assert result["generation_status"] == "complete"
    assert result["generation_plan"]["estimated_primary_requests"]["maximum"] == 0


def test_multiple_method_retrievals_initialize_index_once(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { int first() { return 1; } int second() { return 2; } }")
    write_file(tmp_path, "API.md", "## A\n\nExisting class description.\n")
    mock_model(monkeypatch)
    calls = []
    monkeypatch.setattr(generator, "index_repository_documentation", lambda _path: calls.append(1) or {})
    result = generate(tmp_path)
    assert len(result["generated_methods"]) == 2
    assert result["retrieval"]["query_count"] == 1
    assert calls == [1]


def test_generates_missing_class_and_method_for_multiple_classes(
    tmp_path,
    monkeypatch
):
    write_file(
        tmp_path,
        "Services.java",
        "class Alpha { int alpha() { return 1; } }\n"
        "class Beta { int beta() { return 2; } }\n"
    )
    write_file(tmp_path, "README.md", "")
    mock_model(monkeypatch)

    result = generate(tmp_path)

    assert {item["class"] for item in result["generated_classes"]} == {
        "Alpha",
        "Beta"
    }
    assert {item["class"] for item in result["generated_methods"]} == {
        "Alpha",
        "Beta"
    }
    assert "#### class Alpha — `Services.java`" in result["generated_markdown"]
    assert "#### class Beta — `Services.java`" in result["generated_markdown"]


def test_class_context_uses_supported_methods_not_fields_or_constructors(
    tmp_path,
    monkeypatch
):
    write_file(
        tmp_path,
        "A.java",
        "class A {\n"
        "    private String secret;\n"
        "    A(String secret) { this.secret = secret; }\n"
        "    String value() { return secret; }\n"
        "}\n"
    )
    write_file(tmp_path, "README.md", "")
    prompts = mock_model(monkeypatch)

    generate(tmp_path)

    class_prompt = next(prompt for prompt in prompts if "BATCH_INPUT_JSON:\n" in prompt)
    class_source = json.loads(class_prompt.split("BATCH_INPUT_JSON:\n", 1)[1])["class_source"]
    assert "private String secret" not in class_source
    assert "A(String secret)" not in class_source
    assert "String value()" in class_source


def test_overloaded_methods_keep_distinct_signatures(tmp_path, monkeypatch):
    write_file(
        tmp_path,
        "A.java",
        "class A {\n"
        "    int find(int id) { return id; }\n"
        "    int find(String name) { return name.length(); }\n"
        "}\n"
    )
    write_file(tmp_path, "API.md", "## A\n")
    mock_model(monkeypatch)

    result = generate(tmp_path)

    assert {item["signature"] for item in result["generated_methods"]} == {
        "find(int)",
        "find(String)"
    }
    assert result["generated_markdown"].count("##### Method: `find(") == 2


def test_structured_batches_keep_interfaces_overloads_and_constructors(tmp_path, monkeypatch):
    write_file(
        tmp_path, "Types.java",
        "interface Runner {\n"
        "  int run(int input);\n"
        "  int run(String text);\n"
        "}\n"
        "class Task {\n"
        "  int count;\n"
        "  Task(int count) { this.count = count; }\n"
        "  int work(int input) { return input + count; }\n"
        "}\n"
    )
    write_file(tmp_path, "API.md", "")
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
        symbols = []
        for item in batch["symbols"]:
            parameters = "\n".join(f"- {p['name']}: The supplied value." for p in item["parameters"])
            documentation = (
                "A source-backed type." if item["kind"] == "class" else
                "**Purpose and behavior**\nDescribes the declaration.\n\n"
                f"**Parameters**\n{parameters or '- None.'}\n\n"
                "**Returns**\n- The declared result.\n\n"
                "**Behavior**\nUses the provided source."
            )
            symbols.append({"id": item["id"], "documentation": documentation})
        return json.dumps({"symbols": symbols})

    monkeypatch.setattr(generator, "generate_response", model)
    result = generate(tmp_path)
    assert result["generation_status"] == "complete", result["errors"]
    assert len(prompts) == 2
    assert result["retrieval"]["query_count"] == 2
    assert {(item["class"], item["signature"]) for item in result["generated_methods"]} == {
        ("Runner", "run(int)"), ("Runner", "run(String)"), ("Task", "work(int)")
    }
    assert [item["signature"] for item in result["generated_constructors"]] == ["Task(int)"]
    assert any(item["class"] == "Runner" and item["kind"] == "interface" for item in result["generated_classes"])
    batches = [json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1]) for prompt in prompts]
    ids = [symbol["id"] for batch in batches for symbol in batch["symbols"]]
    assert len(ids) == len(set(ids)) == 6
    assert all(batch["source_file"] == "Types.java" for batch in batches)
    task_batch = next(batch for batch in batches if batch["class"] == "Task")
    task_method = next(item for item in task_batch["symbols"] if item["signature"] == "work(int)")
    assert task_method["source"] == "Included verbatim in class_source."
    assert task_batch["class_source"].count("return input + count") == 1
    assert "| input | int | The supplied value. |" in result["generated_markdown"]
    assert "**Returns**" in result["generated_markdown"]


@pytest.mark.parametrize("bad_response", [
    "not-json",
    '{"symbols":[{"id":"invented","documentation":"Invented."}]}',
    '{"symbols":"not-a-list"}',
    '{"symbols":[],"symbols":[]}',
])
def test_invalid_batch_response_is_retried_and_fails_safely(tmp_path, monkeypatch, bad_response):
    write_file(tmp_path, "A.java", "class A { int one() { return 1; } int two() { return 2; } }")
    write_file(tmp_path, "API.md", "## A\nExisting description.\n")
    calls = []
    monkeypatch.setattr(generator, "generate_response", lambda prompt: calls.append(prompt) or bad_response)
    result = generate(tmp_path)
    assert len(calls) == 2
    assert result["generation_status"] == "failed"
    assert result["generated_markdown"] is None
    assert len([error for error in result["errors"] if error["stage"] == "method_generation"]) == 2


def test_batch_retries_only_missing_symbol(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { int one() { return 1; } int two() { return 2; } }")
    write_file(tmp_path, "API.md", "## A\nExisting description.\n")
    batches = []

    def model(prompt):
        batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
        batches.append(batch)
        items = batch["symbols"][:1] if len(batches) == 1 else batch["symbols"]
        return json.dumps({"symbols": [
            {"id": item["id"], "documentation": valid_method_markdown()} for item in items
        ]})

    monkeypatch.setattr(generator, "generate_response", model)
    result = generate(tmp_path)
    assert result["generation_status"] == "complete", result["errors"]
    assert [len(batch["symbols"]) for batch in batches] == [2, 1]
    assert batches[1]["symbols"][0]["id"] == batches[0]["symbols"][1]["id"]
    assert {item["signature"] for item in result["generated_methods"]} == {"one()", "two()"}


@pytest.mark.parametrize("category", ["incomplete_response", "request_too_large"])
def test_batch_splits_recoverable_provider_failures(tmp_path, monkeypatch, category):
    write_file(tmp_path, "A.java", "class A { int one() { return 1; } int two() { return 2; } }")
    write_file(tmp_path, "API.md", "## A\nExisting description.\n")
    batches = []

    def model(prompt):
        batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
        batches.append(batch)
        if len(batch["symbols"]) > 1:
            raise generator.GroqClientError(category, "Batch must be reduced.")
        return json.dumps({"symbols": [
            {"id": item["id"], "documentation": valid_method_markdown()}
            for item in batch["symbols"]
        ]})

    monkeypatch.setattr(generator, "generate_response", model)
    result = generate(tmp_path)
    assert result["generation_status"] == "complete", result["errors"]
    assert [len(batch["symbols"]) for batch in batches] == [2, 1, 1]
    assert {item["signature"] for item in result["generated_methods"]} == {"one()", "two()"}


def test_batch_rejects_duplicate_response_identifiers(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { int one() { return 1; } int two() { return 2; } }")
    write_file(tmp_path, "API.md", "## A\nExisting description.\n")

    def model(prompt):
        batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
        entry = {"id": batch["symbols"][0]["id"], "documentation": valid_method_markdown()}
        return json.dumps({"symbols": [entry, entry]})

    monkeypatch.setattr(generator, "generate_response", model)
    result = generate(tmp_path)
    assert result["generation_status"] == "failed"
    assert result["generated_methods"] == []
    assert all("duplicate batch identifiers" in error["message"] for error in result["errors"])


def test_batch_size_bounds_include_retrieved_context(tmp_path, monkeypatch):
    padding = "x" * 4300
    methods = "\n".join(
        f"int method{i}() {{ /* {padding} */ return {i}; }}" for i in range(3)
    )
    write_file(tmp_path, "A.java", f"class A {{\n{methods}\n}}")
    write_file(tmp_path, "API.md", "## A\nExisting description.\n")
    prompts = mock_model(monkeypatch)
    result = generate(tmp_path)
    assert result["generation_status"] == "complete", result["errors"]
    assert len(result["generated_methods"]) == 3
    batch_prompts = [prompt for prompt in prompts if "BATCH_INPUT_JSON:\n" in prompt]
    assert batch_prompts
    assert all(len(prompt.encode("utf-8")) <= generator.MAX_BATCH_INPUT_BYTES for prompt in batch_prompts)


def test_batch_retrieval_is_scoped_and_fresh_per_request(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { int one() { return 1; } int two() { return 2; } }")
    write_file(tmp_path, "API.md", "## A\nExisting description.\n")
    queries = []
    current_context = ["First context."]

    def retrieve(repository_path, query, top_k):
        queries.append((repository_path, query, top_k))
        return {
            "available": True, "documents": [current_context[0]],
            "metadatas": [{"documentation_file": "API.md", "section_heading": "A"}]
        }

    monkeypatch.setattr(generator, "retrieve_repository_context", retrieve)
    prompts = mock_model(monkeypatch)
    first = generate(tmp_path)
    current_context[0] = "Fresh context."
    second = generate(tmp_path)
    assert first["generation_status"] == second["generation_status"] == "complete"
    assert len(queries) == 2
    assert all(path == str(tmp_path.resolve()) and "one()" in query and "two()" in query
               for path, query, _ in queries)
    assert "First context." in prompts[0]
    assert "Fresh context." in prompts[1]
    assert "First context." not in prompts[1]


def test_batch_retries_incomplete_parameter_and_return_descriptions(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { int one(int n) { return n; } int two() { return 2; } }")
    write_file(tmp_path, "API.md", "## A\nExisting description.\n")
    batches = []

    def model(prompt):
        batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
        batches.append(batch)
        symbols = []
        for item in batch["symbols"]:
            text = valid_method_markdown()
            if item["signature"] == "one(int)" and len(batches) == 1:
                text = "**Purpose and behavior**\nReturns n.\n**Parameters**\nNone.\n**Returns**\n\n**Behavior**\nReturns n."
            elif item["signature"] == "one(int)":
                text = text.replace("- value: input value.", "- n: input number.")
            symbols.append({"id": item["id"], "documentation": text})
        return json.dumps({"symbols": symbols})

    monkeypatch.setattr(generator, "generate_response", model)
    result = generate(tmp_path)
    assert result["generation_status"] == "complete", result["errors"]
    assert [len(batch["symbols"]) for batch in batches] == [2, 1]
    assert batches[1]["symbols"][0]["signature"] == "one(int)"
    assert "| n | int | input number. |" in result["generated_markdown"]


def test_already_documented_method_is_skipped(tmp_path, monkeypatch):
    write_file(
        tmp_path,
        "A.java",
        "class A { int value() { return 1; } int missing() { return 2; } }\n"
    )
    write_file(tmp_path, "API.md", "## A\nExisting class description.\n### value()\nAlready documented.\n")
    prompts = mock_model(monkeypatch)

    result = generate(tmp_path)

    assert len(result["skipped_documented_methods"]) == 1
    assert result["skipped_documented_methods"][0]["signature"] == "value()"
    assert len(result["generated_methods"]) == 1
    assert len(prompts) == 1
    assert "Method signature: missing()" in prompts[0]


def test_bounded_missing_scope_keeps_parent_and_reports_deferred_work(tmp_path, monkeypatch):
    write_file(
        tmp_path, "A.java",
        "class A { A() {} int one() { return 1; } }\n"
        "class B { B() {} int two() { return 2; } }\n"
    )
    write_file(tmp_path, "API.md", "# API\n\n## Overview\n\nHandwritten overview.\n")
    prompts = mock_model(monkeypatch)
    result = generator.generate_full_documentation(
        str(tmp_path), target_documentation_file="API.md",
        include_repository_overview=True, max_methods=1
    )
    assert result["generation_status"] == "partial", result["errors"]
    assert len(prompts) == 1
    assert [item["class"] for item in result["generated_classes"]] == ["A"]
    assert [item["signature"] for item in result["generated_methods"]] == ["one()"]
    assert result["generated_constructors"] == []
    assert result["generation_plan"]["selected"] == {"classes": 1, "methods": 1, "constructors": 0, "source_files": 1}
    assert result["generation_plan"]["deferred"] == {"classes": 1, "methods": 1, "constructors": 2, "source_files": 0}
    assert result["generation_plan"]["overview"] == "reused"
    assert result["generation_plan"]["estimated_primary_requests"] == {"minimum": 1, "maximum": 2}
    assert result["generation_plan"]["estimated_input_tokens_conservative"] > 0
    assert '"class":"B"' not in prompts[0]


def test_empty_overview_is_filled_in_merged_preview_and_approval(tmp_path, monkeypatch, client):
    write_file(tmp_path, "A.java", "class A { int one() { return 1; } }")
    target = write_file(tmp_path, "API.md", "# API\n\n## Overview\n\n<!-- note -->\n\n## A\nExisting class.\n")
    original = target.read_text(encoding="utf-8")
    mock_model(monkeypatch)
    response = client.post("/documentation/generate/full", json={
        "repository_path": str(tmp_path), "target_documentation_file": "API.md",
        "include_repository_overview": True
    })
    assert response.status_code == 200
    result = response.json()
    assert result["generation_plan"]["overview"] == "generate"
    assert "The repository provides the analyzed Java services." in result["generated_markdown"]
    assert "<!-- note -->" in result["generated_markdown"]
    assert target.read_text(encoding="utf-8") == original
    approved = client.post(
        f"/documentation/generation/{result['generation_id']}/approve", json={"decision": "approve"}
    )
    assert approved.status_code == 200
    assert target.read_text(encoding="utf-8") == result["generated_markdown"]


def test_batch_splits_to_respect_configured_completion_budget(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { int one() { return 1; } int two() { return 2; } }")
    write_file(tmp_path, "API.md", "## A\nExisting description.\n")
    monkeypatch.setenv("GROQ_MAX_COMPLETION_TOKENS", "512")
    prompts = mock_model(monkeypatch)
    result = generate(tmp_path)
    assert result["generation_status"] == "complete", result["errors"]
    batches = [json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1]) for prompt in prompts]
    assert [len(batch["symbols"]) for batch in batches] == [1, 1]
    assert result["generation_plan"]["estimated_completion_tokens_maximum"] == 1024


def test_empty_documentation_file_is_used_as_preview_target(
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "README.md", "")
    mock_model(monkeypatch)

    result = generate(tmp_path)

    assert result["documentation_target"] == "README.md"
    assert result["generated_markdown"]


def test_missing_documentation_file_uses_default_target(
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    mock_model(monkeypatch)

    result = generate(tmp_path)

    assert result["documentation_target"] == "docs/API.md"


def test_generation_works_without_git(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "API.md", "## A\n")
    mock_model(monkeypatch)

    result = generate(tmp_path)

    assert result["generation_status"] == "complete"
    assert result["generated_methods"][0]["method"] == "run"


def test_java_analysis_errors_do_not_report_successful_empty_preview(
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "Broken.java", "class Broken { void run( { }\n")
    mock_model(monkeypatch)

    result = generate(tmp_path)

    assert result["generation_status"] == "failed"
    assert result["generated_markdown"] is None
    assert any(error["stage"] == "java_analysis" for error in result["errors"])


def test_method_prompt_includes_parameter_and_return_evidence(
    tmp_path,
    monkeypatch
):
    write_file(
        tmp_path,
        "A.java",
        "class A {\n"
        "    String greet(String name) {\n"
        "        return \"Hello \" + name;\n"
        "    }\n"
        "}\n"
    )
    write_file(tmp_path, "API.md", "## A\n")
    prompts = mock_model(monkeypatch)

    result = generate(tmp_path)

    prompt = next(item for item in prompts if "BATCH_INPUT_JSON:\n" in item)
    batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
    method = next(item for item in batch["symbols"] if item["kind"] == "method")
    assert method["signature"] == "greet(String)"
    assert any(item["name"] == "name" and item["type"] == "String" for item in method["parameters"])
    assert method["return_type"] == "String"
    assert 'return "Hello " + name' in method["source"] + batch["class_source"]
    assert result["generated_methods"][0]["signature"] == "greet(String)"


def test_exception_handling_is_described_only_from_source(tmp_path, monkeypatch):
    write_file(
        tmp_path,
        "A.java",
        "class A {\n"
        "    int value() {\n"
        "        try { return Integer.parseInt(\"1\"); }\n"
        "        catch (NumberFormatException error) { return 0; }\n"
        "    }\n"
        "}\n"
    )
    write_file(tmp_path, "API.md", "## A\n")
    prompts = mock_model(monkeypatch)

    generate(tmp_path)

    prompt = next(item for item in prompts if "BATCH_INPUT_JSON:\n" in item)
    assert "NumberFormatException" in prompt
    assert "Mention exceptions only when" in prompt


def test_large_method_context_is_bounded_and_flagged(tmp_path, monkeypatch):
    write_file(
        tmp_path,
        "A.java",
        "class A {\n"
        "    void run() {\n"
        "        /* " + ("x" * 15000) + " */\n"
        "    }\n"
        "}\n"
    )
    write_file(tmp_path, "API.md", "## A\n")
    prompts = mock_model(monkeypatch)

    result = generate(tmp_path)

    method_prompt = next(
        item for item in prompts if "Method signature:" in item
    )
    assert len(method_prompt) < 15000
    assert "INCOMPLETE" in method_prompt
    assert result["generated_methods"][0]["source_context_complete"] is False
    assert result["generation_status"] == "partial", result["errors"]


def test_ollama_unavailable_returns_failed_not_successful_empty_document(
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "API.md", "## A\n")

    def unavailable(_prompt):
        raise ConnectionError("Ollama is unavailable")

    monkeypatch.setattr(generator, "generate_response", unavailable)

    result = generate(tmp_path)

    assert result["generation_status"] == "failed"
    assert result["generated_markdown"] is None
    assert any(
        "ConnectionError" in item["message"]
        for item in result["errors"]
    )


def test_empty_ollama_response_is_a_generation_failure(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "API.md", "## A\n")
    mock_model(monkeypatch, response=" \n ")

    result = generate(tmp_path)

    assert result["generation_status"] == "failed"
    assert result["generated_markdown"] is None
    assert "empty documentation response" in result["errors"][0]["message"]


def test_invalid_method_markdown_is_rejected(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "API.md", "## A\nExisting class description.\n")
    mock_model(monkeypatch, response="The method does something useful.")

    result = generate(tmp_path)

    assert result["generation_status"] == "failed"
    assert result["generated_markdown"] is None
    assert "invalid method Markdown" in result["errors"][0]["message"]


def test_repository_document_retrieval_failure_is_reported_but_generation_continues(
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "API.md", "## A\n")
    mock_model(monkeypatch)

    def retrieval_failure(*_args, **_kwargs):
        raise OSError("documentation retrieval unavailable")

    monkeypatch.setattr(
        generator,
        "_extract_class_documentation",
        retrieval_failure
    )

    result = generate(tmp_path)

    assert result["generation_status"] == "partial", result["errors"]
    assert result["generated_methods"]
    assert any(
        item["stage"] == "documentation_retrieval"
        for item in result["errors"]
    )


def test_retrieval_is_scoped_to_selected_repository(tmp_path, monkeypatch):
    repository = tmp_path / "repo"
    unrelated = tmp_path / "other"
    write_file(repository, "A.java", "class A { void run() {} }\n")
    write_file(repository, "API.md", "## A\nRepository-specific context.\n")
    write_file(unrelated, "API.md", "## A\nUNRELATED REPOSITORY SECRET.\n")
    prompts = mock_model(monkeypatch)

    result = generate(repository)

    assert result["retrieval"]["repository_scoped"] is True
    assert "Repository-specific context." in "\n".join(prompts)
    assert "UNRELATED REPOSITORY SECRET" not in "\n".join(prompts)
    assert result["retrieval"]["vector_store_used"] is False
    assert result["retrieval"]["fallback_used"] is True


def test_partial_generation_failure_preserves_successful_method(
    tmp_path,
    monkeypatch
):
    write_file(
        tmp_path,
        "A.java",
        "class A {\n"
        "    int first() { return 1; }\n"
        "    int second() { return 2; }\n"
        "}\n"
    )
    write_file(tmp_path, "API.md", "## A\n")

    def partially_fail(prompt):
        batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
        return json.dumps({"symbols": [
            {"id": item["id"], "documentation": valid_method_markdown()}
            for item in batch["symbols"] if item["signature"] == "first()"
        ]})

    monkeypatch.setattr(generator, "generate_response", partially_fail)

    result = generate(tmp_path)

    assert result["generation_status"] == "partial"
    assert [item["method"] for item in result["generated_methods"]] == [
        "first"
    ]
    assert any(
        "incomplete batch" in item["message"]
        for item in result["errors"]
    )


def test_preview_generation_does_not_modify_markdown(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    readme = write_file(tmp_path, "README.md", "")
    original = readme.read_bytes()
    mock_model(monkeypatch)

    generate(tmp_path)

    assert readme.read_bytes() == original
    assert not (tmp_path / "docs" / "API.md").exists()


def test_existing_endpoint_routes_remain_registered():
    routes = {
        (method, route.path)
        for route in app_module.app.routes
        for method in getattr(route, "methods", set())
    }
    assert ("POST", "/documentation/generate/full") in routes
    assert ("POST", "/analyze") in routes
    assert ("POST", "/analyze/full") in routes
    assert ("POST", "/suggest") in routes
    assert ("POST", "/decision") in routes
    assert ("GET", "/history") in routes


def test_full_generation_endpoint_response_structure(
    client,
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "API.md", "## A\n")
    monkeypatch.setattr(
        app_module,
        "GENERATION_STORE_PATH",
        tmp_path / "generations.sqlite3"
    )
    mock_model(monkeypatch)

    response = client.post(
        "/documentation/generate/full",
        json={"repository_path": str(tmp_path.resolve())}
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert {
        "repository",
        "documentation_target",
        "generated_markdown",
        "generated_classes",
        "generated_methods",
        "skipped_documented_methods",
        "errors",
        "generation_status"
    }.issubset(payload)
    assert payload["generation_status"] == "complete"
    assert payload["approval_status"] == "pending"
    assert payload["generation_id"]


def test_full_generation_endpoint_validates_path_and_target(
    client,
    tmp_path
):
    relative = client.post(
        "/documentation/generate/full",
        json={"repository_path": "relative/repository"}
    )
    invalid_target = client.post(
        "/documentation/generate/full",
        json={
            "repository_path": str(tmp_path.resolve()),
            "target_documentation_file": "../outside.md"
        }
    )
    missing_repository = client.post(
        "/documentation/generate/full",
        json={"repository_path": str((tmp_path / "missing").resolve())}
    )
    assert relative.status_code == 400
    assert invalid_target.status_code == 400
    assert missing_repository.status_code == 404


def test_repository_overview_is_optional_and_generated_when_requested(
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "A.java", "class A { int value() { return 1; } }\n")
    write_file(tmp_path, "API.md", "## A\n")
    prompts = mock_model(monkeypatch)

    result = generator.generate_full_documentation(
        str(tmp_path),
        include_repository_overview=True
    )

    assert result["generation_status"] == "complete"
    assert "## Overview" in result["generated_markdown"]
    assert any("repository overview" in prompt for prompt in prompts)


def test_large_repository_uses_bounded_mocked_model_requests(
    tmp_path,
    monkeypatch
):
    for index in range(100):
        write_file(
            tmp_path,
            f"src/package{index % 10}/Service{index:03d}.java",
            f"class Service{index:03d} {{\n"
            "    int value() {\n"
            "        return 1;\n"
            "    }\n"
            "}\n"
        )
    write_file(tmp_path, "README.md", "")
    prompts = mock_model(monkeypatch)

    result = generator.generate_full_documentation(
        str(tmp_path),
        include_repository_overview=False,
        max_methods=1
    )

    assert result["generation_status"] == "partial"
    assert len(result["generated_classes"]) == 1
    assert len(result["generated_methods"]) == 1
    assert len(prompts) == 1
    assert result["generation_plan"]["deferred"]["classes"] == 99
    assert result["generation_plan"]["deferred"]["methods"] == 99
    assert all(len(prompt) < 15000 for prompt in prompts)


def test_ollama_model_unavailable_is_reported(tmp_path, monkeypatch):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "API.md", "## A\n")

    def missing_model(_prompt):
        raise RuntimeError("model qwen2.5-coder:7b not found")

    monkeypatch.setattr(generator, "generate_response", missing_model)
    result = generate(tmp_path)

    assert result["generation_status"] == "failed"
    assert any(
        "RuntimeError" in error["message"]
        for error in result["errors"]
    )


def test_model_unavailable_http_error_has_safe_classification(monkeypatch):
    class Response:
        status_code = 404

        def json(self):
            return {"error": "model 'qwen2.5-coder:7b' not found"}

    monkeypatch.setattr(
        ollama_client.requests,
        "post",
        lambda *_args, **_kwargs: Response()
    )

    with pytest.raises(ollama_client.OllamaClientError) as error:
        ollama_client.generate_response("prompt", max_retries=1)

    assert error.value.category == "model_unavailable"
    assert "qwen2.5-coder:7b" in str(error.value)


@pytest.mark.parametrize(
    "response, expected",
    [
        ("  Plain **Markdown**  ", "Plain **Markdown**"),
        ("```markdown\n## Heading\n\n- item\n```", "## Heading\n\n- item"),
        ("```md\n### Heading\ntext\n```", "### Heading\ntext"),
        (
            "```markdown\nExample:\n```java\nint value = 1;\n```\n```",
            "Example:\n```java\nint value = 1;\n```"
        ),
        (
            "Value: ₹100 — ready → done.",
            "Value: ₹100 — ready → done."
        )
    ]
)
def test_normalizes_plain_and_fenced_markdown(response, expected):
    assert ollama_client.normalize_markdown_response(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        "",
        "  \n ",
        "```markdown\n## Incomplete",
        "```text\nNot an allowed outer Markdown fence\n```",
        "Text\n```java\nint x = 1;"
    ]
)
def test_rejects_empty_or_malformed_markdown_fences(response):
    with pytest.raises(ValueError):
        ollama_client.normalize_markdown_response(response)


def test_generate_response_uses_configurable_timeout_and_model(
    monkeypatch
):
    captured = {}

    class Response:
        status_code = 200

        def json(self):
            return {"response": "ok"}

    def post(url, json, timeout):
        captured.update(url=url, payload=json, timeout=timeout)
        return Response()

    monkeypatch.setattr(ollama_client.requests, "post", post)

    assert ollama_client.generate_response(
        "prompt",
        timeout=17,
        max_retries=0
    ) == "ok"
    assert captured["timeout"] == 17
    assert captured["payload"]["model"] == "qwen2.5-coder:7b"


@pytest.mark.parametrize(
    "failure",
    [requests.ConnectionError("refused"), requests.Timeout("timed out")]
)
def test_transient_connection_and_timeout_failures_retry(
    monkeypatch,
    failure
):
    calls = []

    class Response:
        status_code = 200

        def json(self):
            return {"response": "recovered"}

    def post(*_args, **_kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise failure
        return Response()

    monkeypatch.setattr(ollama_client.requests, "post", post)
    monkeypatch.setattr(ollama_client.time, "sleep", lambda _delay: None)

    assert ollama_client.generate_response(
        "prompt",
        timeout=1,
        max_retries=1
    ) == "recovered"
    assert len(calls) == 2


def test_http_server_error_retries_but_client_error_does_not(
    monkeypatch
):
    calls = []

    class Response:
        def __init__(self, status_code):
            self.status_code = status_code

        def json(self):
            return {"response": "ok"}

    def server_then_success(*_args, **_kwargs):
        calls.append(True)
        return Response(503 if len(calls) == 1 else 200)

    monkeypatch.setattr(
        ollama_client.requests,
        "post",
        server_then_success
    )
    monkeypatch.setattr(ollama_client.time, "sleep", lambda _delay: None)
    assert ollama_client.generate_response(
        "prompt",
        max_retries=1
    ) == "ok"
    assert len(calls) == 2

    calls.clear()
    monkeypatch.setattr(
        ollama_client.requests,
        "post",
        lambda *_args, **_kwargs: Response(400)
    )
    with pytest.raises(ollama_client.OllamaClientError) as error:
        ollama_client.generate_response("bad prompt", max_retries=1)
    assert error.value.category == "http"
    assert error.value.status_code == 400


def test_retry_exhaustion_and_http_errors_are_classified(monkeypatch):
    calls = []

    def unavailable(*_args, **_kwargs):
        calls.append(True)
        raise requests.ConnectionError("HTTPConnectionPool details")

    monkeypatch.setattr(ollama_client.requests, "post", unavailable)
    monkeypatch.setattr(ollama_client.time, "sleep", lambda _delay: None)

    with pytest.raises(ollama_client.OllamaClientError) as error:
        ollama_client.generate_response(
            "prompt",
            max_retries=1
        )

    assert error.value.category == "connection"
    assert str(error.value) == "Could not connect to the local Ollama server."
    assert len(calls) == 2


def test_timeout_exhaustion_is_classified_and_bounded(monkeypatch):
    calls = []

    def timed_out(*_args, **_kwargs):
        calls.append(True)
        raise requests.Timeout("timeout details")

    monkeypatch.setattr(ollama_client.requests, "post", timed_out)
    monkeypatch.setattr(ollama_client.time, "sleep", lambda _delay: None)

    with pytest.raises(ollama_client.OllamaClientError) as error:
        ollama_client.generate_response(
            "prompt",
            timeout=3,
            max_retries=1
        )

    assert error.value.category == "timeout"
    assert str(error.value) == "Ollama request timed out."
    assert len(calls) == 2


def test_malformed_ollama_json_is_not_retried(monkeypatch):
    calls = []

    class Response:
        status_code = 200

        def json(self):
            raise ValueError("invalid JSON")

    def post(*_args, **_kwargs):
        calls.append(True)
        return Response()

    monkeypatch.setattr(ollama_client.requests, "post", post)
    with pytest.raises(ollama_client.OllamaClientError) as error:
        ollama_client.generate_response("prompt", max_retries=1)
    assert error.value.category == "malformed_response"
    assert len(calls) == 1


def test_defaults_use_five_minute_timeout_and_at_most_one_retry(
    monkeypatch
):
    captured = []

    class Response:
        status_code = 200

        def json(self):
            return {"response": "ok"}

    def post(url, json, timeout):
        captured.append(timeout)
        if len(captured) == 1:
            raise requests.Timeout("first request timed out")
        return Response()

    monkeypatch.setattr(ollama_client.requests, "post", post)
    monkeypatch.setattr(ollama_client.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(
        ollama_client,
        "DEFAULT_REQUEST_TIMEOUT",
        300
    )
    monkeypatch.setattr(ollama_client, "DEFAULT_MAX_RETRIES", 1)

    assert ollama_client.generate_response("prompt") == "ok"
    assert captured == [300, 300]


def test_more_than_one_retry_is_rejected(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ollama_client.requests,
        "post",
        lambda *_args, **_kwargs: calls.append(True)
    )
    with pytest.raises(ValueError, match="between 0 and 1"):
        ollama_client.generate_response("prompt", max_retries=2)
    assert calls == []


def test_generation_accepts_fenced_class_and_method_markdown(
    tmp_path,
    monkeypatch
):
    write_file(
        tmp_path,
        "A.java",
        "class A { int value() { return 1; } }\n"
    )
    write_file(tmp_path, "API.md", "")

    def fenced(prompt):
        if "repository overview" in prompt:
            return "Overview"
        if "Java class" in prompt:
            return "```markdown\nA class based on its implementation.\n```"
        return (
            "```md\n"
            + valid_method_markdown()
            + "\n```"
        )

    mock_model(monkeypatch, response=fenced)
    result = generate(tmp_path)

    assert result["generation_status"] == "complete"
    assert len(result["generated_classes"]) == 1
    assert len(result["generated_methods"]) == 1
    assert "```markdown" not in result["generated_markdown"]


def test_class_failure_is_separate_from_successful_method_generation(
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "README.md", "")

    def class_failure(prompt):
        if "Java class" in prompt:
            return "```markdown\nClass response without a closing fence"
        return valid_method_markdown()

    mock_model(monkeypatch, response=class_failure)
    result = generate(tmp_path)

    assert result["generation_status"] == "partial"
    assert result["generated_classes"] == []
    assert len(result["generated_methods"]) == 1
    assert any(
        error["stage"] == "class_generation"
        for error in result["errors"]
    )


def test_invalid_markdown_format_is_not_retried_by_generation(
    monkeypatch
):
    calls = []

    def invalid_response(_prompt):
        calls.append(True)
        return "```markdown\nincomplete"

    monkeypatch.setattr(generator, "generate_response", invalid_response)

    markdown, error = generator._call_model(
        "prompt",
        "class_generation"
    )

    assert markdown is None
    assert "malformed or incomplete" in error
    assert len(calls) == 1


def test_unicode_survives_python_json_and_fastapi_transport(
    client,
    tmp_path,
    monkeypatch
):
    unicode_text = "₹100 — ready → complete"
    write_file(tmp_path, "A.java", "class A { void run() {} }\n")
    write_file(tmp_path, "API.md", "## A\n")
    mock_model(
        monkeypatch,
        response=(
            "**Purpose and behavior**\n" + unicode_text
            + "\n\n**Parameters**\n- None\n\n**Returns**\n- void\n\n"
            "**Behavior**\n- No additional behavior."
        )
    )

    response = client.post(
        "/documentation/generate/full",
        json={
            "repository_path": str(tmp_path.resolve()),
            "include_repository_overview": False
        }
    )

    assert response.status_code == 200
    assert unicode_text in response.content.decode("utf-8")
    assert unicode_text in response.json()["generated_markdown"]
    assert "â" not in response.content.decode("utf-8")


def test_deterministic_markdown_groups_files_classes_and_explicit_constructors(
    tmp_path,
    monkeypatch
):
    write_file(
        tmp_path,
        "src/z/Shared.java",
        "package z;\n"
        "class Shared {\n"
        "    private int id;\n"
        "    /** Creates the default instance. */\n"
        "    Shared() {}\n"
        "    Shared(int id) { this.id = id; }\n"
        "    int find(int value) { return value; }\n"
        "    int find(String value) { return value.length(); }\n"
        "    void ping() {}\n"
        "    void process(java.util.List<String>[] entries, String... names) {}\n"
        "    class Inner {\n"
        "        Inner(String value) {}\n"
        "        String get() { return \"value\"; }\n"
        "    }\n"
        "}\n"
        "class Second { int value() { return 1; } }\n"
    )
    write_file(
        tmp_path,
        "src/a/Shared.java",
        "package a;\n"
        "class Shared {\n"
        "    Shared(String value) {}\n"
        "    String value() { return \"value\"; }\n"
        "}\n"
    )
    write_file(
        tmp_path,
        "src/r/Item.java",
        "package r;\n"
        "/** Represents a named item. */\n"
        "record Item(String name) {\n"
        "    Item {\n"
        "        if (name == null) throw new IllegalArgumentException();\n"
        "    }\n"
        "    String label() { return name; }\n"
        "}\n"
    )
    write_file(
        tmp_path,
        "README.md",
        "# Project Notes\n\n"
        "## Maintainer notes\n\nKeep this manual section.\n"
    )
    mock_model(monkeypatch)

    first = generate(tmp_path)
    second = generate(tmp_path)
    markdown = first["generated_markdown"]

    assert first["generation_status"] == "complete", first["errors"]
    assert second["generated_markdown"] == markdown
    assert [
        markdown.index(f"### Source file: `{path}`")
        for path in ("src/a/Shared.java", "src/r/Item.java", "src/z/Shared.java")
    ] == sorted(
        markdown.index(f"### Source file: `{path}`")
        for path in ("src/a/Shared.java", "src/r/Item.java", "src/z/Shared.java")
    )
    assert "#### class a.Shared — `src/a/Shared.java`" in markdown
    assert "#### class z.Shared — `src/z/Shared.java`" in markdown
    assert "#### class z.Outer.Inner" not in markdown
    assert "#### class z.Shared.Inner — `src/z/Shared.java`" in markdown
    assert "#### class z.Second — `src/z/Shared.java`" in markdown
    declaration_order = [
        markdown.index("#### class z.Shared — `src/z/Shared.java`"),
        markdown.index("#### class z.Shared.Inner — `src/z/Shared.java`"),
        markdown.index("#### class z.Second — `src/z/Shared.java`")
    ]
    assert declaration_order == sorted(declaration_order)
    assert "#### record r.Item — `src/r/Item.java`" in markdown
    assert {item["signature"] for item in first["generated_constructors"]} >= {
        "Shared()",
        "Shared(int)",
        "Shared(String)",
        "Inner(String)",
        "Item(String)"
    }
    assert "Table of Contents" in markdown
    assert "Keep this manual section." not in markdown
    assert not re.search(r"\b[A-Za-z]:[\\/]", markdown)

    default_constructor = markdown.split(
        "##### Constructor: `Shared()`",
        1
    )[1].split("\n##### ", 1)[0]
    parameterless_method = markdown.split(
        "##### Method: `ping()`",
        1
    )[1].split("\n##### ", 1)[0]
    parameterized_constructor = markdown.split(
        "##### Constructor: `Shared(int)`",
        1
    )[1].split("\n##### ", 1)[0]
    assert "Creates the default instance." in default_constructor
    assert "**Returns**" not in default_constructor
    assert "| Name | Type |" not in default_constructor
    assert "**Returns**" not in parameterless_method
    assert "| Name | Type |" not in parameterless_method
    assert "**Returns**" not in parameterized_constructor
    assert "| id | int |" in parameterized_constructor
    process_method = markdown.split(
        "##### Method: `process(",
        1
    )[1].split("\n##### ", 1)[0]
    assert "| entries | java.util.List<String>[] |" in process_method
    assert "| names | String... |" in process_method


def test_source_types_and_default_package_have_deterministic_sections(
    tmp_path
):
    source = write_file(
        tmp_path,
        "Types.java",
        "/** Runs a task. */\n"
        "interface Worker { void run(); }\n"
        "/** Lists modes. */\n"
        "enum Mode { READY; }\n"
        "/** Stores a name. */\n"
        "record Snapshot(String name) {}\n"
        "/** Marks a declaration. */\n"
        "@interface Marker {}\n"
        "/** Provides a value. */\n"
        "class Commented { int value() { return 1; } }\n"
    )
    parsed_classes = generator._class_nodes(source.read_bytes())
    generated_classes = []
    coverage_classes = []
    for class_name, node in parsed_classes.items():
        identity = {
            "source_file": "Types.java",
            "qualified_class": class_name,
            "kind": "class",
            "name": class_name,
            "parameter_types": []
        }
        generated_classes.append({
            "source_file": "Types.java",
            "package": None,
            "class": class_name,
            "kind": node["kind"],
            "symbol_identity": identity,
            "description": "Source-backed test description.",
            "start_line": node["start_line"],
            "end_line": node["end_line"]
        })
        coverage_classes.append({
            "source_file": "Types.java",
            "package": None,
            "class": class_name,
            "kind": node["kind"],
            "symbol_identity": identity,
            "start_line": node["start_line"],
            "coverage": "missing"
        })
    markdown = generator._render_markdown(
        None,
        generated_classes,
        [],
        [],
        coverage_classes
    )
    generator._validate_generated_markdown(
        markdown,
        generated_classes,
        [],
        []
    )

    assert "**Package:** `(default package)`" in markdown
    for heading in (
        "#### interface Worker — `Types.java`",
        "#### enum Mode — `Types.java`",
        "#### record Snapshot — `Types.java`",
        "#### annotation Marker — `Types.java`",
        "#### class Commented — `Types.java`"
    ):
        assert heading in markdown


def test_absolute_local_paths_in_model_content_fail_preview_validation(
    tmp_path,
    monkeypatch
):
    write_file(tmp_path, "A.java", "class A { int value() { return 1; } }\n")
    write_file(tmp_path, "README.md", "")

    def model(prompt):
        if "Write factual Markdown documentation for this Java class" in prompt:
            return r"Source is located at C:\Users\Private\A.java."
        return valid_method_markdown()

    mock_model(monkeypatch, response=model)

    result = generate(tmp_path)

    assert result["generation_status"] == "failed"
    assert result["generated_markdown"] is None
    assert any(
        error["stage"] == "markdown_validation"
        and "absolute local filesystem path" in error["message"]
        for error in result["errors"]
    )


def test_synthetic_git_repository_preview_approval_rejection_and_staleness(
    tmp_path,
    client,
    monkeypatch
):
    Repo.init(str(tmp_path))
    one = write_file(
        tmp_path,
        "src/one/Book.java",
        "package one;\n"
        "class Book {\n"
        "    Book() {}\n"
        "    Book(int id) { this.id = id; }\n"
        "    private int id;\n"
        "    int find(int value) { return value; }\n"
        "    int find(String value) { return value.length(); }\n"
        "    class Chapter { Chapter(String title) {} int pages() { return 1; } }\n"
        "}\n"
    )
    write_file(
        tmp_path,
        "src/two/Book.java",
        "package two;\n"
        "class Book { String title() { return \"second\"; } }\n"
    )
    target = write_file(
        tmp_path,
        "README.md",
        "# Library API\n\n## Maintainer notes\n\nPreserve this manual section.\n"
    )
    original = target.read_bytes()
    mock_model(monkeypatch)

    preview_response = client.post(
        "/documentation/generate/full",
        json={
            "repository_path": str(tmp_path.resolve()),
            "target_documentation_file": "README.md",
            "include_repository_overview": False
        }
    )
    assert preview_response.status_code == 200, preview_response.text
    preview = preview_response.json()
    assert preview["generation_status"] == "complete", preview["errors"]
    assert len(preview["generated_constructors"]) == 3
    assert "#### class one.Book — `src/one/Book.java`" in preview["generated_markdown"]
    assert "#### class two.Book — `src/two/Book.java`" in preview["generated_markdown"]
    assert target.read_bytes() == original

    approval = client.post(
        f"/documentation/generation/{preview['generation_id']}/approve",
        json={"decision": "approve"}
    )
    assert approval.status_code == 200, approval.text
    approved_content = target.read_text(encoding="utf-8")
    assert "Preserve this manual section." in approved_content
    assert approved_content.count("### Source file: `src/one/Book.java`") == 1
    assert approved_content.count("### Source file: `src/two/Book.java`") == 1
    assert approved_content.count("##### Constructor: `Book()`") == 1

    repeated = client.post(
        "/documentation/generate/full",
        json={
            "repository_path": str(tmp_path.resolve()),
            "target_documentation_file": "README.md",
            "include_repository_overview": False
        }
    )
    assert repeated.status_code == 200, repeated.text
    assert repeated.json()["generated_classes"] == []
    assert repeated.json()["generated_methods"] == []
    assert repeated.json()["generated_constructors"] == []
    assert target.read_text(encoding="utf-8") == approved_content

    one.write_text(
        one.read_text(encoding="utf-8").replace(
            "    class Chapter",
            "    String author() { return \"writer\"; }\n"
            "    class Chapter"
        ),
        encoding="utf-8"
    )
    rejection_preview = client.post(
        "/documentation/generate/full",
        json={
            "repository_path": str(tmp_path.resolve()),
            "target_documentation_file": "README.md",
            "include_repository_overview": False
        }
    ).json()
    before_rejection = target.read_bytes()
    rejection = client.post(
        f"/documentation/generation/{rejection_preview['generation_id']}/reject",
        json={"decision": "reject"}
    )
    assert rejection.status_code == 200
    assert target.read_bytes() == before_rejection

    one.write_text(
        one.read_text(encoding="utf-8").replace(
            "    String author()",
            "    boolean isAvailable() { return true; }\n"
            "    String author()"
        ),
        encoding="utf-8"
    )
    stale_preview = client.post(
        "/documentation/generate/full",
        json={
            "repository_path": str(tmp_path.resolve()),
            "target_documentation_file": "README.md",
            "include_repository_overview": False
        }
    ).json()
    one.write_text(
        one.read_text(encoding="utf-8") + "\n// changed after preview\n",
        encoding="utf-8"
    )
    before_stale_approval = target.read_bytes()
    stale = client.post(
        f"/documentation/generation/{stale_preview['generation_id']}/approve",
        json={"decision": "approve"}
    )
    assert stale.status_code == 409
    assert target.read_bytes() == before_stale_approval
