import re
import subprocess
import json

import pytest
from conftest import batch_response
from fastapi.testclient import TestClient

from app import main
from approval.generation_store import create_pending_record, get_record
from documentation_generation import full_documentation_generator as generator


SOURCE_A = """package demo;
/** Stock records. */
class Stock {
    Stock() {}
    /**
     * Creates stock.
     * @param amount the initial amount
     */
    Stock(int amount) {}
    int get() { return 1; }
    int add(int amount) { return amount + 1; }
    int add(String text) { return text.length(); }
}
/** Existing helper. */
class Existing {
    int ready() { return 1; }
}
"""

SOURCE_B = """package demo;
/** Catalog records. */
class Catalog {
    Catalog(String name) {}
    String name(String value) { return value; }
}
/** A named contract. */
interface Named {
    String label(String prefix);
}
"""

EXISTING = """# Handwritten API

## Overview

Original overview.

## Maintainer notes

Keep this manual text.

## Stock

Existing Stock description.

### get()

Existing get documentation.

## Existing

Existing helper description.

### ready()

Existing ready documentation.
"""


def write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    root = tmp_path / "synthetic"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    write(root, "src/Stock.java", SOURCE_A)
    write(root, "src/Catalog.java", SOURCE_B)
    target = write(root, "docs/API.md", EXISTING)
    monkeypatch.setattr(main, "GENERATION_STORE_PATH", tmp_path / "store.sqlite3")
    monkeypatch.setattr(generator, "index_repository_documentation", lambda _: {
        "indexed_files": [], "skipped_files": [], "deleted_files": [],
        "indexed_chunks": 0, "errors": []
    })
    monkeypatch.setattr(generator, "retrieve_repository_context", lambda *args, **kwargs: {
        "available": True, "error": None, "documents": [], "metadatas": [],
        "distances": [], "context_characters": 0
    })
    prompts = []

    def single_response(prompt):
        if "repository overview" in prompt:
            return "A source-grounded overview."
        if "Java class" in prompt:
            return "A source-grounded type description."
        return (
            "**Purpose and behavior**\nSource-backed description.\n\n"
            "**Parameters**\n- amount: amount explained.\n"
            "- `text`: text explained.\n- name - name explained.\n"
            "- value: value explained.\n- prefix: prefix explained.\n\n"
            "**Returns**\n- Result of operation.\n\n"
            "**Behavior**\nUses the supplied input."
        )

    def model(prompt):
        prompts.append(prompt)
        return batch_response(prompt, single_response)

    monkeypatch.setattr(generator, "generate_response", model)
    with TestClient(main.app) as client:
        yield root, target, client, prompts


def preview(root, client, mode="missing", target="docs/API.md"):
    response = client.post("/documentation/generate/full", json={
        "repository_path": str(root), "target_documentation_file": target,
        "generation_mode": mode, "include_repository_overview": True
    })
    assert response.status_code == 200, response.text
    return response.json()


def decide(client, result, decision):
    return client.post(
        f"/documentation/generation/{result['generation_id']}/{decision}",
        json={"decision": decision}
    )


def assert_anchors(markdown):
    toc = markdown.split("## Table of Contents", 1)[1].split("\n## ", 1)[0]
    anchors = re.findall(r'<a id="([^"]+)"></a>', markdown)
    assert len(anchors) == len(set(anchors))
    markers = re.findall(r"<!-- docguard:symbol:([0-9a-f]{16}) -->", markdown)
    assert len(markers) == len(set(markers))
    for anchor in re.findall(r"\]\(#((?:source|class)-[0-9a-f]{16})\)", toc):
        assert anchors.count(anchor) == 1
        assert re.search(rf'<a id="{anchor}"></a>\s*#{{3,4}}\s', markdown)
    return toc


def library_repository(scenario, method_count=2):
    root, target, client, _ = scenario
    (root / "src" / "Stock.java").unlink()
    (root / "src" / "Catalog.java").unlink()
    methods = "\n".join(f"    int method{i}() {{ return {i}; }}" for i in range(method_count))
    write(root, "src/LibraryManagementApp.java", f"package demo;\nclass LibraryManagementApp {{\n{methods}\n}}\n")
    return root, target, client


def test_nested_fences_do_not_create_phantom_class_mapping(scenario):
    root, target, client = library_repository(scenario, method_count=30)
    original = (
        "# API\n\n## Overview\n\nLibraryManagementApp is mentioned here.\n\n"
        "````markdown\n```\n## LibraryManagementApp\n"
        "This is an example inside a code block.\n```\n````\n"
    )
    target.write_text(original, encoding="utf-8")
    response = client.post("/documentation/generate/full", json={
        "repository_path": str(root), "target_documentation_file": "docs/API.md",
        "generation_mode": "missing", "max_methods": 1,
        "include_repository_overview": False
    })
    assert response.status_code == 200
    result = response.json()
    assert result["generation_id"], result["errors"]
    assert result["generation_status"] == "partial"
    assert any(e["stage"] == "method_limit" and "1 of 30" in e["message"] for e in result["errors"])
    assert len(result["generated_methods"]) == 1
    assert result["preview_format"] == "merged_v1"
    markdown = result["generated_markdown"]
    assert all("This is an example inside a code block." not in prompt for prompt in scenario[3])
    assert original.strip() in markdown
    assert "### Source file: `src/LibraryManagementApp.java`" in markdown
    assert "#### class demo.LibraryManagementApp" in markdown
    assert "##### Method: `method0()`" in markdown
    assert target.read_text(encoding="utf-8") == original
    assert decide(client, result, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == markdown


@pytest.mark.parametrize("mode", ["missing", "full"])
@pytest.mark.parametrize(
    "content",
    [
        "# API\n\n## Overview\n\nLibraryManagementApp is mentioned in the overview.\n",
        "# API\n\n## LibraryManagementApp\n\nManual class description.\n",
        "# API\n\n## Source Files\n\n### Source file: `src/LibraryManagementApp.java`\n\n"
        "**Package:** `demo`\n\n#### class demo.LibraryManagementApp — `src/LibraryManagementApp.java`\n\n"
        "Manual class description.\n",
        "# API\n\n## Source Files\n\n### Source file: `src/LibraryManagementApp.java`\n\n"
        "**Package:** `demo`\n\n"
        f"<!-- docguard:symbol:{generator._identity_marker({'source_file': 'src/LibraryManagementApp.java', 'qualified_class': 'demo.LibraryManagementApp', 'kind': 'class', 'name': 'LibraryManagementApp', 'parameter_types': []})} -->\n"
        "#### class demo.LibraryManagementApp — `src/LibraryManagementApp.java`\n\nManual class description.\n",
        "# API\n\n## Overview\n\nAn unrelated overview.\n"
    ],
    ids=["overview-mention", "manual-heading", "generated-heading-without-marker", "generated-heading-with-marker", "undocumented"]
)
def test_library_heading_formats_merge_and_repeat(scenario, content, mode):
    root, target, client = library_repository(scenario)
    target.write_text(content, encoding="utf-8")
    result = preview(root, client, mode=mode)
    assert result["generation_status"] == "complete", result["errors"]
    assert result["preview_format"] == "merged_v1"
    markdown = result["generated_markdown"]
    assert target.read_text(encoding="utf-8") == content
    assert markdown.count("### Source file: `src/LibraryManagementApp.java`") == 1
    assert markdown.count("##### Method: `method0()`") == 1
    assert markdown.count("##### Method: `method1()`") == 1
    if "Manual class description." in content:
        assert markdown.count("Manual class description.") == 1
    assert "demo.LibraryManagementApp" in assert_anchors(markdown)
    assert decide(client, result, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == markdown
    repeated = preview(root, client, mode=mode)
    assert repeated["generation_id"], repeated["errors"]
    assert decide(client, repeated, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == markdown


def test_coverage_uses_original_line_numbers_after_fences(scenario):
    root, target, client = library_repository(scenario)
    target.write_text(
        "# API\n\n```text\nExample content.\n```\n\n"
        "## LibraryManagementApp\n\n### method0()\nExisting method.\n",
        encoding="utf-8"
    )
    analysis = client.post("/analyze/full", json={"repository_path": str(root)}).json()
    cls = next(item for item in analysis["documentation_analysis"]["classes"]
               if item["class"] == "LibraryManagementApp")
    assert cls["coverage"] == "missing"
    assert next(item for item in cls["methods"] if item["signature"] == "method0()")["coverage"] == "documented"
    result = preview(root, client)
    assert result["generation_id"], result["errors"]
    assert "Existing method." in result["generated_markdown"]
    assert "Method: `method0()`" not in result["generated_markdown"]


def test_unclosed_fence_requires_manual_resolution(scenario):
    root, target, client = library_repository(scenario)
    original = "# API\n\n```markdown\n## LibraryManagementApp\nExample only.\n"
    target.write_text(original, encoding="utf-8")
    result = preview(root, client)
    assert result["generation_id"] is None
    assert result["generated_markdown"] is None
    assert any(e["stage"] == "merge_preview" and "unclosed fenced code block" in e["message"]
               for e in result["errors"])
    assert target.read_text(encoding="utf-8") == original


def test_method_limit_preserves_manual_class_and_stale_checks(scenario):
    root, target, client = library_repository(scenario, method_count=3)
    original = "# API\n\n## LibraryManagementApp\n\nManual class description.\n\n### method0()\nManual method.\n"
    target.write_text(original, encoding="utf-8")
    request = {
        "repository_path": str(root), "target_documentation_file": "docs/API.md",
        "generation_mode": "missing", "max_methods": 1, "include_repository_overview": False
    }
    result = client.post("/documentation/generate/full", json=request).json()
    assert result["generation_status"] == "partial", result["errors"]
    assert any(e["stage"] == "method_limit" and "1 of 2" in e["message"] for e in result["errors"])
    assert len(result["generated_methods"]) == 1
    assert result["preview_format"] == "merged_v1"
    markdown = result["generated_markdown"]
    assert "Manual class description." in markdown and "Manual method." in markdown
    assert "##### Method: `method1()`" in markdown and "##### Method: `method2()`" not in markdown
    assert decide(client, result, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == markdown
    next_result = client.post("/documentation/generate/full", json=request).json()
    assert next_result["generation_id"], next_result["errors"]
    edited = markdown + "\nManual edit after preview.\n"
    target.write_text(edited, encoding="utf-8")
    assert decide(client, next_result, "approve").status_code == 409
    assert target.read_text(encoding="utf-8") == edited


def test_library_cross_document_and_ambiguous_mappings(scenario):
    root, target, client = library_repository(scenario)
    target.write_text("# API\n", encoding="utf-8")
    other = write(root, "README.md", "# Other API\n\n## LibraryManagementApp\n\nExisting description.\n")
    result = preview(root, client)
    assert any(e["stage"] == "target_selection" and "README.md" in e["message"] for e in result["errors"])
    assert not result["generated_methods"]
    assert "Existing description." not in result["generated_markdown"]
    other.write_text("# Other API\n\n## LibraryManagementApp\n\nFirst.\n\n## LibraryManagementApp\n\nSecond.\n", encoding="utf-8")
    result = preview(root, client)
    assert any(e["stage"] == "documentation_coverage" and "LibraryManagementApp" in e["message"] for e in result["errors"])
    assert not result["generated_methods"]
    assert target.read_text(encoding="utf-8") == "# API\n"


def test_modes_preview_approval_grouping_and_repeat(scenario):
    root, target, client, prompts = scenario
    original = target.read_bytes()
    missing = preview(root, client)
    assert missing["generation_status"] == "complete", missing["errors"]
    assert missing["generation_mode"] == "missing"
    assert missing["preview_format"] == "merged_v1"
    assert "Existing Stock description." in missing["generated_markdown"]
    assert "only missing symbol sections" not in missing["generated_markdown"]
    missing_methods = {(item["class"], item["signature"]) for item in missing["generated_methods"]}
    assert ("Stock", "get()") not in missing_methods
    assert ("Stock", "add(int)") in missing_methods
    full = preview(root, client, mode="full")
    assert full["generation_status"] == "complete", full["errors"]
    assert full["generation_mode"] == "full"
    assert full["preview_format"] == "merged_v1"
    assert ("Stock", "get()") in {(item["class"], item["signature"]) for item in full["generated_methods"]}
    assert {item["class"] for item in full["generated_classes"]} == {"Stock", "Existing", "Catalog", "Named"}
    markdown = full["generated_markdown"]
    assert target.read_bytes() == original
    assert "Existing Stock description." in markdown and "Existing get documentation." in markdown
    assert "Keep this manual text." in markdown and "Original overview." in markdown
    assert "only missing symbol sections" not in markdown
    assert markdown.index("## Overview") < markdown.index("## Table of Contents") < markdown.index("## Source Files")
    assert "| text | String | text explained. |" in markdown
    assert "| name | String | name explained. |" in markdown
    assert "| amount | int | the initial amount |" in markdown
    assert any("A named contract." in prompt and '"class":"Named"' in prompt for prompt in prompts)
    assert any("label(String)" in prompt and "abstract methods" in prompt for prompt in prompts)
    for source, names in {
        "src/Stock.java": ("Stock", "Existing"),
        "src/Catalog.java": ("Catalog", "Named"),
    }.items():
        section = markdown.split(f"### Source file: `{source}`", 1)[1].split("\n### Source file:", 1)[0]
        assert all(re.search(rf"#### .*\b{name}\b", section) for name in names)
    toc = assert_anchors(markdown)
    assert all(name in toc for name in ("demo.Stock", "demo.Existing", "demo.Catalog", "demo.Named"))
    assert decide(client, full, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == markdown


def test_new_class_is_added_to_its_existing_toc_group(scenario):
    root, target, client, _ = scenario
    first = preview(root, client)
    assert decide(client, first, "approve").status_code == 200
    write(root, "src/Catalog.java", SOURCE_B + "\nclass Extra { int run() { return 1; } }\n")
    second = preview(root, client)
    assert decide(client, second, "approve").status_code == 200
    markdown = target.read_text(encoding="utf-8")
    toc = assert_anchors(markdown)
    assert toc.index("src/Catalog.java") < toc.index("demo.Extra") < toc.index("src/Stock.java")
    assert toc.count("demo.Extra") == 1
    repeated = preview(root, client)
    assert not repeated["generated_classes"]
    assert not repeated["generated_methods"]
    assert not repeated["generated_constructors"]
    assert decide(client, repeated, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == markdown


def test_other_document_requires_explicit_target(scenario):
    root, target, client, _ = scenario
    write(root, "README.md", "# Separate API\n\n## Stock\n\nStock description.\n\n### get()\nElsewhere.\n")
    target.write_text("# Empty target\n", encoding="utf-8")
    result = preview(root, client)
    assert any(e["stage"] == "target_selection" and "README.md" in e["message"] for e in result["errors"])
    assert not any(item["class"] == "Stock" for item in result["generated_methods"])
    assert decide(client, result, "approve").status_code == 200
    assert not re.search(r"#### (?:class )?(?:demo\.)?Stock\b", target.read_text(encoding="utf-8"))
    selected = preview(root, client, target="README.md")
    assert any(item["class"] == "Stock" for item in selected["generated_methods"])
    assert decide(client, selected, "approve").status_code == 200
    analyzed = client.post("/analyze/full", json={"repository_path": str(root)}).json()
    stock = next(c for c in analyzed["documentation_analysis"]["classes"] if c["class"] == "Stock")
    assert stock["coverage"] == "documented"


def test_ambiguous_class_mapping_is_not_generated(scenario):
    root, target, client, _ = scenario
    write(root, "README.md", "# API\n\n## Stock\n\nDifferent Stock description.\n")
    result = preview(root, client)
    assert any(e["stage"] == "documentation_coverage" and "Stock" in e["message"] for e in result["errors"])
    assert not any(item["class"] == "Stock" for item in result["generated_methods"])
    assert target.read_text(encoding="utf-8") == EXISTING


def test_empty_class_heading_is_not_complete(scenario):
    root, target, client, _ = scenario
    target.write_text("# API\n\n## Named\n\n### label(String)\nExisting method.\n", encoding="utf-8")
    analysis = client.post("/analyze/full", json={"repository_path": str(root)}).json()
    named = next(c for c in analysis["documentation_analysis"]["classes"] if c["class"] == "Named")
    assert named["coverage"] == "missing"
    assert named["methods"][0]["coverage"] == "documented"
    result = preview(root, client)
    assert any(item["class"] == "Named" for item in result["generated_classes"])
    assert not any(item["class"] == "Named" for item in result["generated_methods"])
    assert decide(client, result, "approve").status_code == 200
    assert "Existing method." in target.read_text(encoding="utf-8")


def test_full_mode_preserves_bare_method_and_description_subheading(scenario):
    root, target, client, _ = scenario
    target.write_text(
        "# API\n\n## Stock\n\n### Description\n\nManual class description.\n\n"
        "### get\n\nManual method description.\n",
        encoding="utf-8"
    )
    result = preview(root, client, mode="full")
    assert result["generation_id"], result["errors"]
    markdown = result["generated_markdown"]
    assert markdown.count("Manual class description.") == 1
    assert markdown.count("Manual method description.") == 1
    assert "Method: `get()`" not in markdown
    assert decide(client, result, "approve").status_code == 200
    analysis = client.post("/analyze/full", json={"repository_path": str(root)}).json()
    stock = next(c for c in analysis["documentation_analysis"]["classes"] if c["class"] == "Stock")
    assert stock["coverage"] == "documented"


def test_existing_constructor_group_is_recognized(scenario):
    root, target, client, _ = scenario
    target.write_text(
        "# API\n\n## Stock\n\nStock description.\n\n"
        "### Constructors\n\n#### Stock(int)\n\nManual constructor.\n",
        encoding="utf-8"
    )
    result = preview(root, client, mode="full")
    assert result["generation_id"], result["errors"]
    markdown = result["generated_markdown"]
    assert markdown.count("Manual constructor.") == 1
    assert "Constructor: `Stock(int)`" not in markdown
    assert decide(client, result, "approve").status_code == 200
    analysis = client.post("/analyze/full", json={"repository_path": str(root)}).json()
    stock = next(c for c in analysis["documentation_analysis"]["classes"] if c["class"] == "Stock")
    assert next(c for c in stock["constructors"] if c["signature"] == "Stock(int)")["coverage"] == "documented"


def test_manual_toc_content_survives_reconciliation(scenario):
    root, target, client, _ = scenario
    target.write_text(EXISTING.replace(
        "## Maintainer notes",
        "## Table of Contents\n\n- [Maintainer notes](#maintainer-notes)\n"
        "- [Stock guide](#class-f047484da6429886)\n\n## Maintainer notes"
    ), encoding="utf-8")
    result = preview(root, client)
    markdown = result["generated_markdown"]
    assert "- [Maintainer notes](#maintainer-notes)" in markdown
    assert "- [Stock guide](#class-f047484da6429886)" in markdown
    assert_anchors(markdown)
    assert decide(client, result, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == markdown


def test_existing_legacy_anchors_move_with_their_sections(scenario):
    root, target, client, _ = scenario
    target.write_text(
        "# API\n\n"
        '<a id="source-78bc4d9d5c8b0623"></a>\n'
        '<a id="class-f047484da6429886"></a>\n'
        "## Stock\n\nStock description.\n\n### get()\nExisting.\n",
        encoding="utf-8"
    )
    result = preview(root, client)
    assert result["generation_id"], result["errors"]
    assert_anchors(result["generated_markdown"])
    assert decide(client, result, "approve").status_code == 200


def test_full_mode_includes_java_files_without_types(scenario):
    root, _, client, _ = scenario
    write(root, "src/package-info.java", "package demo;\n")
    result = preview(root, client, mode="full")
    markdown = result["generated_markdown"]
    toc = assert_anchors(markdown)
    assert "src/package-info.java" in toc
    assert "### Source file: `src/package-info.java`\n\n**Package:** `demo`" in markdown


def test_full_mode_documents_repository_with_only_package_declarations(scenario):
    root, target, client, _ = scenario
    (root / "src" / "Catalog.java").unlink()
    (root / "src" / "Stock.java").unlink()
    write(root, "src/package-info.java", "package demo;\n")
    target.write_text("# Notes\n", encoding="utf-8")
    result = preview(root, client, mode="full")
    assert result["generation_status"] == "complete", result["errors"]
    assert "src/package-info.java" in assert_anchors(result["generated_markdown"])
    assert decide(client, result, "approve").status_code == 200


def test_full_mode_accepts_bounded_method_scope(scenario):
    root, target, client, _ = scenario
    before = target.read_bytes()
    response = client.post("/documentation/generate/full", json={
        "repository_path": str(root), "target_documentation_file": "docs/API.md",
        "generation_mode": "full", "max_methods": 1
    })
    assert response.status_code == 200
    result = response.json()
    assert result["generation_status"] == "partial"
    assert len(result["generated_methods"]) == 1
    assert result["generation_plan"]["deferred"]["methods"] > 0
    assert result["generation_plan"]["deferred"]["constructors"] > 0
    assert target.read_bytes() == before
    persisted = client.get(f"/documentation/generation/{result['generation_id']}")
    assert persisted.status_code == 200
    assert persisted.json()["generation_plan"] == result["generation_plan"]
    assert decide(client, result, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == result["generated_markdown"]


def test_full_mode_reports_deferred_source_without_methods(tmp_path, monkeypatch):
    write(tmp_path, "A.java", "class A { int one() { return 1; } }\n")
    write(tmp_path, "package-info.java", "package demo;\n")
    write(tmp_path, "API.md", "## A\nExisting description.\n")
    monkeypatch.setattr(generator, "index_repository_documentation", lambda _: {})
    monkeypatch.setattr(generator, "retrieve_repository_context", lambda **_: {
        "available": True, "documents": [], "metadatas": []
    })
    monkeypatch.setattr(main, "GENERATION_STORE_PATH", tmp_path / "store.sqlite3")
    text = ("**Purpose and behavior**\nReturns one.\n"
            "**Parameters**\nNone.\n**Returns**\nOne.\n**Behavior**\nReturns one.")
    monkeypatch.setattr(generator, "generate_response", lambda prompt: batch_response(prompt, lambda _: text))
    with TestClient(main.app) as client:
        response = client.post("/documentation/generate/full", json={
            "repository_path": str(tmp_path), "target_documentation_file": "API.md",
            "generation_mode": "full", "max_methods": 1, "include_repository_overview": False
        })
    assert response.status_code == 200
    result = response.json()
    assert result["generation_status"] == "partial"
    assert result["generation_plan"]["deferred"]["source_files"] == 1
    assert all(item["source_file"] != "package-info.java" for item in result["target_source_files"])


def test_parameter_tables_and_common_bullet_formats():
    descriptions = generator._parameter_descriptions(
        "- `text`: text description\n"
        "- **name** — name description\n"
        "- `prefix` (String): prefix description\n"
        "| amount | int | amount description |\n"
        "| value | value description |\n"
    )
    assert descriptions == {
        "text": "text description", "name": "name description", "prefix": "prefix description",
        "amount": "amount description", "value": "value description"
    }
    assert generator._symbol_sections("**Parameters:**\n- id: identifier")["parameters"] == "- id: identifier"


@pytest.mark.parametrize(
    ("model_return", "expected"),
    [
        ("`String`: the product's name.", "the product's name."),
        ("String - the name.", "the name."),
        ("**`String`**: the name.", "the name."),
        ("String representation of the name.", "String representation of the name."),
        ("StringBuilder: a builder.", "StringBuilder: a builder."),
    ]
)
def test_return_type_is_not_repeated(model_return, expected):
    documentation = generator._format_symbol_documentation(
        f"**Returns**\n- {model_return}", [], "String"
    )
    assert documentation == f"**Returns**\n\n- `String`: {expected}"


def test_model_return_type_is_not_duplicated_in_merged_preview(scenario, monkeypatch):
    root, _, client, _ = scenario
    model = generator.generate_response

    def typed_return(prompt):
        if "BATCH_INPUT_JSON:\n" in prompt:
            batch = json.loads(prompt.split("BATCH_INPUT_JSON:\n", 1)[1])
            response = json.loads(model(prompt))
            label_ids = {item["id"] for item in batch["symbols"] if item["signature"] == "label(String)"}
            for item in response["symbols"]:
                if item["id"] in label_ids:
                    item["documentation"] = (
                        "**Purpose and behavior**\nReturns a label.\n\n"
                        "**Parameters**\n- prefix: the prefix.\n\n"
                        "**Returns**\n- `String`: the label.\n\n"
                        "**Behavior**\nDeclares a label."
                    )
            return json.dumps(response)
        if "label(String)" in prompt and "abstract methods" in prompt:
            return (
                "**Purpose and behavior**\nReturns a label.\n\n"
                "**Parameters**\n- prefix: the prefix.\n\n"
                "**Returns**\n- `String`: the label.\n\n"
                "**Behavior**\nDeclares a label."
            )
        return model(prompt)

    monkeypatch.setattr(generator, "generate_response", typed_return)
    result = preview(root, client, mode="full")
    assert result["generation_status"] == "complete", result["errors"]
    method = next(item for item in result["generated_methods"] if item["signature"] == "label(String)")
    assert "- `String`: the label." in method["documentation"]
    assert "- `String`: the label." in result["generated_markdown"]
    assert "`String`: `String`:" not in result["generated_markdown"]


def test_source_references_match_disposable_java_lines(scenario):
    root, _, client, _ = scenario
    result = preview(root, client, mode="full")
    assert result["generation_status"] == "complete", result["errors"]
    markdown = result["generated_markdown"]
    catalog = next(item for item in result["generated_classes"] if item["class"] == "Catalog")
    constructor = next(item for item in result["generated_constructors"] if item["signature"] == "Catalog(String)")
    method = next(item for item in result["generated_methods"] if item["signature"] == "label(String)")
    assert SOURCE_B.splitlines()[2] == "class Catalog {"
    assert SOURCE_B.splitlines()[5] == "}"
    assert SOURCE_B.splitlines()[3].strip() == "Catalog(String name) {}"
    assert SOURCE_B.splitlines()[8].strip() == "String label(String prefix);"
    assert (catalog["start_line"], catalog["end_line"]) == (3, 6)
    assert (constructor["start_line"], constructor["end_line"]) == (4, 4)
    assert (method["start_line"], method["end_line"]) == (9, 9)
    assert "- `src/Catalog.java` lines 3–6" in markdown
    assert "- `src/Catalog.java` line 4" in markdown
    assert "- `src/Catalog.java` line 9" in markdown
    fragment = generator._render_markdown(
        None, [catalog], [method], [constructor],
        [{"source_file": "src/Catalog.java", "class": "Catalog", "package": "demo"},
         {"source_file": "src/Catalog.java", "class": "Named", "package": "demo", "kind": "interface"}]
    )
    assert "- `src/Catalog.java` line 4" in fragment
    assert "- `src/Catalog.java` line 9" in fragment


def test_multiline_method_reference_matches_source(scenario):
    root, _, client, _ = scenario
    source = SOURCE_B.replace(
        "    String name(String value) { return value; }",
        "    String name(String value) {\n        return value;\n    }"
    )
    write(root, "src/Catalog.java", source)
    result = preview(root, client, mode="full")
    method = next(item for item in result["generated_methods"] if item["signature"] == "name(String)")
    assert source.splitlines()[4:7] == [
        "    String name(String value) {", "        return value;", "    }"
    ]
    assert (method["start_line"], method["end_line"]) == (5, 7)
    assert "- `src/Catalog.java` lines 5–7" in result["generated_markdown"]


@pytest.mark.parametrize(
    "change",
    ["target", "source", "new_source", "deleted_source", "other_doc", "new_doc", "deleted_doc"]
)
def test_snapshot_rejects_stale_preview(scenario, change):
    root, target, client, _ = scenario
    other = write(root, "README.md", "# Notes\n")
    result = preview(root, client)
    before = target.read_bytes()
    if change == "target":
        target.write_text(EXISTING + "\nchanged\n", encoding="utf-8")
        before = target.read_bytes()
    elif change == "source":
        write(root, "src/Stock.java", SOURCE_A + "\n// changed\n")
    elif change == "new_source":
        write(root, "src/New.java", "class New {}\n")
    elif change == "deleted_source":
        (root / "src" / "Catalog.java").unlink()
    elif change == "other_doc":
        other.write_text("# Changed notes\n", encoding="utf-8")
    elif change == "deleted_doc":
        other.unlink()
    else:
        write(root, "docs/Other.md", "# New docs\n")
    assert decide(client, result, "approve").status_code == 409
    assert target.read_bytes() == before


def test_changes_during_generation_do_not_create_approval(scenario, monkeypatch):
    root, target, client, _ = scenario
    before = target.read_bytes()
    model = generator.generate_response
    changed = False

    def mutate_document(prompt):
        nonlocal changed
        if not changed:
            write(root, "README.md", "# Added during generation\n")
            changed = True
        return model(prompt)

    monkeypatch.setattr(generator, "generate_response", mutate_document)
    response = client.post("/documentation/generate/full", json={
        "repository_path": str(root), "target_documentation_file": "docs/API.md"
    })
    assert response.status_code == 400
    assert "changed during generation" in response.json()["detail"]
    assert target.read_bytes() == before


def test_rejection_preserves_target(scenario):
    root, target, client, _ = scenario
    result = preview(root, client)
    before = target.read_bytes()
    assert decide(client, result, "reject").status_code == 200
    assert target.read_bytes() == before


def test_missing_preview_is_saved_and_approved_as_merged_markdown(scenario):
    root, target, client, _ = scenario
    before = target.read_bytes()
    result = preview(root, client, mode="missing")
    saved = client.get(f"/documentation/generation/{result['generation_id']}").json()
    assert saved["preview_format"] == "merged_v1"
    assert saved["generated_markdown"] == result["generated_markdown"]
    assert "Existing get documentation." in result["generated_markdown"]
    assert "only missing symbol sections" not in result["generated_markdown"]
    assert target.read_bytes() == before
    assert decide(client, result, "approve").status_code == 200
    assert target.read_text(encoding="utf-8") == result["generated_markdown"]


def test_legacy_record_is_labeled_and_cannot_be_approved(scenario):
    root, target, client, _ = scenario
    result = preview(root, client)
    record = get_record(main.GENERATION_STORE_PATH, result["generation_id"])
    record["generation_id"] = "legacy-preview"
    record["generated_markdown"] = "Class documentation already exists; only missing symbol sections are previewed."
    record.pop("preview_format")
    record.pop("repository_snapshot")
    record.pop("status")
    create_pending_record(main.GENERATION_STORE_PATH, record)
    saved = client.get("/documentation/generation/legacy-preview").json()
    assert saved["preview_format"] == "legacy_fragment"
    assert saved["generated_markdown"] == record["generated_markdown"]
    before = target.read_bytes()
    assert decide(client, {"generation_id": "legacy-preview"}, "approve").status_code == 409
    assert target.read_bytes() == before
