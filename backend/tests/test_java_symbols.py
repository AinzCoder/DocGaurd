import pytest
from fastapi.testclient import TestClient
from git import Repo

from analyzer.java_analyzer import analyze_java_file
from analyzer.repository_analyzer import analyze_full_repository
from app.main import app
from change_analysis.change_impact_analyzer import compare_code_models
from models.code_model import Parameter, symbol_identity


def parse(source, path="src/example/Book.java"):
    return analyze_java_file(path, source_code=source.encode("utf-8"))


def test_constructor_model_distinguishes_overloads_methods_and_nested_classes():
    model = parse(
        """package example;
class Book {
    /** Creates a book. */
    public Book() {}
    private Book(java.util.Map<String, Integer> values, String names[]) {
        this();
    }
    void Book(int value) {}
    class Inner { Inner(int... values) {} }
}
class Other { Other() {} }
"""
    )
    book, inner, other = model.classes
    assert model.package == "example"
    assert [item.name for item in book.methods] == ["Book"]
    assert len(book.constructors) == 2
    first, second = book.constructors
    assert first.name == "Book"
    assert first.declaring_class == "Book"
    assert first.package == "example"
    assert first.source_file == "src/example/Book.java"
    assert first.parameters == []
    assert first.signature == "Book()"
    assert first.comment == "Creates a book."
    assert first.modifiers == ["public"]
    assert (first.start_line, first.end_line, first.body) == (4, 4, "{}")
    assert [(p.name, p.type) for p in second.parameters] == [
        ("values", "java.util.Map<String, Integer>"),
        ("names", "String[]"),
    ]
    assert second.modifiers == ["private"]
    assert inner.constructors[0].declaring_class == "Book.Inner"
    assert inner.constructors[0].parameters[0].type == "int..."
    assert other.constructors[0].name == "Other"
    assert not hasattr(first, "return_type")


def test_explicit_compact_record_constructor_uses_declared_record_components():
    model = parse(
        "package example; record Point(int x, String[] names) { "
        "Point { if (x < 0) throw new IllegalArgumentException(); } }"
    )
    ctor = model.classes[0].constructors[0]
    assert ctor.compact is True
    assert [(p.name, p.type) for p in ctor.parameters] == [
        ("x", "int"), ("names", "String[]")
    ]
    assert "IllegalArgumentException" in ctor.body


def test_no_implicit_constructors_and_bad_java_is_rejected():
    assert parse("class Empty {}").classes[0].constructors == []
    with pytest.raises(ValueError, match="syntax error"):
        parse("class Broken { Broken( {}")


def test_full_analysis_exposes_stable_relative_symbol_identities(tmp_path):
    for package in ("a", "b"):
        path = tmp_path / "src" / package / "Book.java"
        path.parent.mkdir(parents=True)
        path.write_text(
            f"package {package};\n"
            "class Book { Book() {} Book(int x) {} "
            "void find(int x) {} void find(String x) {} }\n",
            encoding="utf-8",
        )
    result = analyze_full_repository(str(tmp_path))
    first, second = (item["classes"][0] for item in result["files"])
    assert first["symbol_identity"] == {
        "source_file": "src/a/Book.java",
        "qualified_class": "a.Book",
        "kind": "class",
        "name": "Book",
        "parameter_types": [],
    }
    assert second["symbol_identity"]["qualified_class"] == "b.Book"
    assert first["symbol_identity"] != second["symbol_identity"]
    assert [item["signature"] for item in first["constructors"]] == [
        "Book()", "Book(int)"
    ]
    assert [item["signature"] for item in first["methods"]] == [
        "find(String)", "find(int)"
    ]
    assert [item["symbol_identity"]["kind"] for item in first["constructors"]] == [
        "constructor", "constructor"
    ]
    assert first["methods"][0]["symbol_identity"]["parameter_types"] == ["String"]
    assert first["method_count"] == 2
    assert result["summary"]["method_count"] == 4
    assert "return_type" not in first["constructors"][0]
    assert TestClient(app).post(
        "/analyze/full", json={"repository_path": str(tmp_path)}
    ).json()["files"][0]["classes"][0]["constructors"] == first["constructors"]


def test_constructor_changes_are_distinct_and_capture_signatures():
    old = parse("class Book { Book(int value) { int x = 1; } }")
    new = parse("class Book { Book(String value) { int x = 2; } Book() {} }")
    changes = compare_code_models(old, new)
    types = {item["type"] for item in changes}
    assert types == {
        "constructor_added", "constructor_parameter_type_changed",
        "constructor_body_changed",
    }
    changed = next(item for item in changes if item["type"] == "constructor_parameter_type_changed")
    assert changed["old_signature"] == "Book(int)"
    assert changed["signature"] == "Book(String)"
    assert changed["symbol_identity"]["kind"] == "constructor"
    assert all("method" not in item for item in changes)
    reverse = compare_code_models(new, old)
    assert any(item["type"] == "constructor_removed" and item["signature"] == "Book()" for item in reverse)


def test_constructor_parameter_count_and_name_changes():
    old = parse("class Book { Book(int a) {} }")
    new = parse("class Book { Book(int b, String c) {} }")
    types = {item["type"] for item in compare_code_models(old, new)}
    assert types == {"constructor_parameters_changed", "constructor_parameter_name_changed"}


def test_multiple_unmatched_constructor_overloads_are_not_speculatively_paired():
    old = parse("class Book { Book(int a) {} Book(long a) {} }")
    new = parse("class Book { Book(String a) {} Book(Object a) {} }")
    changes = compare_code_models(old, new)
    assert [item["type"] for item in changes].count("constructor_added") == 2
    assert [item["type"] for item in changes].count("constructor_removed") == 2
    assert not any("parameter" in item["type"] for item in changes)


def test_absolute_input_paths_are_not_used_as_symbol_identities(tmp_path):
    path = tmp_path / "Book.java"
    path.write_text("class Book { Book() {} }", encoding="utf-8")
    constructor = analyze_java_file(str(path)).classes[0].constructors[0]
    assert constructor.source_file is None


def test_identity_normalizes_source_separators_generics_and_varargs():
    first = symbol_identity(
        r"src\Book.java", "example", "Book", "constructor", "Book",
        [Parameter("x", "Map<String, Integer>"), Parameter("values", "int...")],
    )
    second = symbol_identity(
        "src/Book.java", "example", "Book", "constructor", "Book",
        [Parameter("other", "Map<String,Integer>"), Parameter("x", "int[]")],
    )
    assert first == second
    with pytest.raises(ValueError, match="repository-relative"):
        symbol_identity(r"C:\private\Book.java", "example", "Book", "class", "Book")


def test_constructor_events_are_stable_and_comment_only_changes_are_ignored():
    old = parse("class Book { /** before */ Book(int x) { /* a */ } }")
    new = parse("class Book { /** after */ Book(int x) { /* b */ } }")
    assert compare_code_models(old, new) == []
    added = parse("class Book { Book(int x) {} Book() {} }")
    assert compare_code_models(old, added) == compare_code_models(old, added)


def test_incremental_api_reports_relative_constructor_and_method_identities(tmp_path):
    repo = Repo.init(tmp_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Synthetic")
        config.set_value("user", "email", "synthetic@example.invalid")
    source = tmp_path / "Book.java"
    source.write_text(
        "package example; class Book { Book(int x) {} int value() { return 1; } }",
        encoding="utf-8",
    )
    repo.index.add(["Book.java"])
    repo.index.commit("Initial")
    source.write_text(
        "package example; class Book { Book(String x) {} int value() { return 2; } }",
        encoding="utf-8",
    )
    try:
        response = TestClient(app).post("/analyze", json={"repository_path": str(tmp_path)})
        assert response.status_code == 200
        changes = response.json()["results"][0]["changes"]
        constructor = next(item for item in changes if item["type"] == "constructor_parameter_type_changed")
        assert constructor["symbol_identity"]["qualified_class"] == "example.Book"
        assert constructor["symbol_identity"]["source_file"] == "Book.java"
        assert constructor["old_symbol_identity"]["parameter_types"] == ["int"]
        assert constructor["symbol_identity"]["parameter_types"] == ["String"]
        method = next(item for item in changes if item["type"] == "method_body_changed")
        assert method["symbol_identity"]["kind"] == "method"
        assert method["symbol_identity"]["source_file"] == "Book.java"
    finally:
        repo.close()


def test_new_and_removed_classes_report_explicit_constructors():
    old = parse("class Existing {}")
    new = parse("class Existing {} class Added { Added() {} }")
    assert any(item["type"] == "constructor_added" for item in compare_code_models(old, new))
    assert any(item["type"] == "constructor_removed" for item in compare_code_models(new, old))
