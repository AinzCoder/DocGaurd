import hashlib
import json
import re
from pathlib import Path

from tree_sitter import Parser

from analyzer.java_analyzer import JAVA_LANGUAGE, source_line_range, source_line_starts
from analyzer.repository_analyzer import analyze_full_repository
from documentation_analysis.documentation_coverage import (
    analyze_documentation_coverage
)
from llm.groq_client import GroqClientError, generate_response, generation_deadline
from llm.markdown_response import normalize_markdown_response
from rag.indexer import index_repository_documentation
from rag.repository_context_retriever import retrieve_repository_context
from timing import timed


MAX_METHOD_SOURCE_CHARS = 12000
MAX_CLASS_SOURCE_CHARS = 8000
MAX_RETRIEVED_DOCUMENT_CHARS = 4000
MAX_OVERVIEW_CONTEXT_CHARS = 12000
CLASS_NODE_TYPES = {
    "class_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
    "annotation_type_declaration"
}


def _relative_path(root: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Repository file path must be relative.")
    resolved_path = (root / path).resolve()
    if not resolved_path.is_relative_to(root):
        raise ValueError("Repository file path escapes the repository.")
    return resolved_path


def _bounded_source(source: str, limit: int) -> tuple[str, bool]:
    if len(source) <= limit:
        return source, True
    head_length = limit * 2 // 3
    tail_length = limit - head_length
    return (
        source[:head_length]
        + "\n/* ... SOURCE CONTEXT TRUNCATED ... */\n"
        + source[-tail_length:],
        False
    )


def _class_nodes(source_code: bytes) -> dict[str, dict]:
    parser = Parser(JAVA_LANGUAGE)
    tree = parser.parse(source_code)
    result = {}
    line_starts = source_line_starts(source_code)

    def visit_class(child, enclosing_name=None):
        name_node = child.child_by_field_name("name")
        if name_node is None:
            return
        simple_name = source_code[
            name_node.start_byte:name_node.end_byte
        ].decode("utf-8")
        class_name = (
            f"{enclosing_name}.{simple_name}"
            if enclosing_name
            else simple_name
        )
        start_line, end_line = source_line_range(child, line_starts)
        body = child.child_by_field_name("body")
        result[class_name] = {
            "declaration": source_code[
                child.start_byte:(
                    body.start_byte if body is not None else child.end_byte
                )
            ].decode("utf-8"),
            "kind": {
                "class_declaration": "class",
                "interface_declaration": "interface",
                "enum_declaration": "enum",
                "record_declaration": "record",
                "annotation_type_declaration": "annotation"
            }[child.type],
            "start_line": start_line,
            "end_line": end_line
        }
        if body is not None:
            for member in body.named_children:
                if member.type in CLASS_NODE_TYPES:
                    visit_class(member, class_name)

    for child in tree.root_node.named_children:
        if child.type in CLASS_NODE_TYPES:
            visit_class(child)
    return result


def _read_source_file(
    repository_root: Path,
    relative_file: str
) -> tuple[str | None, dict[str, dict] | None, str | None, dict | None]:
    try:
        source_code = _relative_path(
            repository_root,
            relative_file
        ).read_bytes()
        return (
            source_code.decode("utf-8"),
            _class_nodes(source_code),
            hashlib.sha256(source_code).hexdigest(),
            None
        )
    except (OSError, UnicodeDecodeError, ValueError) as error:
        return None, None, None, {
            "stage": "source_read",
            "file": relative_file,
            "message": str(error)
        }


def _method_source(source: str, method: dict) -> tuple[str | None, bool]:
    start_line = method.get("start_line")
    end_line = method.get("end_line")
    if start_line is None or end_line is None or end_line < start_line:
        return None, False
    lines = source.splitlines()
    if start_line < 1 or end_line > len(lines):
        return None, False
    source_segment = "\n".join(lines[start_line - 1:end_line])
    return _bounded_source(source_segment, MAX_METHOD_SOURCE_CHARS)


def _class_implementation_context(
    source: str,
    class_info: dict,
    class_node: dict
) -> tuple[str, bool]:
    context_parts = [class_node.get("declaration", "")]
    source_complete = True
    context_length = sum(len(part) for part in context_parts)
    for method in class_info.get("methods", []):
        if not method.get("body_available"):
            continue
        method_source, method_complete = _method_source(source, method)
        if method_source:
            context_parts.append(method_source)
            context_length += len(method_source) + 2
            source_complete = source_complete and method_complete
            if context_length > MAX_CLASS_SOURCE_CHARS * 2:
                source_complete = False
                break
    bounded_context, bounded_complete = _bounded_source(
        "\n\n".join(part for part in context_parts if part.strip()),
        MAX_CLASS_SOURCE_CHARS
    )
    return bounded_context, source_complete and bounded_complete


def _signature_context(class_info: dict) -> str:
    lines = []
    for method in class_info.get("methods", []):
        comment = method.get("comment")
        line = (
            f"- {method.get('signature')}: "
            f"returns {method.get('return_type') or 'unspecified'}"
        )
        if comment:
            line += f"; source comment: {comment}"
        lines.append(line)
    if not lines:
        return "(No methods were extracted.)"
    bounded_context, is_complete = _bounded_source("\n".join(lines), 2000)
    if not is_complete:
        return bounded_context + "\n... method signature context truncated ..."
    return bounded_context


def _class_implementation_evidence(
    source: str | None,
    class_info: dict
) -> str:
    if source is None:
        return "(Java source is unavailable.)"
    evidence = []
    current_length = 0
    for method in class_info.get("methods", []):
        method_source, _ = _method_source(source, method)
        if method_source:
            snippet = f"{method.get('signature')}:\n{method_source}"
            evidence.append(snippet)
            current_length += len(snippet) + 2
            if current_length >= 4000:
                break
    if not evidence:
        return "(No method implementation evidence was extracted.)"
    bounded_evidence, _ = _bounded_source(
        "\n\n".join(evidence),
        4000
    )
    return bounded_evidence


def _extract_class_documentation(
    repository_root: Path,
    documentation_file: str | None,
    class_name: str,
    package_name: str | None
) -> tuple[str, list[dict]]:
    if not documentation_file:
        return "", []

    try:
        document_path = _relative_path(repository_root, documentation_file)
        if not document_path.exists():
            return "", []
        content = document_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as error:
        return "", [{
            "stage": "documentation_retrieval",
            "file": documentation_file,
            "message": str(error)
        }]

    headings = list(re.finditer(
        r"(?m)^(#{1,6})\s+(.+?)\s*#*\s*$",
        content
    ))
    expected_names = {class_name}
    if package_name:
        expected_names.add(f"{package_name}.{class_name}")
    for index, heading in enumerate(headings):
        title = heading.group(2).strip().replace("`", "")
        if title not in expected_names:
            continue
        end = len(content)
        for next_heading in headings[index + 1:]:
            if len(next_heading.group(1)) <= len(heading.group(1)):
                end = next_heading.start()
                break
        section = content[heading.start():end].strip()
        return _bounded_source(
            section,
            MAX_RETRIEVED_DOCUMENT_CHARS
        )[0], []
    return "", []


def _safe_class_documentation(
    repository_root: Path,
    documentation_file: str | None,
    class_result: dict,
    errors: list[dict],
    source_file: str
) -> str:
    try:
        context, retrieval_errors = _extract_class_documentation(
            repository_root,
            documentation_file,
            class_result.get("class", ""),
            class_result.get("package")
        )
    except Exception as error:
        context = ""
        retrieval_errors = [{
            "stage": "documentation_retrieval",
            "file": documentation_file,
            "message": str(error)
        }]

    for retrieval_error in retrieval_errors:
        errors.append({
            **retrieval_error,
            "source_file": source_file,
            "class": class_result.get("class")
        })
    return context


def _ensure_generation_index(repository_root: Path, retrieval_state: dict) -> None:
    if retrieval_state["indexing"] is not None:
        return
    try:
        indexing_summary = index_repository_documentation(str(repository_root))
        retrieval_state["indexing"] = {
            "indexed_files": len(indexing_summary.get("indexed_files", [])),
            "skipped_files": len(indexing_summary.get("skipped_files", [])),
            "deleted_files": len(indexing_summary.get("deleted_files", [])),
            "indexed_chunks": indexing_summary.get("indexed_chunks", 0),
            "error_count": len(indexing_summary.get("errors", []))
        }
        if indexing_summary.get("errors"):
            retrieval_state["errors"].append({
                "stage": "vector_indexing",
                "message": (
                    "Some repository documentation could not be indexed; "
                    "repository-local Markdown fallback remains available."
                )
            })
    except Exception as error:
        retrieval_state["indexing"] = {
            "indexed_files": 0,
            "skipped_files": 0,
            "deleted_files": 0,
            "indexed_chunks": 0,
            "error_count": 1
        }
        retrieval_state["errors"].append({
            "stage": "vector_indexing",
            "message": (
                "Repository documentation indexing was unavailable "
                f"({type(error).__name__}); repository-local Markdown "
                "fallback remains available."
            )
        })


def _generation_documentation_context(
    repository_root: Path,
    query: str,
    local_fallback: str,
    retrieval_state: dict
) -> str:
    _ensure_generation_index(repository_root, retrieval_state)
    retrieval_state["query_count"] += 1
    try:
        result = retrieve_repository_context(
            repository_path=str(repository_root),
            query=query,
            top_k=2
        )
    except Exception as error:
        result = {
            "available": False,
            "error": f"retrieval_failed_{type(error).__name__}",
            "documents": [],
            "metadatas": []
        }

    parts = []
    seen = set()
    if result.get("available"):
        for document, metadata in zip(
            result.get("documents", []),
            result.get("metadatas", [])
        ):
            if not document or document in seen:
                continue
            seen.add(document)
            parts.append(
                "Repository-scoped retrieved documentation "
                "(supporting context, not proof of current behavior):\n"
                f"File: {metadata.get('documentation_file', '(unknown)')}\n"
                f"Section: {metadata.get('section_heading', '(document)')}\n"
                f"{document}"
            )
        if parts:
            retrieval_state["vector_store_used"] = True
            retrieval_state["retrieved_chunks"] += len(parts)
    else:
        retrieval_state["errors"].append({
            "stage": "vector_retrieval",
            "message": (
                "Repository-scoped vector retrieval was unavailable; "
                "bounded repository-local Markdown context was used."
            )
        })

    if local_fallback.strip() and local_fallback.strip() not in seen:
        for document in seen:
            local_fallback = local_fallback.replace(document, "")
    if local_fallback.strip():
        parts.append(
            "Repository-local Markdown fallback (supporting context only):\n"
            + local_fallback.strip()
        )
    retrieval_state["fallback_used"] = retrieval_state["fallback_used"] or (
        not result.get("available") or not result.get("documents")
    )
    if not result.get("available") or not result.get("documents"):
        retrieval_state["fallback_count"] += 1

    if not parts:
        return ""
    bounded_context, _ = _bounded_source(
        "\n\n".join(parts),
        MAX_RETRIEVED_DOCUMENT_CHARS
    )
    return bounded_context


def _validate_model_markdown(
    response: str,
    stage: str,
    expected_heading: str | None = None
) -> str:
    markdown = normalize_markdown_response(response)
    if not re.search(r"[A-Za-z0-9]", markdown):
        raise ValueError("Groq returned no usable Markdown content.")
    if stage == "method_generation":
        required_sections = (
            "Purpose and behavior",
            "Parameters",
            "Returns",
            "Behavior"
        )
        if any(section.lower() not in markdown.lower()
               for section in required_sections):
            raise ValueError(
                "Groq returned invalid method Markdown; required sections "
                "are missing."
            )
    if stage == "constructor_generation" and any(
        section.lower() not in markdown.lower()
        for section in ("Purpose and behavior", "Behavior")
    ):
        raise ValueError(
            "Groq returned invalid constructor Markdown; required sections "
            "are missing."
        )
    if expected_heading:
        lines = markdown.splitlines()
        if lines:
            heading_match = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", lines[0])
            if (
                heading_match
                and heading_match.group(1).strip().lower()
                == expected_heading.strip().lower()
            ):
                lines = lines[1:]
                while lines and not lines[0].strip():
                    lines.pop(0)
                markdown = "\n".join(lines).strip()
                if not markdown:
                    raise ValueError(
                        "Groq returned an empty documentation section."
                    )
    return markdown


def _flatten_generated_headings(
    markdown: str,
    duplicate_titles: set[str]
) -> str:
    lines = markdown.splitlines()
    result = []
    fence_character = None
    fence_length = 0
    duplicate_keys = {title.strip().lower() for title in duplicate_titles}

    for line in lines:
        fence_match = re.match(r"^[ \t]*(`{3,}|~{3,})(.*)$", line)
        if fence_match:
            fence = fence_match.group(1)
            if fence_character is None:
                fence_character = fence[0]
                fence_length = len(fence)
            elif fence[0] == fence_character and len(fence) >= fence_length:
                fence_character = None
                fence_length = 0
            result.append(line)
            continue

        heading_match = (
            None
            if fence_character is not None
            else re.match(r"^(#{1,6})[ \t]+(.+?)\s*#*\s*$", line)
        )
        if heading_match is None:
            result.append(line)
            continue

        title = heading_match.group(2).strip()
        normalized_title = re.sub(r"`", "", title).strip().lower()
        if normalized_title in duplicate_keys:
            continue

        result.append(f"**{title}**")

    return "\n".join(result).strip()


def _call_model(
    prompt: str,
    stage: str,
    expected_heading: str | None = None,
    provider_state: dict[str, str] | None = None
) -> tuple[str | None, str | None]:
    if provider_state and provider_state.get("error"):
        return None, provider_state["error"]
    try:
        markdown = _validate_model_markdown(
            generate_response(prompt),
            stage,
            expected_heading
        )
    except GroqClientError as error:
        if provider_state is not None:
            provider_state["error"] = error.public_message
        return None, error.public_message
    except ValueError as error:
        return None, str(error)
    except Exception as error:
        return None, (
            f"{stage}: model generation failed "
            f"({type(error).__name__})."
        )
    if stage == "class_generation":
        return _flatten_generated_headings(
            markdown,
            {expected_heading or ""}
        ), None
    if stage in {"method_generation", "constructor_generation"}:
        return _flatten_generated_headings(
            markdown,
            {expected_heading or ""}
        ), None
    if stage == "overview_generation":
        return _flatten_generated_headings(
            markdown,
            {"Overview"}
        ), None
    return markdown, None


def _class_identity(file_info: dict, class_info: dict) -> str:
    package_name = file_info.get("package")
    qualified_name = class_info.get(
        "name",
        class_info.get("class", "")
    )
    if package_name and not qualified_name.startswith(package_name + "."):
        qualified_name = f"{package_name}.{qualified_name}"
    return f"{qualified_name} — {file_info.get('file', '')}"


def _class_prompt(
    file_info: dict,
    class_info: dict,
    class_source: str,
    existing_documentation: str,
    source_context_complete: bool
) -> str:
    bounded_class_source, prompt_complete = _bounded_source(
        class_source,
        MAX_CLASS_SOURCE_CHARS
    )
    source_complete = source_context_complete and prompt_complete
    prompt = f"""Write factual Markdown documentation for this Java class.

Use only evidence in the supplied source. Do not invent business rules,
endpoints, exceptions, side effects, or behavior. Do not document constructors
or fields. If the implementation does not provide enough evidence, state that
clearly instead of guessing. Return only a concise class description without
a class heading.

Package: {file_info.get('package') or 'not declared'}
Class: {class_info.get('name')}
Source file: {file_info.get('file')}
Class source lines: {class_info.get('start_line')}–{class_info.get('end_line')}
Class source context complete: {source_complete}
Extracted class comment: {class_info.get('comment') or 'none'}
Extracted method context:
{_signature_context(class_info)}

Existing documentation context (supporting context, not implementation proof):
{existing_documentation or '(No matching existing class documentation.)'}

Java class source evidence:
{bounded_class_source}
"""
    return prompt


def _method_prompt(
    file_info: dict,
    class_info: dict,
    method: dict,
    method_source: str,
    source_complete: bool,
    existing_documentation: str
) -> str:
    if source_complete:
        source_note = "The complete method source range is included."
    else:
        source_note = (
            "The method source was bounded and is INCOMPLETE. Do not claim "
            "behavior that depends on omitted code."
        )

    parameter_context = "\n".join(
        f"- {parameter.get('name')}: {parameter.get('type')}"
        for parameter in method.get("parameters", [])
    ) or "- None"
    return f"""Write factual Markdown documentation for this Java method.

Use only behavior evidenced by the implementation. Do not infer behavior
from names alone. Do not invent API endpoints, business rules, side effects,
or exceptions. Mention exceptions only when the included source explicitly
throws, catches, or declares them. If a detail is not evident, say so.
Respect Java integer overflow; do not claim arithmetic is always exact.
Return the section body only, without a method heading or source heading.
Use these exact labels: **Purpose and behavior**, **Parameters**,
**Returns**, and **Behavior**. Include an **Exceptions** section only when
the included source explicitly declares, throws, or catches exceptions.
Include a short bullet under Parameters and Returns even when the method has
no parameters or returns void.

Class: {_class_identity(file_info, class_info)}
Method signature: {method.get('signature')}
Return type: {method.get('return_type') or 'unspecified'}
Parameters:
{parameter_context}
Source file: {file_info.get('file')}
Source line range: {method.get('start_line')}–{method.get('end_line')}
Extracted source comment: {method.get('comment') or 'none'}
Source context completeness: {source_note}

Class context:
{_signature_context(class_info)}

Existing class documentation context (supporting context, not implementation proof):
{existing_documentation or '(No matching class documentation.)'}

Java method implementation:
{method_source}
"""


def _constructor_prompt(
    file_info: dict,
    class_info: dict,
    constructor: dict,
    constructor_source: str,
    source_complete: bool,
    existing_documentation: str
) -> str:
    parameter_context = "\n".join(
        f"- {parameter.get('name')}: {parameter.get('type')}"
        for parameter in constructor.get("parameters", [])
    ) or "- None"
    completeness = (
        "The complete constructor source range is included."
        if source_complete
        else "The constructor source is INCOMPLETE; do not infer omitted behavior."
    )
    return f"""Write factual Markdown documentation for this explicit Java
constructor. Do not invent implicit constructors, return values, exceptions,
or behavior. Use only the constructor implementation, its source comment,
and parameter declarations as evidence. Return the section body only, without
a heading. Use **Purpose and behavior** and **Behavior** labels. Include a
**Parameters** section only when parameters exist and an **Exceptions**
section only when directly evidenced by the source.

Class: {_class_identity(file_info, class_info)}
Constructor signature: {constructor.get('signature')}
Parameters:
{parameter_context}
Source file: {file_info.get('file')}
Source line range: {constructor.get('start_line')}–{constructor.get('end_line')}
Extracted source comment: {constructor.get('comment') or 'none'}
Source completeness: {completeness}
Existing documentation context (supporting context, not implementation proof):
{existing_documentation or '(No matching constructor documentation.)'}

Java constructor implementation:
{constructor_source}
"""


def _symbol_sections(documentation: str) -> dict[str, str]:
    sections = {}
    current = None
    content = []
    for line in documentation.splitlines():
        match = re.match(
            r"^\*\*(Purpose and behavior|Parameters|Returns|Behavior|Exceptions)\*\*\s*$",
            line,
            re.I
        )
        if match:
            if current is not None:
                sections[current] = "\n".join(content).strip()
            current = match.group(1).casefold()
            content = []
        elif current is not None:
            content.append(line)
    if current is not None:
        sections[current] = "\n".join(content).strip()
    if not sections:
        sections["purpose and behavior"] = documentation.strip()
    return sections


def _parameter_descriptions(section: str) -> dict[str, str]:
    descriptions = {}
    for line in section.splitlines():
        match = re.match(r"^\s*[-*]\s+([A-Za-z_$][\w$]*)\s*:\s*(.*?)\s*$", line)
        if match:
            descriptions[match.group(1)] = match.group(2)
    return descriptions


def _markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _format_symbol_documentation(
    documentation: str,
    parameters: list[dict],
    return_type: str | None = None,
    constructor: bool = False
) -> str:
    sections = _symbol_sections(documentation)
    purpose = sections.get("purpose and behavior", "").strip()
    behavior = sections.get("behavior", "").strip()
    rendered = []
    if purpose:
        rendered.extend(["**Description**", "", purpose])
    if behavior and behavior != purpose:
        rendered.extend(["", "**Behavior**", "", behavior])

    if parameters:
        descriptions = _parameter_descriptions(
            sections.get("parameters", "")
        )
        rendered.extend([
            "",
            "**Parameters**",
            "",
            "| Name | Type | Description |",
            "| --- | --- | --- |"
        ])
        for parameter in parameters:
            rendered.append(
                "| "
                + " | ".join((
                    _markdown_cell(str(parameter.get("name") or "?")),
                    _markdown_cell(str(parameter.get("type") or "?")),
                    _markdown_cell(
                        descriptions.get(parameter.get("name"), "Not provided.")
                    )
                ))
                + " |"
            )

    if not constructor and return_type and return_type.strip().lower() != "void":
        return_description = sections.get("returns", "").strip()
        if return_description:
            return_description = re.sub(
                r"(?m)^\s*[-*]\s*",
                "",
                return_description
            ).strip()
        rendered.extend([
            "",
            "**Returns**",
            "",
            f"- `{_markdown_cell(return_type)}`"
            + (f": {return_description}" if return_description else "")
        ])
    exceptions = sections.get("exceptions", "").strip()
    if exceptions:
        rendered.extend(["", "**Exceptions**", "", exceptions])
    return "\n".join(rendered).strip()


def _overview_prompt(class_summaries: list[dict]) -> str:
    context = "\n".join(
        (
            f"- {item['identity']}: {item['summary']}"
            + (
                f" Evidence: {item['evidence']}"
                if item.get("evidence")
                else ""
            )
        )
        for item in class_summaries
    )
    bounded_context, complete = _bounded_source(
        context,
        MAX_OVERVIEW_CONTEXT_CHARS
    )
    completeness_note = (
        "All collected class summaries are included."
        if complete
        else "The overview evidence is truncated; do not imply completeness."
    )
    return f"""Write a concise repository overview in Markdown using only the
class summaries and evidence below. Do not invent system purpose, business
rules, APIs, or behavior. Do not claim completeness when evidence is partial.
Return only the overview text, without a heading.

Evidence completeness: {completeness_note}
Class summaries:
{bounded_context}
"""


def _default_target(full_analysis: dict, coverage: dict) -> str:
    targets = coverage.get("proposed_documentation_targets", [])
    if len(targets) == 1:
        return targets[0]
    markdown_files = [
        item for item in full_analysis.get("documentation_files", [])
        if Path(item).suffix.lower() == ".md"
    ]
    empty_findings = coverage.get("empty_documentation_findings", [])
    empty_targets = sorted({
        item["documentation_target"]
        for item in empty_findings
        if item.get("documentation_target")
        and Path(item["documentation_target"]).suffix.lower() == ".md"
    })
    if len(empty_targets) == 1:
        return empty_targets[0]
    if len(markdown_files) == 1:
        return markdown_files[0]
    return "docs/API.md"


def _identity_payload(item: dict, kind: str, name: str) -> dict:
    identity = item.get("symbol_identity")
    if isinstance(identity, dict):
        source_file = (item.get("source_file") or "").replace("\\", "/")
        identity_file = identity.get("source_file")
        if (
            not isinstance(identity_file, str)
            or Path(identity_file).is_absolute()
            or ".." in Path(identity_file).parts
            or identity_file.replace("\\", "/") != source_file
        ):
            raise ValueError(
                "Symbol identity must use its repository-relative source file."
            )
        if identity.get("kind") != kind or identity.get("name") != name:
            raise ValueError("Symbol identity does not match the generated symbol.")
        return identity
    source_file = item.get("source_file", "")
    package = item.get("package")
    class_name = item.get("class", "")
    qualified_class = f"{package}.{class_name}" if package else class_name
    return {
        "source_file": source_file.replace("\\", "/"),
        "qualified_class": qualified_class,
        "kind": kind,
        "name": name,
        "parameter_types": [
            parameter.get("type") or "?"
            for parameter in item.get("parameters", [])
        ]
    }


def _identity_marker(identity: dict) -> str:
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _anchor(kind: str, identity: dict) -> str:
    return f"{kind}-{_identity_marker(identity)}"


def _validate_generated_markdown(
    markdown: str,
    generated_classes: list[dict],
    generated_methods: list[dict],
    generated_constructors: list[dict]
) -> None:
    if re.search(r"\b[A-Za-z]:[\\/]|\\\\[^\\]+\\|(?<![\w`])/(?:Users|home|tmp|workspace)/", markdown):
        raise ValueError(
            "Generated Markdown contains an absolute local filesystem path."
        )
    markers = re.findall(r"<!-- docguard:symbol:([a-f0-9]{16}) -->", markdown)
    if len(markers) != len(set(markers)):
        raise ValueError("Generated Markdown contains duplicate symbol identities.")
    anchors = re.findall(r'<a id="([^"]+)"></a>', markdown)
    if len(anchors) != len(set(anchors)):
        raise ValueError("Generated Markdown contains duplicate anchors.")
    toc_targets = re.findall(r"\]\(#([^)]+)\)", markdown)
    if any(target not in anchors for target in toc_targets):
        raise ValueError("Generated Markdown contains an invalid table-of-contents link.")

    heading_level = 0
    for heading in re.finditer(r"(?m)^(#{1,6})\s+.+$", markdown):
        level = len(heading.group(1))
        if heading_level and level > heading_level + 1:
            raise ValueError("Generated Markdown has an invalid heading hierarchy.")
        heading_level = level

    fence_character = None
    fence_length = 0
    for line in markdown.splitlines():
        fence = re.match(r"^[ \t]*(`{3,}|~{3,})", line)
        if fence is None:
            continue
        marker = fence.group(1)
        if fence_character is None:
            fence_character = marker[0]
            fence_length = len(marker)
        elif marker[0] == fence_character and len(marker) >= fence_length:
            fence_character = None
            fence_length = 0
    if fence_character is not None:
        raise ValueError("Generated Markdown contains an unbalanced code fence.")

    expected_symbols = set()
    expected_files = set()
    expected_classes = set()
    expected_headings = []
    expected_class_headings = set()
    for kind, items, name_key in (
        ("class", generated_classes, "class"),
        ("method", generated_methods, "method"),
        ("constructor", generated_constructors, "name")
    ):
        for item in items:
            source_file = item.get("source_file", "")
            if not source_file or Path(source_file).is_absolute() or ".." in Path(
                source_file
            ).parts:
                raise ValueError("Generated symbols must use repository-relative paths.")
            expected_files.add(source_file.replace("\\", "/"))
            identity = _identity_payload(item, kind, item.get(name_key, ""))
            expected_symbols.add(_identity_marker(identity))
            if kind == "class":
                package = item.get("package")
                qualified_name = (
                    f"{package}.{item.get('class')}"
                    if package
                    else item.get("class", "")
                )
                expected_headings.append(
                    f"#### {item.get('kind', 'class')} {qualified_name} — "
                    f"`{source_file}`"
                )
                expected_class_headings.add(expected_headings[-1])
            else:
                heading_kind = "Method" if kind == "method" else "Constructor"
                expected_headings.append(
                    f"##### {heading_kind}: `{item.get('signature')}`"
                )
                class_identity = item.get("class_symbol_identity")
                if class_identity:
                    expected_symbols.add(_identity_marker(class_identity))
                else:
                    class_identity = {
                        "source_file": source_file.replace("\\", "/"),
                        "qualified_class": (
                            f"{item['package']}.{item['class']}"
                            if item.get("package")
                            else item.get("class", "")
                        ),
                        "kind": "class",
                        "name": item.get("class", ""),
                        "parameter_types": []
                    }
                    expected_classes.add(_identity_marker(class_identity))
                class_package = item.get("package")
                class_name = item.get("class", "")
                class_qualified_name = (
                    f"{class_package}.{class_name}"
                    if class_package
                    else class_name
                )
                expected_class_headings.add(
                    f"#### {item.get('class_kind', 'class')} "
                    f"{class_qualified_name} — `{source_file}`"
                )
    if set(markers) != expected_symbols | expected_classes:
        raise ValueError("Generated Markdown contains unexpected or missing symbol identities.")
    for source_file in expected_files:
        if f"### Source file: `{source_file}`" not in markdown:
            raise ValueError(
                f"Generated Markdown is missing source file section '{source_file}'."
            )
    for heading in expected_headings + sorted(expected_class_headings):
        if heading not in markdown:
            raise ValueError(
                f"Generated Markdown is missing expected symbol heading '{heading}'."
            )


def _render_markdown(
    overview: str | None,
    generated_classes: list[dict],
    generated_methods: list[dict],
    generated_constructors: list[dict],
    coverage_classes: list[dict]
) -> str:
    generated_class_by_key = {
        (item["source_file"], item["class"]): item
        for item in generated_classes
    }
    methods_by_key = {}
    constructors_by_key = {}
    for item in generated_methods:
        methods_by_key.setdefault(
            (item["source_file"], item["class"]),
            []
        ).append(item)
    for item in generated_constructors:
        constructors_by_key.setdefault(
            (item["source_file"], item["class"]),
            []
        ).append(item)

    classes_by_file = {}
    for class_result in coverage_classes:
        key = (class_result.get("source_file"), class_result.get("class"))
        if not (
            key in generated_class_by_key
            or methods_by_key.get(key)
            or constructors_by_key.get(key)
        ):
            continue
        classes_by_file.setdefault(key[0], []).append(class_result)

    lines = ["# Repository Documentation"]
    if overview:
        lines.extend(["", "## Overview", "", overview.strip()])

    lines.extend(["", "## Table of Contents"])
    for source_file in sorted(item for item in classes_by_file if item):
        file_identity = {
            "source_file": source_file.replace("\\", "/"),
            "kind": "source_file"
        }
        lines.append(
            f"- [`{source_file}`](#{_anchor('source', file_identity)})"
        )
        for class_result in sorted(
            classes_by_file[source_file],
            key=lambda item: (
                item.get("start_line") or 0,
                item.get("class") or ""
            )
        ):
            class_identity = class_result.get("symbol_identity") or _identity_payload(
                class_result,
                "class",
                class_result.get("class", "")
            )
            package = class_result.get("package")
            qualified_name = (
                f"{package}.{class_result['class']}"
                if package
                else class_result["class"]
            )
            lines.append(
                f"  - [{class_result.get('kind', 'class')} "
                f"{qualified_name}](#{_anchor('class', class_identity)})"
            )

    lines.extend(["", "## Source Files"])
    for source_file in sorted(item for item in classes_by_file if item):
        file_identity = {
            "source_file": source_file.replace("\\", "/"),
            "kind": "source_file"
        }
        lines.extend([
            "",
            f'<a id="{_anchor("source", file_identity)}"></a>',
            f"### Source file: `{source_file}`",
            ""
        ])
        file_classes = classes_by_file[source_file]
        package = next(
            (item.get("package") for item in file_classes if item.get("package")),
            None
        )
        lines.append(f"**Package:** `{package or '(default package)'}`")

        for class_result in sorted(
            file_classes,
            key=lambda item: (
                item.get("start_line") or 0,
                item.get("class") or ""
            )
        ):
            class_name = class_result.get("class")
            class_key = (source_file, class_name)
            class_item = generated_class_by_key.get(class_key)
            class_identity = class_result.get("symbol_identity") or _identity_payload(
                class_result,
                "class",
                class_name or ""
            )
            class_identity = dict(class_identity)
            class_identity["kind"] = "class"
            package = class_result.get("package")
            qualified_name = (
                f"{package}.{class_name}" if package else class_name
            )
            class_kind = class_result.get("kind", "class")
            lines.extend([
                "",
                f"<!-- docguard:symbol:{_identity_marker(class_identity)} -->",
                f'<a id="{_anchor("class", class_identity)}"></a>',
                f"#### {class_kind} {qualified_name} — `{source_file}`",
                ""
            ])
            if class_item:
                lines.extend([
                    class_item["description"].strip(),
                    "",
                    "**Source**",
                    f"- `{source_file}` lines "
                    f"{class_item.get('start_line')}–{class_item.get('end_line')}"
                ])
            else:
                lines.append(
                    "Class documentation already exists; only missing "
                    "symbol sections are previewed."
                )

            for constructor in sorted(
                constructors_by_key.get(class_key, []),
                key=lambda item: (
                    item.get("start_line") or 0,
                    item.get("signature") or ""
                )
            ):
                identity = _identity_payload(
                    constructor,
                    "constructor",
                    constructor.get("name", "")
                )
                lines.extend([
                    "",
                    f"<!-- docguard:symbol:{_identity_marker(identity)} -->",
                    f"##### Constructor: `{constructor['signature']}`",
                    "",
                    constructor["documentation"].strip(),
                    "",
                    "**Source**",
                    f"- `{source_file}` lines "
                    f"{constructor.get('start_line')}–{constructor.get('end_line')}"
                ])

            for method in sorted(
                methods_by_key.get(class_key, []),
                key=lambda item: (
                    item.get("start_line") or 0,
                    item.get("signature") or ""
                )
            ):
                identity = _identity_payload(
                    method,
                    "method",
                    method.get("method", "")
                )
                lines.extend([
                    "",
                    f"<!-- docguard:symbol:{_identity_marker(identity)} -->",
                    f"##### Method: `{method['signature']}`",
                    "",
                    method["documentation"].strip(),
                    "",
                    "**Source**",
                    f"- `{source_file}` lines "
                    f"{method.get('start_line')}–{method.get('end_line')}"
                ])
                if not method.get("source_context_complete", True):
                    lines.append(
                        "- Implementation context was truncated; review the "
                        "complete source before approval."
                    )

    if not generated_classes and not generated_methods and not generated_constructors:
        lines.extend(["", "No missing class, constructor, or method documentation was found."])
    return "\n".join(lines).rstrip() + "\n"


@timed("documentation.generate_full")
@generation_deadline
def generate_full_documentation(
    repository_path: str,
    target_documentation_file: str | None = None,
    include_repository_overview: bool = True,
    max_methods: int | None = None
) -> dict:
    repository_root = Path(repository_path).expanduser().resolve()
    if not repository_root.exists():
        raise FileNotFoundError("Repository path does not exist.")
    if not repository_root.is_dir():
        raise NotADirectoryError("Repository path must be a directory.")

    full_analysis = analyze_full_repository(str(repository_root))
    for file_info in full_analysis.get("files", []):
        if file_info.get("file"):
            file_info["file"] = file_info["file"].replace("\\", "/")
    full_analysis["documentation_files"] = [
        item.replace("\\", "/")
        for item in full_analysis.get("documentation_files", [])
    ]
    coverage = analyze_documentation_coverage(
        str(repository_root),
        full_analysis
    )
    documentation_target = (
        target_documentation_file
        or _default_target(full_analysis, coverage)
    )
    target_path = _relative_path(repository_root, documentation_target)
    if target_path.suffix.lower() != ".md":
        raise ValueError("target_documentation_file must have a .md extension.")
    if target_path.exists():
        target_hash_at_generation = hashlib.sha256(
            target_path.read_bytes()
        ).hexdigest()
    else:
        target_hash_at_generation = "__missing__"

    errors = [
        *full_analysis.get("errors", []),
        *coverage.get("errors", [])
    ]
    errors.extend({
        "stage": "documentation_coverage",
        "file": item.get("source_file"),
        "message": (
            f"{item.get('class')} has {item.get('coverage')} documentation "
            "mapping; generation was skipped to avoid duplicating uncertain content."
        )
    } for item in coverage.get("classes", [])
        if item.get("coverage") in {"ambiguous", "unsupported"})

    generated_classes = []
    generated_methods = []
    generated_constructors = []
    provider_state: dict[str, str] = {}
    skipped_documented_methods = []
    skipped_documented_constructors = []
    class_summaries = []
    source_hashes = {}
    retrieval_state = {
        "strategy": "repository_scoped_chromadb_with_local_markdown_fallback",
        "vector_store_used": False,
        "repository_scoped": True,
        "fallback_used": False,
        "fallback_count": 0,
        "query_count": 0,
        "retrieved_chunks": 0,
        "indexing": None,
        "errors": []
    }
    file_results_by_path = {
        item.get("file"): item
        for item in full_analysis.get("files", [])
    }
    classes_by_file = {}
    for class_result in coverage.get("classes", []):
        classes_by_file.setdefault(
            class_result.get("source_file"),
            []
        ).append(class_result)

    for class_result in coverage.get("classes", []):
        for method in class_result.get("methods", []):
            if method.get("coverage") == "documented":
                skipped_documented_methods.append({
                    "source_file": class_result.get("source_file"),
                    "class": class_result.get("class"),
                    "signature": method.get("signature"),
                    "documentation_file": method.get("documentation_file")
                })
        for constructor in class_result.get("constructors", []):
            if constructor.get("coverage") == "documented":
                skipped_documented_constructors.append({
                    "source_file": class_result.get("source_file"),
                    "class": class_result.get("class"),
                    "signature": constructor.get("signature"),
                    "documentation_file": constructor.get("documentation_file")
                })

    missing_methods = [
        (class_result, method)
        for class_result in coverage.get("classes", [])
        if class_result.get("coverage") not in {"ambiguous", "unsupported"}
        for method in class_result.get("methods", [])
        if method.get("coverage") == "missing"
    ]
    selected_methods = missing_methods
    if max_methods is not None:
        selected_methods = missing_methods[:max_methods]
        if len(selected_methods) < len(missing_methods):
            errors.append({
                "stage": "method_limit",
                "file": None,
                "message": (
                    f"Generated {len(selected_methods)} of "
                    f"{len(missing_methods)} missing methods because "
                    "max_methods was reached."
                )
            })

    missing_classes = [
        class_result
        for class_result in coverage.get("classes", [])
        if class_result.get("coverage") == "missing"
    ]

    missing_class_keys = {
        (item.get("source_file"), item.get("class"))
        for item in missing_classes
    }
    selected_methods_by_class = {}
    for class_result, method in selected_methods:
        selected_methods_by_class.setdefault(
            (class_result.get("source_file"), class_result.get("class")),
            []
        ).append((class_result, method))

    for file_info in full_analysis.get("files", []):
        source_file = file_info.get("file")
        class_results = classes_by_file.get(source_file, [])
        if not source_file or not class_results:
            continue

        source, class_nodes, source_hash, source_error = _read_source_file(
            repository_root,
            source_file
        )
        if source_error:
            errors.append(source_error)
            continue
        if source is None or class_nodes is None:
            errors.append({
                "stage": "source_read",
                "file": source_file,
                "message": "Java source could not be decoded."
            })
            continue
        if source_hash:
            source_hashes[source_file] = source_hash

        for class_result in class_results:
            class_name = class_result.get("class")
            class_key = (source_file, class_name)
            class_node = class_nodes.get(class_name)
            if class_node is not None:
                class_result["kind"] = class_node["kind"]
                class_result["start_line"] = class_node["start_line"]
                class_result["end_line"] = class_node["end_line"]
            generated_description = None

            if class_key in missing_class_keys:
                if class_node is None:
                    errors.append({
                        "stage": "class_context",
                        "file": source_file,
                        "class": class_name,
                        "message": (
                            "Parsed class source context is unavailable; "
                            "class documentation was not generated."
                        )
                    })
                else:
                    existing_docs = _safe_class_documentation(
                        repository_root,
                        class_result.get("documentation_file"),
                        class_result,
                        errors,
                        source_file
                    )
                    existing_docs = _generation_documentation_context(
                        repository_root,
                        (
                            f"Java class {class_name}, source file "
                            f"{source_file}, full documentation generation"
                        ),
                        existing_docs,
                        retrieval_state
                    )
                    class_context, class_context_complete = (
                        _class_implementation_context(
                            source,
                            class_result,
                            class_node
                        )
                    )
                    if (
                        class_context.strip()
                        == class_node.get("declaration", "").strip()
                        and not class_result.get("comment")
                    ):
                        errors.append({
                            "stage": "class_context",
                            "file": source_file,
                            "class": class_name,
                            "message": (
                                "No extracted method implementation or "
                                "class comment provides evidence for class "
                                "documentation."
                            )
                        })
                    else:
                        prompt = _class_prompt(
                            file_info,
                            class_result,
                            class_context,
                            existing_docs,
                            class_context_complete
                        )
                        generated_description, error_message = _call_model(
                            prompt,
                            "class_generation",
                            class_name,
                            provider_state
                        )
                        if error_message:
                            errors.append({
                                "stage": "class_generation",
                                "file": source_file,
                                "class": class_name,
                                "message": error_message
                            })
                            generated_description = None
                        else:
                            generated_classes.append({
                                "source_file": source_file,
                                "package": class_result.get("package"),
                                "class": class_name,
                                "kind": class_result.get("kind", "class"),
                                "identity": _class_identity(
                                    file_info,
                                    class_result
                                ),
                                "symbol_identity": class_result.get(
                                    "symbol_identity"
                                ),
                                "description": generated_description,
                                "start_line": class_node["start_line"],
                                "end_line": class_node["end_line"],
                                "source_context_complete": (
                                    class_context_complete
                                )
                            })
                            if not class_context_complete:
                                errors.append({
                                    "stage": "class_context",
                                    "file": source_file,
                                    "class": class_name,
                                    "message": (
                                        "Class source context was "
                                        "truncated; generated class "
                                        "description requires review."
                                    )
                                })

            for selected_class, method in selected_methods_by_class.get(
                class_key,
                []
            ):
                method_source, source_complete = _method_source(
                    source,
                    method
                )
                if method_source is None:
                    errors.append({
                        "stage": "method_context",
                        "file": source_file,
                        "class": class_name,
                        "method": method.get("signature"),
                        "message": (
                            "Method source line range is unavailable or "
                            "invalid."
                        )
                    })
                    continue

                existing_docs = _safe_class_documentation(
                    repository_root,
                    selected_class.get("documentation_file"),
                    selected_class,
                    errors,
                    source_file
                )
                existing_docs = _generation_documentation_context(
                    repository_root,
                    (
                        f"Java class {class_name}, method "
                        f"{method.get('signature')}, source file "
                        f"{source_file}, documentation for a source change"
                    ),
                    existing_docs,
                    retrieval_state
                )
                prompt = _method_prompt(
                    file_info,
                    selected_class,
                    method,
                    method_source,
                    source_complete,
                    existing_docs
                )
                documentation, error_message = _call_model(
                    prompt,
                    "method_generation",
                    f"{method.get('name')}({', '.join(
                        item.get('type') or '?'
                        for item in method.get('parameters', [])
                    )})",
                    provider_state
                )
                if error_message:
                    errors.append({
                        "stage": "method_generation",
                        "file": source_file,
                        "class": class_name,
                        "method": method.get("signature"),
                        "message": error_message
                    })
                    continue

                generated_methods.append({
                    "source_file": source_file,
                    "package": selected_class.get("package"),
                    "class": class_name,
                    "signature": method.get("signature"),
                    "method": method.get("name"),
                    "return_type": method.get("return_type"),
                    "parameters": method.get("parameters", []),
                    "documentation": _format_symbol_documentation(
                        documentation,
                        method.get("parameters", []),
                        method.get("return_type")
                    ),
                    "start_line": method.get("start_line"),
                    "end_line": method.get("end_line"),
                    "source_context_complete": source_complete,
                    "symbol_identity": method.get("symbol_identity"),
                    "class_symbol_identity": selected_class.get(
                        "symbol_identity"
                    ),
                    "class_kind": selected_class.get("kind", "class"),
                    "class_start_line": selected_class.get("start_line"),
                    "class_end_line": selected_class.get("end_line")
                })
                if not source_complete:
                    errors.append({
                        "stage": "method_context",
                        "file": source_file,
                        "class": class_name,
                        "method": method.get("signature"),
                        "message": (
                            "Method context was truncated; generated "
                            "documentation must be reviewed against the "
                            "complete implementation."
                        )
                    })

            for constructor in class_result.get("constructors", []):
                if constructor.get("coverage") != "missing":
                    continue
                constructor_source, source_complete = _method_source(
                    source,
                    constructor
                )
                if constructor_source is None:
                    errors.append({
                        "stage": "constructor_context",
                        "file": source_file,
                        "class": class_name,
                        "constructor": constructor.get("signature"),
                        "message": (
                            "Constructor source line range is unavailable or "
                            "invalid."
                        )
                    })
                    continue
                if constructor.get("comment"):
                    documentation = constructor["comment"]
                    error_message = None
                else:
                    existing_docs = _safe_class_documentation(
                        repository_root,
                        class_result.get("documentation_file"),
                        class_result,
                        errors,
                        source_file
                    )
                    existing_docs = _generation_documentation_context(
                        repository_root,
                        (
                            f"Java constructor {constructor.get('signature')}, "
                            f"class {class_name}, source file {source_file}"
                        ),
                        existing_docs,
                        retrieval_state
                    )
                    prompt = _constructor_prompt(
                        file_info,
                        class_result,
                        constructor,
                        constructor_source,
                        source_complete,
                        existing_docs
                    )
                    documentation, error_message = _call_model(
                        prompt,
                        "constructor_generation",
                        constructor.get("signature"),
                        provider_state
                    )
                if error_message:
                    errors.append({
                        "stage": "constructor_generation",
                        "file": source_file,
                        "class": class_name,
                        "constructor": constructor.get("signature"),
                        "message": error_message
                    })
                    continue
                generated_constructors.append({
                    "source_file": source_file,
                    "package": class_result.get("package"),
                    "class": class_name,
                    "name": constructor.get("name"),
                    "signature": constructor.get("signature"),
                    "parameters": constructor.get("parameters", []),
                    "documentation": _format_symbol_documentation(
                        documentation,
                        constructor.get("parameters", []),
                        constructor=True
                    ),
                    "start_line": constructor.get("start_line"),
                    "end_line": constructor.get("end_line"),
                    "source_context_complete": source_complete,
                    "symbol_identity": constructor.get("symbol_identity"),
                    "class_symbol_identity": class_result.get(
                        "symbol_identity"
                    ),
                    "class_kind": class_result.get("kind", "class"),
                    "class_start_line": class_result.get("start_line"),
                    "class_end_line": class_result.get("end_line"),
                    "compact": constructor.get("compact", False)
                })
                if not source_complete:
                    errors.append({
                        "stage": "constructor_context",
                        "file": source_file,
                        "class": class_name,
                        "constructor": constructor.get("signature"),
                        "message": (
                            "Constructor context was truncated; review the "
                            "complete source before approval."
                        )
                    })

            implementation_evidence = _class_implementation_evidence(
                source,
                class_result
            )
            has_implementation_evidence = (
                implementation_evidence
                != "(No method implementation evidence was extracted.)"
            )
            if has_implementation_evidence or class_result.get("comment"):
                class_summaries.append({
                    "identity": _class_identity(file_info, class_result),
                    "summary": (
                        generated_description
                        or class_result.get("comment")
                        or "Implementation evidence is provided below."
                    ),
                    "evidence": (
                        f"{_signature_context(class_result)}\n"
                        f"Implementation evidence:\n"
                        f"{implementation_evidence}"
                    )
                })

    overview = None
    if include_repository_overview:
        if class_summaries:
            overview, overview_error = _call_model(
                _overview_prompt(class_summaries),
                "overview_generation",
                provider_state=provider_state
            )
            if overview_error:
                errors.append({
                    "stage": "overview_generation",
                    "file": None,
                    "message": overview_error
                })
        else:
            errors.append({
                "stage": "overview_generation",
                "file": None,
                "message": (
                    "No source-backed class summaries were available for "
                    "repository overview generation."
                )
            })

    has_generated_content = bool(
        generated_classes or generated_methods or generated_constructors or overview
    )
    has_generation_errors = bool(errors)
    missing_constructors = [
        constructor
        for class_result in coverage.get("classes", [])
        for constructor in class_result.get("constructors", [])
        if constructor.get("coverage") == "missing"
    ]
    no_missing_documentation = not (
        missing_classes or missing_methods or missing_constructors
    )
    if (
        no_missing_documentation
        and not include_repository_overview
        and not has_generated_content
        and not has_generation_errors
    ):
        generation_status = "partial" if has_generation_errors else "complete"
        generated_markdown = (
            "# Repository Documentation\n\n"
            "No missing class, constructor, or method documentation was found.\n"
        )
    elif not has_generated_content:
        generation_status = "failed"
        generated_markdown = None
        if not errors:
            errors.append({
                "stage": "generation",
                "file": None,
                "message": "No source-backed documentation could be generated."
            })
    else:
        generation_status = (
            "partial" if has_generation_errors else "complete"
        )
        generated_markdown = _render_markdown(
            overview,
            generated_classes,
            generated_methods,
            generated_constructors,
            coverage.get("classes", [])
        )
        try:
            _validate_generated_markdown(
                generated_markdown,
                generated_classes,
                generated_methods,
                generated_constructors
            )
        except ValueError as error:
            errors.append({
                "stage": "markdown_validation",
                "file": documentation_target,
                "message": str(error)
            })
            generation_status = "failed"
            generated_markdown = None

    return {
        "repository": full_analysis.get("repository"),
        "documentation_target": documentation_target,
        "generated_markdown": generated_markdown,
        "generated_classes": generated_classes,
        "generated_methods": generated_methods,
        "generated_constructors": generated_constructors,
        "skipped_documented_methods": skipped_documented_methods,
        "skipped_documented_constructors": skipped_documented_constructors,
        "repository_overview": overview,
        "errors": errors,
        "generation_status": generation_status,
        "source_hashes": source_hashes,
        "target_hash_at_generation": target_hash_at_generation,
        "ambiguous_documentation_mappings": coverage.get(
            "ambiguous_mappings",
            []
        ),
        "retrieval": retrieval_state,
        "context_limits": {
            "method_source_characters": MAX_METHOD_SOURCE_CHARS,
            "class_source_characters": MAX_CLASS_SOURCE_CHARS,
            "retrieved_document_characters": MAX_RETRIEVED_DOCUMENT_CHARS,
            "overview_context_characters": MAX_OVERVIEW_CONTEXT_CHARS
        }
    }
