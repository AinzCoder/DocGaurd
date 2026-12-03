import hashlib
import json
import re
import tempfile
from pathlib import Path

from documentation_analysis.documentation_coverage import (
    _class_title_matches,
    _description_has_content,
    _is_constructor_heading_scope,
    _is_method_heading_scope,
    _parse_headings,
    _signature_parameter_types
)


class AmbiguousDocumentationMapping(ValueError):
    pass


def _headings(content: str) -> list[dict]:
    return _parse_headings(content, "")


def _class_heading_matches(title: str, class_item: dict) -> bool:
    title = re.sub(
        r"^(?:class|interface|enum|record|annotation)\s+",
        "",
        title.strip(),
        flags=re.IGNORECASE
    )
    class_name = class_item["class"]
    package_name = class_item.get("package")
    candidates = {class_name, class_item.get("identity", "")}
    if package_name:
        candidates.add(f"{package_name}.{class_name}")
    return title.strip() in candidates or _class_title_matches(
        title.strip(),
        {"name": class_name, "package": package_name},
        class_item.get("source_file", "")
    )


def _heading_prefix_start(content: str, heading_start: int) -> int:
    match = re.search(
        r"(?s)(?:[ \t\r\n]*(?:<!-- docguard:symbol:[0-9a-f]{16} -->|"
        r'<a id="(?:source|class)-[0-9a-f]{16}"></a>))+[ \t\r\n]*$',
        content[:heading_start]
    )
    return match.start() if match else heading_start


def _class_section(
    content: str,
    class_item: dict
) -> tuple[dict | None, list[dict], int]:
    headings = _headings(content)
    matches = [
        heading for heading in headings
        if _class_heading_matches(heading["title"], class_item)
    ]
    if len(matches) > 1:
        raise AmbiguousDocumentationMapping(
            f"Multiple documentation sections match class "
            f"'{class_item['class']}'."
        )
    if not matches:
        return None, headings, len(content)

    class_heading = matches[0]
    section_end = len(content)
    for heading in headings:
        if (
            heading["start"] > class_heading["start"]
            and heading["level"] <= class_heading["level"]
        ):
            section_end = _heading_prefix_start(content, heading["start"])
            break
    children = [
        heading for heading in headings
        if class_heading["start"] < heading["start"] < section_end
        and heading["level"] > class_heading["level"]
    ]
    return class_heading, children, section_end


def _method_types(title: str, method_name: str):
    return _signature_parameter_types(title, method_name)


def _has_method_heading(
    content: str,
    class_heading: dict,
    class_children: list[dict],
    section_end: int,
    method_item: dict,
    class_item: dict
) -> bool:
    signature = method_item.get("signature", "")
    match = re.match(r"^([A-Za-z_$][\w$]*)\s*\((.*)\)$", signature)
    if match is None:
        raise ValueError(
            f"Generated method signature is invalid: {signature!r}."
        )
    method_name = match.group(1)
    expected_types = _method_types(signature, method_name)
    if expected_types is None:
        raise ValueError(
            f"Generated method signature is invalid: {signature!r}."
        )

    matching = []
    ancestors = []
    for heading in class_children:
        if heading["level"] <= class_heading["level"]:
            continue
        while ancestors and ancestors[-1]["level"] >= heading["level"]:
            ancestors.pop()
        if not _is_method_heading_scope(ancestors):
            ancestors.append(heading)
            continue
        heading_title = heading["title"]
        if heading_title.startswith("Constructor: "):
            ancestors.append(heading)
            continue
        if heading_title.startswith("Method: "):
            heading_title = heading_title[len("Method: "):]
        heading_types = _signature_parameter_types(
            heading_title, method_name,
            class_item.get("class"), class_item.get("package")
        )
        if heading_types is not None and tuple(heading_types) == tuple(
            expected_types
        ):
            matching.append(heading)
        ancestors.append(heading)
    if len(matching) > 1:
        raise AmbiguousDocumentationMapping(
            f"Multiple documentation headings match method '{signature}'."
        )
    return bool(matching)


def _identity_marker(item: dict, kind: str, name: str) -> str:
    identity = item.get("symbol_identity")
    if not isinstance(identity, dict):
        source_file = (item.get("source_file") or "").replace("\\", "/")
        package = item.get("package")
        class_name = item.get("class", "")
        parameters = item.get("parameters", [])
        parameter_types = [
            parameter.get("type") or "?"
            for parameter in parameters
        ]
        if not parameter_types and kind in {"method", "constructor"}:
            parsed_types = _signature_parameter_types(
                item.get("signature", ""),
                name
            )
            if parsed_types is not None:
                parameter_types = parsed_types
        identity = {
            "source_file": source_file,
            "qualified_class": (
                f"{package}.{class_name}" if package else class_name
            ),
            "kind": kind,
            "name": name,
            "parameter_types": parameter_types
        }
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _validate_record_identity(
    item: dict,
    kind: str,
    name: str,
    identity_key: str = "symbol_identity"
) -> None:
    identity = item.get(identity_key)
    if not isinstance(identity, dict):
        return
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


def _anchor_id(prefix: str, identity: dict) -> str:
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True
    )
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _ensure_toc(content: str, class_items: list[dict], source_files: list[dict] | None = None) -> str:
    source_references = {}
    class_references = {}
    for item in source_files or []:
        source_file = item["source_file"].replace("\\", "/")
        source_anchor = _anchor_id("source", {"source_file": source_file, "kind": "source_file"})
        source_references[source_file] = f"- [`{source_file}`](#{source_anchor})"
    for item in class_items:
        source_file = item.get("source_file", "").replace("\\", "/")
        class_name = item.get("class", "")
        package = item.get("package")
        class_identity = item.get("class_symbol_identity")
        if class_identity is None and item.get("kind", "class") == "class":
            class_identity = item.get("symbol_identity")
        if not isinstance(class_identity, dict):
            class_identity = {
                "source_file": source_file,
                "qualified_class": (
                    f"{package}.{class_name}" if package else class_name
                ),
                "kind": "class",
                "name": class_name,
                "parameter_types": []
            }
        source_identity = {
            "source_file": source_file,
            "kind": "source_file"
        }
        source_anchor = _anchor_id("source", source_identity)
        class_anchor = _anchor_id("class", class_identity)
        qualified_name = f"{package}.{class_name}" if package else class_name
        source_references[source_file] = (
            f"- [`{source_file}`](#{source_anchor})"
        )
        class_references[source_file, class_name] = (
            f"  - [{item.get('kind', item.get('class_kind', 'class'))} "
            f"{qualified_name}]"
            f"(#{class_anchor})"
        )

    for item in class_items:
        source_file = item.get("source_file", "").replace("\\", "/")
        source_identity = {
            "source_file": source_file,
            "kind": "source_file"
        }
        source_anchor = _anchor_id("source", source_identity)
        source_heading = f"### Source file: `{item.get('source_file')}`"
        source_heading_plain = f"Source file: {item.get('source_file')}"
        source_match = next(
            (
                heading for heading in _headings(content)
                if heading["level"] == 3
                and heading["title"] == source_heading_plain
            ),
            None
        )
        if source_match is not None and f'<a id="{source_anchor}"></a>' not in content:
            content = (
                content[:source_match["start"]]
                + f'<a id="{source_anchor}"></a>\n'
                + content[source_match["start"]:]
            )
        elif source_match is None and f'<a id="{source_anchor}"></a>' not in content:
            class_heading, _, _ = _class_section(
                content,
                {
                    **item,
                    "class": item.get("class"),
                    "source_file": item.get("source_file")
                }
            )
            if class_heading is not None:
                content = (
                    content[:class_heading["start"]]
                    + f'<a id="{source_anchor}"></a>\n'
                    + content[class_heading["start"]:]
                )

        class_item = {
            **item,
            "class": item.get("class"),
            "source_file": item.get("source_file")
        }
        class_heading, _, _ = _class_section(content, class_item)
        class_identity = item.get("class_symbol_identity")
        if class_identity is None and item.get("kind", "class") == "class":
            class_identity = item.get("symbol_identity")
        if not isinstance(class_identity, dict):
            package = item.get("package")
            class_identity = {
                "source_file": source_file,
                "qualified_class": (
                    f"{package}.{item.get('class')}"
                    if package
                    else item.get("class", "")
                ),
                "kind": "class",
                "name": item.get("class", ""),
                "parameter_types": []
            }
        class_anchor = _anchor_id("class", class_identity)
        if class_heading is not None and f'<a id="{class_anchor}"></a>' not in content:
            content = (
                content[:class_heading["start"]]
                + f'<a id="{class_anchor}"></a>\n'
                + content[class_heading["start"]:]
            )

    toc_heading = next(
        (
            heading for heading in _headings(content)
            if heading["level"] == 2
            and heading["title"].casefold() == "table of contents"
        ),
        None
    )
    toc_lines = ["<!-- docguard:toc:start -->"]
    for source_file in sorted(source_references):
        toc_lines.append(source_references[source_file])
        toc_lines.extend(
            class_references[key]
            for key in sorted(class_references)
            if key[0] == source_file
        )
    toc_lines.append("<!-- docguard:toc:end -->")
    managed_toc = "\n".join(toc_lines)
    if toc_heading is None:
        title_heading = next(
            (
                heading for heading in _headings(content)
                if heading["level"] == 1
            ),
            None
        )
        toc_block = "## Table of Contents\n\n" + managed_toc
        overview_heading = next((
            heading for heading in _headings(content)
            if heading["level"] == 2 and heading["title"].casefold() == "overview"
        ), None)
        if overview_heading is not None:
            insertion = next((
                heading["start"] for heading in _headings(content)
                if heading["start"] > overview_heading["start"] and heading["level"] <= 2
            ), len(content))
            return (
                content[:insertion].rstrip() + "\n\n" + toc_block + "\n\n"
                + content[insertion:].lstrip("\r\n")
            ).rstrip() + "\n"
        if title_heading is None:
            return _append_block(content, toc_block)
        return (
            content[:title_heading["end"]].rstrip()
            + "\n\n"
            + toc_block
            + "\n\n"
            + content[title_heading["end"]:].lstrip("\r\n")
        )

    existing_section_end = len(content)
    for heading in _headings(content):
        if (
            heading["start"] > toc_heading["start"]
            and heading["level"] <= toc_heading["level"]
        ):
            existing_section_end = heading["start"]
            break
    existing_section = content[toc_heading["end"]:existing_section_end]
    existing_section = re.sub(
        r"(?ms)^[ \t]*<!-- docguard:toc:start -->.*?"
        r"^[ \t]*<!-- docguard:toc:end -->[ \t]*\r?\n?",
        "", existing_section
    )
    legacy_lines = set(source_references.values()) | set(class_references.values())
    existing_section = "\n".join(
        line for line in existing_section.splitlines() if line not in legacy_lines
    )
    preserved = existing_section.strip()
    return (
        content[:toc_heading["end"]].rstrip()
        + "\n\n"
        + (preserved + "\n\n" if preserved else "")
        + managed_toc
        + "\n\n"
        + content[existing_section_end:].lstrip("\r\n")
    )


def _append_source_file_section(content: str, source_file: str) -> str:
    title = f"Source file: {source_file}"
    headings = _headings(content)
    if any(
        heading["level"] == 3 and heading["title"] == title
        for heading in headings
    ):
        heading = next(
            heading for heading in headings
            if heading["level"] == 3 and heading["title"] == title
        )
        anchor = _anchor_id(
            "source",
            {
                "source_file": source_file.replace("\\", "/"),
                "kind": "source_file"
            }
        )
        if f'<a id="{anchor}"></a>' not in content:
            return (
                content[:heading["start"]]
                + f'<a id="{anchor}"></a>\n'
                + content[heading["start"]:]
            )
        return content
    source_files_heading = next(
        (
            heading for heading in headings
            if heading["level"] == 2
            and heading["title"].strip().casefold() == "source files"
        ),
        None
    )
    anchor = _anchor_id(
        "source",
        {
            "source_file": source_file.replace("\\", "/"),
            "kind": "source_file"
        }
    )
    file_block = (
        f'<a id="{anchor}"></a>\n'
        f"### Source file: `{source_file}`"
    )
    if source_files_heading is None:
        content = _append_block(content, "## Source Files\n\n" + file_block)
        return content
    _, _, section_end = _class_section(
        content,
        {"class": "Source Files", "identity": "Source Files"}
    )
    return _append_block(
        content[:section_end],
        file_block
    ) + (
        "\n" + content[section_end:].lstrip("\r\n")
        if content[section_end:].strip()
        else ""
    )


def _has_constructor_heading(
    class_heading: dict,
    class_children: list[dict],
    constructor: dict,
    class_item: dict
) -> bool:
    signature = constructor.get("signature", "")
    match = re.match(r"^([A-Za-z_$][\w$]*)\s*\((.*)\)$", signature)
    if match is None:
        raise ValueError(
            f"Generated constructor signature is invalid: {signature!r}."
        )
    expected_types = _signature_parameter_types(signature, match.group(1))
    matching = []
    ancestors = []
    for heading in class_children:
        if heading["level"] <= class_heading["level"]:
            continue
        while ancestors and ancestors[-1]["level"] >= heading["level"]:
            ancestors.pop()
        if not _is_constructor_heading_scope(ancestors):
            ancestors.append(heading)
            continue
        title = heading["title"]
        if title.startswith("Constructor: "):
            title = title[len("Constructor: "):]
        elif title.startswith("Method: "):
            ancestors.append(heading)
            continue
        types = _signature_parameter_types(
            title,
            match.group(1),
            class_item.get("class"),
            class_item.get("package")
        )
        if types is not None and tuple(types) == tuple(expected_types):
            matching.append(heading)
        ancestors.append(heading)
    if len(matching) > 1:
        raise AmbiguousDocumentationMapping(
            f"Multiple documentation headings match constructor '{signature}'."
        )
    return bool(matching)


def _append_symbols(
    content: str,
    class_heading: dict,
    section_end: int,
    symbols: list[dict],
    kind: str
) -> str:
    symbol_level = class_heading["level"] + 1
    if symbol_level > 6:
        raise ValueError(
            "The existing class heading is too deep to add symbol headings."
        )
    blocks = []
    for item in symbols:
        signature = item["signature"]
        name = (
            item.get("name")
            if kind == "constructor"
            else item.get("method")
        ) or signature.split("(", 1)[0]
        blocks.extend([
            f"<!-- docguard:symbol:{_identity_marker(item, kind, name)} -->",
            f"{'#' * symbol_level} {kind.title()}: `{signature}`",
            item.get("documentation", "").strip(),
            "**Source**",
            _source_line(item)
        ])
    block = "\n\n".join(blocks)
    prefix = content[:section_end].rstrip()
    suffix = content[section_end:].lstrip("\r\n")
    if suffix:
        return prefix + "\n\n" + block + "\n\n" + suffix
    return prefix + "\n\n" + block + "\n"


def _source_line(item: dict) -> str:
    start_line = item.get("start_line")
    end_line = item.get("end_line")
    if start_line is None or end_line is None:
        return f"- `{item.get('source_file')}`"
    if start_line == end_line:
        return f"- `{item.get('source_file')}` line {start_line}"
    return (
        f"- `{item.get('source_file')}` lines "
        f"{start_line}–{end_line}"
    )


def _append_block(content: str, block: str) -> str:
    content = content.rstrip()
    if not content:
        return block.strip() + "\n"
    return content + "\n\n" + block.strip() + "\n"


def _insert_class_description(
    content: str,
    class_heading: dict,
    section_end: int,
    class_item: dict
) -> str:
    description = class_item.get("description", "").strip()
    source = _source_line(class_item)
    block = f"{description}\n\n**Source**\n{source}"
    insertion_point = class_heading["end"]
    content = (
        content[:insertion_point]
        + "\n"
        + block
        + "\n"
        + content[insertion_point:]
    )
    return content





def _append_class_section(content: str, class_item: dict) -> str:
    source_file = class_item.get("source_file")
    if not source_file or Path(source_file).is_absolute() or ".." in Path(
        source_file
    ).parts:
        raise ValueError("Generated source file path must be repository-relative.")
    content = _append_source_file_section(content, source_file)
    title = f"Source file: {source_file}"
    file_heading = next(
        heading for heading in _headings(content)
        if heading["level"] == 3 and heading["title"] == title
    )
    section_end = len(content)
    for heading in _headings(content):
        if (
            heading["start"] > file_heading["start"]
            and heading["level"] <= file_heading["level"]
        ):
            section_end = _heading_prefix_start(content, heading["start"])
            break
    package_label = class_item.get("package") or "(default package)"
    file_body = content[file_heading["end"]:section_end]
    if "**Package:**" not in file_body:
        content = (
            content[:file_heading["end"]].rstrip()
            + f"\n\n**Package:** `{package_label}`\n\n"
            + content[file_heading["end"]:].lstrip("\r\n")
        )
        file_heading = next(
            heading for heading in _headings(content)
            if heading["level"] == 3 and heading["title"] == title
        )
        section_end = len(content)
        for heading in _headings(content):
            if (
                heading["start"] > file_heading["start"]
                and heading["level"] <= file_heading["level"]
            ):
                section_end = _heading_prefix_start(content, heading["start"])
                break
    package = class_item.get("package")
    class_name = class_item.get("class", "")
    qualified_name = f"{package}.{class_name}" if package else class_name
    class_identity = class_item.get("symbol_identity")
    if not isinstance(class_identity, dict):
        class_identity = {
            "source_file": source_file.replace("\\", "/"),
            "qualified_class": qualified_name,
            "kind": "class",
            "name": class_name,
            "parameter_types": []
        }
    marker = _identity_marker(class_item, "class", class_name)
    class_anchor = _anchor_id("class", class_identity)
    heading = (
        f"{class_item.get('kind', 'class')} {qualified_name} — "
        f"`{source_file}`"
    )
    block = [
        f"<!-- docguard:symbol:{marker} -->",
        f'<a id="{class_anchor}"></a>',
        f"#### {heading}"
    ]
    if class_item.get("description"):
        block.extend([
            "",
            class_item["description"].strip(),
            "",
            "**Source**",
            _source_line(class_item)
        ])
    else:
        block.extend(["", f"**Source file:** `{source_file}`"])
    prefix = content[:section_end].rstrip()
    suffix = content[section_end:].lstrip("\r\n")
    class_block = "\n".join(block)
    if suffix:
        return prefix + "\n\n" + class_block + "\n\n" + suffix
    return prefix + "\n\n" + class_block + "\n"


def _ensure_source_package(content: str, item: dict) -> str:
    source_file = item["source_file"]
    content = _append_source_file_section(content, source_file)
    title = f"Source file: {source_file}"
    headings = _headings(content)
    heading = next(h for h in headings if h["level"] == 3 and h["title"] == title)
    end = next((
        h["start"] for h in headings
        if h["start"] > heading["start"] and h["level"] <= 3
    ), len(content))
    if "**Package:**" not in content[heading["end"]:end]:
        package = item.get("package") or "(default package)"
        content = content[:heading["end"]] + f"\n**Package:** `{package}`\n" + content[heading["end"]:]
    return content


def _group_existing_classes(content: str, class_items: list[dict]) -> str:
    for item in sorted(class_items, key=lambda value: (
        value.get("source_file") or "", value.get("class") or ""
    )):
        if not item.get("mapping_files"):
            continue
        heading, children, section_end = _class_section(content, item)
        if heading is None:
            raise AmbiguousDocumentationMapping(
                f"Existing class section for '{item.get('class')}' was not found."
            )
        source_title = f"Source file: {item['source_file']}"
        preceding = [
            h for h in _headings(content)
            if h["start"] < heading["start"] and h["level"] <= 3
        ]
        if preceding and preceding[-1]["level"] == 3 and preceding[-1]["title"] == source_title:
            continue
        delta = 4 - heading["level"]
        if any(child["level"] + delta > 6 for child in children):
            raise AmbiguousDocumentationMapping(
                f"Class '{item['class']}' contains headings too deep to group safely."
            )
        block_start = _heading_prefix_start(content, heading["start"])
        block = content[block_start:section_end]
        for child in reversed([heading] + children):
            start = child["start"] - block_start
            end = child["end"] - block_start
            original = block[start:end]
            block = block[:start] + re.sub(
                r"^(\s{0,3})#{1,6}", r"\1" + "#" * (child["level"] + delta),
                original, count=1
            ) + block[end:]
        content = content[:block_start] + content[section_end:]
        source_anchor = _anchor_id("source", {
            "source_file": item["source_file"].replace("\\", "/"),
            "kind": "source_file"
        })
        block = block.replace(f'<a id="{source_anchor}"></a>\n', "")
        if not any(h["title"] == source_title for h in _headings(content)):
            content = content.replace(f'<a id="{source_anchor}"></a>\n', "")
        content = _append_source_file_section(content, item["source_file"])
        file_heading = next(h for h in _headings(content) if h["level"] == 3 and h["title"] == source_title)
        file_end = next((
            _heading_prefix_start(content, h["start"]) for h in _headings(content)
            if h["start"] > file_heading["start"] and h["level"] <= 3
        ), len(content))
        if "**Package:**" not in content[file_heading["end"]:file_end]:
            package = item.get("package") or "(default package)"
            content = content[:file_heading["end"]] + f"\n**Package:** `{package}`\n" + content[file_heading["end"]:]
            file_end += len(f"\n**Package:** `{package}`\n")
        content = content[:file_end].rstrip() + "\n\n" + block.strip() + "\n\n" + content[file_end:].lstrip("\r\n")
    return content


def _overview_section(content: str) -> tuple[dict | None, bool]:
    headings = _headings(content)
    for index, heading in enumerate(headings):
        if heading["level"] == 2 and heading["title"].strip().casefold() == "overview":
            end = next(
                (item["start"] for item in headings[index + 1:] if item["level"] <= 2),
                len(content)
            )
            text = re.sub(r"<!--.*?-->", "", content[heading["end"]:end], flags=re.S)
            text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+.*$", "", text)
            return heading, bool(re.search(r"[^\W_]", text))
    return None, False


def merge_generated_documentation(
    existing_content: str,
    record: dict
) -> str:
    _parse_headings(existing_content, "", require_closed=True)
    content = existing_content
    if not content.strip():
        content = "# Repository Documentation\n"

    overview = record.get("repository_overview")
    overview_heading, has_overview = _overview_section(content)
    if overview and not has_overview:
        if overview_heading is None:
            content = _append_block(content, f"## Overview\n\n{overview.strip()}")
        else:
            end = overview_heading["end"]
            content = content[:end] + "\n" + overview.strip() + "\n" + content[end:]

    generated_classes = record.get("generated_classes", [])
    generated_methods = record.get("generated_methods", [])
    generated_constructors = record.get("generated_constructors", [])
    target_classes = record.get("target_classes", [])
    content = _group_existing_classes(content, target_classes)
    source_files = record.get("target_source_files", [])
    for item in sorted(source_files, key=lambda value: value["source_file"]):
        source_path = Path(item["source_file"])
        if source_path.is_absolute() or ".." in source_path.parts:
            raise ValueError("Source file path must be repository-relative.")
        content = _ensure_source_package(content, item)
    for item in target_classes + generated_classes + generated_methods + generated_constructors:
        source_file = item.get("source_file")
        if (
            not source_file
            or Path(source_file).is_absolute()
            or ".." in Path(source_file).parts
        ):
            raise ValueError(
                "Generated symbols must use repository-relative source paths."
            )
    for kind, items, name_key in (
        ("class", generated_classes, "class"),
        ("method", generated_methods, "method"),
        ("constructor", generated_constructors, "name")
    ):
        for item in items:
            _validate_record_identity(item, kind, item.get(name_key, ""))
            if kind != "class":
                _validate_record_identity(
                    item,
                    "class",
                    item.get("class", ""),
                    "class_symbol_identity"
                )
    symbol_markers = []
    symbol_markers.extend(
        _identity_marker(item, "class", item.get("class", ""))
        for item in generated_classes
    )
    symbol_markers.extend(
        _identity_marker(item, "method", item.get("method", ""))
        for item in generated_methods
    )
    symbol_markers.extend(
        _identity_marker(item, "constructor", item.get("name", ""))
        for item in generated_constructors
    )
    if len(symbol_markers) != len(set(symbol_markers)):
        raise ValueError("Generation preview contains duplicate symbol identities.")

    classes_by_key = {
        (item.get("source_file"), item.get("class")): item
        for item in generated_classes
    }
    methods_by_key = {}
    for method in generated_methods:
        methods_by_key.setdefault(
            (method.get("source_file"), method.get("class")),
            []
        ).append(method)
    constructors_by_key = {}
    for constructor in generated_constructors:
        constructors_by_key.setdefault(
            (constructor.get("source_file"), constructor.get("class")),
            []
        ).append(constructor)

    class_order = {}
    for item in generated_classes:
        key = (item.get("source_file"), item.get("class"))
        class_order[key] = item.get("start_line") or 0
    for item in generated_methods + generated_constructors:
        key = (item.get("source_file"), item.get("class"))
        line = item.get("class_start_line") or item.get("start_line") or 0
        if key not in class_order or (
            class_order[key] == 0 and line
        ):
            class_order[key] = line
    ordered_keys = sorted(
        {
            (item.get("source_file"), item.get("class"))
            for item in (
                generated_classes
                + generated_methods
                + generated_constructors
            )
        },
        key=lambda item: (
            item[0] or "",
            class_order.get(item, 0),
            item[1] or ""
        )
    )

    for class_key in ordered_keys:
        source_file, class_name = class_key
        class_item = classes_by_key.get(class_key)
        methods = methods_by_key.get(class_key, [])
        constructors = constructors_by_key.get(class_key, [])
        class_item = dict(class_item or {})
        class_item.setdefault("class", class_name)
        class_item.setdefault("source_file", source_file)
        related_symbols = methods + constructors
        if related_symbols:
            class_item.setdefault("package", related_symbols[0].get("package"))
        class_item.setdefault(
            "symbol_identity",
            {
                "source_file": (source_file or "").replace("\\", "/"),
                "qualified_class": (
                    f"{class_item['package']}.{class_name}"
                    if class_item.get("package")
                    else class_name
                ),
                "kind": "class",
                "name": class_name,
                "parameter_types": []
            }
        )
        if class_key not in classes_by_key and related_symbols:
            class_identity = related_symbols[0].get("class_symbol_identity")
            if not isinstance(class_identity, dict):
                package = class_item.get("package")
                class_identity = {
                    "source_file": (source_file or "").replace("\\", "/"),
                    "qualified_class": (
                        f"{package}.{class_name}" if package else class_name
                    ),
                    "kind": "class",
                    "name": class_name,
                    "parameter_types": []
                }
            class_item["symbol_identity"] = class_identity
            class_item["kind"] = related_symbols[0].get(
                "class_kind",
                "class"
            )

        class_heading, class_children, section_end = _class_section(
            content,
            class_item
        )
        if class_heading is None:
            content = _append_class_section(content, class_item)
            class_heading, class_children, section_end = _class_section(
                content,
                class_item
            )

        if class_heading is None:
            raise ValueError(
                f"Unable to create a section for class '{class_name}'."
            )

        if class_item.get("description") and class_item.get("coverage") != "documented":
            first_child_start = min(
                (
                    heading["start"]
                    for heading in class_children
                    if heading["start"] > class_heading["start"]
                ),
                default=section_end
            )
            class_description = content[
                class_heading["end"]:first_child_start
            ]
            if not _description_has_content(class_description):
                content = _insert_class_description(
                    content,
                    class_heading,
                    section_end,
                    class_item
                )
                class_heading, class_children, section_end = _class_section(
                    content,
                    class_item
                )

        new_constructors = [
            constructor for constructor in constructors
            if constructor.get("coverage") != "documented"
            and not _has_constructor_heading(
                class_heading,
                class_children,
                constructor,
                class_item
            )
        ]
        new_constructors.sort(
            key=lambda item: (
                item.get("start_line") or 0,
                item.get("signature") or ""
            )
        )
        if new_constructors:
            first_member = next((
                child for child in class_children
                if child["level"] == class_heading["level"] + 1
                and child["title"].casefold() not in {"description", "overview"}
            ), None)
            insertion = (
                _heading_prefix_start(content, first_member["start"])
                if first_member else section_end
            )
            content = _append_symbols(
                content,
                class_heading,
                insertion,
                new_constructors,
                "constructor"
            )
        class_heading, class_children, section_end = _class_section(content, class_item)
        new_methods = [
            method for method in methods
            if method.get("coverage") != "documented"
            and not _has_method_heading(
                content, class_heading, class_children, section_end, method, class_item
            )
        ]
        new_methods.sort(key=lambda item: (item.get("start_line") or 0, item.get("signature") or ""))
        if new_methods:
            content = _append_symbols(content, class_heading, section_end, new_methods, "method")

    toc_classes = {}
    for item in target_classes + generated_classes + generated_methods + generated_constructors:
        key = (item.get("source_file"), item.get("class"))
        toc_classes.setdefault(key, item)
    content = _ensure_toc(
        content,
        [
            {
                **item,
                "source_file": source_file,
                "class": class_name,
                "kind": item.get("kind", "class")
            }
            for (source_file, class_name), item in sorted(
                toc_classes.items(),
                key=lambda entry: (entry[0][0] or "", entry[0][1] or "")
            )
        ],
        source_files
    )

    result = content.rstrip() + "\n"
    result.encode("utf-8").decode("utf-8")
    if not result.strip():
        raise ValueError("Approved Markdown must not be empty.")
    if sum(
        1 for heading in _headings(result)
        if heading["level"] == 1
        and heading["title"].strip() == "Repository Documentation"
    ) > 1:
        raise ValueError("Document contains duplicate repository title headings.")
    return result


def atomic_write_markdown(destination: Path, content: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
            temporary_file.flush()
            import os
            os.fsync(temporary_file.fileno())

        written_content = temporary_path.read_text(encoding="utf-8")
        if written_content != content or not written_content.strip():
            raise OSError("Temporary Markdown validation failed.")
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
