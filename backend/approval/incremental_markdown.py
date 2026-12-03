import hashlib
import json
import re

from approval.generation_markdown import (
    AmbiguousDocumentationMapping,
    _class_section,
    merge_generated_documentation,
)
from documentation_analysis.documentation_coverage import _parse_headings


def change_key(source_file: str, class_name: str, signature: str) -> str:
    identity = json.dumps(
        [source_file.replace("\\", "/"), class_name, signature],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def merge_change_preview(
    existing: str,
    symbol: dict,
    correction: str,
    change_type: str,
    heading_titles: list[str],
    approved_blocks: list[str],
) -> tuple[str, str, str]:
    _parse_headings(existing, "", require_closed=True)
    if not correction.strip():
        raise ValueError("The provider returned an empty correction.")
    if re.search(r"<!--\s*docguard:", correction, re.IGNORECASE):
        raise ValueError("The provider response contains a reserved marker.")
    if _parse_headings(correction, "", require_closed=True):
        raise ValueError("The provider response must not contain Markdown headings.")

    signature = symbol.get("old_signature") or symbol.get("signature") or symbol["class"]
    key = change_key(symbol["source_file"], symbol["class"], signature)
    start = f"<!-- docguard:change:{key}:start -->"
    end = f"<!-- docguard:change:{key}:end -->"
    removed = change_type in {"method_removed", "class_removed"}
    label = (
        "**Source change: removed.** This symbol no longer exists in the selected source. "
        "Preserved documentation may require manual review."
        if removed else
        "**Documentation correction for a source change.** "
        "Existing handwritten content is preserved and may require review."
    )
    block = f"{start}\n{label}\n\n{correction.strip()}\n{end}"
    if existing.count(start) != existing.count(end) or existing.count(start) > 1:
        raise AmbiguousDocumentationMapping("Change correction markers are ambiguous.")
    if start in existing:
        begin = existing.index(start)
        finish = existing.index(end, begin) + len(end)
        previous = existing[begin:finish]
        if previous not in approved_blocks:
            raise AmbiguousDocumentationMapping(
                "The existing correction was edited or its generated ownership cannot be verified."
            )
        return existing[:begin] + block + existing[finish:], block, key

    class_heading, children, section_end = _class_section(existing, symbol)
    if class_heading is None:
        if change_type == "method_added":
            record = {"generated_methods": [{**symbol, "documentation": block}]}
            return merge_generated_documentation(existing, record), block, key
        if change_type != "class_added":
            raise AmbiguousDocumentationMapping("The class documentation section was not found.")
        record = {"generated_classes": [{
            **symbol, "description": block,
        }]}
        return merge_generated_documentation(existing, record), block, key

    method_name = symbol.get("method")
    if method_name:
        matches = [heading for heading in children if heading["title"] in heading_titles]
        if len(matches) > 1:
            raise AmbiguousDocumentationMapping("The method documentation section is ambiguous.")
        if not matches:
            if change_type != "method_added":
                raise AmbiguousDocumentationMapping("The method documentation section was not found.")
            record = {"generated_methods": [{
                **symbol, "documentation": block,
            }]}
            return merge_generated_documentation(existing, record), block, key
        heading = matches[0]
    else:
        heading = class_heading

    headings = _parse_headings(existing, "", require_closed=True)
    next_heading = next(
        (item["start"] for item in headings if item["start"] > heading["start"]),
        section_end,
    )
    before = existing[:next_heading].rstrip()
    after = existing[next_heading:].lstrip("\r\n")
    return before + "\n\n" + block + ("\n\n" + after if after else "\n"), block, key
