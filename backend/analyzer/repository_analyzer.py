from pathlib import Path

from analyzer.java_analyzer import analyze_java_file
from models.code_model import symbol_identity, symbol_signature
from repository.repository_scanner import scan_repository
from timing import timed


BODY_PREVIEW_LIMIT = 240


def _method_signature(method) -> str:
    return symbol_signature(method.name, method.parameters)


def _body_preview(body: str | None) -> str | None:
    if body is None:
        return None

    preview = " ".join(body.split())
    if len(preview) > BODY_PREVIEW_LIMIT:
        return preview[:BODY_PREVIEW_LIMIT].rstrip() + "..."
    return preview


def _serialize_class(class_info, source_file: str, package: str | None) -> dict:
    methods = []
    for method in sorted(
        class_info.methods,
        key=lambda item: (
            item.name,
            tuple(parameter.type or "" for parameter in item.parameters),
            item.start_line or 0
        )
    ):
        methods.append({
            "name": method.name,
            "signature": _method_signature(method),
            "return_type": method.return_type,
            "parameters": [
                {
                    "name": parameter.name,
                    "type": parameter.type
                }
                for parameter in method.parameters
            ],
            "body_available": method.body is not None,
            "body_preview": _body_preview(method.body),
            "comment": method.comment,
            "parameter_descriptions": method.parameter_descriptions,
            "start_line": method.start_line,
            "end_line": method.end_line,
            "symbol_identity": symbol_identity(
                source_file, package, class_info.name, "method",
                method.name, method.parameters
            )
        })

    constructors = []
    for constructor in sorted(
        class_info.constructors,
        key=lambda item: (
            item.name,
            tuple(parameter.type or "" for parameter in item.parameters),
            item.start_line or 0
        )
    ):
        constructors.append({
            "name": constructor.name,
            "declaring_class": constructor.declaring_class,
            "package": constructor.package,
            "source_file": constructor.source_file,
            "signature": symbol_signature(constructor.name, constructor.parameters),
            "parameters": [
                {"name": parameter.name, "type": parameter.type}
                for parameter in constructor.parameters
            ],
            "body_available": constructor.body is not None,
            "body_preview": _body_preview(constructor.body),
            "comment": constructor.comment,
            "parameter_descriptions": constructor.parameter_descriptions,
            "start_line": constructor.start_line,
            "end_line": constructor.end_line,
            "modifiers": constructor.modifiers,
            "compact": constructor.compact,
            "symbol_identity": symbol_identity(
                source_file, package, class_info.name, "constructor",
                constructor.name, constructor.parameters
            )
        })

    return {
        "name": class_info.name,
        "comment": class_info.comment,
        "method_count": len(methods),
        "methods": methods,
        "constructors": constructors,
        "symbol_identity": symbol_identity(
            source_file, package, class_info.name, "class", class_info.name
        )
    }


@timed("repository.full_analysis")
def analyze_full_repository(repository_path: str) -> dict:
    repository_info = scan_repository(repository_path)
    root = Path(repository_info.root_path)
    java_files = [
        file_path
        for file_path in repository_info.source_files
        if Path(file_path).suffix.lower() == ".java"
    ]

    files = []
    errors = []
    class_count = 0
    method_count = 0
    total_java_source_lines = 0
    files_analyzed = 0
    line_count_unavailable = 0

    for relative_path in java_files:
        file_result = {
            "file": relative_path,
            "package": None,
            "line_count": None,
            "class_count": 0,
            "method_count": 0,
            "classes": []
        }
        source_path = root / relative_path

        try:
            source_code = source_path.read_bytes()
            file_result["line_count"] = len(source_code.splitlines())
            total_java_source_lines += file_result["line_count"]
            code_file = analyze_java_file(
                relative_path,
                source_code=source_code
            )
            file_result["package"] = code_file.package
        except Exception as error:
            if file_result["line_count"] is None:
                line_count_unavailable += 1
            errors.append({
                "file": relative_path,
                "stage": "java_analysis",
                "message": str(error)
            })
            files.append(file_result)
            continue

        serialized_classes = [
            _serialize_class(class_info, relative_path, code_file.package)
            for class_info in sorted(
                code_file.classes,
                key=lambda item: item.name
            )
        ]
        file_result["classes"] = serialized_classes
        file_result["class_count"] = len(serialized_classes)
        file_result["method_count"] = sum(
            class_info["method_count"]
            for class_info in serialized_classes
        )
        class_count += file_result["class_count"]
        method_count += file_result["method_count"]
        files_analyzed += 1
        files.append(file_result)

    return {
        "repository": repository_info.project_name,
        "summary": {
            "java_file_count": len(java_files),
            "files_analyzed": files_analyzed,
            "files_with_errors": len(errors),
            "class_count": class_count,
            "method_count": method_count,
            "total_java_source_lines": total_java_source_lines,
            "line_count_unavailable": line_count_unavailable
        },
        "files": files,
        "documentation_files": repository_info.documentation_files,
        "errors": errors
    }
