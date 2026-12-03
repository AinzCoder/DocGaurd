from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
import re


@dataclass
class Parameter:
    name: str
    type: str


@dataclass
class Method:
    name: str
    return_type: str
    parameters: list[Parameter] = field(default_factory=list)
    comment: str | None = None
    body: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    parameter_descriptions: dict[str, str] = field(default_factory=dict)


@dataclass
class Constructor:
    name: str
    declaring_class: str
    package: str | None
    source_file: str | None
    parameters: list[Parameter] = field(default_factory=list)
    comment: str | None = None
    body: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    modifiers: list[str] = field(default_factory=list)
    compact: bool = False
    parameter_descriptions: dict[str, str] = field(default_factory=dict)

    @property
    def signature(self) -> str:
        return symbol_signature(self.name, self.parameters)


@dataclass
class Class:
    name: str
    methods: list[Method] = field(default_factory=list)
    comment: str | None = None
    constructors: list[Constructor] = field(default_factory=list)


@dataclass
class CodeFile:
    file_path: str
    language: str
    classes: list[Class] = field(default_factory=list)
    package: str | None = None


def relative_source_file(file_path: str) -> str | None:
    normalized = file_path.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or PureWindowsPath(file_path).drive or ".." in path.parts:
        return None
    return path.as_posix()


def symbol_signature(name: str, parameters: list[Parameter]) -> str:
    return f"{name}({', '.join(parameter.type or '?' for parameter in parameters)})"


def symbol_parameter_types(parameters: list[Parameter]) -> tuple[str, ...]:
    return tuple(
        re.sub(r"\s*([<>,\[\].?&])\s*", r"\1", parameter.type or "?")
        .replace("...", "[]")
        for parameter in parameters
    )


def symbol_identity(
    source_file: str,
    package: str | None,
    class_name: str,
    kind: str,
    name: str,
    parameters: list[Parameter] | None = None,
) -> dict:
    relative = relative_source_file(source_file)
    if relative is None:
        raise ValueError("Symbol source file must be repository-relative.")
    if kind not in {"class", "constructor", "method"}:
        raise ValueError("Invalid Java symbol kind.")
    return {
        "source_file": relative,
        "qualified_class": f"{package}.{class_name}" if package else class_name,
        "kind": kind,
        "name": name,
        "parameter_types": list(symbol_parameter_types(parameters or [])),
    }