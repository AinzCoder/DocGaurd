import hashlib
from pathlib import Path

from repository.repository_scanner import scan_repository


def repository_snapshot(repository_root: Path) -> dict[str, dict[str, str]]:
    root = repository_root.resolve()
    scanned = scan_repository(str(root))

    def hashes(paths: list[str]) -> dict[str, str]:
        result = {}
        for path in sorted(paths):
            relative = Path(path)
            resolved = (root / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not resolved.is_relative_to(root):
                raise ValueError("Repository snapshot contains an unsafe path.")
            result[relative.as_posix()] = hashlib.sha256(resolved.read_bytes()).hexdigest()
        return result

    return {
        "sources": hashes([
            path for path in scanned.source_files
            if Path(path).suffix.lower() == ".java"
        ]),
        "documentation": hashes(scanned.documentation_files),
    }
