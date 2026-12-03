from analyzer.java_analyzer import analyze_java_file
from rag.documentation_generator import generate_update_for_change
from rag.indexer import index_repository_documentation
from rag.repository_context_retriever import get_repository_index_status
from fastapi import Depends, FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Literal
from git import Repo
from git.exc import GitCommandError
import uuid
import hashlib
from fastapi.middleware.cors import CORSMiddleware
import json
from datetime import datetime, timezone

from drift_analysis.drift_detector import (
    detect_documentation_drift,
    find_empty_documentation_files
)
from approval.incremental_markdown import change_key, merge_change_preview
from approval.repository_snapshot import repository_snapshot

from git_analysis.git_analyzer import NotGitRepositoryError, get_java_file_changes
from models.code_model import CodeFile, symbol_identity, symbol_signature
from analyzer.repository_analyzer import analyze_full_repository
from documentation_generation.full_documentation_generator import (
    generate_full_documentation
)
from documentation_analysis.documentation_coverage import (
    analyze_documentation_coverage,
    find_documentation_mapping,
    DEFAULT_DOCUMENTATION_TARGET,
)
from approval.generation_store import (
    approved_change_blocks,
    create_pending_record,
    get_record,
    list_audit_records,
    parse_timestamp,
)
from approval.generation_workflow import (
    GenerationConflictError,
    GenerationNotFoundError,
    approve_generation,
    reject_generation
)
from approval.generation_markdown import (
    AmbiguousDocumentationMapping,
    merge_generated_documentation
)

from change_analysis.change_impact_analyzer import (
    compare_code_models
)

from documentation_analysis.documentation_mapper import (
    map_code_to_documentation
)
from repository_identity import get_repository_identity
from timing import timed
from llm.groq_client import GroqClientError, capacity_waiting
from app.security import Access, authenticate, list_workspaces, resolve_repository

app = FastAPI(
    title="AI Documentation Maintenance System",
    description=(
        "Detects documentation drift in evolving codebases."
    ),
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RepositoryRequest(BaseModel):
    repository_path: str | None = None
    repository_id: str | None = None


class FullDocumentationGenerationRequest(RepositoryRequest):
    target_documentation_file: str | None = None
    include_repository_overview: bool = True
    max_methods: int | None = Field(default=None, gt=0)
    generation_mode: Literal["full", "missing"] = "missing"


class GenerationDecisionRequest(BaseModel):
    decision: str


class AnalyzeRequest(RepositoryRequest):
    mode: str = "working_tree"
    base_commit: str | None = None


class ChangeSuggestionRequest(AnalyzeRequest):
    file: str
    change: dict

# Persistent repository registry
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPOSITORY_FILE = DATA_DIR / "repositories.json"
HISTORY_FILE = DATA_DIR / "documentation_history.json"
GENERATION_STORE_PATH = DATA_DIR / "documentation_generations.sqlite3"


def _public_workspace_result(value, workspace):
    if not workspace.repository_id:
        return value
    identity = get_repository_identity(workspace.path)
    path = str(workspace.path.resolve())

    def clean(item):
        if isinstance(item, dict):
            result = {key: clean(child) for key, child in item.items()}
            if "stage" in item and "message" in item:
                result["message"] = "Repository operation failed."
            if item.get("failure_reason"):
                result["failure_reason"] = "Repository operation failed."
            return result
        if isinstance(item, list):
            return [clean(child) for child in item]
        if isinstance(item, str):
            return item.replace(identity, workspace.repository_id).replace(
                path, "[workspace]"
            ).replace(path.replace("\\", "/"), "[workspace]")
        return item

    return clean(value)

def load_history():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not HISTORY_FILE.exists():
        return []

    with open(HISTORY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_history(history):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


def load_repositories():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not REPOSITORY_FILE.exists():
        return []

    with open(REPOSITORY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_repositories(repositories):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPOSITORY_FILE, "w", encoding="utf-8") as file:
        json.dump(repositories, file, indent=4)

class SuggestionRequest(RepositoryRequest):
    file_path: str
    class_name: str
    method_name: str
    change_type: str


class RagIndexRequest(RepositoryRequest):
    pass

class DecisionRequest(RepositoryRequest):
    documentation_file: str
    class_name: str
    method_name: str
    decision: str
    documentation: str | None = None



@app.post("/suggest")
def generate_suggestion(request: SuggestionRequest, access: Access = Depends(authenticate)):
    workspace = resolve_repository(access, request.repository_path, request.repository_id)
    repository_path = workspace.path.resolve()
    if not repository_path.exists() or not repository_path.is_dir():
        return {
            "error": "Repository path does not exist or is not a directory."
        }

    requested_file = Path(request.file_path)
    if requested_file.is_absolute() or ".." in requested_file.parts:
        return {"error": "Source file must be repository-relative."}
    code_path = (repository_path / requested_file).resolve()
    if (
        not code_path.is_relative_to(repository_path)
        or not code_path.exists()
        or not code_path.is_file()
    ):
        return {
            "error": f"Source file not found: {request.file_path}"
        }

    current_code = code_path.read_text(encoding="utf-8")

    # Parse the Java source and extract developer comments.
    code_model = analyze_java_file(str(code_path))

    developer_comment = None

    for class_info in code_model.classes:
        if class_info.name != request.class_name:
            continue

        for method in class_info.methods:
            if method.name == request.method_name:
                developer_comment = method.comment
                break

        break

    # Generate documentation using the extracted comment.
    try:
        result = generate_update_for_change(
            class_name=request.class_name,
            method_name=request.method_name,
            change_type=request.change_type,
            code=current_code,
            developer_comment=developer_comment,
            repository_path=str(repository_path),
            source_file=code_path.relative_to(repository_path).as_posix()
        )
    except GroqClientError as error:
        return {"error": error.public_message}
    except ValueError:
        return {"error": "Groq returned invalid documentation."}

    return _public_workspace_result({
        **result,
        "developer_comment": developer_comment
    }, workspace)


@app.post("/rag/index")
def index_repository_rag(request: RagIndexRequest, access: Access = Depends(authenticate)):
    workspace = resolve_repository(access, request.repository_path, request.repository_id)
    repository_path = workspace.path
    if not repository_path.is_absolute():
        raise HTTPException(
            status_code=400,
            detail="repository_path must be an absolute path."
        )
    try:
        result = index_repository_documentation(str(repository_path))
        if workspace.repository_id:
            result["repository_id"] = workspace.repository_id
        return _public_workspace_result(result, workspace)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Repository path does not exist."
        ) from error
    except NotADirectoryError as error:
        raise HTTPException(
            status_code=400,
            detail="Repository path must be a directory."
        ) from error
    except ValueError as error:
        detail = "Could not index repository documentation." if access.mode == "hosted" else str(error)
        raise HTTPException(status_code=400, detail=detail) from error


@app.get("/rag/status")
def repository_rag_status(repository_path: str | None = None, repository_id: str | None = None, access: Access = Depends(authenticate)):
    workspace = resolve_repository(access, repository_path, repository_id)
    path = workspace.path
    if not path.is_absolute():
        raise HTTPException(
            status_code=400,
            detail="repository_path must be an absolute path."
        )
    try:
        result = get_repository_index_status(str(path))
        if workspace.repository_id:
            result["repository_id"] = workspace.repository_id
        return _public_workspace_result(result, workspace)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Repository path does not exist."
        ) from error
    except NotADirectoryError as error:
        raise HTTPException(
            status_code=400,
            detail="repository_path must be a directory."
        ) from error



@app.post("/decision")
def documentation_decision(request: DecisionRequest, access: Access = Depends(authenticate)):
    workspace = resolve_repository(access, request.repository_path, request.repository_id)
    if access.mode == "hosted":
        raise HTTPException(403, "The legacy decision workflow is unavailable in hosted mode.")
    request.repository_path = str(workspace.path)

    decision = request.decision.lower()

    if decision == "reject":
        history = load_history()

        history.append({
            "repository_path": request.repository_path,
            "documentation_file": request.documentation_file,
            "class_name": request.class_name,
            "method_name": request.method_name,
            "decision": "rejected",
            "documentation": None,
            "timestamp": datetime.now().astimezone().isoformat()
        })

        save_history(history)

        return {
            "status": "rejected",
            "message": "Documentation was not modified."
        }

    if decision not in {"approve", "edit"}:
        return {
            "status": "error",
            "message": "Decision must be approve, reject, or edit."
        }

    raise HTTPException(
        status_code=403,
        detail="Legacy writes are disabled. Generate and approve a protected preview instead.",
    )


def _history_order_key(entry: dict):
    value = entry.get("created_at") if "created_at" in entry else entry.get("timestamp")
    timestamp = parse_timestamp(value)
    return (
        timestamp is not None,
        timestamp or datetime.min.replace(tzinfo=timezone.utc),
        str(entry.get("generation_id") or ""),
        json.dumps(entry, sort_keys=True, ensure_ascii=True),
    )


@app.get("/history")
def get_documentation_history(access: Access = Depends(authenticate)):
    if access.mode == "hosted":
        history = []
        for audit in list_audit_records(GENERATION_STORE_PATH):
            record = get_record(GENERATION_STORE_PATH, audit["generation_id"])
            if not record or not record.get("workspace_id"):
                continue
            try:
                workspace = resolve_repository(access, None, record["workspace_id"])
            except HTTPException as error:
                if error.status_code == 404:
                    continue
                raise
            history.append(_public_workspace_result(
                {**audit, "repository_identity": record["workspace_id"]}, workspace
            ))
        return {"history": sorted(history, key=_history_order_key, reverse=True)}
    return {
        "history": sorted(
            load_history() + list_audit_records(GENERATION_STORE_PATH),
            key=_history_order_key,
            reverse=True,
        )
    }



@app.get("/repositories")
def get_repositories(access: Access = Depends(authenticate)):
    """Return all registered repositories."""
    if access.mode == "hosted":
        return {"repositories": list_workspaces(access)}
    return {
        "repositories": load_repositories()
    }


@app.post("/repositories")
def add_repository(request: RepositoryRequest, access: Access = Depends(authenticate)):
    """Validate and register a local Git repository."""

    if access.mode == "hosted":
        raise HTTPException(403, "Hosted repository imports are disabled.")
    repository_path = resolve_repository(access, request.repository_path, request.repository_id).path

    if not repository_path.exists():
        return {
            "status": "error",
            "message": "Repository path does not exist."
        }

    if not repository_path.is_dir():
        return {
            "status": "error",
            "message": "The provided path is not a directory."
        }

    try:
        with Repo(str(repository_path)) as git_repository:

            if git_repository.bare:
                return {
                    "status": "error",
                    "message": "Bare Git repositories are not supported."
                }

            branch = (
                git_repository.active_branch.name
                if not git_repository.head.is_detached
                else "Detached HEAD"
            )

    except Exception:
        return {
            "status": "error",
            "message": "The selected directory is not a valid Git repository."
        }

    repositories = load_repositories()

    resolved_path = str(repository_path.resolve())

    for repository in repositories:
        if repository["path"].lower() == resolved_path.lower():
            return {
                "status": "error",
                "message": "This repository is already registered."
            }

    repository_data = {
        "id": len(repositories) + 1,
        "name": repository_path.name,
        "path": resolved_path,
        "branch": branch
    }

    repositories.append(repository_data)
    save_repositories(repositories)

    return {
        "status": "success",
        "message": "Repository registered successfully.",
        "repository": repository_data
    }


@app.delete("/repositories/{repository_id}")
def delete_repository(repository_id: str, access: Access = Depends(authenticate)):
    """Remove a registered repository."""
    if access.mode == "hosted":
        resolve_repository(access, None, repository_id)
        raise HTTPException(403, "Hosted workspace removal is not available.")
    try:
        local_id = int(repository_id)
    except ValueError as error:
        raise HTTPException(400, "Invalid repository ID.") from error

    repositories = load_repositories()

    updated_repositories = [
        repository
        for repository in repositories
        if repository["id"] != local_id
    ]

    if len(updated_repositories) == len(repositories):
        return {
            "status": "error",
            "message": "Repository not found."
        }

    save_repositories(updated_repositories)

    return {
        "status": "success",
        "message": "Repository removed successfully."
    }


@app.get("/")
def root():

    return {
        "message": "AI Documentation Maintenance System is running"
    }


@app.post("/analyze/full")
@timed("request.analyze_full")
def analyze_full_repository_endpoint(request: RepositoryRequest, access: Access = Depends(authenticate)):
    workspace = resolve_repository(access, request.repository_path, request.repository_id)
    repository_path = workspace.path
    if not repository_path.is_absolute():
        raise HTTPException(
            status_code=400,
            detail="repository_path must be an absolute path."
        )

    try:
        analysis = analyze_full_repository(str(repository_path))
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Repository path does not exist."
        ) from error
    except NotADirectoryError as error:
        raise HTTPException(
            status_code=400,
            detail="Repository path must be a directory."
        ) from error
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="Repository scan failed."
        ) from error

    documentationAnalysis = analyze_documentation_coverage(
        str(repository_path.resolve()),
        analysis
    )
    analysis["errors"].extend(documentationAnalysis["errors"])

    return _public_workspace_result({
        "repository": analysis["repository"],
        "analysis_mode": "full",
        "summary": analysis["summary"],
        "files": analysis["files"],
        "documentation_files": analysis["documentation_files"],
        "documentation_analysis": documentationAnalysis,
        "errors": analysis["errors"]
    }, workspace)


@app.post("/documentation/generate/full")
def generate_full_documentation_endpoint(
    request: FullDocumentationGenerationRequest,
    access: Access = Depends(authenticate),
):
    workspace = resolve_repository(access, request.repository_path, request.repository_id)
    repository_path = workspace.path
    if not repository_path.is_absolute():
        raise HTTPException(
            status_code=400,
            detail="repository_path must be an absolute path."
        )

    try:
        result = generate_full_documentation(
            repository_path=str(repository_path),
            target_documentation_file=request.target_documentation_file,
            include_repository_overview=request.include_repository_overview,
            max_methods=request.max_methods,
            generation_mode=request.generation_mode
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Repository path does not exist."
        ) from error
    except NotADirectoryError as error:
        raise HTTPException(
            status_code=400,
            detail="Repository path must be a directory."
        ) from error
    except ValueError as error:
        detail = "Invalid documentation generation request." if access.mode == "hosted" else str(error)
        raise HTTPException(status_code=400, detail=detail) from error
    except GroqClientError as error:
        raise HTTPException(status_code=503, detail=error.public_message) from error
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="Repository analysis failed."
        ) from error

    if (
        result.get("generation_status") not in {"complete", "partial"}
        or not result.get("generated_markdown")
        or any(
            item.get("stage") in {
                "class_generation", "method_generation",
                "constructor_generation", "overview_generation"
            }
            for item in result.get("errors", [])
        )
    ):
        return _public_workspace_result({
            **result,
            "generation_id": None,
            "approval_status": "unavailable"
        }, workspace)

    source_hashes = result.get("source_hashes", {})
    if len(source_hashes) > 5000:
        raise HTTPException(
            status_code=413,
            detail=(
                "The generation depends on too many Java files to create a "
                "bounded approval record."
            )
        )

    resolved_repository = repository_path.resolve()
    repository_identity = get_repository_identity(resolved_repository)
    generationId = uuid.uuid4().hex
    createdAt = datetime.now().astimezone().isoformat()
    record = {
        "generation_id": generationId,
        "repository": resolved_repository.name,
        "repository_identity": repository_identity,
        "workspace_id": workspace.repository_id,
        "repository_path": str(resolved_repository),
        "documentation_target": result["documentation_target"],
        "generated_markdown": result["generated_markdown"],
        "generated_classes": result.get("generated_classes", []),
        "generated_methods": result.get("generated_methods", []),
        "generated_constructors": result.get("generated_constructors", []),
        "repository_overview": result.get("repository_overview"),
        "ambiguous_documentation_mappings": result.get(
            "ambiguous_documentation_mappings",
            []
        ),
        "generation_status": result["generation_status"],
        "created_at": createdAt,
        "source_hashes": source_hashes,
        "target_hash_before": result.get(
            "target_hash_at_generation",
            "__missing__"
        ),
        "generation_mode": result["generation_mode"],
        "generation_plan": result.get("generation_plan"),
        "repository_snapshot": result["repository_snapshot"],
        "target_classes": result["target_classes"],
        "target_source_files": result["target_source_files"]
    }
    record["preview_format"] = "merged_v1"
    try:
        target_path = repository_path / result["documentation_target"]
        existing_content = target_path.read_text(encoding="utf-8") if target_path.exists() else ""
        record["generated_markdown"] = merge_generated_documentation(existing_content, record)
    except (AmbiguousDocumentationMapping, ValueError, OSError, UnicodeDecodeError) as error:
        return _public_workspace_result({
            **result,
            "generated_markdown": None,
            "generation_status": "failed",
            "errors": [*result.get("errors", []), {
                "stage": "merge_preview",
                "file": result["documentation_target"],
                "message": str(error)
            }],
            "generation_id": None,
            "approval_status": "unavailable"
        }, workspace)
    try:
        create_pending_record(GENERATION_STORE_PATH, record)
    except ValueError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="Could not persist the generation approval preview."
        ) from error

    return _public_workspace_result({
        **result,
        "generated_markdown": record["generated_markdown"],
        "preview_format": record["preview_format"],
        "generation_id": generationId,
        "approval_status": "pending"
    }, workspace)


def _authorized_generation(generation_id: str, access: Access) -> dict:
    record = get_record(GENERATION_STORE_PATH, generation_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Generation was not found."
        )
    if access.mode == "hosted":
        workspace_id = record.get("workspace_id")
        if not workspace_id:
            raise HTTPException(404, "Generation was not found.")
        workspace = resolve_repository(access, None, workspace_id)
        if str(workspace.path.resolve()) != record.get("repository_path"):
            raise HTTPException(404, "Generation was not found.")
    return record


@app.get("/documentation/generation/capacity")
async def documentation_capacity(response: Response, access: Access = Depends(authenticate)):
    response.headers["Cache-Control"] = "no-store"
    return {"waiting": capacity_waiting()}


@app.get("/documentation/generation/{generation_id}")
def get_documentation_generation(generation_id: str, access: Access = Depends(authenticate)):
    record = _authorized_generation(generation_id, access)
    public_record = dict(record)
    public_record.setdefault("preview_format", "legacy_fragment")
    public_record.pop("repository_path", None)
    if access.mode == "hosted":
        public_record["repository_identity"] = record["workspace_id"]
    if access.mode == "hosted":
        workspace = resolve_repository(access, None, record["workspace_id"])
        return _public_workspace_result(public_record, workspace)
    return public_record


@app.post("/documentation/generation/{generation_id}/approve")
def approve_documentation_generation(
    generation_id: str,
    request: GenerationDecisionRequest,
    access: Access = Depends(authenticate),
):
    generation = _authorized_generation(generation_id, access)
    if request.decision != "approve":
        raise HTTPException(
            status_code=400,
            detail="Explicit decision 'approve' is required."
        )
    try:
        record = approve_generation(
            GENERATION_STORE_PATH,
            generation_id
        )
    except GenerationNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except GenerationConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    if record.get("status") == "stale":
        raise HTTPException(
            status_code=409,
            detail=("Generation preview is stale." if access.mode == "hosted" else record.get("failure_reason"))
            or "Generation preview is stale."
        )
    if record.get("status") == "failed":
        raise HTTPException(
            status_code=500,
            detail=("Documentation approval failed." if access.mode == "hosted" else record.get("failure_reason"))
            or "Documentation approval failed."
        )
    result = {
        "generation_id": generation_id,
        "status": record["status"],
        "generation_status": record.get("generation_status"),
        "documentation_target": record["documentation_target"],
        "audit": record.get("audit")
    }
    if access.mode == "hosted":
        return _public_workspace_result(result, resolve_repository(access, None, generation["workspace_id"]))
    return result


@app.post("/documentation/generation/{generation_id}/reject")
def reject_documentation_generation(
    generation_id: str,
    request: GenerationDecisionRequest,
    access: Access = Depends(authenticate),
):
    generation = _authorized_generation(generation_id, access)
    if request.decision != "reject":
        raise HTTPException(
            status_code=400,
            detail="Explicit decision 'reject' is required."
        )
    try:
        record = reject_generation(
            GENERATION_STORE_PATH,
            generation_id
        )
    except GenerationNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except GenerationConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    result = {
        "generation_id": generation_id,
        "status": record["status"],
        "documentation_target": record["documentation_target"],
        "audit": record.get("audit")
    }
    if access.mode == "hosted":
        return _public_workspace_result(result, resolve_repository(access, None, generation["workspace_id"]))
    return result


@app.post("/analyze")
@timed("request.analyze_git")
def analyze_repository(request: AnalyzeRequest, access: Access = Depends(authenticate)):
    workspace = resolve_repository(access, request.repository_path, request.repository_id)
    repository_path = str(workspace.path)

    try:
        analysis = get_java_file_changes(
            repository_path,
            mode=request.mode,
            base_commit=request.base_commit
        )
    except NotGitRepositoryError as error:
        detail = "Git-based analysis requires a Git repository; ZIP imports do not include Git history." if access.mode == "hosted" else str(error)
        raise HTTPException(status_code=400, detail=detail) from error
    except ValueError as error:
        detail = "Git comparison failed." if access.mode == "hosted" else str(error)
        raise HTTPException(status_code=400, detail=detail) from error
    except GitCommandError as error:
        raise HTTPException(
            status_code=500,
            detail="Git comparison failed." if access.mode == "hosted" else f"Git comparison failed: {error}"
        ) from error

    root = analysis["root"]
    results = []

    for file_change in analysis["changes"]:
        oldPath = file_change["old_path"]
        newPath = file_change["new_path"]
        filePath = file_change["file"]
        errors = []
        changes = []
        oldModel = CodeFile(
            file_path=oldPath or newPath,
            language="Java"
        )
        newModel = CodeFile(
            file_path=newPath or oldPath,
            language="Java"
        )

        for side, sourcePath, sourceContent, isJava in (
            (
                "old",
                oldPath,
                file_change["old_content"],
                bool(oldPath and oldPath.lower().endswith(".java"))
            ),
            (
                "new",
                newPath,
                file_change["new_content"],
                bool(newPath and newPath.lower().endswith(".java"))
            )
        ):
            if not isJava:
                continue
            if sourceContent is None:
                errors.append({
                    "stage": "source_read",
                    "file": sourcePath,
                    "message": (
                        f"Java source contents are unavailable for "
                        f"{side} version."
                    )
                })
                continue

            try:
                model = analyze_java_file(sourcePath, source_code=sourceContent)
                if side == "old":
                    oldModel = model
                else:
                    newModel = model
            except Exception as error:
                errors.append({
                    "stage": "java_analysis",
                    "file": sourcePath,
                    "message": str(error)
                })

        if not any(
            error["stage"] in {"source_read", "java_analysis"}
            for error in errors
        ):
            changes = compare_code_models(oldModel, newModel)
            for change in changes:
                isRemoved = change["type"] in {
                    "class_removed",
                    "method_removed",
                    "constructor_removed"
                }
                sourceFile = (
                    oldPath
                    if isRemoved and oldPath
                    else newPath or oldPath
                )
                change["source_file"] = sourceFile

                methodName = change.get("method")
                sourceModel = oldModel if isRemoved else newModel
                if change["type"] in {"class_added", "class_removed"}:
                    change["symbol_identity"] = symbol_identity(
                        sourceFile, sourceModel.package, change["class"],
                        "class", change["class"]
                    )
                if methodName:
                    classInfo = next(
                        (
                            item for item in sourceModel.classes
                            if item.name == change.get("class")
                        ),
                        None
                    )
                    candidateMethods = (
                        [
                            method for method in classInfo.methods
                            if method.name == methodName
                        ]
                        if classInfo
                        else []
                    )
                    eventLine = (
                        change.get("old_start_line")
                        if isRemoved
                        else change.get("start_line")
                    )
                    methodInfo = next(
                        (
                            method for method in candidateMethods
                            if method.start_line == eventLine
                        ),
                        candidateMethods[0]
                        if len(candidateMethods) == 1
                        else None
                    )
                    if methodInfo:
                        change["parameter_types"] = [
                            parameter.type
                            for parameter in methodInfo.parameters
                        ]
                        change["method_signature"] = (
                            symbol_signature(methodInfo.name, methodInfo.parameters)
                        )
                        change["symbol_identity"] = symbol_identity(
                            sourceFile, sourceModel.package, classInfo.name,
                            "method", methodInfo.name, methodInfo.parameters
                        )

        documentation_files = []
        drift_results = []
        javaPath = (
            newPath
            if newPath and newPath.lower().endswith(".java")
            else oldPath
        )

        try:
            documentation_files = map_code_to_documentation(
                str(root),
                javaPath
            )
        except Exception as error:
            errors.append({
                "stage": "documentation_mapping",
                "file": javaPath,
                "message": str(error)
            })

        if not any(
            error["stage"] == "documentation_mapping"
            for error in errors
        ):
            try:
                detectedDrift = detect_documentation_drift(
                    str(root),
                    documentation_files,
                    changes
                )
                for finding in detectedDrift:
                    if finding.get("type") == "documentation_error":
                        errors.append({
                            "stage": "documentation_read",
                            "file": finding.get("documentation_file"),
                            "message": finding.get("reason")
                        })
                    else:
                        drift_results.append(finding)
            except Exception as error:
                errors.append({
                    "stage": "drift_detection",
                    "file": javaPath,
                    "message": str(error)
                })

            try:
                emptyResults = find_empty_documentation_files(
                    str(root),
                    documentation_files
                )
                for finding in emptyResults:
                    if finding.get("type") == "documentation_error":
                        errors.append({
                            "stage": "documentation_read",
                            "file": finding.get("documentation_file"),
                            "message": finding.get("reason")
                        })
                    else:
                        drift_results.append(finding)
            except Exception as error:
                errors.append({
                    "stage": "empty_documentation_check",
                    "file": javaPath,
                    "message": str(error)
                })

        result = {
            "file": filePath,
            "changes": changes,
            "documentation_files": documentation_files,
            "drift": drift_results,
            "change_type": file_change["change_type"],
            "git_change_type": file_change["git_change_type"],
            "old_file": oldPath,
            "new_file": newPath
        }
        if errors:
            result["errors"] = errors
        results.append(result)

    return _public_workspace_result({
        "repository": root.name,
        "current_commit": analysis["current_commit"],
        "previous_commit": analysis["previous_commit"],
        "results": results,
        "mode": analysis["mode"]
    }, workspace)


@app.post("/documentation/generate/change")
def generate_change_preview(
    request: ChangeSuggestionRequest,
    access: Access = Depends(authenticate),
):
    workspace = resolve_repository(access, request.repository_path, request.repository_id)
    root = workspace.path.resolve()
    if not root.is_dir():
        raise HTTPException(400, "Repository path must be an existing directory.")
    if request.mode not in {"working_tree", "commits"}:
        raise HTTPException(400, "Change suggestions require a Git comparison.")

    try:
        snapshot = repository_snapshot(root)
        if len(snapshot["sources"]) > 5000:
            raise HTTPException(413, "The repository has too many Java files for an approval preview.")
        analyzed = analyze_repository(
            AnalyzeRequest(
                repository_path=request.repository_path,
                repository_id=request.repository_id,
                mode=request.mode,
                base_commit=request.base_commit,
            ),
            access,
        )
        files = [item for item in analyzed["results"] if item["file"] == request.file]
        if len(files) != 1 or files[0].get("errors"):
            raise HTTPException(409, "The selected file is unavailable or its analysis failed.")
        selected = files[0]
        matches = [
            finding for finding in selected["drift"]
            if isinstance(finding.get("evidence"), dict)
            and finding["evidence"].get("change") == request.change
        ]
        if len(matches) != 1 or request.change not in selected["changes"]:
            raise HTTPException(409, "The selected change or drift finding is no longer available. Analyze again.")
        finding = matches[0]
        kind = request.change.get("type")
        allowed = {
            "class_added", "class_removed", "method_added", "method_removed",
            "parameters_changed", "parameter_name_changed", "parameter_type_changed",
            "return_type_changed", "method_body_changed",
        }
        if kind not in allowed:
            raise HTTPException(400, "This change type cannot be generated.")
        if finding.get("finding_type") == "ambiguous_documentation_mapping":
            raise HTTPException(409, "Documentation mapping is ambiguous; resolve it before generation.")
        git_data = get_java_file_changes(str(root), request.mode, request.base_commit)
        git_files = [item for item in git_data["changes"] if item["file"] == request.file]
        if len(git_files) != 1:
            raise HTTPException(409, "The selected Git change is no longer available.")
        git_file = git_files[0]
        old_bytes, new_bytes = git_file["old_content"], git_file["new_content"]
        new_path = git_file["new_path"]
        if new_path:
            live = (root / new_path).resolve()
            if not live.is_relative_to(root) or not live.is_file() or live.read_bytes() != new_bytes:
                raise HTTPException(409, "The working source differs from the selected Git comparison.")
        elif git_file["old_path"] and (root / git_file["old_path"]).exists():
            raise HTTPException(409, "The removed source exists in the working tree; analyze again.")

        class_name = request.change.get("class")
        method_name = request.change.get("method")
        if not isinstance(class_name, str) or not class_name:
            raise HTTPException(400, "The change has no class identity.")
        if method_name is not None and (not isinstance(method_name, str) or not method_name):
            raise HTTPException(400, "The change has an invalid method identity.")
        selected_source = new_bytes if new_bytes is not None else old_bytes
        if selected_source is None:
            raise HTTPException(409, "Source evidence is unavailable.")
        source_model = analyze_java_file(new_path or git_file["old_path"], source_code=selected_source)

        def find_method(source, path, line):
            if source is None or not method_name:
                return None
            model = analyze_java_file(path or request.file, source_code=source)
            candidates = [
                method for cls in model.classes if cls.name == class_name
                for method in cls.methods if method.name == method_name
                and (line is None or method.start_line == line)
            ]
            if len(candidates) != 1:
                raise HTTPException(409, "The changed method cannot be identified uniquely.")
            return candidates[0]

        old_method = find_method(old_bytes, git_file["old_path"], request.change.get("old_start_line")) \
            if method_name and kind != "method_added" else None
        new_method = find_method(new_bytes, new_path, request.change.get("start_line")) \
            if method_name and kind != "method_removed" else None
        method = new_method or old_method
        signature = symbol_signature(method_name, method.parameters) if method else class_name
        old_signature = symbol_signature(method_name, old_method.parameters) if old_method else signature
        source_file = request.change.get("source_file")
        if not isinstance(source_file, str) or source_file != (git_file["old_path"] if kind in {"method_removed", "class_removed"} else new_path):
            raise HTTPException(409, "The source identity changed; analyze again.")
        mapping = find_documentation_mapping(
            str(root), selected["documentation_files"], class_name,
            method_name=method_name,
            parameter_types=tuple(parameter.type for parameter in (old_method or method).parameters)
            if method else None,
            source_file=source_file,
            package=source_model.package,
        )
        if mapping["errors"]:
            raise HTTPException(409, "Documentation could not be read; resolve the analysis errors.")
        if mapping["status"] == "ambiguous":
            raise HTTPException(409, "Documentation mapping is ambiguous; resolve it before generation.")
        targets = mapping["documentation_files"]
        if not targets:
            markdown_files = [path for path in selected["documentation_files"] if Path(path).suffix.lower() == ".md"]
            if len(markdown_files) > 1 or (selected["documentation_files"] and not markdown_files):
                raise HTTPException(409, "A unique Markdown documentation target could not be determined.")
            targets = markdown_files or [DEFAULT_DOCUMENTATION_TARGET]
        if len(targets) != 1:
            raise HTTPException(409, "A unique documentation target could not be determined.")
        target = targets[0]
        relative = Path(target)
        target_path = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not target_path.is_relative_to(root) or target_path.suffix.lower() != ".md":
            raise HTTPException(400, "Documentation target must be a repository-relative Markdown file.")
        existing = target_path.read_text(encoding="utf-8") if target_path.exists() else ""
        before_hash = hashlib.sha256(target_path.read_bytes()).hexdigest() if target_path.exists() else "__missing__"

        def source_excerpt(source, member):
            if source is None:
                return "(not present)"
            text = source.decode("utf-8")
            if member and member.start_line and member.end_line:
                text = "\n".join(text.splitlines()[member.start_line - 1:member.end_line])
            if len(text.encode("utf-8")) > 12000:
                raise HTTPException(413, "The selected source evidence is too large for targeted generation.")
            return text

        evidence = (
            f"Selected signature: {signature}\nPrevious signature: {old_signature}\n"
            f"Previous source:\n{source_excerpt(old_bytes, old_method)}\n\n"
            f"Current source:\n{source_excerpt(new_bytes, new_method)}"
        )
        arguments = {
            "class_name": class_name,
            "method_name": method_name or class_name,
            "change_type": kind,
            "code": evidence,
            "developer_comment": new_method.comment if new_method else None,
            "repository_path": str(root),
            "source_file": source_file,
            "require_context": True,
        }
        if not method_name:
            arguments["symbol_kind"] = "class"
        result = generate_update_for_change(**arguments)
        retrieval = result.get("rag_retrieval", {})
        if not retrieval.get("available") or (retrieval.get("indexing") or {}).get("errors"):
            raise HTTPException(503, "Repository documentation retrieval is unavailable.")
        correction = result.get("suggestion")
        if not isinstance(correction, str) or not correction.strip():
            raise HTTPException(502, "The provider returned an empty documentation correction.")
        symbol = {
            "source_file": source_file,
            "class": class_name,
            "package": source_model.package,
            "method": method_name,
            "signature": signature,
            "old_signature": old_signature,
            "start_line": request.change.get("start_line") or request.change.get("old_start_line"),
            "end_line": request.change.get("end_line") or request.change.get("old_end_line"),
        }
        identity = get_repository_identity(root)
        key = change_key(source_file, class_name, old_signature)
        prior = approved_change_blocks(GENERATION_STORE_PATH, identity, target, key)
        merged, block, key = merge_change_preview(
            existing, symbol, correction, kind,
            mapping["evidence"].get("method_headings", []), prior,
        )
        latest = get_java_file_changes(str(root), request.mode, request.base_commit)
        latest_files = [item for item in latest["changes"] if item["file"] == request.file]
        if (
            repository_snapshot(root) != snapshot
            or latest["current_commit"] != git_data["current_commit"]
            or latest["previous_commit"] != git_data["previous_commit"]
            or len(latest_files) != 1
            or latest_files[0]["old_content"] != old_bytes
            or latest_files[0]["new_content"] != new_bytes
        ):
            raise HTTPException(409, "Repository changed during generation; analyze again.")
        generation_id = uuid.uuid4().hex
        record = {
            "generation_id": generation_id,
            "repository": root.name,
            "repository_identity": identity,
            "workspace_id": workspace.repository_id,
            "repository_path": str(root),
            "documentation_target": target,
            "generated_markdown": merged,
            "existing_markdown": existing,
            "proposed_correction": correction,
            "change": request.change,
            "drift_reason": finding.get("reason"),
            "change_key": key,
            "change_block": block,
            "generated_classes": [] if method_name else [symbol],
            "generated_methods": [symbol] if method_name else [],
            "generated_constructors": [],
            "repository_overview": None,
            "ambiguous_documentation_mappings": [],
            "generation_status": "partial",
            "generation_mode": "change",
            "created_at": datetime.now().astimezone().isoformat(),
            "source_hashes": snapshot["sources"],
            "target_hash_before": before_hash,
            "repository_snapshot": snapshot,
            "preview_format": "merged_v1",
        }
        create_pending_record(GENERATION_STORE_PATH, record)
        public = {key: value for key, value in record.items() if key != "repository_path"}
        public["status"] = "pending"
        if workspace.repository_id:
            public["repository_identity"] = workspace.repository_id
        return _public_workspace_result(public, workspace)
    except GroqClientError as error:
        raise HTTPException(503, error.public_message) from error
    except AmbiguousDocumentationMapping as error:
        raise HTTPException(409, str(error)) from error
    except (ValueError, UnicodeDecodeError) as error:
        detail = "Could not generate a safe change preview." if access.mode == "hosted" else str(error)
        raise HTTPException(400, detail) from error
    except OSError as error:
        raise HTTPException(500, "Could not read or persist the change preview.") from error