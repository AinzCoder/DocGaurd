from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import stat

import pytest
from git import Repo

from app import main
from git_analysis import git_analyzer
import pipeline


@pytest.fixture
def changed_repository(tmp_path):
    path = tmp_path / "repository"
    path.mkdir()
    with Repo.init(path) as repo:
        with repo.config_writer() as config:
            config.set_value("user", "name", "DocGuard Test")
            config.set_value("user", "email", "docguard@example.test")
        java = path / "Example.java"
        java.write_text("class Example { int value() { return 1; } }\n", encoding="utf-8")
        repo.index.add(["Example.java"])
        commit = repo.index.commit("initial").hexsha
    java.write_text("class Example { int value() { return 2; } }\n", encoding="utf-8")
    return path, commit


@pytest.fixture
def track_repositories(monkeypatch):
    opened = []
    closed = []
    processes = []
    original_close = Repo.close

    def open_repo(*args, **kwargs):
        repo = Repo(*args, **kwargs)
        opened.append(repo)
        return repo

    def close_repo(repo):
        tracked = any(repo is item for item in opened)
        if tracked:
            for name in ("cat_file_all", "cat_file_header"):
                command = getattr(repo.git, name)
                if command is not None and command.proc is not None:
                    processes.append(command.proc)
        original_close(repo)
        if tracked:
            closed.append(repo)

    monkeypatch.setattr(Repo, "close", close_repo)

    def track(module):
        monkeypatch.setattr(module, "Repo", open_repo)
        return opened, closed, processes

    return track


def assert_released(opened, closed, processes):
    assert len(closed) == len(opened)
    assert all(any(repo is item for item in closed) for repo in opened)
    assert all(repo.git.cat_file_all is None and repo.git.cat_file_header is None for repo in opened)
    assert all(process.poll() is not None for process in processes)


def test_analysis_closes_cached_git_processes(changed_repository, track_repositories):
    path, _ = changed_repository
    opened, closed, processes = track_repositories(git_analyzer)

    result = git_analyzer.get_java_file_changes(str(path))

    assert result["repository"] is opened[0]
    assert result["changes"][0]["change_type"] == "M"
    assert processes
    assert_released(opened, closed, processes)


def test_analysis_allows_disposable_repository_cleanup(changed_repository):
    path, _ = changed_repository
    result = git_analyzer.get_java_file_changes(str(path))

    def remove_readonly(function, target, exc_info):
        error = exc_info[1]
        if getattr(error, "winerror", None) != 5:
            raise error
        os.chmod(target, stat.S_IWRITE)
        function(target)

    shutil.rmtree(path, onerror=remove_readonly)

    assert result["changes"] and not path.exists()


def test_analysis_closes_repository_when_reading_fails(changed_repository, track_repositories, monkeypatch):
    path, _ = changed_repository
    opened, closed, processes = track_repositories(git_analyzer)

    def fail_read(*args):
        raise OSError("test read failure")

    monkeypatch.setattr(git_analyzer, "_read_commit_file", fail_read)
    with pytest.raises(OSError, match="test read failure"):
        git_analyzer.get_java_file_changes(str(path))

    assert processes
    assert_released(opened, closed, processes)


def test_bare_repository_validation_closes_repository(tmp_path, track_repositories):
    path = tmp_path / "bare"
    with Repo.init(path, bare=True):
        pass
    opened, closed, processes = track_repositories(git_analyzer)

    with pytest.raises(ValueError, match="Bare Git repositories"):
        git_analyzer.get_java_file_changes(str(path))

    assert_released(opened, closed, processes)


def test_git_helpers_close_on_success_and_failure(changed_repository, track_repositories):
    path, commit = changed_repository
    opened, closed, processes = track_repositories(git_analyzer)

    assert b"return 1" in git_analyzer.get_file_from_commit(str(path), commit, "Example.java")
    with pytest.raises(KeyError):
        git_analyzer.get_file_from_commit(str(path), commit, "Missing.java")
    assert git_analyzer.analyze_git_repository(str(path))

    assert len(opened) == 3
    assert processes
    assert_released(opened, closed, processes)


def test_concurrent_analysis_closes_each_independent_repository(changed_repository, track_repositories):
    path, _ = changed_repository
    opened, closed, processes = track_repositories(git_analyzer)

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: git_analyzer.get_java_file_changes(str(path)), range(12)))

    assert all(result["changes"][0]["change_type"] == "M" for result in results)
    assert len(opened) == 12
    assert_released(opened, closed, processes)


def test_registration_closes_repository(changed_repository, track_repositories, monkeypatch, tmp_path):
    path, _ = changed_repository
    opened, closed, processes = track_repositories(main)
    data = tmp_path / "data"
    monkeypatch.setattr(main, "DATA_DIR", data)
    monkeypatch.setattr(main, "REPOSITORY_FILE", data / "repositories.json")

    result = main.add_repository(main.RepositoryRequest(repository_path=str(path)), main.Access("local"))

    assert result["status"] == "success"
    assert len(opened) == 1
    assert_released(opened, closed, processes)


def test_pipeline_closes_repository_on_early_return(changed_repository, track_repositories):
    path, _ = changed_repository
    opened, closed, processes = track_repositories(pipeline)

    pipeline.run_pipeline(str(path))

    assert len(opened) == 1
    assert_released(opened, closed, processes)


def test_pipeline_closes_repository_on_failure(changed_repository, track_repositories, monkeypatch):
    path, _ = changed_repository
    with Repo(str(path)) as repo:
        repo.index.add(["Example.java"])
        repo.index.commit("second")
    opened, closed, processes = track_repositories(pipeline)

    def fail_read(*args):
        raise OSError("test pipeline failure")

    monkeypatch.setattr(pipeline, "get_file_from_commit", fail_read)
    with pytest.raises(OSError, match="test pipeline failure"):
        pipeline.run_pipeline(str(path))

    assert len(opened) == 1
    assert_released(opened, closed, processes)
