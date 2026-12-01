from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/privacy_guard.py"
spec = importlib.util.spec_from_file_location("privacy_guard", SCRIPT)
assert spec is not None and spec.loader is not None
guard = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = guard
spec.loader.exec_module(guard)

ENV_SECRET_NAME = "FEISHU_APP_SECRET"


def fixture_key() -> str:
    return "sk-" + "A1" * 16


@pytest.mark.parametrize("path", [
    "PRD.md", "PRD_v4.md", "docs/PRD_v2.md", ".env", "config/.env", ".env.local",
    "nested/.env.production", "config/config.yaml", "config/sensitive_words.txt",
    "data/reset_bot.db", "data/cache.json", "output/post.png", "logs/today.txt",
    "browser_profiles/x/state.json", "nested/browser_profiles/x/state.json",
    "state.db", "state.sqlite", "state.sqlite3", "cert.pem", "private.key",
    "cookies.json", "x_cookie_store.json", "CONFIG\\CONFIG.YAML",
])
def test_forbidden_paths(path: str) -> None:
    findings = guard.scan_bytes(path, b"")
    assert len(findings) == 1
    assert findings[0].rule.startswith("path.")
    assert findings[0].line is None


@pytest.mark.parametrize("path", [
    "config/config.example.yaml", "config/.env.example", ".env.example", ".env.local.example",
    "config/sensitive_words.example.txt", "README.md", "src/reset_bot/config.py",
    "metadata/file.txt", "tests/test_config.py",
])
def test_allowed_paths(path: str) -> None:
    assert guard.forbidden_path_rule(path) is None


@pytest.mark.parametrize("token,rule", [
    ("sk-" + "A" * 16, "api-key.openai-anthropic"),
    ("sk-" + "ant-" + "B" * 20, "api-key.openai-anthropic"),
    ("AIza" + "a" * 20, "api-key.google"),
    ("ghp_" + "A" * 20, "api-key.github"),
    ("github_pat_" + "B" * 20, "api-key.github-pat"),
    ("xoxb-" + "1" * 10, "api-key.slack"),
    ("xoxa-" + "1" * 10, "api-key.slack"),
    ("xoxp-" + "1" * 10, "api-key.slack"),
    ("xoxr-" + "1" * 10, "api-key.slack"),
    ("xoxs-" + "1" * 10, "api-key.slack"),
    ("cli_" + "a" * 12, "feishu.app-id"),
    ("ou_" + "b" * 16, "feishu.open-id"),
    ("oc_" + "c" * 16, "feishu.chat-id"),
    ("-----BEGIN " + "PRIVATE KEY-----", "private-key"),
    ("-----BEGIN " + "RSA PRIVATE KEY-----", "private-key"),
    ("-----BEGIN " + "EC PRIVATE KEY-----", "private-key"),
    ("-----BEGIN " + "OPENSSH PRIVATE KEY-----", "private-key"),
])
def test_forbidden_content_and_safe_findings(token: str, rule: str) -> None:
    findings = guard.scan_text("settings.txt", f"comment\nvalue={token}\n")
    assert [finding.rule for finding in findings] == [rule]
    assert findings[0].line == 2
    assert token not in repr(findings)
    assert findings[0].preview == "[REDACTED]"


@pytest.mark.parametrize("prefix", ["C:" + "\\Users\\", "D:" + "/Users/", "/" + "Users/",
                                        "/" + "home/"])
def test_personal_paths(prefix: str) -> None:
    private_path = prefix + "fixture_person" + "/project"
    findings = guard.scan_text("notes.txt", private_path)
    assert [finding.rule for finding in findings] == ["personal-home-path"]
    assert "fixture_person" not in repr(findings)


@pytest.mark.parametrize("name", ["<user>", "<name>", "example", "your_user"])
def test_placeholder_home_paths_allowed(name: str) -> None:
    for prefix in ("C:" + "\\Users\\", "D:" + "/Users/", "/" + "Users/", "/" + "home/"):
        assert not guard.scan_text("README.md", prefix + name + "/project")


@pytest.mark.parametrize("assignment", [
    "=some-private-value", "='some-private-value'", '= "some-private-value" # comment',
    " = some-private-value # comment",
])
def test_nonempty_feishu_secret(assignment: str) -> None:
    findings = guard.scan_text("settings.txt", ENV_SECRET_NAME + assignment)
    assert [finding.rule for finding in findings] == ["feishu.app-secret"]
    assert "some-private-value" not in repr(findings)


@pytest.mark.parametrize("value", ["", "''", '""', "# fill locally", "your_feishu_app_secret",
                                      "<secret>", "${LOCAL_SECRET}"])
def test_empty_or_placeholder_feishu_secret(value: str) -> None:
    assert not guard.scan_text("config/.env.example", f"{ENV_SECRET_NAME}={value}")


def test_opt_out_is_fixture_only_and_line_local() -> None:
    token = fixture_key()
    opted_out = token + " # privacy-guard: allow\n"
    assert not guard.scan_text("tests/fixtures/settings.txt", opted_out)
    for path in ("src/reset_bot/config.py", "tests/test_privacy_guard.py", "README.md",
                 "tests/fixtures/../../config.py", "fixtures/settings.txt"):
        assert guard.scan_text(path, opted_out)
    findings = guard.scan_text("tests/fixtures/settings.txt", opted_out + token)
    assert len(findings) == 1 and findings[0].line == 2
    assert guard.scan_bytes("tests/fixtures/.env", opted_out.encode())[0].rule == "path.env"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
def test_unicode_text_encodings(encoding: str) -> None:
    findings = guard.scan_bytes("notes.txt", ("注释\n" + fixture_key()).encode(encoding))
    assert len(findings) == 1


def test_binary_files_skip_content_but_enforce_paths() -> None:
    data = b"\x89PNG\x00\xff" + fixture_key().encode()
    assert not guard.scan_bytes("image.png", data)
    assert guard.scan_bytes("data/image.png", data)[0].rule == "path.runtime"
    assert not guard.scan_bytes("binary.bin", b"\xff\xfe\x01")


def test_shipped_templates_are_clean() -> None:
    for path in ("config/config.example.yaml", "config/.env.example",
                 "config/selectors.yaml", "config/sensitive_words.example.txt"):
        assert not guard.scan_bytes(path, (ROOT / path).read_bytes())


def test_filenames_cannot_leak_tokens_or_personal_paths() -> None:
    private_path = "C:" + "\\Users\\" + "fixture_person" + "\\" + fixture_key() + ".txt"
    findings = guard.scan_text(private_path, fixture_key())
    assert "fixture_person" not in repr(findings)
    assert fixture_key() not in repr(findings)


def test_cli_runs_without_site_packages_and_returns_clean_json() -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT), "--paths", "config/config.example.yaml",
         "config/.env.example"], cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert json.loads(result.stdout) == {"findings": [], "errors": []}
    assert result.stderr == ""


def test_cli_violation_has_no_secret_leakage(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    private = fixture_key()
    app_secret = "opaque-private-app-secret"
    path.write_text(f"{private}\n{ENV_SECRET_NAME}={app_secret}\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT), "--paths", str(path)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert len(report["findings"]) == 2
    for finding in report["findings"]:
        assert set(finding) == {"file", "line", "rule", "preview"}
    assert private not in result.stdout + result.stderr
    assert app_secret not in result.stdout + result.stderr


def test_cli_io_failure_is_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert guard.main(["--paths", fixture_key() + ".txt"]) == 2
    output = capsys.readouterr()
    assert fixture_key() not in output.out + output.err
    assert json.loads(output.out)["errors"]


def test_cli_invalid_arguments_do_not_echo_secrets(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        guard.main(["--staged", "--unknown", fixture_key()])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert fixture_key() not in output.out + output.err
    assert json.loads(output.out)["errors"]


def test_staged_mode_reads_index_and_handles_unusual_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    name = "notes with spaces\nand unicode 注释.txt"
    (tmp_path / name.replace("\n", "_")).write_text("clean working copy", encoding="utf-8")

    def fake_run(command, **kwargs):
        assert kwargs["stderr"] == subprocess.PIPE
        calls.append(command)
        if command[1:] == ["rev-parse", "--show-toplevel"]:
            output = str(tmp_path).encode() + b"\n"
        elif command[1:] == ["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"]:
            output = name.encode() + b"\x00"
        elif command[1:] == ["show", ":" + name]:
            output = fixture_key().encode()
        else:
            pytest.fail("Unexpected Git command")
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr=b"")

    monkeypatch.setattr(guard, "find_git", lambda: "fixture-git")
    monkeypatch.setattr(guard.subprocess, "run", fake_run)
    findings = guard.inspect_git("staged", tmp_path)
    assert len(findings) == 1
    assert findings[0].file == name
    assert calls[-1] == ["fixture-git", "show", ":" + name]


def test_all_tracked_reads_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tracked.txt").write_text(fixture_key(), encoding="utf-8")
    (tmp_path / "untracked.txt").write_text(fixture_key(), encoding="utf-8")
    calls = []

    def fake_git(executable, root, *args):
        calls.append(args)
        return str(tmp_path).encode() if args[0] == "rev-parse" else b"tracked.txt\x00"

    monkeypatch.setattr(guard, "find_git", lambda: "fixture-git")
    monkeypatch.setattr(guard, "_git", fake_git)
    findings = guard.inspect_git("all-tracked", tmp_path)
    assert [finding.file for finding in findings] == ["tracked.txt"]
    assert calls[-1] == ("ls-files", "-z")


def test_find_git_prefers_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard.shutil, "which", lambda name: "fixture-git")
    assert guard.find_git() == "fixture-git"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows fallback")
def test_find_git_windows_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard.shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    assert guard.find_git() == str(Path(r"C:\Program Files\Git\cmd\git.exe"))


def test_missing_git_fails_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard.shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    with pytest.raises(guard.GuardError, match="--paths"):
        guard.find_git()


def test_git_failure_never_echoes_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stdout=b"", stderr=fixture_key().encode())

    monkeypatch.setattr(guard.subprocess, "run", fake_run)
    with pytest.raises(guard.GuardError) as error:
        guard._git("fixture-git", tmp_path, "show", ":settings.txt")
    assert fixture_key() not in str(error.value)
