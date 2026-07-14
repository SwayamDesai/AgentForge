"""Deterministic, evidence-backed repository intelligence."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import tomllib
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.repository.languages import EXTENSION_MAP

EXPLORER_VERSION = "1"
EXCLUSION_POLICY_VERSION = "2"
MAX_FILE_BYTES = 1_000_000

_SKIP_PARTS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    "coverage",
    "data",
}
_SECRET_NAMES = {
    "credentials.json",
    "secrets.json",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "id_rsa",
    "id_ed25519",
}
_MANIFEST_NAMES = {
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "setup.cfg",
    "uv.lock",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "go.mod",
    "go.sum",
    "Cargo.toml",
    "Cargo.lock",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "Makefile",
    "Dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
}


class LanguageStat(BaseModel):
    language: str
    files: int = Field(ge=0)
    bytes: int = Field(ge=0)


class Dependency(BaseModel):
    name: str
    ecosystem: str
    group: Literal["runtime", "development", "optional", "build"] = "runtime"
    constraint: str | None = None
    source_file: str


class EntryPoint(BaseModel):
    path: str
    kind: str
    command: str | None = None
    evidence: str


class TestInventory(BaseModel):
    files: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    config_files: list[str] = Field(default_factory=list)
    commands: list[str] = Field(default_factory=list)


class ArchitectureComponent(BaseModel):
    path: str
    role: str
    confidence: Literal["high", "medium", "low"]
    evidence: str


class ImportantFile(BaseModel):
    path: str
    score: int = Field(ge=0)
    reasons: list[str]


class RepositoryFile(BaseModel):
    path: str
    content_hash: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=0)
    language: str


class SkippedFile(BaseModel):
    path: str
    reason: str


class RepositoryMap(BaseModel):
    repository_id: str
    revision: str = Field(min_length=40, max_length=40)
    explorer_version: str = EXPLORER_VERSION
    exclusion_policy_version: str = EXCLUSION_POLICY_VERSION
    languages: list[LanguageStat]
    manifests: list[str]
    dependencies: list[Dependency]
    entry_points: list[EntryPoint]
    tests: TestInventory
    components: list[ArchitectureComponent]
    important_files: list[ImportantFile]
    files: list[RepositoryFile]
    skipped_files: list[SkippedFile]
    warnings: list[str]

    @property
    def cache_key(self) -> str:
        raw = (
            f"{self.repository_id}:{self.revision}:{self.explorer_version}:"
            f"{self.exclusion_policy_version}"
        )
        return hashlib.sha256(raw.encode()).hexdigest()


class RepositoryExplorer:
    """Build a stable map from tracked files in an exact Git worktree."""

    def explore(self, root: Path, repository_id: str, revision: str) -> RepositoryMap:
        root = root.expanduser().resolve()
        self._verify_revision(root, revision)
        tracked = self._tracked_files(root)
        files: list[RepositoryFile] = []
        skipped: list[SkippedFile] = []
        contents: dict[str, str] = {}

        for relative in tracked:
            path = root / relative
            reason = self._skip_reason(path, relative, root)
            if reason:
                skipped.append(SkippedFile(path=relative, reason=reason))
                continue
            raw = path.read_bytes()
            if b"\0" in raw[:8192]:
                skipped.append(SkippedFile(path=relative, reason="binary"))
                continue
            text = raw.decode("utf-8", errors="replace")
            contents[relative] = text
            files.append(
                RepositoryFile(
                    path=relative,
                    content_hash=hashlib.sha256(raw).hexdigest(),
                    size_bytes=len(raw),
                    language=EXTENSION_MAP.get(path.suffix.lower(), "unknown"),
                )
            )

        files.sort(key=lambda item: item.path)
        manifests = sorted(
            path for path in contents if Path(path).name in _MANIFEST_NAMES
        )
        dependencies, warnings = self._dependencies(contents, manifests)
        entries = self._entry_points(contents)
        tests = self._tests(contents, dependencies)
        components = self._components(files)
        important = self._important_files(files, manifests, entries, tests)
        counts: dict[str, list[int]] = {}
        for item in files:
            stats = counts.setdefault(item.language, [0, 0])
            stats[0] += 1
            stats[1] += item.size_bytes

        return RepositoryMap(
            repository_id=repository_id,
            revision=revision,
            languages=[
                LanguageStat(language=language, files=values[0], bytes=values[1])
                for language, values in sorted(
                    counts.items(), key=lambda item: (-item[1][1], item[0])
                )
            ],
            manifests=manifests,
            dependencies=dependencies,
            entry_points=entries,
            tests=tests,
            components=components,
            important_files=important,
            files=files,
            skipped_files=sorted(skipped, key=lambda item: item.path),
            warnings=warnings,
        )

    @staticmethod
    def _verify_revision(root: Path, revision: str) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Repository revision must be a lowercase full Git SHA")
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if result.returncode != 0 or result.stdout.strip() != revision:
            raise ValueError(
                "Worktree HEAD does not match the requested repository revision"
            )
        status = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "status",
                "--porcelain=v1",
                "--untracked-files=no",
            ],
            capture_output=True,
            check=False,
            timeout=30,
        )
        if status.returncode != 0 or status.stdout:
            raise ValueError(
                "Repository indexing requires a clean exact-revision worktree"
            )

    @staticmethod
    def _tracked_files(root: Path) -> list[str]:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
            timeout=30,
        )
        if result.returncode != 0:
            raise ValueError("Repository explorer requires a valid Git worktree")
        return sorted(
            item.decode("utf-8", errors="surrogateescape")
            for item in result.stdout.split(b"\0")
            if item
        )

    @staticmethod
    def _skip_reason(path: Path, relative: str, root: Path) -> str | None:
        parts = Path(relative).parts
        if any(part in _SKIP_PARTS for part in parts):
            return "excluded directory"
        name = path.name.lower()
        is_env_secret = name.startswith(".env") and name not in {
            ".env.example",
            ".env.sample",
        }
        if (
            is_env_secret
            or name in _SECRET_NAMES
            or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}
        ):
            return "secret-like file"
        if path.is_symlink():
            try:
                path.resolve().relative_to(root)
            except ValueError:
                return "symlink escapes repository"
            return "symlink"
        if not path.is_file():
            return "not a regular file"
        if path.stat().st_size > MAX_FILE_BYTES:
            return "oversized"
        return None

    def _dependencies(
        self, contents: dict[str, str], manifests: list[str]
    ) -> tuple[list[Dependency], list[str]]:
        dependencies: list[Dependency] = []
        warnings: list[str] = []
        for path in manifests:
            text = contents[path]
            name = Path(path).name
            try:
                if name == "pyproject.toml":
                    data = tomllib.loads(text)
                    project = data.get("project", {})
                    for value in project.get("dependencies", []):
                        dep, constraint = self._split_python_requirement(str(value))
                        dependencies.append(
                            Dependency(
                                name=dep,
                                constraint=constraint,
                                ecosystem="python",
                                source_file=path,
                            )
                        )
                    for group, values in project.get(
                        "optional-dependencies", {}
                    ).items():
                        for value in values:
                            dep, constraint = self._split_python_requirement(str(value))
                            dependencies.append(
                                Dependency(
                                    name=dep,
                                    constraint=constraint,
                                    ecosystem="python",
                                    group="optional",
                                    source_file=path,
                                )
                            )
                elif name == "requirements.txt":
                    for line in text.splitlines():
                        line = line.strip()
                        if line and not line.startswith(("#", "-")):
                            dep, constraint = self._split_python_requirement(line)
                            dependencies.append(
                                Dependency(
                                    name=dep,
                                    constraint=constraint,
                                    ecosystem="python",
                                    source_file=path,
                                )
                            )
                elif name == "package.json":
                    data = json.loads(text)
                    for group_name, group in (
                        ("runtime", data.get("dependencies", {})),
                        ("development", data.get("devDependencies", {})),
                    ):
                        for dep, constraint in sorted(group.items()):
                            dependencies.append(
                                Dependency(
                                    name=dep,
                                    constraint=str(constraint),
                                    ecosystem="npm",
                                    group=group_name,
                                    source_file=path,
                                )
                            )
                elif name == "go.mod":
                    for dep, constraint in re.findall(
                        r"^\s*([\w./-]+)\s+(v[^\s]+)", text, re.MULTILINE
                    ):
                        if dep != "module":
                            dependencies.append(
                                Dependency(
                                    name=dep,
                                    constraint=constraint,
                                    ecosystem="go",
                                    source_file=path,
                                )
                            )
                elif name == "Cargo.toml":
                    data = tomllib.loads(text)
                    for group_name, key in (
                        ("runtime", "dependencies"),
                        ("development", "dev-dependencies"),
                        ("build", "build-dependencies"),
                    ):
                        for dep, constraint in sorted(data.get(key, {}).items()):
                            dependencies.append(
                                Dependency(
                                    name=dep,
                                    constraint=str(constraint),
                                    ecosystem="cargo",
                                    group=group_name,
                                    source_file=path,
                                )
                            )
            except (
                ValueError,
                TypeError,
                json.JSONDecodeError,
                tomllib.TOMLDecodeError,
            ) as exc:
                warnings.append(f"Could not parse {path}: {exc}")
        unique = {
            (item.ecosystem, item.name, item.group, item.source_file): item
            for item in dependencies
        }
        return sorted(
            unique.values(), key=lambda item: (item.ecosystem, item.name, item.group)
        ), sorted(warnings)

    @staticmethod
    def _split_python_requirement(value: str) -> tuple[str, str | None]:
        match = re.match(r"^([A-Za-z0-9_.-]+)\s*(.*)$", value)
        return (match.group(1), match.group(2) or None) if match else (value, None)

    def _entry_points(self, contents: dict[str, str]) -> list[EntryPoint]:
        entries: dict[tuple[str, str], EntryPoint] = {}
        conventional = {
            "main.py",
            "app.py",
            "manage.py",
            "cli.py",
            "server.py",
            "index.js",
            "index.ts",
            "main.go",
        }
        for path, text in contents.items():
            if Path(path).name in conventional:
                entries[(path, "conventional")] = EntryPoint(
                    path=path,
                    kind="conventional",
                    evidence=f"conventional filename {Path(path).name}",
                )
            if path.endswith(".py"):
                try:
                    tree = ast.parse(text)
                    if any(
                        isinstance(node, ast.If)
                        and isinstance(node.test, ast.Compare)
                        and "__name__" in ast.unparse(node.test)
                        and "__main__" in ast.unparse(node.test)
                        for node in tree.body
                    ):
                        entries[(path, "python-main")] = EntryPoint(
                            path=path,
                            kind="python-main",
                            command=f"python {path}",
                            evidence="__name__ == '__main__' guard",
                        )
                except (SyntaxError, ValueError):
                    pass
            if Path(path).name == "package.json":
                try:
                    data = json.loads(text)
                    for script, command in sorted(data.get("scripts", {}).items()):
                        if script in {"start", "dev", "serve", "cli"}:
                            entries[(path, f"npm:{script}")] = EntryPoint(
                                path=path,
                                kind=f"npm-script:{script}",
                                command=f"npm run {script}",
                                evidence=f"package.json scripts.{script}",
                            )
                except json.JSONDecodeError:
                    pass
        return sorted(entries.values(), key=lambda item: (item.path, item.kind))

    @staticmethod
    def _tests(
        contents: dict[str, str], dependencies: list[Dependency]
    ) -> TestInventory:
        files = sorted(
            path
            for path in contents
            if re.search(
                r"(^|/)(test_[^/]+\.py|[^/]+_test\.go|[^/]+\.(test|spec)\.(js|ts|jsx|tsx)|[^/]+Tests?\.java)$",
                path,
            )
        )
        config_names = {
            "pytest.ini",
            "tox.ini",
            "jest.config.js",
            "jest.config.ts",
            "vitest.config.ts",
            "playwright.config.ts",
        }
        configs = sorted(
            path
            for path in contents
            if Path(path).name in config_names
            or (
                Path(path).name == "pyproject.toml" and "[tool.pytest" in contents[path]
            )
        )
        dep_names = {item.name.lower() for item in dependencies}
        frameworks: set[str] = set()
        commands: list[str] = []
        if any(path.endswith(".py") for path in files) or "pytest" in dep_names:
            frameworks.add("pytest")
            commands.append("pytest -q")
        if any(path.endswith("_test.go") for path in files):
            frameworks.add("go test")
            commands.append("go test ./...")
        if any(re.search(r"\.(test|spec)\.(js|ts|jsx|tsx)$", path) for path in files):
            framework = "vitest" if "vitest" in dep_names else "jest"
            frameworks.add(framework)
            commands.append("npm test")
        if any(
            path.endswith("Tests.java") or path.endswith("Test.java") for path in files
        ):
            frameworks.add("junit")
        return TestInventory(
            files=files,
            frameworks=sorted(frameworks),
            config_files=configs,
            commands=commands,
        )

    @staticmethod
    def _components(files: list[RepositoryFile]) -> list[ArchitectureComponent]:
        top = Counter(item.path.split("/", 1)[0] for item in files if "/" in item.path)
        components: list[ArchitectureComponent] = []
        for path, count in sorted(top.items()):
            lower = path.lower()
            role = (
                "tests"
                if lower in {"test", "tests", "spec"}
                else "documentation"
                if lower in {"doc", "docs"}
                else "source"
                if lower in {"src", "app", "lib", "pkg", "cmd", "api"}
                else "module"
            )
            confidence = "high" if role != "module" else "medium"
            components.append(
                ArchitectureComponent(
                    path=path,
                    role=role,
                    confidence=confidence,
                    evidence=f"top-level directory containing {count} tracked files",
                )
            )
        return components

    @staticmethod
    def _important_files(
        files: list[RepositoryFile],
        manifests: list[str],
        entries: list[EntryPoint],
        tests: TestInventory,
    ) -> list[ImportantFile]:
        manifest_set = set(manifests)
        entry_set = {item.path for item in entries}
        test_set = set(tests.files)
        important: list[ImportantFile] = []
        for item in files:
            reasons: list[str] = []
            score = 0
            name = Path(item.path).name.lower()
            if item.path in manifest_set:
                score += 100
                reasons.append("dependency/build manifest")
            if item.path in entry_set:
                score += 80
                reasons.append("entry point")
            if name.startswith("readme"):
                score += 60
                reasons.append("repository documentation")
            if item.path in test_set:
                score += 30
                reasons.append("test")
            if name in {
                "dockerfile",
                "makefile",
                "docker-compose.yml",
                "docker-compose.yaml",
            }:
                score += 40
                reasons.append("build/runtime configuration")
            if score:
                important.append(
                    ImportantFile(path=item.path, score=score, reasons=reasons)
                )
        return sorted(important, key=lambda item: (-item.score, item.path))[:30]
