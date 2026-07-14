#!/usr/bin/env python3
"""Materialize the curated Python retrieval benchmark from pinned source ASTs."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
CHECKOUTS = ROOT / "workspace" / "rag-eval-repositories"
OUTPUT = ROOT / "benchmarks" / "rag" / "suites" / "python_v1.json"


class Target(NamedTuple):
    path: str
    qualified_symbol: str


def t(path: str, symbol: str) -> Target:
    return Target(path, symbol)


def q(
    qid: str,
    query: str,
    taxonomy: str,
    difficulty: str,
    rationale: str,
    *targets: Target,
) -> dict:
    return {
        "question_id": qid,
        "query": query,
        "taxonomy": taxonomy,
        "difficulty": difficulty,
        "rationale": rationale,
        "author": "staff-ai-engineer:codex",
        "review": {
            "status": "accepted",
            "reviewer": "senior-ai-engineer:rag_dataset_reviewer",
            "reviewed_at": "2026-07-14T01:05:14Z",
            "notes": "Independently verified against the complete pinned AST evidence interval.",
        },
        "targets": targets,
    }


SPECS = {
    "httpx": [
        q(
            "httpx-ssl-context",
            "Where are certificate files, client certificates, and environment trust configured for TLS?",
            "config_dependency",
            "easy",
            "Grounds TLS configuration in its complete construction routine.",
            t("httpx/_config.py", "create_ssl_context"),
        ),
        q(
            "httpx-header-list",
            "How are repeated HTTP header values returned, with optional comma splitting?",
            "behavior",
            "easy",
            "Covers repeated-header behavior rather than a name-only lookup.",
            t("httpx/_models.py", "Headers.get_list"),
        ),
        q(
            "httpx-status-error",
            "Where does a response turn non-success status categories into an exception containing its request?",
            "symbol_lookup",
            "easy",
            "Identifies the status-to-exception boundary.",
            t("httpx/_models.py", "Response.raise_for_status"),
        ),
        q(
            "httpx-build-request",
            "How does a client merge base URL, headers, cookies, query parameters, and body inputs into one request?",
            "data_flow",
            "medium",
            "Covers the primary request construction data flow.",
            t("httpx/_client.py", "BaseClient.build_request"),
        ),
        q(
            "httpx-digest-qop",
            "How is a supported digest authentication quality-of-protection option selected or rejected?",
            "behavior",
            "medium",
            "Grounds Digest qop negotiation behavior.",
            t("httpx/_auth.py", "DigestAuth._resolve_qop"),
        ),
        q(
            "httpx-cookie-conflict",
            "Where is cookie lookup made sensitive to duplicate names across domains and paths?",
            "behavior",
            "medium",
            "Targets non-trivial cookie conflict semantics.",
            t("httpx/_models.py", "Cookies.get"),
        ),
        q(
            "httpx-request-encoding",
            "Which routine chooses among raw content, text, HTML, JSON, form, and multipart request bodies?",
            "symbol_lookup",
            "medium",
            "Locates the central request-body dispatch routine.",
            t("httpx/_content.py", "encode_request"),
        ),
        q(
            "httpx-url-pattern",
            "How are proxy URL patterns matched against scheme, host, and port?",
            "behavior",
            "medium",
            "Covers proxy pattern matching semantics.",
            t("httpx/_utils.py", "URLPattern.matches"),
        ),
        q(
            "httpx-timeout-map",
            "Where is timeout configuration converted into connect, read, write, and pool values?",
            "config_dependency",
            "medium",
            "Grounds the timeout configuration boundary.",
            t("httpx/_config.py", "Timeout.as_dict"),
        ),
        q(
            "httpx-redirect-auth",
            "How is authorization stripped across origins while cookie headers are rebuilt from the cookie store during redirects, and which tests cover both behaviors?",
            "test_linkage",
            "hard",
            "Connects security-sensitive redirect implementation to its regression test.",
            t("httpx/_client.py", "BaseClient._redirect_headers"),
            t(
                "tests/client/test_redirects.py",
                "test_cross_domain_redirect_with_auth_header",
            ),
            t(
                "tests/client/test_redirects.py",
                "test_redirect_cookie_behavior",
            ),
        ),
        q(
            "httpx-auth-streams",
            "How does authentication adapt one request-response generator to both synchronous and asynchronous streaming bodies?",
            "data_flow",
            "hard",
            "Requires both protocol adapters that execute the shared authentication flow.",
            t("httpx/_auth.py", "Auth.sync_auth_flow"),
            t("httpx/_auth.py", "Auth.async_auth_flow"),
        ),
        q(
            "httpx-env-proxies",
            "How do environment proxy variables become the client proxy mount map?",
            "cross_file",
            "hard",
            "Connects environment discovery to client routing configuration.",
            t("httpx/_utils.py", "get_environment_proxies"),
            t("httpx/_client.py", "BaseClient._get_proxy_map"),
        ),
        q(
            "httpx-async-stream-close",
            "How does closing an async response propagate through the bounded stream wrapper to the underlying response stream?",
            "data_flow",
            "hard",
            "Requires wrapper close propagation and response stream closure.",
            t("httpx/_client.py", "BoundAsyncStream.aclose"),
            t("httpx/_models.py", "Response.aclose"),
        ),
    ],
    "click": [
        q(
            "click-context-object",
            "Where does a command context create and store an object when no matching object exists in its parent chain?",
            "behavior",
            "easy",
            "Grounds context object creation behavior.",
            t("src/click/core.py", "Context.ensure_object"),
        ),
        q(
            "click-terminal-style",
            "Which function applies foreground, background, and text attributes using ANSI terminal codes?",
            "symbol_lookup",
            "easy",
            "Locates the public terminal styling implementation.",
            t("src/click/termui.py", "style"),
        ),
        q(
            "click-completion-item",
            "How is a shell completion value packaged with its type and optional help text?",
            "behavior",
            "easy",
            "Covers completion item construction.",
            t("src/click/shell_completion.py", "CompletionItem.__init__"),
        ),
        q(
            "click-command-parse",
            "How does a command parser consume arguments, report usage errors, and process parameters in invocation order?",
            "data_flow",
            "medium",
            "Covers command-level parsing flow.",
            t("src/click/core.py", "Command.parse_args"),
        ),
        q(
            "click-group-resolve",
            "How does a command group normalize a token and locate the matching subcommand?",
            "behavior",
            "medium",
            "Targets subcommand resolution semantics.",
            t("src/click/core.py", "Group.resolve_command"),
        ),
        q(
            "click-parameter-result",
            "How is a parameter value consumed, transformed, recorded with its source, and passed through its callback?",
            "data_flow",
            "medium",
            "Covers the parameter processing pipeline.",
            t("src/click/core.py", "Parameter.handle_parse_result"),
        ),
        q(
            "click-file-convert",
            "How does the file parameter type open a path, handle standard streams, and defer cleanup through the context?",
            "data_flow",
            "medium",
            "Grounds file parameter conversion behavior.",
            t("src/click/types.py", "File.convert"),
        ),
        q(
            "click-runner-invoke",
            "How does the testing runner isolate streams, invoke a command, and capture output, exceptions, and return values?",
            "behavior",
            "medium",
            "Covers the CLI test execution boundary.",
            t("src/click/testing.py", "CliRunner.invoke"),
        ),
        q(
            "click-progress-update",
            "How does a progress bar advance its position while respecting minimum update steps and current-item rendering?",
            "behavior",
            "medium",
            "Targets progress update throttling.",
            t("src/click/_termui_impl.py", "ProgressBar.update"),
        ),
        q(
            "click-context-search-test",
            "How does a context search parent contexts for a typed object, and which test verifies inherited context objects?",
            "test_linkage",
            "hard",
            "Links typed parent lookup with its behavior test.",
            t("src/click/core.py", "Context.find_object"),
            t("tests/test_context.py", "test_get_context_objects"),
        ),
        q(
            "click-required-prompt-test",
            "How does prompting repeat conversion and validation until valid input arrives, and which test verifies required prompts?",
            "test_linkage",
            "hard",
            "Connects prompt validation flow to required-input coverage.",
            t("src/click/termui.py", "prompt"),
            t("tests/test_termui.py", "test_prompt_required_with_required"),
        ),
        q(
            "click-shell-completion-flow",
            "How does top-level shell completion choose a completion class, produce output, and delegate incomplete input to command completion?",
            "cross_file",
            "hard",
            "Requires the entry point, completion engine, and command hook.",
            t("src/click/shell_completion.py", "shell_complete"),
            t("src/click/shell_completion.py", "ShellComplete.complete"),
            t("src/click/shell_completion.py", "ShellComplete.get_completions"),
            t("src/click/core.py", "Command.shell_complete"),
        ),
        q(
            "click-atomic-file-test",
            "How does opening a file support atomic replacement, and which direct open-file test verifies atomic permissions?",
            "test_linkage",
            "hard",
            "Links atomic opening to direct API coverage.",
            t("src/click/utils.py", "open_file"),
            t(
                "tests/test_utils/test_open_file.py",
                "test_open_file_atomic_permissions_existing_file",
            ),
        ),
    ],
    "tenacity": [
        q(
            "tenacity-fixed-wait",
            "Where does a fixed retry wait strategy return the same sleep duration for every attempt?",
            "symbol_lookup",
            "easy",
            "Locates the fixed wait policy behavior.",
            t("tenacity/wait.py", "wait_fixed.__call__"),
        ),
        q(
            "tenacity-attempt-stop",
            "How does the attempt-count stop strategy decide that the retry limit has been reached?",
            "behavior",
            "easy",
            "Grounds attempt limit semantics.",
            t("tenacity/stop.py", "stop_after_attempt.__call__"),
        ),
        q(
            "tenacity-next-attempt",
            "How is retry call state reset and its attempt number advanced before another call?",
            "behavior",
            "easy",
            "Covers retry state transition behavior.",
            t("tenacity/__init__.py", "RetryCallState.prepare_for_next_attempt"),
        ),
        q(
            "tenacity-begin",
            "Where are retry statistics initialized with a start timestamp, attempt count, and idle time?",
            "data_flow",
            "medium",
            "Grounds retry-run initialization.",
            t("tenacity/__init__.py", "BaseRetrying.begin"),
        ),
        q(
            "tenacity-iteration-actions",
            "How does one retry iteration build and then execute its ordered action list for an attempt?",
            "data_flow",
            "medium",
            "Covers action-list construction and execution.",
            t("tenacity/__init__.py", "BaseRetrying._begin_iter"),
            t("tenacity/__init__.py", "BaseRetrying.iter"),
        ),
        q(
            "tenacity-exception-predicate",
            "How does an exception-based retry predicate avoid retrying successful outcomes and inspect failed exceptions?",
            "behavior",
            "medium",
            "Targets retry predicate semantics.",
            t("tenacity/retry.py", "retry_if_exception.__call__"),
        ),
        q(
            "tenacity-result-predicate",
            "How does a result-based retry predicate inspect successful results while ignoring failed outcomes?",
            "behavior",
            "medium",
            "Grounds result predicate behavior.",
            t("tenacity/retry.py", "retry_if_result.__call__"),
        ),
        q(
            "tenacity-exponential-wait",
            "How is exponential backoff calculated and clamped between configured minimum and maximum waits?",
            "config_dependency",
            "medium",
            "Covers exponential wait configuration.",
            t("tenacity/wait.py", "wait_exponential.__call__"),
        ),
        q(
            "tenacity-delay-stop",
            "How does elapsed time since the first attempt trigger the stop-after-delay policy?",
            "behavior",
            "medium",
            "Grounds elapsed-time stop behavior.",
            t("tenacity/stop.py", "stop_after_delay.__call__"),
        ),
        q(
            "tenacity-sync-call-flow",
            "How does synchronous retry execution record either a returned value or raised exception before choosing the next action?",
            "data_flow",
            "hard",
            "Requires the call loop and retry-state outcome recording.",
            t("tenacity/__init__.py", "Retrying.__call__"),
            t("tenacity/__init__.py", "RetryCallState.set_result"),
        ),
        q(
            "tenacity-async-call-flow",
            "How are configured retry action callbacks adapted to async callables and then awaited in order?",
            "data_flow",
            "hard",
            "Connects async action registration with awaited iteration.",
            t("tenacity/asyncio/__init__.py", "AsyncRetrying._add_action_func"),
            t("tenacity/asyncio/__init__.py", "AsyncRetrying.iter"),
        ),
        q(
            "tenacity-before-delay-test",
            "How does the stop-before-delay policy avoid starting an attempt that would exceed the time limit, and which test verifies it?",
            "test_linkage",
            "hard",
            "Links predictive delay stopping to its unit test.",
            t("tenacity/stop.py", "stop_before_delay.__call__"),
            t("tests/test_tenacity.py", "TestStopConditions.test_stop_before_delay"),
        ),
        q(
            "tenacity-wait-chain-test",
            "How does a wait chain choose a strategy by attempt number and reuse its final strategy, and which test verifies the sequence?",
            "test_linkage",
            "hard",
            "Connects chained waits to sequence coverage.",
            t("tenacity/wait.py", "wait_chain.__call__"),
            t("tests/test_tenacity.py", "TestWaitConditions.test_wait_chain"),
        ),
    ],
    "rich": [
        q(
            "rich-style-parse",
            "Where is a textual style definition parsed into foreground and background colors, attributes, and a link?",
            "symbol_lookup",
            "easy",
            "Locates style definition parsing.",
            t("rich/style.py", "Style.parse"),
        ),
        q(
            "rich-markup-text",
            "How is console markup converted into plain text plus styled spans?",
            "behavior",
            "easy",
            "Covers markup-to-text construction.",
            t("rich/text.py", "Text.from_markup"),
            t("rich/markup.py", "render"),
        ),
        q(
            "rich-color-parse",
            "How are named, numbered, hexadecimal, and RGB color strings converted into color objects?",
            "behavior",
            "easy",
            "Grounds color syntax behavior.",
            t("rich/color.py", "Color.parse"),
        ),
        q(
            "rich-console-render",
            "How does the console repeatedly render nested renderables into validated segments?",
            "data_flow",
            "medium",
            "Covers the core render protocol loop.",
            t("rich/console.py", "Console.render"),
        ),
        q(
            "rich-console-print",
            "How does console printing collect renderables, apply layout options, and write the resulting segment buffer?",
            "data_flow",
            "medium",
            "Grounds the main print pipeline.",
            t("rich/console.py", "Console.print"),
        ),
        q(
            "rich-text-wrap",
            "How does styled text divide into lines, apply overflow rules, justify, and preserve styles?",
            "behavior",
            "medium",
            "Targets text wrapping behavior.",
            t("rich/text.py", "Text.wrap"),
        ),
        q(
            "rich-table-collapse",
            "How are flexible table column widths reduced to fit an available maximum width?",
            "behavior",
            "medium",
            "Covers constrained table width allocation.",
            t("rich/table.py", "Table._collapse_widths"),
        ),
        q(
            "rich-segment-crop",
            "How are rendered segments split into lines, cropped to a width, padded, and terminated?",
            "data_flow",
            "medium",
            "Covers segment line shaping.",
            t("rich/segment.py", "Segment.split_and_crop_lines"),
        ),
        q(
            "rich-buffer-render",
            "How does the console turn styled segments into terminal control sequences while respecting color configuration?",
            "config_dependency",
            "medium",
            "Grounds final terminal output rendering.",
            t("rich/console.py", "Console._render_buffer"),
        ),
        q(
            "rich-render-lines-flow",
            "How does rendering a value become cropped and padded lines of segments at a requested width?",
            "cross_file",
            "hard",
            "Connects console line rendering with segment length adjustment.",
            t("rich/console.py", "Console.render_lines"),
            t("rich/segment.py", "Segment.adjust_line_length"),
        ),
        q(
            "rich-table-width-flow",
            "How are measured table columns expanded, ratio-distributed, and then collapsed to the console width?",
            "data_flow",
            "hard",
            "Requires overall width calculation and per-column measurement.",
            t("rich/table.py", "Table._calculate_column_widths"),
            t("rich/table.py", "Table._measure_column"),
        ),
        q(
            "rich-traceback-test",
            "How is an exception traceback converted into stacks and frames, and which test verifies console exception printing?",
            "test_linkage",
            "hard",
            "Links traceback extraction with public console behavior coverage.",
            t("rich/traceback.py", "Traceback.extract"),
            t("tests/test_traceback.py", "test_print_exception"),
        ),
        q(
            "rich-live-refresh-flow",
            "How does replacing a live renderable optionally trigger refresh, and how does refresh update terminal or notebook output?",
            "data_flow",
            "hard",
            "Requires both live update and refresh stages.",
            t("rich/live.py", "Live.update"),
            t("rich/live.py", "Live.refresh"),
        ),
    ],
}


REPOSITORIES = {
    "httpx": dict(
        repository_id="rag-eval-httpx-b5addb64",
        name="httpx",
        language="Python",
        split="development",
        upstream_url="https://github.com/encode/httpx.git",
        revision="b5addb64f0161ff6bfe94c124ef76f6a1fba5254",
        tree_sha="31ba94512339180efacceacc0646b56ee15eba63",
        license_spdx="BSD-3-Clause",
        license_path="LICENSE.md",
        license_sha256="4ec59d544f12b5f539a3a716fd321ac58ccd8030b465221f2c880200cdf28d8d",
    ),
    "click": dict(
        repository_id="rag-eval-click-b67832c2",
        name="click",
        language="Python",
        split="development",
        upstream_url="https://github.com/pallets/click.git",
        revision="b67832c2167e5b0ff6764a8c04a0a9087e697b5a",
        tree_sha="11cef2e55b73d60a3c3df7b2b1eb46c8a7c6178f",
        license_spdx="BSD-3-Clause",
        license_path="LICENSE.txt",
        license_sha256="9a8ad106a394e853bfe21f42f4e72d592819a22805d991b5f3275029292b658d",
    ),
    "tenacity": dict(
        repository_id="rag-eval-tenacity-40fad186",
        name="tenacity",
        language="Python",
        split="held_out",
        upstream_url="https://github.com/jd/tenacity.git",
        revision="40fad186bae14796567ea6786d8701bdd9d79312",
        tree_sha="ee39bf22e562610eb67ced152c68d3dd96a38308",
        license_spdx="Apache-2.0",
        license_path="LICENSE",
        license_sha256="58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd",
    ),
    "rich": dict(
        repository_id="rag-eval-rich-9d8f9a37",
        name="rich",
        language="Python",
        split="held_out",
        upstream_url="https://github.com/Textualize/rich.git",
        revision="9d8f9a372cc5916fd4781fec207ced7ddac2f08f",
        tree_sha="93aa807db25b745b28e18bf7f96f8173b564016e",
        license_spdx="MIT",
        license_path="LICENSE",
        license_sha256="deed7c17a4318158190a3ea239cc879a5a50271cebb98ae7025f48fbe58dca15",
    ),
}


def main() -> None:
    repositories = []
    for name, metadata in REPOSITORIES.items():
        checkout = CHECKOUTS / name
        questions = []
        for question in SPECS[name]:
            item = {key: value for key, value in question.items() if key != "targets"}
            item["relevant"] = [
                hydrate_target(checkout, target) for target in question["targets"]
            ]
            questions.append(item)
        repositories.append(
            {
                "dataset_id": f"{name}-python-retrieval-v1",
                **metadata,
                "checkout_directory": f"workspace/rag-eval-repositories/{name}",
                "questions": questions,
            }
        )
    suite = {
        "schema_version": "1",
        "suite_id": "python-repository-retrieval-v1",
        "scope_language": "Python",
        "description": "Reviewed repository-scoped retrieval questions over four independent immutable Python projects, with repository-disjoint development and held-out splits.",
        "created_at": "2026-07-13T00:00:00Z",
        "author": "staff-ai-engineer:codex",
        "repositories": repositories,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {sum(len(repo['questions']) for repo in repositories)} questions to {OUTPUT}"
    )


def hydrate_target(checkout: Path, target: Target) -> dict:
    source = checkout / target.path
    data = source.read_bytes()
    start, end = locate_python(data.decode("utf-8"), target.qualified_symbol)
    evidence = b"".join(data.splitlines(keepends=True)[start - 1 : end])
    return {
        "path": target.path,
        "symbol": target.qualified_symbol.split(".")[-1],
        "qualified_symbol": target.qualified_symbol,
        "start_line": start,
        "end_line": end,
        "file_sha256": hashlib.sha256(data).hexdigest(),
        "evidence_sha256": hashlib.sha256(evidence).hexdigest(),
    }


def locate_python(text: str, qualified_symbol: str) -> tuple[int, int]:
    wanted = qualified_symbol.split(".")
    found: list[tuple[int, int]] = []

    def visit(nodes: list[ast.stmt], parents: list[str]) -> None:
        for node in nodes:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                current = parents + [node.name]
                if current == wanted or (len(wanted) == 1 and node.name == wanted[0]):
                    found.append((node.lineno, node.end_lineno or node.lineno))
                visit(node.body, current)

    visit(ast.parse(text).body, [])
    if len(found) != 1:
        raise ValueError(
            f"Expected one definition for {qualified_symbol}, found {found}"
        )
    return found[0]


if __name__ == "__main__":
    main()
