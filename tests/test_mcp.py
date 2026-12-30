"""The MCP server, driven by the official SDK's client, and its six tools."""

from __future__ import annotations

import re
import subprocess
import sys
import threading
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import MCPError
from mcp_types import INVALID_PARAMS

from bytely.graph.build import build_graph
from bytely.mcp import tools
from bytely.mcp.server import NO_GRAPH, create_server
from bytely.mcp.tools import MAX_REPLY_CHARS, TOOLS, Tool, Workspace

if TYPE_CHECKING:
    from pathlib import Path

    from mcp_types import CallToolResult

# The protocol each kind of client ends up with: an old one opens with the
# `initialize` handshake, a new one finds the stateless protocol by asking.
MODES = {"legacy": "2025-11-25", "auto": "2026-07-28"}

STORE = (
    "class Store:\n"
    "    def save(self, key: str) -> None:\n"
    "        write_file(key)\n"
    "\n"
    "\n"
    "def write_file(path: str) -> None:\n"
    "    pass\n"
)


def _project(root: Path) -> None:
    (root / "pkg").mkdir(parents=True, exist_ok=True)
    (root / "pkg" / "store.py").write_text(STORE, encoding="utf-8")


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A project that has been built once, as the server sees it."""
    _project(tmp_path)
    build_graph(str(tmp_path))
    return Workspace(tmp_path, create=False)


async def _call(
    workspace: Workspace, tool: str, **arguments: Any
) -> CallToolResult:
    async with Client(create_server(workspace)) as client:
        return await client.call_tool(tool, arguments)


def _text(result: CallToolResult) -> str:
    [content] = result.content
    assert content.type == "text"
    return content.text


@pytest.mark.parametrize("mode", MODES)
async def test_old_and_new_clients_can_list_and_call(
    workspace: Workspace, mode: str
) -> None:
    async with Client(create_server(workspace), mode=mode) as client:
        assert client.protocol_version == MODES[mode]
        assert client.server_info is not None
        assert client.server_info.name == "bytely"
        assert "bytely_find_code" in (client.instructions or "")
        listed = await client.list_tools()
        assert [tool.name for tool in listed.tools] == [t.name for t in TOOLS]
        found = await client.call_tool("bytely_file_api", {"file": "store.py"})
        assert not found.is_error

        with pytest.raises(MCPError) as unknown:
            await client.call_tool("nope", {})
        assert unknown.value.code == INVALID_PARAMS


@pytest.mark.parametrize("mode", MODES)
async def test_mcp_command_serves_clients_over_stdio(
    workspace: Workspace, mode: str
) -> None:
    command = StdioServerParameters(
        command=sys.executable,
        args=["-P", "-m", "bytely", "mcp", str(workspace.root)],
    )
    async with Client(command, mode=mode) as client:
        api = await client.call_tool("bytely_file_api", {"file": "store.py"})
        assert "skeleton — pkg/store.py" in _text(api)


async def test_a_slow_tool_does_not_block_the_server(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()

    def slow(_workspace: Workspace, _arguments: dict[str, Any]) -> str:
        assert release.wait(timeout=30)
        return "done"

    tool = Tool("slow", "Waits.", {"type": "object"}, slow)
    monkeypatch.setitem(tools.TOOLS_BY_NAME, "slow", tool)
    answers: list[str] = []

    async def call_slow(client: Client) -> None:
        answers.append(_text(await client.call_tool("slow", {})))

    async with (
        Client(create_server(workspace)) as client,
        anyio.create_task_group() as group,
    ):
        group.start_soon(call_slow, client)
        await anyio.sleep(0.1)
        # Listing is answered while the tool is still running.
        with anyio.fail_after(10):
            await client.list_tools()
        assert answers == []
        release.set()
    assert answers == ["done"]


async def test_a_crash_in_a_tool_is_reported_not_fatal(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_workspace: Workspace, _arguments: dict[str, Any]) -> str:
        raise RuntimeError("boom")

    tool = Tool("broken", "Fails.", {"type": "object"}, broken)
    monkeypatch.setitem(tools.TOOLS_BY_NAME, "broken", tool)
    async with Client(create_server(workspace)) as client:
        failed = await client.call_tool("broken", {})
        assert failed.is_error
        assert _text(failed) == "broken failed: boom"
        assert not (await client.call_tool("bytely_repo_map", {})).is_error


async def test_tools_list_describes_every_tool(workspace: Workspace) -> None:
    async with Client(create_server(workspace)) as client:
        listed = (await client.list_tools()).tools
    for tool in listed:
        assert tool.description
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert set(schema.get("required", [])) <= set(schema["properties"])
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint
        assert tool.annotations.open_world_hint is False


async def test_a_directory_without_a_graph_gets_no_tools_and_is_not_indexed(
    tmp_path: Path,
) -> None:
    _project(tmp_path)
    fresh = Workspace(tmp_path, create=False)
    async with Client(create_server(fresh)) as client:
        assert (await client.list_tools()).tools == []
        called = await client.call_tool("bytely_find_code", {"query": "save"})
    assert called.is_error
    assert _text(called) == NO_GRAPH
    assert not (tmp_path / "bytely").exists()


async def test_each_tool_answers_from_the_graph(workspace: Workspace) -> None:
    found = await _call(
        workspace, "bytely_find_code", query="save store", limit=1
    )
    assert not found.is_error
    text = _text(found)
    assert "save · method · pkg/store.py:L2-L3" in text
    # Code is included by default, as the reference implementation does.
    assert "def save(self, key: str) -> None:" in text
    # The follow-up advice names this surface's tools.
    assert 'bytely_file_api file="pkg/store.py"' in text
    assert "bytely skeleton" not in text

    traced = await _call(workspace, "bytely_trace_calls", symbol="write_file")
    assert "calls ← Store.save · method" in _text(traced)
    out = await _call(
        workspace, "bytely_trace_calls", symbol="Store.save", direction="out"
    )
    assert "calls → write_file · function" in _text(out)

    every = await _call(
        workspace, "bytely_find_all", pattern="WRITE_FILE", ignore_case=True
    )
    assert "2 hits in 2 symbols" in _text(every)

    api = await _call(workspace, "bytely_file_api", file="store.py")
    assert "- L6-L7  function write_file" in _text(api)

    repo = await _call(workspace, "bytely_repo_map", max_dirs=2)
    assert _text(repo).startswith("repo map — 1 file")

    fresh = await _call(workspace, "bytely_check_freshness", no_cache=True)
    assert _text(fresh) == "fresh: Graph is up to date.\n"


async def test_trace_calls_takes_files_scopes_and_full_depth(
    workspace: Workspace,
) -> None:
    (workspace.root / "pkg" / "app.py").write_text(
        "from pkg.store import write_file\n"
        "\n"
        "\n"
        "def run() -> None:\n"
        "    write_file('x')\n",
        encoding="utf-8",
    )
    # A file stands for what it defines: its outside dependents are listed
    # with the definition they reach; calls inside the file are not.
    by_file = await _call(workspace, "bytely_trace_calls", file="pkg/store.py")
    text = _text(by_file)
    assert "calls ← run · function · pkg/app.py:L4-L5  (via write_file)" in (
        text
    )
    assert "save · method" not in text.split("\n", 2)[-1]

    full = await _call(
        workspace, "bytely_trace_calls", symbol="write_file", depth="full"
    )
    assert not full.is_error

    elsewhere = await _call(
        workspace, "bytely_trace_calls", symbol="write_file", **{"in": "other"}
    )
    assert elsewhere.is_error
    assert "No symbol matches 'write_file' under other" in _text(elsewhere)


async def test_unknown_arguments_are_ignored_and_bad_ones_explained(
    workspace: Workspace,
) -> None:
    extra = await _call(workspace, "bytely_repo_map", verbose=True)
    assert not extra.is_error

    cases = [
        ("bytely_find_code", {}, "query"),
        ("bytely_find_code", {"query": "x", "limit": 0}, "limit"),
        ("bytely_trace_calls", {"symbol": "save", "depth": "deep"}, "depth"),
        ("bytely_trace_calls", {"symbol": "nothing"}, "No symbol matches"),
        ("bytely_find_all", {"pattern": "("}, "Invalid pattern"),
        ("bytely_file_api", {"file": "nope.py"}, "No indexed file matches"),
    ]
    for tool, arguments, expected in cases:
        result = await _call(workspace, tool, **arguments)
        assert result.is_error, (tool, arguments)
        assert expected in _text(result), (tool, arguments)


async def test_a_rebuild_is_announced_and_an_unchanged_graph_is_reused(
    workspace: Workspace,
) -> None:
    first = await _call(workspace, "bytely_file_api", file="store.py")
    assert not _text(first).startswith("(graph refreshed")
    graph = workspace.last.graph if workspace.last else None

    again = await _call(workspace, "bytely_file_api", file="store.py")
    assert not _text(again).startswith("(graph refreshed")
    assert workspace.last is not None
    assert workspace.last.graph is graph  # reused, not re-read

    (workspace.root / "pkg" / "extra.py").write_text(
        "def added():\n    pass\n", encoding="utf-8"
    )
    changed = await _call(workspace, "bytely_file_api", file="extra.py")
    assert _text(changed).startswith("(graph refreshed: 1 file re-parsed)")


async def test_a_scoped_graph_stays_scoped(tmp_path: Path) -> None:
    _project(tmp_path)
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "lib.py").write_text(
        "def write_file():\n    pass\n", encoding="utf-8"
    )
    build_graph(str(tmp_path), exclude_patterns=["vendor/**"])
    scoped = Workspace(tmp_path, create=False)

    hits = await _call(scoped, "bytely_find_all", pattern="write_file")
    assert "vendor/" not in _text(hits)
    fresh = await _call(scoped, "bytely_check_freshness")
    assert _text(fresh).startswith("fresh")


async def test_a_runaway_pattern_is_an_error_and_the_server_keeps_answering(
    workspace: Workspace,
) -> None:
    (workspace.root / "pkg" / "long.py").write_text(
        f"TEXT = '{'a' * 60}!'\n", encoding="utf-8"
    )
    stopped = await _call(workspace, "bytely_find_all", pattern="(a|aa)+$")
    assert stopped.is_error
    assert "too slow" in _text(stopped)

    literal = await _call(
        workspace, "bytely_find_all", pattern="aaa!", fixed=True
    )
    assert "1 hits" in _text(literal)


async def test_a_huge_reply_is_cut_at_a_line_and_says_so(
    workspace: Workspace,
) -> None:
    (workspace.root / "pkg" / "huge.py").write_text(
        "".join(f"def function_{n}():\n    pass\n\n\n" for n in range(2000)),
        encoding="utf-8",
    )
    text = _text(await _call(workspace, "bytely_file_api", file="huge.py"))
    assert MAX_REPLY_CHARS * 0.9 < len(text) < MAX_REPLY_CHARS + 400
    body, _, note = text.rpartition("[bytely] Reply cut: ")
    assert "more characters not shown" in note
    assert re.fullmatch(
        r"- L\d+-L\d+  function function_\d+.*", body.splitlines()[-1]
    )


def test_mcp_command_rejects_a_missing_directory(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-P",
            "-m",
            "bytely",
            "mcp",
            str(tmp_path / "missing"),
        ],
        input=b"",
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode != 0
    assert b"does not exist" in completed.stderr
