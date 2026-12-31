"""The Model Context Protocol server, over stdio.

The official Python SDK speaks the protocol, both the versions that open
with an `initialize` handshake and the stateless ones from 2026-07-28 on.
This module only connects it to the tools in `bytely.mcp.tools`. A tool that
cannot answer returns its message as a result with `is_error`, so the agent
can see it and retry.

Importing the SDK takes about half a second, so only `bytely mcp` imports
this module.
"""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import anyio
import anyio.to_thread
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INVALID_PARAMS,
    CallToolResult,
    ListToolsResult,
    TextContent,
    ToolAnnotations,
)
from mcp_types import Tool as ToolListing

from bytely.graph.refresh import NoGraphError
from bytely.graph.write import graph_path
from bytely.mcp.tools import TOOLS, TOOLS_BY_NAME, Tool, ToolError

if TYPE_CHECKING:
    from typing import Any

    from mcp.server.context import ServerRequestContext
    from mcp_types import CallToolRequestParams, PaginatedRequestParams

    from bytely.mcp.tools import Workspace

NO_GRAPH = "No graph found here; run `bytely build` in the repository first."

INSTRUCTIONS = (
    "This repository is indexed by bytely: a graph of every definition, "
    "its exact file:line span, and who calls what. Prefer these tools to "
    "grepping and reading files; one call usually replaces several reads. "
    'bytely_find_code answers "how does X work" / "where is Y" with '
    "ranked definitions and their code (put synonyms and names you would "
    "guess in `also`: it matches words); "
    "bytely_find_all finds every occurrence of a pattern; "
    'bytely_trace_calls shows callers or callees, and with depth="all" '
    "the blast radius of a change; bytely_file_api lists a file's API; "
    "bytely_repo_map orients you in an unfamiliar repository. Results "
    "reflect uncommitted edits: the graph refreshes before each query."
)

# Every tool only answers questions about local files. (A query may refresh
# bytely's own cache, which is not part of the user's work.)
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def _version() -> str:
    try:
        return version("bytely")
    except PackageNotFoundError:  # a source checkout
        return "0"


def _has_graph(workspace: Workspace) -> bool:
    """Whether there is a graph to answer from (or one may be built)."""
    return (
        workspace.create
        or graph_path(
            workspace.context_dir or str(workspace.root / "bytely")
        ).is_file()
    )


def _listing(tool: Tool) -> ToolListing:
    return ToolListing(
        name=tool.name,
        description=tool.description,
        input_schema=tool.input_schema,
        annotations=READ_ONLY,
    )


def _result(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=text)], is_error=is_error
    )


def _answer(
    workspace: Workspace, tool: Tool, arguments: dict[str, Any]
) -> CallToolResult:
    if not _has_graph(workspace):
        return _result(NO_GRAPH, is_error=True)
    try:
        return _result(tool.call(workspace, arguments))
    except ToolError as error:
        return _result(str(error), is_error=True)
    except NoGraphError:
        return _result(NO_GRAPH, is_error=True)
    except Exception as error:  # noqa: BLE001 - reported to the agent
        print(  # noqa: T201 - stderr; stdout carries the protocol
            f"bytely: {tool.name} failed: {error!r}", file=sys.stderr
        )
        return _result(f"{tool.name} failed: {error}", is_error=True)


def create_server(workspace: Workspace) -> Server[dict[str, Any]]:
    """An MCP server answering from `workspace`, for any SDK transport."""
    # A query can take seconds (a rebuild, a slow search), so it runs in a
    # thread and the server keeps answering pings and cancellations. Queries
    # run one at a time: they share the workspace's graph.
    one_at_a_time = anyio.CapacityLimiter(1)

    async def list_tools(
        _context: ServerRequestContext[dict[str, Any]],
        _params: PaginatedRequestParams | None,
    ) -> ListToolsResult:
        # A directory that never had a graph gets no tools: each would only
        # answer "run bytely build", at the cost of their schemas in every
        # prompt.
        listed = TOOLS if _has_graph(workspace) else ()
        return ListToolsResult(tools=[_listing(tool) for tool in listed])

    async def call_tool(
        _context: ServerRequestContext[dict[str, Any]],
        params: CallToolRequestParams,
    ) -> CallToolResult:
        tool = TOOLS_BY_NAME.get(params.name)
        if tool is None:
            raise MCPError(INVALID_PARAMS, f"Unknown tool: {params.name}")
        return await anyio.to_thread.run_sync(
            _answer,
            workspace,
            tool,
            params.arguments or {},
            limiter=one_at_a_time,
        )

    return Server(
        "bytely",
        version=_version(),
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def serve(workspace: Workspace) -> None:
    """Answer requests on stdin until it closes."""

    async def run() -> None:
        server = create_server(workspace)
        async with stdio_server() as (reader, writer):
            await server.run(
                reader, writer, server.create_initialization_options()
            )

    anyio.run(run)
