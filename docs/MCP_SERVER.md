# MCP server

`truestar mcp` serves the Model Context Protocol on stdio (newline delimited JSON-RPC 2.0). This page
covers the protocol side: revisions, discovery, output schemas, progress, cancellation, resources and
tasks. The JSON each tool returns is the agent JSON of its command ([AGENT_INTERFACE.md](AGENT_INTERFACE.md)).

```json
{"mcpServers": {"truestar": {"command": "python", "args": ["-m", "truestar", "mcp"]}}}
```

## Transports

| `--impl` | server | protocol |
|---|---|---|
| `auto` (default), `builtin` | builtin, no dependencies | 2026-07-28 stateless requests, the tasks extension, progress, cancellation, resources; 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05 through `initialize` |
| `sdk` | the official `mcp` package (1.10 and later) | what the installed SDK speaks; tools with `outputSchema`, no resources or tasks |

Until 0.6 `auto` picked the SDK when it was installed; it now picks the builtin server, the one that
speaks 2026-07-28. `--impl sdk` still runs the SDK.

## Protocol revisions

A request whose `params._meta` holds `io.modelcontextprotocol/protocolVersion` is served without a
handshake:

```json
{"jsonrpc": "2.0", "id": 1, "method": "tools/list",
 "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                      "io.modelcontextprotocol/clientCapabilities": {}}}}
```

* Every result carries `resultType` (`"complete"`, or `"task"` for a task handle) and
  `_meta["io.modelcontextprotocol/serverInfo"]`.
* `server/discover`, `tools/list`, `resources/list`, `resources/templates/list` and `resources/read` carry
  `ttlMs` (3600000: the lists change only when truestar is reinstalled) and `cacheScope` `"public"`.
* `tools/list` returns the tools in one fixed order.
* A version the server does not know gets error `-32022` with `data.supported` (every version above) and
  `data.requested`.
* A resource that does not exist is `-32602` (it is `-32002` for requests without the `_meta` version).

A request without the `_meta` version is served as the 2025 and 2024 revisions describe, after
`initialize` and `notifications/initialized`; those results are unchanged (`ping` answers `{}`).
`server/discover` works in both and lists `supportedVersions`: `2026-07-28` and the four handshake
revisions.

## Tools

21 tools. Each has `inputSchema`, `outputSchema`, `annotations` and returns its document as
`structuredContent` and as JSON text. The 16 tools that existed in 0.6 are described in
[AGENT_INTERFACE.md](AGENT_INTERFACE.md#mcp-server). Added here:

| tool | wraps | arguments | returns |
|---|---|---|---|
| `environment` | `truestar switches --id`, `truestar backends` | `backends` (default true; false skips the torch import), `timeout_s` | `truestar_version`, `python`, `platform`, `machine`, `packages`, `backends`, `torch_version`, `kernelset` (`id`, `effective_id`, `settings`), `switches_set`, `unknown_switches` |
| `compile_native` | `truestar export --to c` | `model_path`, `output_path` (both required), `runtime`, `samples`, `static_batch`, `second_batch`, `tolerance`, `timeout_s` | envelope with `status` `written` or `refused`, `output` (`path`, `bytes`, `sha256`), `report` (the deploy report: checks, runtime, codes) |
| `run_artifact` | `truestar run` | `artifact_path`, `inputs_path` (`.safetensors`; both required), `output_path`, `expected_path`, `executor`, `timeout_s` | envelope with `verdict` `ran`, `match` or `differs`, `outputs` (`name`, `dtype`, `shape`, `sha256` of the bytes), `digest`, `differing` |
| `certify` | `truestar certify` | `model_path` (required), `device`, `dtype`, `runs`, `verify_path`, `output_path`, `timeout_s` | envelope with `status` `ok` or `divergent`, `bits_equal`, `certificate` |
| `bisect` | `truestar bisect` | `repo`, `script_path` (both required; the script is executed as `python script_path OUT`), `good` and `bad`, or `pythons`, `point_timeout_s`, `timeout_s` | the `bisect` agent JSON: `first_bad`, `last_good`, `first_divergent`, `runs` |

`explain_code` answers in process; every other tool runs the CLI in a child process. The file guards of
the older tools hold for the new ones: `compile_native` overwrites only a file that `export --to c` wrote,
`run_artifact` reads only `.safetensors` inputs (no pickle) and overwrites only an outputs file `truestar
run` wrote, `certify` overwrites only a truestar certificate, and `bisect` runs only a script inside
`repo` (no absolute path, no `..`).

`outputSchema` types every field the document has; it requires none at the root, because a call refused
for its arguments returns `{"error": message}` with `isError` true, and that document meets the schema too.

## Progress and cancellation

A `tools/call` whose `params._meta.progressToken` is set gets `notifications/progress` on stdout while it
runs: one when its child starts, then one per line the child writes to stderr, with `progress` counting
1, 2, 3 and the line as `message` (200 characters at most). The builtin server reads stdin while tools
run (each `tools/call` has a worker thread), so a `notifications/cancelled` with the call's `requestId`
kills its child process and the child's own processes within about 50 ms, and the call gets no
response, as the spec asks. Requests other than `tools/call` are answered in order on the reading thread.

## Resources

| URI | type | holds |
|---|---|---|
| `truestar://codes` | `application/json` | every TS code with severity, slug, meaning, fix and docs URL |
| `truestar://switches` | `application/json` | every `TRUESTAR_` switch: default, values, effect on the bits, owner |
| `truestar://docs/AGENTS.md`, `AGENT_INTERFACE.md`, `ERROR_CONTRACT.md`, `MCP_SERVER.md` | `text/markdown` | the agent docs, listed when the server runs from a source checkout (a wheel has no docs folder) |

## Tasks extension

`server/discover` lists `capabilities.extensions["io.modelcontextprotocol/tasks"]`. A 2026-07-28
`tools/call` whose `_meta["io.modelcontextprotocol/clientCapabilities"].extensions` names the extension
gets a task handle for the 17 tools that run a model or a command (all but `list_backends`,
`explain_code`, `environment` and `first_divergence`):

```json
{"resultType": "task", "taskId": "4f0c...", "status": "working", "statusMessage": "check_model is running",
 "createdAt": "2026-12-16T10:30:00.000Z", "lastUpdatedAt": "2026-12-16T10:30:00.000Z",
 "ttlMs": 3600000, "pollIntervalMs": 1000}
```

| method | answer |
|---|---|
| `tasks/get` `{taskId}` | the task with `resultType` `"complete"`; `status` `working`, `completed` (with `result`, the `CallToolResult`) or `cancelled` |
| `tasks/cancel` `{taskId}` | an empty result; the child is killed and the task ends `cancelled` |
| `tasks/update` `{taskId, inputResponses}` | an empty result; no tool asks for input, so responses are ignored |

An unknown `taskId` is error `-32602`. A client that does not name the extension never gets a task.
Progress notifications are not sent for tasks (the extension does not carry them).

## Not built

`subscriptions/listen` and `notifications/tasks` (clients poll `tasks/get`), per request
`io.modelcontextprotocol/logLevel` logging (deprecated in 2026-07-28; the server logs nothing), and
multi round trip `input_required` results (no tool needs input from the client).
