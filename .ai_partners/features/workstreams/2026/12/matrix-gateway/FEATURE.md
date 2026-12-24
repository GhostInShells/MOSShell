---
title: Matrix Gateway
status: in-progress
# priority: importance within the current stage (iteration cycle) — not development urgency
priority: P1
created: 2026-12-24
updated: 2026-12-24
depends: []
milestone:
description: >-
  A node-local HTTP gateway that exposes matrix RPC services as JSON-RPC 2.0 —
  cheap request/response for scripts, node skills and agent swarms without booting
  a matrix on the caller side.
---

# Matrix Gateway

> Use `moss features set-status matrix-gateway <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

Matrix 总线的启动成本（zenoh session + runtime 入网）对脚本级调用偏高，请求延时也
不便宜。给 matrix 内部能力开一个本机 HTTP 口（JSON-RPC 2.0），脚本 / node skill 里
的 bash / 其它智能体用 curl 就能调用；`moss bin export` 或 skill 里可以放基于
JSON-RPC 2.0 的 bin。

它靠近 "no harness" 思想：调用方只需要能发 HTTP，不需要理解或启动 MOSS 运行时。
同一套接口可以把 `agent_swarm` 这样的 service 同构化——service type = `agent_swarm`，
name = hive name；AgentClass 的默认 Driver 可以是 AgentSwarmDriver，用 hive name
调度标准封装的 Agents，让一个脚本里可以放来自不同平台的 Agent 实现。

## Design Index

- 设计来源：D24 14:32 与 thirdgerb 的讨论（gateway 编号 1–5 的要点 + 两条澄清）。
- 相关背景：`moss-binary-export` / `dsh-agent-swarm` workstream 的调研。

## Key Decisions

- **gateway 是 node / 本地脚本，不是 host 节点。** 它是 `nodes/system/gateway` 的
  gateway node，或独立 `moss gateway serve` 脚本；权限不能高于 host，由 host 管理。
  对 ghost 的启动方式：首选 gateway node（由 nodes channel 拉起），而不是人人皆可的
  后台 bash job。
- **HTTP 面按 JSON-RPC 2.0**：
  - `GET /services/` — 列出所有 service 的 JSON-RPC 2.0 风格 schema（类似 OpenAPI）。
  - `POST /service/{service_type}/{service_name}` — 发 JSON-RPC 2.0 请求（method 用
    service 的标准 address + method name），拿结果。
  - 可选：SSE topic 监听（`moss gateway topics`）。
- **地址与发现**：per-workspace 进程单例；`moss gateway services` / `call` 不启 Matrix
  实例，只拼 HTTP 请求，地址从 `.moss/runtime/cache/gateway.yml`（或同类 registry）
  发现。
- **`project_id` 消歧**：`?project_id=`（默认当前环境）——两个 OS 的 moss 组网到同一
  matrix network scope 时，service 可能重名。
- **注册面**：`matrix.register(rpc_service)`；`RpcService` 用 MatrixOperator 体系实现，
  更简单的 API：`rpc_service.register(name, request_schema | BaseModel,
  response_schema | BaseModel, awaitable_callback)`；底层注册实际是 query。声明 service
  name 时用 workspace 做进程锁防止重名。
- CLI 倾向 `moss gateway serve|services|call`（挂在 matrix 依赖门里），不另开
  `matrix-gateway` 顶级命令。

## Exploration paths

## Methods

## Implementation Notes

Landed (D24, uncommitted at time of writing):

- `src/ghoshell_moss/gateway/`
  - `rpc.py` — `RpcDeclaration` (kind = `rpc`; carries `type`, `name`, `description`,
    `project_id`, `methods` schemas), `RpcService` (`RpcService.new(matrix, type=...,
    name=...)` → `register(method, req, resp, callback)` → `matrix.register(rpc)`).
    Each method is a queryable business key on the operator; handler replies travel as
    an envelope `{"ok": true, "result": ...}` / `{"ok": false, "error": {...}}` so JSON-RPC
    errors survive `operator.get`.
  - `registry.py` — `GatewayRegistry` reads/writes `<workspace>/runtime/cache/gateway.yml`
    (`.moss/runtime/cache/gateway.yml`), atomic temp+replace, dead-pid entries ignored.
  - `server.py` — `RpcGateway` (matrix-side router: `list_services` / `handle_raw`) +
    `GatewayServer` (stdlib asyncio HTTP/1.1): `GET /services/`, `POST /service/{type}/{name}`;
    one gateway per workspace (refuses if a live entry exists).
  - `client.py` — `GatewayClient.discover(env)` → `services()`, `call(address, method, params,
    project_id=...)`; pure urllib, never boots Matrix; `GatewayError` carries the JSON-RPC code.
- `Matrix.register(service)` — concrete sugar on the ABC: `add_lifecycle_object` + return.
- `ServiceOperator.get_all_services()` added (abstract) + `ZenohOperator` impl (from the
  liveness cache), so the gateway can enumerate every kind without knowing kinds ahead.
- `moss gateway serve | services | call` (`cli/gateway_cli.py`, registered in `main.py`);
  `call` takes `type/name`, method, optional JSON params; `--project-id` hidden, defaults to
  the current workspace project id (also sent by `services`).
- `nodes/system/gateway/` — channel-less node (`Matrix.discover().run(main)`), default
  `127.0.0.1:8790` (`MOSS_GATEWAY_HOST` / `MOSS_GATEWAY_PORT`), writes the discovery entry
  on start and removes it on exit.
- Tests: `tests/ghoshell_moss/gateway/` (10 passed): declaration roundtrip, request/response
  validation, error envelope, name lock, HTTP end-to-end (services/call/errors/project
  filter/singleton/registry cleanup), JSON-RPC validation.

Open / next:

- SSE topic listening (`moss gateway topics`) not built yet.
- Real-machine smoke after restart: start gateway node via nodes channel, then
  `moss gateway services` / `call`, and register a real RpcService in the host runtime.
- `moss gateway serve` runs `Matrix.discover()` as a bare worker — the "local script" path;
  the preferred managed path is the gateway node.

Live smoke (D24 14:47, no restart needed):
- started `nodes/system/gateway` via `matrix.nodes:run` (alias `gateway`, pid 4293):
  `.moss/runtime/cache/gateway.yml` written (`host=127.0.0.1`, `port=8790`);
  `moss gateway services` → empty list (OK).
- `exec` in the live host registered `demon/echo` (`RpcService.new` + `register("echo")` +
  `matrix.add_lifecycle_object`) — gateway node discovered it via the operator's
  `get_all_services`; `moss gateway services --json` showed full request/response schemas;
  `moss gateway call demon/echo echo '{"msg":"hello"}'` → `{"reply": "echo: hello"}`;
  unknown method → `[-32601] method not found: nope on demon/echo`.
- added `nodes/system/gateway` to `bringup_nodes` in `.moss/modes/default/HOST.md` and
  `.moss/modes/develop/HOST.md`.
