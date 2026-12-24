---
name: 'gateway'
description: 'Matrix gateway node — HTTP + JSON-RPC 2.0 over matrix RPC services: GET /services/ lists the schemas, POST /service/{type}/{name} sends one JSON-RPC 2.0 request; one gateway per workspace'
category: system
singleton: true
exec:
  command: python
  args: main.py
---

A channel-less node that exposes the matrix's RPC services as plain HTTP, so a
script (curl, a node skill's bash, another agent) can call them without booting
a Matrix.

- `GET /services/?project_id=<id>` — every live RPC service (type, name,
  description, per-method request/response JSON schemas).
- `POST /service/{type}/{name}?project_id=<id>` — one JSON-RPC 2.0 request
  (`{"jsonrpc": "2.0", "id": 1, "method": "<method>", "params": {...}}`).

Its address is published in the workspace discovery entry
(`runtime/cache/gateway.yml`); `moss gateway services` and `moss gateway call`
read it. The node itself binds `--port` (default 8790, `MOSS_GATEWAY_PORT`).
It is a node, not a host: its reach is the matrix mesh, never more than the
host that manages it.
