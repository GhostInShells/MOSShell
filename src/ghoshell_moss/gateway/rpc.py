"""RPC service — one JSON-RPC 2.0 surface declared on the matrix.

Shaped after the web view service (a declaration + a server + the operator's
query channel):

- :class:`RpcDeclaration` is the identity: ``type`` (what the service is, e.g.
  ``agent_swarm``), ``name`` (which one, e.g. the hive name), and the JSON
  schemas of every method.
- :class:`RpcService` is the serve side. ``register(method, request, response,
  callback)`` adds a method — it must be called before the service is entered
  (``matrix.register(rpc_service)``), since the declaration is frozen into the
  operator's meta at ``provide`` time. Each method is a queryable business key
  on the operator, so a call is one ordinary matrix query.
- The wire format of a handler reply is an envelope::

      {"ok": true,  "result": <json>}
      {"ok": false, "error": {"code": <json-rpc code>, "message": "..."}}

  The envelope keeps the error code and message across the operator (whose
  ``get`` only returns successful replies), so the gateway can reconstruct a
  proper JSON-RPC 2.0 error object.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from pydantic import BaseModel, Field, ValidationError
from typing_extensions import Self

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.service import (
    Query,
    ServiceDeclaration,
    ServiceOperator,
    ServiceProvider,
    ServiceServer,
)

__all__ = [
    'RPC_KIND',
    'PARSE_ERROR',
    'INVALID_REQUEST',
    'METHOD_NOT_FOUND',
    'INVALID_PARAMS',
    'INTERNAL_ERROR',
    'SERVICE_NOT_FOUND',
    'SERVICE_AMBIGUOUS',
    'SERVICE_NO_REPLY',
    'RpcMethodSchema',
    'RpcDeclaration',
    'RpcService',
    'json_schema_of',
    'error_payload',
]

RPC_KIND = 'rpc'
"""Service kind of every RPC service — the gateway discovers them by this kind."""

# JSON-RPC 2.0 error codes (the standard range) + the gateway's server errors.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
SERVICE_NOT_FOUND = -32001
SERVICE_AMBIGUOUS = -32002
SERVICE_NO_REPLY = -32003


class RpcMethodSchema(BaseModel):
    """The JSON schemas of one method, as they travel in the declaration."""

    request: dict[str, Any] | None = None
    """JSON schema of the params object; ``None`` = any JSON value is accepted."""

    response: dict[str, Any] | None = None
    """JSON schema of the result; ``None`` = schema unstated."""


class RpcDeclaration(ServiceDeclaration):
    """Identity of one RPC service. Frozen into the meta at provide() time."""

    type: str
    """Service type — what the service is (e.g. ``agent_swarm``)."""

    name: str
    """Service name — which one of that type (e.g. the hive name)."""

    description: str = ""
    """One line of human-facing explanation."""

    project_id: str = ""
    """The workspace that declared it — disambiguates same-named services in one scope."""

    methods: dict[str, RpcMethodSchema] = Field(default_factory=dict)
    """Registered methods: name → request/response JSON schemas."""

    @classmethod
    def kind(cls) -> str:
        return RPC_KIND

    def to_service(self) -> dict[str, Any]:
        """The JSON-RPC-style discovery shape used by ``GET /services/``."""
        return {
            'type': self.type,
            'name': self.name,
            'description': self.description,
            'project_id': self.project_id,
            'methods': {
                method: schema.model_dump()
                for method, schema in self.methods.items()
            },
        }


def json_schema_of(schema: Any) -> dict[str, Any] | None:
    """Normalize a request/response schema to a JSON schema dict (or ``None``)."""
    if schema is None:
        return None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema()
    if isinstance(schema, BaseModel):
        return type(schema).model_json_schema()
    if isinstance(schema, dict):
        return schema
    raise TypeError(
        f"rpc schema must be a pydantic BaseModel class/instance, a JSON schema dict, "
        f"or None — got {schema!r}",
    )


def _model_of(schema: Any) -> type[BaseModel] | None:
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema
    if isinstance(schema, BaseModel):
        return type(schema)
    return None


def error_payload(code: int, message: str, data: Any = None) -> bytes:
    error: dict[str, Any] = {'code': code, 'message': message}
    if data is not None:
        error['data'] = data
    return json.dumps({'ok': False, 'error': error}).encode('utf-8')


@dataclass
class _MethodSpec:
    name: str
    request_model: type[BaseModel] | None
    response_model: type[BaseModel] | None
    callback: Callable[..., Any]
    takes_request: bool


def _takes_one_positional(callback: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(callback)
    except (TypeError, ValueError):
        return True
    positional = [
        p for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 1


class RpcService(ServiceServer):
    """Serve side of an RPC service — declaration + registered method handlers.

    Usage::

        rpc = RpcService.new(matrix, type="agent_swarm", name="hive-1")
        rpc.register("call", RequestModel, ResponseModel, callback)
        await matrix.register(rpc)

    The callback receives the validated request model (or the raw params dict
    when ``request_schema`` is ``None``; a zero-argument callback is called
    with nothing). Its return value is validated against ``response_schema``
    when that is a pydantic model, then JSON-encoded.

    The service name is held by a workspace process lock while the service is
    entered — two live services must not declare the same ``type/name``.
    """

    def __init__(
            self,
            declaration: RpcDeclaration,
            operator_factory: Callable[[], Awaitable[ServiceOperator]],
            *,
            lock_dir: Path | None = None,
            logger: logging.Logger | None = None,
    ):
        self._declaration = declaration
        self._operator_factory = operator_factory
        self._lock_dir = Path(lock_dir) if lock_dir is not None else None
        self._logger = logger or logging.getLogger('moss.gateway.rpc')
        self._specs: dict[str, _MethodSpec] = {}
        self._provider: ServiceProvider | None = None
        self._lock_file: Path | None = None

    # -- ServiceServer interface -----------------------------------------

    @property
    def declaration(self) -> ServiceDeclaration:
        return self._declaration

    @property
    def provider(self) -> ServiceProvider:
        if self._provider is None:
            raise RuntimeError("RpcService not entered")
        return self._provider

    @classmethod
    def new(
            cls,
            matrix: Matrix,
            *,
            type: str,
            name: str,
            description: str = '',
    ) -> Self:
        """Build an RPC service bound to ``matrix`` (not yet provided)."""
        if not type or not name:
            raise ValueError("rpc service requires a non-empty type and name")
        declaration = RpcDeclaration(
            type=type,
            name=name,
            description=description,
            project_id=matrix.env.project_id,
        )
        lock_dir = matrix.env.workspace_path / 'runtime' / 'cache' / 'gateway' / 'locks'
        return cls(
            declaration,
            lambda: matrix.service_operator(),
            lock_dir=lock_dir,
            logger=getattr(matrix, 'logger', None),
        )

    # -- registration ----------------------------------------------------

    def register(
            self,
            name: str,
            request_schema: type[BaseModel] | BaseModel | dict[str, Any] | None = None,
            response_schema: type[BaseModel] | BaseModel | dict[str, Any] | None = None,
            callback: Callable[..., Any] | None = None,
    ) -> Self:
        """Register one method — before the service is entered/provided."""
        if self._provider is not None:
            raise RuntimeError(
                "RpcService is already provided; register methods before matrix.register()",
            )
        if callback is None:
            raise ValueError(f"rpc method {name!r} requires a callback")
        if not name or '/' in name:
            raise ValueError(f"invalid rpc method name: {name!r}")
        if name in self._specs:
            raise ValueError(f"rpc method {name!r} is already registered")
        self._declaration.methods[name] = RpcMethodSchema(
            request=json_schema_of(request_schema),
            response=json_schema_of(response_schema),
        )
        self._specs[name] = _MethodSpec(
            name=name,
            request_model=_model_of(request_schema),
            response_model=_model_of(response_schema),
            callback=callback,
            takes_request=_takes_one_positional(callback),
        )
        return self

    async def __aenter__(self) -> Self:
        if self._provider is not None:
            return self
        self._acquire_name_lock()
        try:
            operator = await self._operator_factory()
            provider = await operator.provide(self._declaration)
            for spec in self._specs.values():
                provider.queryable(spec.name, self._make_handler(spec))
            self._provider = provider
        except BaseException:
            self._release_name_lock()
            raise
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if self._provider is not None:
                await self._provider.__aexit__(exc_type, exc_val, exc_tb)
                self._provider = None
        finally:
            self._release_name_lock()

    # -- method handler --------------------------------------------------

    def _make_handler(self, spec: _MethodSpec):
        async def _handle(query: Query) -> bytes:
            raw = query.get('payload')
            params: Any = {}
            if raw:
                try:
                    params = json.loads(raw)
                except (TypeError, ValueError):
                    return error_payload(INVALID_PARAMS, 'params is not valid JSON')

            if spec.request_model is not None:
                if not isinstance(params, dict):
                    return error_payload(INVALID_PARAMS, 'params must be a JSON object')
                try:
                    request: Any = spec.request_model.model_validate(params)
                except ValidationError as e:
                    return error_payload(INVALID_PARAMS, f'invalid params: {e}')
            else:
                request = params

            try:
                if spec.takes_request:
                    result = spec.callback(request)
                else:
                    result = spec.callback()
                if inspect.isawaitable(result):
                    result = await result
            except Exception as e:
                self._logger.exception('rpc method %s failed', spec.name)
                return error_payload(INTERNAL_ERROR, str(e) or type(e).__name__)

            try:
                if spec.response_model is not None:
                    if isinstance(result, spec.response_model):
                        out = result.model_dump(mode='json')
                    else:
                        out = spec.response_model.model_validate(result).model_dump(mode='json')
                elif isinstance(result, BaseModel):
                    out = result.model_dump(mode='json')
                else:
                    out = result
                return json.dumps({'ok': True, 'result': out}).encode('utf-8')
            except Exception as e:
                self._logger.exception('rpc method %s returned an invalid result', spec.name)
                return error_payload(INTERNAL_ERROR, f'invalid result: {e}')

        return _handle

    # -- workspace process lock (unique type/name) -----------------------

    def _lock_path(self) -> Path | None:
        if self._lock_dir is None:
            return None
        safe_type = self._declaration.type.replace('/', '_')
        safe_name = self._declaration.name.replace('/', '_')
        return self._lock_dir / f'{safe_type}__{safe_name}.lock'

    def _acquire_name_lock(self) -> None:
        path = self._lock_path()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                pid = int(data.get('pid', 0))
            except (OSError, ValueError, TypeError):
                pid = 0
            if pid > 0 and _pid_alive(pid):
                raise RuntimeError(
                    f"rpc service {self._declaration.type}/{self._declaration.name} "
                    f"is already declared by pid {pid} in this workspace",
                )
            # stale lock — fall through and reclaim.
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix='.lock.', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as file:
                json.dump({
                    'pid': os.getpid(),
                    'type': self._declaration.type,
                    'name': self._declaration.name,
                    'project_id': self._declaration.project_id,
                }, file)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        self._lock_file = path

    def _release_name_lock(self) -> None:
        path = self._lock_file
        self._lock_file = None
        if path is None:
            return
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
