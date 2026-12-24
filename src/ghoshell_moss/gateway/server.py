"""Gateway HTTP server + the matrix-side RPC router.

:class:`RpcGateway` is the pure router — it lists the live RPC declarations and
turns one JSON-RPC 2.0 request into one operator query. :class:`GatewayServer`
is a thin asyncio HTTP/1.1 skin over it:

    GET  /services/?project_id=<pid>       → {"services": [...]}
    POST /service/{type}/{name}?project_id= → JSON-RPC 2.0 response

Only the standard library is used for HTTP (``asyncio.start_server``): the
gateway stays dependency-free so a node or script can serve it cheaply.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import parse_qs, unquote, urlsplit

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.service import ServiceMeta, ServiceOperator

from .registry import GatewayRegistry
from .rpc import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    RPC_KIND,
    SERVICE_AMBIGUOUS,
    SERVICE_NOT_FOUND,
    SERVICE_NO_REPLY,
    RpcDeclaration,
)

__all__ = ['RpcGateway', 'GatewayServer']


def _rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        'jsonrpc': '2.0',
        'id': request_id,
        'error': {'code': code, 'message': message},
    }


def _rpc_result(request_id: Any, result: Any) -> dict[str, Any]:
    return {'jsonrpc': '2.0', 'id': request_id, 'result': result}


class RpcGateway:
    """Matrix-side router: discovery + dispatch for the JSON-RPC 2.0 surface."""

    def __init__(
            self,
            operator_factory: Callable[[], Awaitable[ServiceOperator]],
            logger: logging.Logger | None = None,
    ):
        self._operator_factory = operator_factory
        self._logger = logger or logging.getLogger('moss.gateway')

    # -- discovery -------------------------------------------------------

    async def list_services(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """All live RPC declarations, optionally narrowed to one project_id."""
        operator = await self._operator_factory()
        metas = await operator.get_all_services()
        services: list[dict[str, Any]] = []
        for meta in metas:
            if meta.get('kind') != RPC_KIND:
                continue
            try:
                declaration = RpcDeclaration.model_validate(meta.get('data') or {})
            except Exception as e:
                self._logger.warning(
                    'invalid rpc declaration at %s: %s', meta.get('address'), e,
                )
                continue
            if project_id and declaration.project_id != project_id:
                continue
            item = declaration.to_service()
            item['address'] = meta.get('address', '')
            services.append(item)
        services.sort(key=lambda s: (s['type'], s['name'], s['address']))
        return services

    async def _find(
            self,
            service_type: str,
            name: str,
            project_id: str | None = None,
    ) -> tuple[ServiceMeta, RpcDeclaration] | list[dict[str, Any]]:
        """Find one service — returns (meta, declaration) or the candidate list."""
        operator = await self._operator_factory()
        metas = await operator.get_all_services()
        matches: list[tuple[ServiceMeta, RpcDeclaration]] = []
        for meta in metas:
            if meta.get('kind') != RPC_KIND:
                continue
            try:
                declaration = RpcDeclaration.model_validate(meta.get('data') or {})
            except Exception:
                continue
            if declaration.type != service_type or declaration.name != name:
                continue
            if project_id and declaration.project_id != project_id:
                continue
            matches.append((meta, declaration))
        if len(matches) == 1:
            return matches[0]
        return [decl.to_service() for _, decl in matches]

    # -- dispatch --------------------------------------------------------

    async def handle_raw(
            self,
            service_type: str,
            name: str,
            body: bytes,
            *,
            project_id: str | None = None,
    ) -> dict[str, Any]:
        """Parse the HTTP body and handle one JSON-RPC 2.0 request."""
        try:
            request = json.loads(body) if body else None
        except (TypeError, ValueError):
            return _rpc_error(None, PARSE_ERROR, 'parse error: body is not valid JSON')
        if not isinstance(request, dict):
            return _rpc_error(None, INVALID_REQUEST, 'invalid request: expected a JSON object')

        request_id = request.get('id')
        if request.get('jsonrpc') != '2.0':
            return _rpc_error(request_id, INVALID_REQUEST, 'invalid request: jsonrpc must be "2.0"')
        method = request.get('method')
        if not isinstance(method, str) or not method:
            return _rpc_error(request_id, INVALID_REQUEST, 'invalid request: method must be a string')
        params = request.get('params')
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _rpc_error(request_id, INVALID_PARAMS, 'params must be a JSON object')

        found = await self._find(service_type, name, project_id)
        if isinstance(found, list):
            if not found:
                return _rpc_error(
                    request_id, SERVICE_NOT_FOUND,
                    f'service not found: {service_type}/{name}',
                )
            addresses = ', '.join(c.get('address', '') for c in found)
            return _rpc_error(
                request_id, SERVICE_AMBIGUOUS,
                f'service {service_type}/{name} is ambiguous — pass project_id; '
                f'candidates: {addresses}',
            )
        meta, declaration = found
        if method not in declaration.methods:
            return _rpc_error(
                request_id, METHOD_NOT_FOUND,
                f'method not found: {method} on {service_type}/{name}',
            )

        try:
            operator = await self._operator_factory()
            replies = await operator.get(
                RPC_KIND, method, json.dumps(params).encode('utf-8'), meta,
            )
        except Exception as e:
            self._logger.exception(
                'rpc dispatch failed: %s/%s method=%s', service_type, name, method,
            )
            return _rpc_error(request_id, INTERNAL_ERROR, str(e) or type(e).__name__)
        if not replies:
            return _rpc_error(
                request_id, SERVICE_NO_REPLY,
                f'service {service_type}/{name} did not reply',
            )

        try:
            envelope = json.loads(replies[0]['payload'])
        except (TypeError, ValueError):
            return _rpc_error(request_id, INTERNAL_ERROR, 'service reply is not valid JSON')
        if not isinstance(envelope, dict):
            return _rpc_error(request_id, INTERNAL_ERROR, 'service reply is not an envelope')
        if envelope.get('ok'):
            return _rpc_result(request_id, envelope.get('result'))
        error = envelope.get('error')
        if not isinstance(error, dict):
            error = {'code': INTERNAL_ERROR, 'message': str(error)}
        return {'jsonrpc': '2.0', 'id': request_id, 'error': error}


class GatewayServer:
    """HTTP/1.1 gateway over an ``RpcGateway`` — one per workspace."""

    def __init__(
            self,
            matrix: Matrix,
            *,
            host: str = '127.0.0.1',
            port: int = 0,
            registry: GatewayRegistry | None = None,
            logger: logging.Logger | None = None,
    ):
        self._matrix = matrix
        self._host = host
        self._port = port
        self._registry = registry or GatewayRegistry(matrix.env.workspace_path)
        self._logger = logger or getattr(matrix, 'logger', None) or logging.getLogger('moss.gateway')
        self._gateway = RpcGateway(lambda: matrix.service_operator(), self._logger)
        self._server: asyncio.Server | None = None
        self._url: str = ''

    @property
    def url(self) -> str:
        return self._url

    async def start(self) -> str:
        """Bind the HTTP port, publish the discovery entry, return the base URL."""
        existing = self._registry.read()
        if existing is not None:
            raise RuntimeError(
                f'gateway already running at {existing.get("url", existing)} '
                f'(pid={existing.get("pid")}) — one gateway per workspace',
            )
        self._server = await asyncio.start_server(self._handle_connection, self._host, self._port)
        sockets = self._server.sockets or []
        actual_port = sockets[0].getsockname()[1] if sockets else self._port
        self._port = actual_port
        self._url = f'http://{self._host}:{actual_port}'
        self._registry.write({
            'host': self._host,
            'port': actual_port,
            'url': self._url,
            'pid': os.getpid(),
            'project_id': self._matrix.env.project_id,
            'started_at': time.time(),
        })
        self._logger.info('gateway serving at %s', self._url)
        return self._url

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self._registry.remove(pid=os.getpid())
        self._url = ''

    async def __aenter__(self) -> 'GatewayServer':
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.stop()

    # -- HTTP --------------------------------------------------------------

    async def _handle_connection(
            self,
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
    ) -> None:
        try:
            request_line = await reader.readline()
            if not request_line:
                return
            parts = request_line.decode('latin-1').strip().split()
            if len(parts) < 2:
                await self._send(writer, 400, {'error': 'bad request'})
                return
            http_method, target = parts[0], parts[1]
            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if not line or line in (b'\r\n', b'\n'):
                    break
                decoded = line.decode('latin-1').rstrip('\r\n')
                if ':' in decoded:
                    key, value = decoded.split(':', 1)
                    headers[key.strip().lower()] = value.strip()
            length = int(headers.get('content-length', '0') or '0')
            body = await reader.readexactly(length) if length > 0 else b''

            parsed = urlsplit(target)
            path = parsed.path.rstrip('/') or '/'
            query = parse_qs(parsed.query)
            project_id = query.get('project_id', [None])[0] or None

            if http_method == 'GET' and path == '/services':
                services = await self._gateway.list_services(project_id)
                await self._send(writer, 200, {'jsonrpc': '2.0', 'services': services})
                return
            if http_method == 'POST' and path.startswith('/service/'):
                segments = [unquote(s) for s in path.split('/') if s]
                if len(segments) != 3:
                    await self._send(writer, 404, {'error': f'not found: {parsed.path}'})
                    return
                _, service_type, name = segments
                response = await self._gateway.handle_raw(
                    service_type, name, body, project_id=project_id,
                )
                await self._send(writer, 200, response)
                return
            await self._send(writer, 404, {'error': f'not found: {http_method} {parsed.path}'})
        except asyncio.IncompleteReadError:
            pass
        except Exception:
            self._logger.exception('gateway connection error')
            try:
                await self._send(writer, 500, {'error': 'internal error'})
            except Exception:
                pass
        finally:
            try:
                await writer.drain()
            except Exception:
                pass
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    @staticmethod
    async def _send(writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        reason = {200: 'OK', 400: 'Bad Request', 404: 'Not Found', 500: 'Internal Server Error'}.get(
            status, 'Error',
        )
        head = (
            f'HTTP/1.1 {status} {reason}\r\n'
            f'Content-Type: application/json; charset=utf-8\r\n'
            f'Content-Length: {len(body)}\r\n'
            f'Connection: close\r\n'
            f'\r\n'
        ).encode('latin-1')
        writer.write(head + body)
