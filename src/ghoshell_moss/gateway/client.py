"""Gateway client — discover the workspace gateway, call JSON-RPC 2.0 services.

Pure HTTP (stdlib ``urllib``): the caller never boots a Matrix instance. The
gateway's address comes from the workspace discovery entry
(``<workspace>/runtime/cache/gateway.yml``).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from .registry import GatewayRegistry

__all__ = ['GatewayClient', 'GatewayError', 'GatewayUnavailable']


class GatewayUnavailable(RuntimeError):
    """No live gateway entry for this workspace, or the HTTP call did not reach it."""


class GatewayError(RuntimeError):
    """A JSON-RPC 2.0 error returned by the gateway or the service."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f'[{code}] {message}')
        self.code = code
        self.message = message
        self.data = data


class GatewayClient:
    """HTTP client for one gateway (``http://host:port``)."""

    def __init__(self, url: str, *, timeout: float = 10.0):
        self._url = url.rstrip('/')
        self._timeout = timeout

    @property
    def url(self) -> str:
        return self._url

    @classmethod
    def discover(cls, env: Any = None, *, timeout: float = 10.0) -> 'GatewayClient':
        """Build a client from the workspace's gateway entry; raise when absent."""
        if env is None:
            from ghoshell_moss.core.blueprint.environment import Environment
            env = Environment.discover()
        entry = GatewayRegistry(env.workspace_path).read()
        if entry is None or not entry.get('url'):
            raise GatewayUnavailable(
                f'no running gateway found for workspace {env.workspace_path} — '
                f'start one with `moss gateway serve` or the gateway node',
            )
        return cls(str(entry['url']), timeout=timeout)

    # -- API ---------------------------------------------------------------

    def services(
            self,
            *,
            project_id: str | None = None,
            type: str | None = None,
            name: str | None = None,
    ) -> list[dict[str, Any]]:
        """List the gateway's RPC services (optionally filtered)."""
        query: dict[str, str] = {}
        if project_id:
            query['project_id'] = project_id
        path = '/services/'
        if query:
            path += '?' + urllib.parse.urlencode(query)
        reply = self._request('GET', path)
        services = reply.get('services') or []
        if type is not None:
            services = [s for s in services if s.get('type') == type]
        if name is not None:
            services = [s for s in services if s.get('name') == name]
        return services

    def call(
            self,
            address: str,
            method: str,
            params: dict[str, Any] | None = None,
            *,
            project_id: str | None = None,
    ) -> Any:
        """Call one method — ``address`` is ``type/name``."""
        service_type, name = parse_address(address)
        path = f'/service/{urllib.parse.quote(service_type, safe="")}/{urllib.parse.quote(name, safe="")}'
        if project_id:
            path += '?' + urllib.parse.urlencode({'project_id': project_id})
        request = {
            'jsonrpc': '2.0',
            'id': 1,
            'method': method,
            'params': params or {},
        }
        reply = self._request('POST', path, payload=request)
        if 'error' in reply and reply['error'] is not None:
            error = reply['error']
            raise GatewayError(
                int(error.get('code', 0)),
                str(error.get('message', '')),
                error.get('data'),
            )
        return reply.get('result')

    # -- internals ---------------------------------------------------------

    def _request(self, method: str, path: str, *, payload: dict | None = None) -> dict:
        url = self._url + path
        data = json.dumps(payload).encode('utf-8') if payload is not None else None
        request = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={'Content-Type': 'application/json'},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as e:
            raise GatewayUnavailable(
                f'gateway {self._url} answered HTTP {e.code} for {method} {path}',
            ) from e
        except (urllib.error.URLError, OSError) as e:
            raise GatewayUnavailable(
                f'cannot reach gateway at {self._url}: {e}',
            ) from e
        try:
            reply = json.loads(body.decode('utf-8'))
        except (UnicodeDecodeError, ValueError) as e:
            raise GatewayUnavailable(f'gateway replied with invalid JSON: {e}') from e
        if not isinstance(reply, dict):
            raise GatewayUnavailable('gateway replied with a non-object JSON payload')
        return reply


def parse_address(address: str) -> tuple[str, str]:
    """Split a service address ``type/name`` into its two parts."""
    text = address.strip().strip('/')
    if '/' not in text:
        raise ValueError(f'service address must be type/name — got {address!r}')
    service_type, name = text.split('/', 1)
    if not service_type or not name or '/' in name:
        raise ValueError(f'service address must be type/name — got {address!r}')
    return service_type, name
