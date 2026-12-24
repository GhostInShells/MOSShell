"""Gateway server + client — HTTP JSON-RPC 2.0 end to end over a fake operator."""

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from ghoshell_moss.gateway.client import GatewayClient, GatewayError, parse_address
from ghoshell_moss.gateway.registry import GatewayRegistry
from ghoshell_moss.gateway.rpc import (
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    RpcDeclaration,
    RpcService,
    SERVICE_NOT_FOUND,
)
from ghoshell_moss.gateway.server import GatewayServer, RpcGateway


class AddRequest(BaseModel):
    a: int
    b: int


class AddResponse(BaseModel):
    total: int


class _Provider:
    def __init__(self, meta):
        self.meta = meta
        self.handlers: dict = {}

    def queryable(self, key, handler):
        self.handlers[key] = handler
        return SimpleNamespace(key=key, close=lambda: None)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass


class _Operator:
    def __init__(self, address: str = 'node/test/cell'):
        self.address = address
        self.providers: dict = {}

    async def provide(self, declaration):
        provider = _Provider(declaration.to_meta(self.address))
        self.providers[declaration.kind()] = provider
        return provider

    async def get_all_services(self):
        return [p.meta for p in self.providers.values()]

    async def get(self, kind, key, params, *services):
        provider = self.providers[kind]
        handler = provider.handlers[key]

        async def _call(meta):
            payload = await handler({
                'address': 'node/cli/caller',
                'key': key,
                'payload': params,
                'timestamp': 0.0,
            })
            return {'address': meta['address'], 'key': key, 'payload': payload, 'timestamp': 0.0}

        return [await _call(meta) for meta in services]


class _Matrix:
    def __init__(self, operator, workspace: Path, project_id: str = 'proj-1'):
        self._operator = operator
        self.env = SimpleNamespace(workspace_path=workspace, project_id=project_id)
        self.logger = logging.getLogger('test.gateway')

    async def service_operator(self):
        return self._operator


async def _operator():
    return None


async def _setup(operator: _Operator):
    service = RpcService(
        RpcDeclaration(type='calc', name='add', description='adder', project_id='proj-1'),
        lambda: _coro(operator),
    )
    service.register('call', AddRequest, AddResponse, lambda req: AddResponse(total=req.a + req.b))
    await service.__aenter__()
    return service


def test_parse_address():
    assert parse_address('agent_swarm/hive-1') == ('agent_swarm', 'hive-1')
    with pytest.raises(ValueError):
        parse_address('just-a-type')
    with pytest.raises(ValueError):
        parse_address('a/b/c')


@pytest.mark.asyncio
async def test_gateway_serves_services_and_rpc_over_http(tmp_path: Path):
    operator = _Operator()
    service = await _setup(operator)
    matrix = _Matrix(operator, tmp_path)
    server = GatewayServer(matrix, host='127.0.0.1', port=0)
    url = await server.start()
    try:
        client = GatewayClient(url)
        services = await asyncio.to_thread(client.services, project_id='proj-1')
        assert len(services) == 1
        entry = services[0]
        assert entry['type'] == 'calc'
        assert entry['name'] == 'add'
        assert entry['description'] == 'adder'
        assert entry['address'] == 'node/test/cell'
        assert 'call' in entry['methods']
        assert entry['methods']['call']['request']['type'] == 'object'

        result = await asyncio.to_thread(
            client.call, 'calc/add', 'call', {'a': 2, 'b': 3}, project_id='proj-1',
        )
        assert result == {'total': 5}

        with pytest.raises(GatewayError) as exc:
            await asyncio.to_thread(client.call, 'calc/add', 'nope', {}, project_id='proj-1')
        assert exc.value.code == METHOD_NOT_FOUND

        with pytest.raises(GatewayError) as exc:
            await asyncio.to_thread(client.call, 'calc/nope', 'call', {}, project_id='proj-1')
        assert exc.value.code == SERVICE_NOT_FOUND

        with pytest.raises(GatewayError) as exc:
            await asyncio.to_thread(client.call, 'calc/add', 'call', {'a': 1}, project_id='proj-1')
        assert exc.value.code == -32602  # invalid params

        # project filter: another project sees no such service
        with pytest.raises(GatewayError) as exc:
            await asyncio.to_thread(client.call, 'calc/add', 'call', {'a': 1, 'b': 1}, project_id='other')
        assert exc.value.code == SERVICE_NOT_FOUND

        # discovery is published while serving
        assert GatewayRegistry(tmp_path).read()['url'] == url
    finally:
        await server.stop()
        await service.__aexit__(None, None, None)
    assert GatewayRegistry(tmp_path).read() is None


@pytest.mark.asyncio
async def test_gateway_is_singleton_per_workspace(tmp_path: Path):
    operator = _Operator()
    matrix = _Matrix(operator, tmp_path)
    first = GatewayServer(matrix, host='127.0.0.1', port=0)
    await first.start()
    second = GatewayServer(matrix, host='127.0.0.1', port=0)
    with pytest.raises(RuntimeError, match='already running'):
        await second.start()
    await first.stop()


@pytest.mark.asyncio
async def test_jsonrpc_request_validation(tmp_path: Path):
    operator = _Operator()
    gateway = RpcGateway(lambda: _coro(operator))

    reply = await gateway.handle_raw('calc', 'add', b'{not json')
    assert reply['error']['code'] == PARSE_ERROR

    reply = await gateway.handle_raw('calc', 'add', json.dumps({'method': 'call'}).encode())
    assert reply['error']['code'] == INVALID_REQUEST

    reply = await gateway.handle_raw(
        'calc', 'add', json.dumps({'jsonrpc': '2.0', 'id': 7, 'method': 'call', 'params': []}).encode(),
    )
    assert reply['id'] == 7
    assert reply['error']['code'] == -32602


async def _coro(value):
    return value
