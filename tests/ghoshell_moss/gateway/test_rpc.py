"""RPC service — declaration round-trip, method registration, handler envelopes, name lock."""

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from ghoshell_moss.gateway.rpc import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    RPC_KIND,
    RpcDeclaration,
    RpcService,
)


class AddRequest(BaseModel):
    a: int
    b: int


class AddResponse(BaseModel):
    total: int


class _Handle:
    def __init__(self, key: str):
        self._key = key

    @property
    def key(self) -> str:
        return self._key

    def close(self) -> None:
        pass


class _FakeProvider:
    def __init__(self, declaration: RpcDeclaration):
        self.declaration = declaration
        self.meta = declaration.to_meta('node/test/cell')
        self.handlers: dict = {}

    def queryable(self, key, handler):
        self.handlers[key] = handler
        return _Handle(key)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass


class _FakeOperator:
    """Enough of ServiceOperator for RpcService to provide + dispatch."""

    def __init__(self):
        self.providers: dict[str, _FakeProvider] = {}
        self.provided: list[RpcDeclaration] = []

    async def provide(self, declaration: RpcDeclaration):
        provider = _FakeProvider(declaration)
        self.providers[declaration.kind()] = provider
        self.provided.append(declaration)
        return provider


async def _opera():
    return None


def test_declaration_kind_and_roundtrip():
    decl = RpcDeclaration(
        type='agent_swarm',
        name='hive-1',
        description='one hive',
        project_id='p1',
        methods={'call': {'request': {'type': 'object'}, 'response': None}},
    )
    assert decl.kind() == RPC_KIND
    meta = decl.to_meta('node/test/cell')
    assert meta['kind'] == RPC_KIND
    restored = RpcDeclaration.model_validate(meta['data'])
    assert restored.type == 'agent_swarm'
    assert restored.name == 'hive-1'
    assert restored.project_id == 'p1'
    assert 'call' in restored.methods
    assert restored.to_service()['methods']['call']['request'] == {'type': 'object'}


def test_register_duplicate_method_and_after_provide():
    service = RpcService(RpcDeclaration(type='t', name='n'), _opera)
    service.register('add', AddRequest, AddResponse, lambda req: {'total': 0})
    with pytest.raises(ValueError, match='already registered'):
        service.register('add', None, None, lambda: None)
    with pytest.raises(ValueError, match='invalid rpc method name'):
        service.register('bad/name', None, None, lambda: None)


@pytest.mark.asyncio
async def test_handler_validates_request_and_response():
    operator = _FakeOperator()
    service = RpcService(RpcDeclaration(type='calc', name='main'), lambda: _coro(operator))
    service.register(
        'add', AddRequest, AddResponse,
        lambda req: AddResponse(total=req.a + req.b),
    )
    await service.__aenter__()
    provider = operator.providers[RPC_KIND]
    handler = provider.handlers['add']

    ok = json.loads(await handler({} | {'payload': json.dumps({'a': 2, 'b': 3}).encode()}))
    assert ok == {'ok': True, 'result': {'total': 5}}

    bad = json.loads(await handler({'payload': json.dumps({'a': 2}).encode()}))
    assert bad['ok'] is False
    assert bad['error']['code'] == INVALID_PARAMS

    not_json = json.loads(await handler({'payload': b'{not json'}))
    assert not_json['error']['code'] == INVALID_PARAMS

    await service.__aexit__(None, None, None)
    with pytest.raises(RuntimeError, match='not entered'):
        _ = service.provider


@pytest.mark.asyncio
async def test_handler_callback_exception_is_internal_error():
    operator = _FakeOperator()
    service = RpcService(RpcDeclaration(type='calc', name='boom'), lambda: _coro(operator))

    async def boom(params):
        raise RuntimeError('kaboom')

    service.register('call', None, None, boom)
    await service.__aenter__()
    handler = operator.providers[RPC_KIND].handlers['call']
    reply = json.loads(await handler({'payload': json.dumps({'x': 1}).encode()}))
    assert reply['error']['code'] == INTERNAL_ERROR
    assert 'kaboom' in reply['error']['message']


@pytest.mark.asyncio
async def test_zero_arg_callback_is_called_without_params():
    operator = _FakeOperator()
    service = RpcService(RpcDeclaration(type='ping', name='one'), lambda: _coro(operator))
    service.register('ping', None, None, lambda: {'pong': True})
    await service.__aenter__()
    handler = operator.providers[RPC_KIND].handlers['ping']
    reply = json.loads(await handler({'payload': None}))
    assert reply == {'ok': True, 'result': {'pong': True}}


@pytest.mark.asyncio
async def test_name_lock_refuses_duplicate_live_declaration(tmp_path: Path):
    operator = _FakeOperator()
    first = RpcService(
        RpcDeclaration(type='calc', name='same'), lambda: _coro(operator),
        lock_dir=tmp_path,
    )
    first.register('call', None, None, lambda p: 'ok')
    await first.__aenter__()
    second = RpcService(
        RpcDeclaration(type='calc', name='same'), lambda: _coro(operator),
        lock_dir=tmp_path,
    )
    second.register('call', None, None, lambda p: 'ok')
    with pytest.raises(RuntimeError, match='already declared'):
        await second.__aenter__()
    await first.__aexit__(None, None, None)
    # released → a new service with the same name can enter now
    await second.__aenter__()
    await second.__aexit__(None, None, None)


async def _coro(value):
    return value
