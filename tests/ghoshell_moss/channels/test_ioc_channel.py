"""The IoC channel — host contracts opened as object-channel virtual children.

The tests pin the design: `contracts()` lists the host's bound contracts; `contract(...)`
opens a contract as a virtual child object channel; the child's `call` runs with the
service as `self`; `remove(name)` closes the view while the container keeps the instance.
"""

from __future__ import annotations

import pytest
from ghoshell_common.helpers import generate_import_path
from ghoshell_container import Container, IoCContainer, Provider

from ghoshell_moss.channels.ioc_channel import build_ioc_channel, new_ioc_channel


class CounterService:
    """A host service the ioc channel can open as an object channel."""

    def __init__(self) -> None:
        self.value = 0

    def add(self, n: int) -> int:
        self.value += n
        return self.value


class NoticedService(CounterService):
    async def __notice__(self) -> str:
        return f"value={self.value}"

    async def __named_notice__(self) -> dict[str, str]:
        return {"counter": f"value={self.value}"}


class UnboundService:
    """A class this test container never binds."""


class BlankDocService:
    """
    """


class CounterProvider(Provider[CounterService]):
    def __init__(self, singleton: bool = True) -> None:
        self._singleton = singleton
        self.created = 0

    def contract(self):
        return CounterService

    def singleton(self) -> bool:
        return self._singleton

    def factory(self, con: IoCContainer) -> CounterService:
        self.created += 1
        return CounterService()


def _container(service: CounterService | None = None) -> Container:
    container = Container(name="test-ioc")
    container.set(CounterService, service if service is not None else CounterService())
    return container


@pytest.mark.asyncio
async def test_list_lists_the_host_container_contracts_with_docstrings():
    container = _container()
    async with new_ioc_channel(container).bootstrap() as runtime:
        listed = await runtime.execute_command("list")

    assert generate_import_path(CounterService) in listed
    assert "A host service" in listed


@pytest.mark.asyncio
async def test_list_survives_a_whitespace_only_docstring():
    import inspect

    doc = inspect.getdoc(BlankDocService)
    assert doc and not doc.strip()  # getdoc returns a truthy blank line, not None

    container = _container()
    container.set(BlankDocService, BlankDocService())
    async with new_ioc_channel(container).bootstrap() as runtime:
        listed = await runtime.execute_command("list")

    assert generate_import_path(BlankDocService) in listed
    assert generate_import_path(BlankDocService) + " —" not in listed


@pytest.mark.asyncio
async def test_list_stringifies_a_non_type_contract():
    container = _container()
    container.set("alias:counter", CounterService())
    async with new_ioc_channel(container).bootstrap() as runtime:
        listed = await runtime.execute_command("list")

    assert "alias:counter" in listed


@pytest.mark.asyncio
async def test_the_channel_exposes_list_read_contract_remove():
    async with new_ioc_channel(_container()).bootstrap() as runtime:
        await runtime.refresh_metas()
        meta = runtime.self_meta()

    assert {command.name for command in meta.commands} == {"list", "read", "contract", "remove"}


@pytest.mark.asyncio
async def test_read_reads_the_contract_source_by_import_path():
    container = _container()
    async with new_ioc_channel(container).bootstrap() as runtime:
        source = await runtime.execute_command(
            "read", kwargs={"contract": generate_import_path(CounterService)}
        )
        unknown = await runtime.execute_command(
            "read", kwargs={"contract": "no.such.module:Missing"}
        )

    assert "class CounterService" in source
    assert "def add" in source
    assert "cannot resolve contract" in unknown


@pytest.mark.asyncio
async def test_contract_opens_a_virtual_child_and_call_uses_the_service_as_self():
    service = CounterService()
    container = _container(service)
    chan = new_ioc_channel(container)

    async with chan.bootstrap() as runtime:
        opened = await runtime.execute_command(
            "contract",
            kwargs={
                "name": "counter",
                "description": "a counter service",
                "contract": generate_import_path(CounterService),
            },
        )
        assert "opened `counter`" in opened

        child = chan.virtual_children()["counter"]
        async with child.bootstrap() as child_runtime:
            result = await child_runtime.execute_command(
                "call",
                kwargs={"text__": "async def call(self):\n    return str(self.add(2))\n"},
            )
        assert result == "2"
        assert service.value == 2

        removed = await runtime.execute_command("remove", kwargs={"name": "counter"})
        assert "removed `counter`" in removed
    assert "counter" not in chan.virtual_children()


@pytest.mark.asyncio
async def test_contract_child_instruction_only_names_the_contract_import_path():
    container = _container()
    chan = new_ioc_channel(container)
    async with chan.bootstrap() as runtime:
        await runtime.execute_command(
            "contract",
            kwargs={
                "name": "counter",
                "description": "a counter service",
                "contract": generate_import_path(CounterService),
            },
        )
    child = chan.virtual_children()["counter"]
    async with child.bootstrap() as child_runtime:
        await child_runtime.refresh_metas()
        meta = child_runtime.self_meta()
    assert f"Interface: {generate_import_path(CounterService)}" in meta.instruction
    assert "class CounterService" not in meta.instruction


@pytest.mark.asyncio
async def test_contract_rejects_duplicate_unbound_and_unknown_contracts():
    container = _container()

    async with new_ioc_channel(container).bootstrap() as runtime:
        await runtime.execute_command(
            "contract",
            kwargs={
                "name": "counter",
                "description": "a counter service",
                "contract": generate_import_path(CounterService),
            },
        )
        duplicate = await runtime.execute_command(
            "contract",
            kwargs={
                "name": "counter",
                "description": "again",
                "contract": generate_import_path(CounterService),
            },
        )
        unbound = await runtime.execute_command(
            "contract",
            kwargs={
                "name": "other",
                "description": "not bound",
                "contract": generate_import_path(UnboundService),
            },
        )
        unknown = await runtime.execute_command(
            "remove", kwargs={"name": "no-such-child"}
        )

    assert "already exists" in duplicate
    assert "not bound" in unbound
    assert "no child" in unknown


@pytest.mark.asyncio
async def test_contract_child_carries_the_services_channel_like_notice():
    service = NoticedService()
    container = _container(service)
    chan = new_ioc_channel(container)
    async with chan.bootstrap() as runtime:
        await runtime.execute_command(
            "contract",
            kwargs={
                "name": "noticed",
                "description": "a noticed service",
                "contract": generate_import_path(CounterService),
            },
        )
    child = chan.virtual_children()["noticed"]
    async with child.bootstrap() as child_runtime:
        await child_runtime.refresh_metas()
        meta = child_runtime.self_meta()
    assert meta.notice == "value=0"
    assert meta.named_notices == {"counter": "value=0"}


@pytest.mark.asyncio
async def test_build_ioc_channel_is_an_ioc_factory():
    container = _container()
    factory = build_ioc_channel()
    chan = factory(container)
    async with chan.bootstrap() as runtime:
        listed = await runtime.execute_command("list")
    assert generate_import_path(CounterService) in listed
