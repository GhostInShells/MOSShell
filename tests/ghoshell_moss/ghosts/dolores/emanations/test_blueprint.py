"""Type-level contracts of the emanation blueprint.

Nothing here mocks or fakes. Every assertion is about the types themselves: what a value may
contain, what a declaration must provide, what a kind must write and what the base class has
already decided for it. Behaviour that needs a live dsh session is out of scope and not written.

The two subclasses below are real instances of their types, not stubs — one declaration that is
never built, one loop small enough to read at a glance.
"""

from __future__ import annotations

import pytest
from pydantic import Field, ValidationError

from ghoshell_moss.ghosts.dolores.emanation import blueprint as bp
from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule
from ghoshell_moss.message import Message


class _Declared(bp.EmanationMeta):
    """A declaration that exists only as a value in these tests — never built."""

    description: str = Field(default="a kind that lives in this file")
    ego_instruction: str = Field(default="never mounted")

    def factory(self, container):  # pragma: no cover - no test builds a module
        raise NotImplementedError("this declaration is never built")


class _ProbeLoop(bp.EmanationLoop):
    """A real loop, written small: one address, no transport of its own."""

    def __init__(self, name: str = "alpha", *, kind: str = "probe") -> None:
        self._info = bp.EmanationInfo(kind=kind, name=name, description="a probe")
        super().__init__()

    @property
    def id(self) -> str:
        return f"{self._info.unique_name}#1"

    @property
    def info(self) -> bp.EmanationInfo:
        return self._info

    def validate_against(self, module: bp.EmanationModule) -> None:
        if module.meta.kind() != self._info.kind:
            raise ValueError(f"{self._info.kind} is not {module.meta.kind()}")

    @property
    def session(self) -> bp.EmanationSession:
        raise AssertionError("a loop has no transport before run()")

    def state_notice(self) -> str:
        return ""

    async def run(self, module, anchor, output) -> None:  # pragma: no cover
        return None


# ── the address ───────────────────────────────────────────────────────────


def test_address_round_trips():
    info = bp.EmanationInfo(kind="deep_review", name="alpha")
    assert info.unique_name == "deep_review/alpha"

    again = bp.EmanationInfo.unpack(info.unique_name)
    assert (again.kind, again.name) == ("deep_review", "alpha")
    assert again.description == ""


@pytest.mark.parametrize("segment", ["a/b", "a b", "a\tb", "a<b", "a>b", ""])
def test_a_segment_that_cannot_round_trip_is_refused(segment: str):
    with pytest.raises(ValidationError):
        bp.EmanationInfo(kind="probe", name=segment)
    with pytest.raises(ValidationError):
        bp.EmanationInfo(kind=segment, name="alpha")


@pytest.mark.parametrize("address", ["alpha", "/alpha", "kind/", "kind/alpha/extra", ""])
def test_unpack_refuses_a_malformed_address(address: str):
    with pytest.raises(ValueError):
        bp.EmanationInfo.unpack(address)


# ── what an output may say ────────────────────────────────────────────────


def test_the_state_vocabulary_is_closed():
    assert {state.value for state in bp.EmanationLoopState} == {
        "progress", "idled", "error", "stopped", "done",
    }


def test_an_output_takes_a_state_by_value_and_refuses_a_foreign_one():
    info = bp.EmanationInfo(kind="probe", name="alpha")
    output = bp.EmanationOutput(info=info, loop_id="run-1", state="done")
    assert output.state is bp.EmanationLoopState.done

    with pytest.raises(ValidationError):
        bp.EmanationOutput(info=info, loop_id="run-1", state="finished")


def test_an_output_cannot_exist_without_its_origin():
    info = bp.EmanationInfo(kind="probe", name="alpha")
    with pytest.raises(ValidationError):
        bp.EmanationOutput(info=info)
    with pytest.raises(ValidationError):
        bp.EmanationOutput(loop_id="run-1")


def test_output_messages_are_messages_not_text():
    info = bp.EmanationInfo(kind="probe", name="alpha")
    with pytest.raises(ValidationError):
        bp.EmanationOutput(info=info, loop_id="run-1", messages=["hello"])


# ── the declaration ───────────────────────────────────────────────────────


@pytest.mark.parametrize(("class_name", "kind"), [
    ("DeepReviewMeta", "deep_review"),
    ("ExploreEmanation", "explore"),
    ("DeepReasoning", "deep_reasoning"),
])
def test_kind_is_derived_from_the_class_name(class_name: str, kind: str):
    declaration = type(class_name, (bp.EmanationMeta,), {})
    assert declaration.kind() == kind


def test_factory_is_the_only_thing_a_declaration_must_write():
    assert bp.EmanationMeta.__abstractmethods__ == frozenset({"factory"})

    class _NoFactory(bp.EmanationMeta):
        description: str = Field(default="declared")
        ego_instruction: str = Field(default="use it")

    with pytest.raises(TypeError):
        _NoFactory()


def test_new_info_carries_the_kind_and_the_description():
    info = _Declared().new_info("alpha", "one reviewer")
    assert info.kind == _Declared.kind()
    assert info.name == "alpha"
    assert info.description == "one reviewer"


# ── the loop: a run, before it happens ────────────────────────────────────


def test_a_loop_owes_exactly_these_members():
    assert bp.EmanationLoop.__abstractmethods__ == frozenset(
        {"id", "info", "validate_against", "session", "state_notice", "run"}
    )


def test_a_loop_owns_its_wait_ttl_and_can_extend_it():
    loop = _ProbeLoop()
    loop.set_ttl(900)
    assert loop.ttl == 900
    with pytest.raises(ValueError, match="positive"):
        loop.set_ttl(0)


def test_a_loop_waits_for_the_next_step_unless_it_says_otherwise():
    loop = _ProbeLoop()
    assert loop.depend_next_ego_step is True
    assert loop.unique_name == "probe/alpha"


def test_new_output_speaks_as_the_loop():
    loop = _ProbeLoop()
    output = loop.new_output(bp.EmanationLoopState.idled, reason="waiting for a steer")

    assert output.info is loop.info
    assert output.loop_id == loop.id
    assert output.state is bp.EmanationLoopState.idled
    assert output.reason == "waiting for a steer"
    assert output.messages == []


def test_new_output_turns_text_into_a_message():
    output = _ProbeLoop().new_output(bp.EmanationLoopState.progress, "halfway")

    assert len(output.messages) == 1
    assert isinstance(output.messages[0], Message)


def test_new_output_passes_a_message_through():
    message = Message.new().with_content("as given")
    output = _ProbeLoop().new_output(bp.EmanationLoopState.progress, message)

    assert output.messages == [message]


def test_new_output_refuses_what_it_cannot_turn_into_a_message():
    with pytest.raises((TypeError, AttributeError)):
        _ProbeLoop().new_output(bp.EmanationLoopState.progress, 42)


# ── the module: one method left to the kind ───────────────────────────────


def test_abs_module_leaves_exactly_one_method_to_the_kind():
    assert AbsEmanationModule.__abstractmethods__ == frozenset({"build_ego_channel"})


def test_abs_module_cannot_be_instantiated_without_that_method():
    class _NoChannel(AbsEmanationModule):
        pass

    with pytest.raises(TypeError):
        _NoChannel(meta=None, connection=None, context=None)


# ── the manager: the blueprint names the edge; one implementation holds it ──


@pytest.mark.parametrize("member", ["tick", "as_ego_channel"])
def test_the_manager_declares_the_edge_abstract(member: str):
    """The step edge and the root channel are the manager's contract; the verbs and the
    channel factory live in the concrete manager, not in the blueprint."""
    assert member in bp.EmanationsManager.__abstractmethods__


# ── the session: what a run talks back through ────────────────────────────


def test_a_session_owes_exactly_these_members():
    assert bp.EmanationSession.__abstractmethods__ == frozenset({
        "info", "anchor", "session_id", "thinking_token", "ctx", "session_position",
        "excluded_tools", "shell", "observer", "session", "steer", "inject", "is_running",
        "compact", "to_anchor", "archive", "is_busy",
        "__aenter__", "__aexit__",
    })


# ── the module's own surface ──────────────────────────────────────────────


def test_every_exported_name_resolves():
    assert bp.__all__
    for name in bp.__all__:
        assert hasattr(bp, name), name


def test_config_is_named_for_its_key():
    assert bp.EmanationsConfig.conf_name() == "emanations"
