"""ProjectMessageBoxProvider — assembles the message bus from the environment.

The provider is the only place that knows where the sqlite file lives and which
transport the bus speaks. The blueprint surface stays free of both. Topic is a
private transport detail: the bridge is registered as a Matrix lifecycle object,
so Matrix starts and closes the subscription; the bus itself stays synchronous.
"""

import contextlib
from typing import Type

from ghoshell_container import IoCContainer, Provider

from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.core.blueprint.environment import Environment
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.message_bus import MessageBus
from ghoshell_moss.core.concepts.topic import TopicService
from ghoshell_moss.project.messagebox.bus import LocalMessageBus
from ghoshell_moss.project.messagebox.sqlite_store import SqliteMessageStore
from ghoshell_moss.project.messagebox.topic import TopicBridge

__all__ = ["ProjectMessageBoxProvider"]


class ProjectMessageBoxProvider(Provider[MessageBus]):
    """One MessageBus per project container, shared by every consumer in the process.

    Storage is ghost-isolated: a ghost gets ``<ghost_home>/runtime/messagebox.db``;
    a ghost-less project gets ``<workspace>/runtime/messagebox.db``. The default
    account is ``ghost/<name>`` when a ghost is running, and None otherwise.
    When the container has a ``TopicService``, a ``TopicBridge`` is attached and
    registered with the Matrix lifecycle; otherwise the bus is local-only.
    """

    def singleton(self) -> bool:
        return True

    def contract(self) -> Type[MessageBus]:
        return MessageBus

    def factory(self, con: IoCContainer) -> MessageBus:
        env = Environment.discover(bootstrap=False)
        logger = con.get(LoggerItf)
        if env.no_ghost:
            root = env.workspace.runtime().abspath()
            default_account = None
            namespace = "workspace"
        else:
            root = env.ghost_home / "runtime"
            default_account = f"ghost/{env.ghost_name}"
            namespace = env.ghost_name
        store = SqliteMessageStore(root / "messagebox.db", logger=logger)
        bus = LocalMessageBus(
            store,
            default_account=default_account,
            logger=logger,
        )
        # A Project can run the message box without a Matrix (the debug path in
        # MessageBoxScript.run_in_project). The topic transport is optional: when the
        # project container has no TopicService/zenoh binding, the bus stays local-only.
        topic_service = None
        with contextlib.suppress(Exception):
            topic_service = con.get(TopicService)
        if topic_service is not None:
            bridge = TopicBridge(
                topic_service,
                f"messagebox/{namespace}",
                store,
                bus.dispatch,
                logger=logger,
            )
            bus.attach_publisher(bridge.publish)
            matrix = None
            with contextlib.suppress(Exception):
                matrix = con.get(Matrix)
            if matrix is not None:
                # Sync registration: appends before the run, schedules an enter
                # if the matrix is already running. Matrix owns the lifetime.
                matrix.register_lifecycle_object(bridge)
        return bus
