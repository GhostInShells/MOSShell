"""Emanation kinds that ship with the prototype.

A kind is three objects and three places to write:

1. **EmanationMeta** — the declaration: ``description`` / ``ego_instruction`` /
   ``default_child``, and ``factory(container) -> EmanationModule``. It is exposed as a
   module-level instance; that instance *is* the registration.
2. **module** (subclass ``AbsEmanationModule``) — ``build_ego_channel`` adds this kind's own
   verbs. Admitting runs, dispatching them at a step edge, cancelling and cleaning up belong to
   the base class, which is the only place a run's task is owned.
3. **loop** (subclass ``EmanationLoop``) — one run: ``run(module, anchor, output)`` opens the
   transport from the coordinate it was dispatched with, works, publishes, and closes what it
   opened in a ``finally``.

## Discovery

The manager scans ``DOLORES.emanations`` **one level deep** and takes every module-level
``EmanationMeta`` instance it finds. An absent package is the ordinary empty state, and a broken
module costs only its own declarations.

A shipped kind is re-exported by the ghost home's ``DOLORES.emanations`` package (its
``__init__.py`` imports it), so a kind declared here reaches every ghost without a change on
the ghost side. This package therefore holds only the kinds that *ship*; a ghost's own kinds
live in its home and need not touch this tree.

There is no per-kind config store: code is the config. ``EmanationsConfig`` decides whether the
organ mounts at all and which kinds pass its filters; ``default_child`` decides what is loaded at
boot and kept in the default child set — every loaded kind is held by the manager, and `load`
brings a discovered kind in, `unload` closes it.

Declaration sketch (a module here, or a file under the ghost home)::

    from pydantic import Field

    from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection
    from ghoshell_moss.ghosts.dolores.context import DoloresContext
    from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationMeta
    from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule


    class ReviewModule(AbsEmanationModule):
        def build_ego_channel(self, channel):
            return channel  # add this kind's own verbs; the generic ones are already mounted


    class ReviewEmanation(EmanationMeta):
        description: str = Field(default="A reviewer you can aim at a thread.")
        ego_instruction: str = Field(default="Create one reviewer per question.")
        default_child: bool = False

        def factory(self, container):
            return ReviewModule(
                meta=self,
                connection=container.force_fetch(DshConnection),
                context=container.force_fetch(DoloresContext),
            )


    review = ReviewEmanation()

The channel name is the kind (``review``); an instance's address is ``review/<name>``.
"""
