"""Shipped emanation kinds.

A kind is one ``EmanationMeta`` subclass declared at module level: the class is the config,
its ``factory`` builds the control channel. The ghost's own kinds live under its home's
``DOLORES/emanations`` tree and are discovered the same way — this package is only for the
kinds that ship with the prototype.

Declaration sketch (a module here, or a file under the ghost home)::

    from ghoshell_moss.ghosts.dolores.emanation.module import (
        EmanationMeta, EmanationModule, new_emanation_channel,
    )

    class ReviewEmanation(EmanationMeta):
        '''One reviewer you can aim at a question.'''

        max_turns: int = 4

        def factory(self, container):
            module = EmanationModule(self, container)
            chan = new_emanation_channel(module, instruction="...")
            # register the kind's own create command on `chan.build` here
            return chan

    review = ReviewEmanation()

`configs/emanation_review.yml` is materialized from this declaration on first boot; the
ghost turns it on by setting ``enabled: true``. `autostart` decides whether the channel is
a sustain child of ``emanation`` or a gated virtual child opened on demand.
"""
