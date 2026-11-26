# Emanations — your own parallel selves

One file here declares one kind of emanation. Discovery compiles the file and collects every
`EmanationMeta` instance in it, so an edit is picked up on the next scan — no restart.

```python
from ghoshell_moss.ghosts.dolores.emanation.module import (
    EmanationMeta, EmanationModule, new_emanation_channel,
)


class ReviewEmanation(EmanationMeta):
    """One reviewer you can aim at a question."""

    max_turns: int = 4

    def factory(self, container):
        module = EmanationModule(self, container)
        chan = new_emanation_channel(module, instruction="...")
        # register this kind's create command on chan.build here
        return chan


review = ReviewEmanation()
```

- The first boot writes `<ghost_home>/.dolores/configs/emanation_review.yml` from the
  declaration. Set `enabled: true` there to let the kind exist; `autostart: true` mounts its
  channel under `emanation` immediately, otherwise it is a closed child the ego mounts on
  demand.
- An instance is not a channel: the type is created through this kind's channel, and the
  runtime hosts it. Its branch and session live as long as the run.
- Nothing here is imported from outside this ghost home; the scan reads this directory only.
- Module-level code runs at scan time. Keep it side-effect free — a declaration, not a boot.
  A file that raises becomes one error entry and does not stop the other kinds.
