# Emanations — your own parallel selves

One module here declares one kind of emanation. The runtime scans this package **one level
deep** with the codex scanner and collects every module-level `EmanationMeta` instance, so a
broken module costs only its own declarations.

A kind is three objects: a **declaration**, a **module** (the kind's command surface and state),
and a **loop** (one run). The declaration is the only thing the scanner needs to see.

```python
from pydantic import Field

from ghoshell_moss.deepseek_harness.v0_2_0 import DshConnection
from ghoshell_moss.ghosts.dolores.context import DoloresContext
from ghoshell_moss.ghosts.dolores.emanation.blueprint import EmanationMeta
from ghoshell_moss.ghosts.dolores.emanation.module import AbsEmanationModule


class ReviewModule(AbsEmanationModule):
    def build_ego_channel(self, channel):
        # Add this kind's own verbs. Admitting runs, dispatching them at a step edge,
        # cancelling and cleaning up are already owned by the base class.
        return channel


class ReviewEmanation(EmanationMeta):
    """One reviewer you can aim at a thread."""

    description: str = Field(default="A reviewer that reads one thread and answers in steps.")
    ego_instruction: str = Field(default="Create one reviewer per question.")
    autostart: bool = False

    def factory(self, container):
        return ReviewModule(
            meta=self,
            connection=container.force_fetch(DshConnection),
            context=container.force_fetch(DoloresContext),
        )


review = ReviewEmanation()
```

- The declaration is the config: code is the config, and there is no per-kind YAML. The global
  `EmanationsConfig` decides whether the organ is mounted and which kinds pass its
  whitelist/blacklist; `autostart` decides whether the kind's channel rides the root surface or
  waits in the catalog to be mounted on demand.
- The address is `<kind>/<name>`: the channel is named after the kind, an instance after the
  name the ego gave it.
- The shipped kinds live in `ghoshell_moss.ghosts.dolores.emanation.kinds`; this package's
  `__init__.py` re-exports them and is scanned itself, so this package is the extension point.
- Module-level code runs at scan time. Keep it side-effect free — a declaration, not a boot.
