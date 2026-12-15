"""CAPs this home defines itself — grouped by family, mirroring `ghoshell_moss.caps`.

`moss codex cap` reads this namespace: whatever is exported here is a thing the space offers.
"""

from DOLORES.caps.model_func import Clothing, DetectPeople, Person
from DOLORES.caps.runtime_func import CheckComponents

__all__ = ["DetectPeople", "Person", "Clothing", "CheckComponents"]
