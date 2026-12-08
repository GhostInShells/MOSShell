"""Model-call caps — each class's fields are the answer.

One module per question shape; the class name is what `moss codex cap` reports.
"""

from DOLORES.caps.model_func.vision import Clothing, DetectPeople, Person

__all__ = ["DetectPeople", "Person", "Clothing"]
