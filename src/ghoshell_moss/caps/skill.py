"""Skills — a cap whose public classmethods are the callable surface."""

from abc import ABC, abstractmethod

from ghoshell_moss.code_as_prompt import CAP

__all__ = ["Skill"]


class Skill(CAP, ABC):
    """A capability called directly: public classmethods declared inside a code space."""

    # The class body carries the shape; `instruction()` carries the rules a caller is
    # expected to follow. `SkillExample` at the foot of this module is the smallest
    # complete skill.

    @classmethod
    @abstractmethod
    def instruction(cls) -> str:
        """What a caller must know before using this skill."""
        return (
            "A skill is a class in a code space. Callers use it through its public\n"
            "classmethods; there is no entry point, registry or argv of its own.\n"
            "\n"
            "Placement\n"
            "  Declare the class inside the space that holds the manifest\n"
            "  (`code_as_prompt.py`, normally `<ghost_home>/python/src`), or import it\n"
            "  into that space. Address it at least three levels deep, as\n"
            "  `<Project>.skills.<Category>.<module>`; a flat layout stops scaling at\n"
            "  the second category.\n"
            "\n"
            "Shape\n"
            "  The docstring is the description a listing shows — enough to filter by.\n"
            "  Public classmethods are the surface: declare them on the class so a\n"
            "  caller never constructs an instance. Two parameters is the practical\n"
            "  ceiling, because the call is written by hand.\n"
            "  Keep each method to one line of body; the work lives in the module.\n"
            "  Complex logic is referenced from the skill source, never inlined into it.\n"
            "\n"
            "Calling\n"
            '  moss codex run -m <import path> -c "<Class>.<method>(<args>)"\n'
            "\n"
            "Distribution\n"
            "  Ship it as a package on PyPI. An installed copy becomes visible only when\n"
            "  the space imports it — reachability from the manifest is the boundary."
        )


class SkillExample(Skill):
    """The smallest complete skill — an example, not for use."""

    @classmethod
    def instruction(cls) -> str:
        return "Call `SkillExample.hello_world()` to print one greeting."

    @classmethod
    def hello_world(cls) -> None:
        """Print a greeting."""
        print("hello world")
