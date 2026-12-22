from ghoshell_moss.core.concepts.command import Observe

__all__ = ["mark_observe"]


async def mark_observe() -> Observe:
    """
    Insert an observation point to ensure the current logos stream is observed.
    """
    return Observe()
