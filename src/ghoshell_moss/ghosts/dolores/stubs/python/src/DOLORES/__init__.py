"""DOLORES — the ghost's own Python capabilities.

Each module under this package is a capability declaration. The first line of a module
docstring is its readable name. Agents come in two shapes: `DoloresAgentClass` turns
`async def agent_*` methods into ops, and `DoloresAgent` declares a dsh preset in code.
Modules without either are ordinary code.

The tree is registered on the ghost's `sys.path` at startup. Keep it importable with no
side effects, and keep the tests next to it in ``python/tests``.
"""
