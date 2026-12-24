"""Matrix gateway — JSON-RPC 2.0 over the matrix's addressed services.

A gateway is a node (or local script) that opens a loopback HTTP port and
translates between HTTP / JSON-RPC 2.0 and the matrix service operator:

    GET  /services/                      → every RPC service's schema
    POST /service/{service_type}/{name}  → one JSON-RPC 2.0 request

Services register themselves through :class:`RpcService` + ``matrix.register``:
a service type is the declaration's kind, a service name its identity, and each
``register``d method a business key on the operator's query channel.
"""

from .rpc import (
    RPC_KIND,
    RpcDeclaration,
    RpcMethodSchema,
    RpcService,
)
from .registry import GatewayRegistry
from .server import GatewayServer, RpcGateway
from .client import GatewayClient, GatewayError, GatewayUnavailable

__all__ = [
    'RPC_KIND',
    'RpcDeclaration',
    'RpcMethodSchema',
    'RpcService',
    'GatewayRegistry',
    'GatewayServer',
    'RpcGateway',
    'GatewayClient',
    'GatewayError',
    'GatewayUnavailable',
]
