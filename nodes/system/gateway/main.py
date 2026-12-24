"""Matrix gateway node entry point.

Start:  moss nodes run nodes/system/gateway [-- --port 8790] [-- --host 127.0.0.1]
Debug:  python main.py [--port 8790]

A channel-less node: it owns one loopback HTTP port and translates JSON-RPC 2.0
requests onto the matrix service operator. Its address is published in the
workspace discovery entry (``runtime/cache/gateway.yml``), which
``moss gateway services`` / ``moss gateway call`` read. One gateway per workspace.
"""

from __future__ import annotations

import argparse
import os
import sys

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.gateway.server import GatewayServer

DEFAULT_HOST = os.getenv("MOSS_GATEWAY_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("MOSS_GATEWAY_PORT", "8790"))


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args, _ = parser.parse_known_args(argv)
    return args


async def main(matrix: Matrix) -> None:
    args = _parse_args(sys.argv[1:])
    server = GatewayServer(matrix, host=args.host, port=args.port)
    url = await server.start()
    print(f"[gateway] serving at {url}", flush=True)
    try:
        await matrix.wait_closed()
    finally:
        await server.stop()


if __name__ == "__main__":
    Matrix.discover().run(main)
