"""`python -m memjoin.adapters.mcp`: run the server over stdio."""

from memjoin.adapters.mcp.server import build_server


def run() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    run()
