"""CLI entry point for the flagship interactive dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.visuals.dashboard import create_dash_app, load_dashboard_bundle


def main() -> None:
    """Parse CLI args, load serialized artifacts, and run Dash server."""
    parser = argparse.ArgumentParser(description="Run the flagship simulation dashboard.")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to dashboard manifest JSON describing serialized artifacts.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Dash server host.")
    parser.add_argument("--port", type=int, default=8050, help="Dash server port.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Dash debug mode.",
    )
    args = parser.parse_args()

    bundle = load_dashboard_bundle(args.manifest)
    app = create_dash_app(bundle)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
