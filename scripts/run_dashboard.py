#!/usr/bin/env python
"""Start the TraceGrid local monitoring & analytics dashboard."""
import argparse

from _common import ROOT, setup_logging  # noqa: F401

from cctrack.dashboard_api import serve


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    setup_logging()
    srv = serve(args.host, args.port)
    print(f"TraceGrid Dashboard running at http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        srv.shutdown()


if __name__ == "__main__":
    main()
