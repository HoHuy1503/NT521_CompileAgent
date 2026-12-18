"""
Launch the NT521 CompileAgent Interactive Web Demo server.

Usage:
    python scripts/web_demo.py
    python scripts/web_demo.py --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="NT521 CompileAgent Interactive Web Demo")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print(
            "[!] Missing `uvicorn` or `fastapi`. Please activate your project .venv or run:\n"
            "    pip install fastapi uvicorn",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[+] Starting NT521 CompileAgent Web Demo at http://{args.host}:{args.port}")
    uvicorn.run(
        "web.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
