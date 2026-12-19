"""Entrypoint: `python backend/run.py` (or `uvicorn app.main:app` from backend/)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os  # noqa: E402

import uvicorn  # noqa: E402

def _port_busy(port: int) -> bool:
    """Preflight bind test: uvicorn logs bind errors itself, so check before starting."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


if __name__ == "__main__":
    port = int(os.environ.get("NEUROWAVE_API_PORT", "8000"))
    if _port_busy(port):
        alt = 8011 if port != 8011 else 8000
        print(f"\n[neurowave] Port {port} is already in use — another program is listening on "
              f"127.0.0.1:{port} (uvicorn would fail with WinError 10048).\n"
              f"  Option A (recommended): use a free port, e.g. {alt}:\n"
              f"      $env:NEUROWAVE_API_PORT={alt}; python backend/run.py\n"
              f"    and point the frontend at it:\n"
              f"      $env:VITE_API_TARGET=\"http://127.0.0.1:{alt}\"  (then start the frontend)\n"
              f"  Option B: find and stop the other process, e.g.:\n"
              f"      Get-NetTCPConnection -State Listen -LocalPort {port}\n"
              f"      Stop-Process -Id <pid>\n", file=sys.stderr)
        sys.exit(1)
    uvicorn.run("app.main:app", host="127.0.0.1", port=port, reload=False)
