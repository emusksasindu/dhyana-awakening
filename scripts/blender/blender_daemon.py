"""Persistent Hot-Blender localhost HTTP JSON RPC daemon (`127.0.0.1:8788`).

Run via:
    blender.exe --background --python scripts/blender/blender_daemon.py

Pre-initializes MPFB2 once on startup so repeated hero builds execute in seconds
without cold-starting Blender + MPFB2 on every iteration.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import bpy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FACE_FIT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "face_fit"))
for _p in (FACE_FIT_DIR, SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Pre-initialize MPFB2 HumanService once at daemon boot (supports Blender 4.2+ extension & legacy addon paths)
try:
    from mpfb.services.humanservice import HumanService  # noqa: E402,F401
except ModuleNotFoundError:
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService  # noqa: E402,F401

HOST = "127.0.0.1"
PORT = 8788

_RELOAD_MODULES = (
    "fit_face",
    "yogi_warrior_outfit",
    "physique_and_hair",
    "export_hero_preview_glb",
)


def _reload_pipeline_modules():
    """Import or hot-reload all hero pipeline modules in dependency order."""
    loaded = {}
    for mod_name in _RELOAD_MODULES:
        if mod_name in sys.modules:
            loaded[mod_name] = importlib.reload(sys.modules[mod_name])
        else:
            loaded[mod_name] = importlib.import_module(mod_name)
    return loaded["export_hero_preview_glb"]


class HotBlenderRequestHandler(BaseHTTPRequestHandler):
    """Single-threaded main-thread HTTP JSON handler for Blender operations."""

    def log_message(self, fmt: str, *args) -> None:
        sys.stdout.write(f"[HotBlender] {self.address_string()} - {fmt % args}\n")
        sys.stdout.flush()

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _drain_request_body(self) -> bytes:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            length = 0
        if length > 0:
            return self.rfile.read(length)
        return b""

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "blender": bpy.app.version_string,
                },
            )
            return
        self._send_json(404, {"ok": False, "error": f"Unknown GET endpoint: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        self._drain_request_body()
        path = self.path.split("?", 1)[0]

        if path == "/build_hero":
            t0 = time.perf_counter()
            try:
                exporter = _reload_pipeline_modules()
                exporter.main()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "elapsed_ms": round(elapsed_ms, 1),
                        "glb_path": str(exporter.OUT_GLB),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                tb = traceback.format_exc()
                sys.stderr.write(f"[HotBlender] /build_hero failed:\n{tb}\n")
                sys.stderr.flush()
                self._send_json(
                    500,
                    {
                        "ok": False,
                        "elapsed_ms": round(elapsed_ms, 1),
                        "error": str(exc),
                        "traceback": tb,
                    },
                )
            return

        if path == "/shutdown":
            self._send_json(200, {"ok": True, "status": "shutting_down"})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        self._send_json(404, {"ok": False, "error": f"Unknown POST endpoint: {path}"})


def serve_forever(host: str = HOST, port: int = PORT) -> None:
    server = HTTPServer((host, port), HotBlenderRequestHandler)
    print(f"[HotBlender] Ready on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[HotBlender] Shutdown complete.", flush=True)


if __name__ == "__main__":
    serve_forever()
