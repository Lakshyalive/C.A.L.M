"""
scripts/web_server.py
FastAPI + WebSocket bridge between therapy_voice.py and the browser UI.
"""

import asyncio
import secrets
import threading
import time
import webbrowser

import uvicorn
from scripts.local_ui import allowed_socket
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

app = FastAPI()

SESSION = secrets.token_urlsafe(32)
_server_loop = None
_client = None
_state = "idle"
interrupt_event = threading.Event()
stop_listening_event = threading.Event()
mic_enabled = threading.Event()


def disable():
    mic_enabled.clear()
    stop_listening_event.set()
    interrupt_event.set()


def snapshot():
    return {"type": "state", "value": _state, "enabled": mic_enabled.is_set()}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global _client
    if not allowed_socket(websocket.headers.get("host"), websocket.headers.get("origin"),
                          websocket.scope["server"][1]):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        token = await asyncio.wait_for(websocket.receive_text(), 5)
        if _client is not None or not secrets.compare_digest(token.encode(), SESSION.encode()):
            await websocket.close(code=1008)
            return
        _client = websocket
        await websocket.send_json(snapshot())
        while True:
            action = (await websocket.receive_json()).get("action")
            if action == "start":
                mic_enabled.set()
            elif action == "stop":
                disable()
            elif action == "interrupt":
                interrupt_event.set()
            elif action == "done_listening":
                stop_listening_event.set()
            await websocket.send_json(snapshot())
    except (asyncio.TimeoutError, WebSocketDisconnect, ValueError, AttributeError):
        pass
    finally:
        if _client is websocket:
            disable()
            _client = None


async def publish(message):
    global _state
    if message["type"] == "state":
        _state = message["value"]
        message = snapshot()
    if _client is not None:
        await _client.send_json(message)


def send_to_ui(message):
    if _server_loop:
        asyncio.run_coroutine_threadsafe(publish(message), _server_loop)


# ── Serve HTML ─────────────────────────────────────────────

@app.get("/")
async def root():
    try:
        with open("static/index.html", "r") as f:
            return HTMLResponse(f.read(), headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})
    except FileNotFoundError:
        return HTMLResponse("<h1>static/index.html not found</h1>", status_code=404)


# ── Start server ───────────────────────────────────────────

def start_ui_server(host="127.0.0.1", port=8000):
    """Start the FastAPI server in a background daemon thread."""

    config = uvicorn.Config(app, host=host, port=port, log_level="warning",
                            ws_ping_interval=5, ws_ping_timeout=5)
    server = uvicorn.Server(config)

    def run():
        global _server_loop
        _server_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_server_loop)
        _server_loop.run_until_complete(server.serve())

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() >= deadline:
            raise RuntimeError("UI server failed to start. Check the loopback port.")
        time.sleep(.05)
    webbrowser.open(f"http://{host}:{port}/#{SESSION}")     # auto-open browser
    print("      Use the automatically opened private session tab.")