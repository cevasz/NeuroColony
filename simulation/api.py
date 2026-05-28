"""
simulation/api.py
-----------------
Servidor FastAPI que expone la simulación vía WebSocket y REST.
Sirve el dashboard HTML como raíz.
"""

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from simulation.worker import SimulationWorker, SimulationConfig

# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="NeuroColony-EC Dashboard", version="2.0.0")

STATIC_DIR = Path(__file__).parent / "static"
EXPORT_DIR = Path("runs/exports")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

# Servir archivos estáticos si existen
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Worker global compartido por todas las conexiones WS
worker = SimulationWorker()

# Set de WebSockets conectados (broadcast)
connected_clients: set[WebSocket] = set()
broadcast_task: asyncio.Task | None = None


# ─── Tarea de broadcast asíncrono ────────────────────────────────────────────

async def broadcast_loop():
    """Lee el último snapshot del worker a intervalos de 30 FPS y lo envía a todos los clientes WS."""
    last_sent_step = -1
    while True:
        # Frecuencia máxima de actualización de 30 FPS (33 ms)
        await asyncio.sleep(0.033)

        if not connected_clients:
            continue

        snapshot = worker.latest_snapshot
        if snapshot is None:
            continue

        step = snapshot.get("step", 0)
        if step == last_sent_step:
            continue

        last_sent_step = step
        msg = json.dumps(snapshot)
        dead: set[WebSocket] = set()
        for ws in list(connected_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.add(ws)
        connected_clients.difference_update(dead)


@app.on_event("startup")
async def startup_event():
    global broadcast_task
    broadcast_task = asyncio.create_task(broadcast_loop())


@app.on_event("shutdown")
async def shutdown_event():
    worker.stop()
    if broadcast_task:
        broadcast_task.cancel()


# ─── Rutas ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    html_path = STATIC_DIR / "dashboard.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>dashboard.html not found</h1>", status_code=404)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connected_clients.add(ws)
    try:
        while True:
            # Escuchar mensajes del cliente (ping keepalive)
            data = await asyncio.wait_for(ws.receive_text(), timeout=30)
            if data == "ping":
                await ws.send_text('{"type":"pong"}')
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    finally:
        connected_clients.discard(ws)


@app.post("/control")
async def control(body: dict[str, Any]):
    """
    Body esperado:
    {
      "action": "start" | "pause" | "resume" | "stop" | "restart",
      "config": {  // solo para start/restart
        "initial_agents": 20,
        "dynamic_env": true,
        "speed_factor": 5,
        "dt": 0.01,
        "model_path": null
      }
    }
    """
    action = body.get("action", "")
    cfg_data = body.get("config", {})

    if action in ("start", "restart"):
        cfg = SimulationConfig(
            initial_agents=int(cfg_data.get("initial_agents", 20)),
            dynamic_env=bool(cfg_data.get("dynamic_env", True)),
            speed_factor=int(cfg_data.get("speed_factor", 5)),
            dt=float(cfg_data.get("dt", 0.01)),
            model_path=cfg_data.get("model_path") or None,
        )
        # Arrancar en hilo separado para no bloquear
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: worker.start(cfg))
        return JSONResponse({"status": "started", "config": cfg_data})

    elif action == "pause":
        worker.pause()
        return JSONResponse({"status": "paused"})

    elif action == "resume":
        worker.resume()
        return JSONResponse({"status": "resumed"})

    elif action == "stop":
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, worker.stop)
        return JSONResponse({"status": "stopped"})

    return JSONResponse({"error": f"Unknown action: {action}"}, status_code=400)


@app.get("/status")
async def get_status():
    return JSONResponse({
        "running": worker.running,
        "paused": worker.paused,
        "step": worker.step_count,
        "divisions": worker.total_divisions,
        "clients": len(connected_clients),
    })


@app.get("/export/csv")
async def export_csv():
    csv_content = worker.build_csv()
    if not csv_content or csv_content == "step,N,nutrients,divisions,avg_energy":
        return JSONResponse({"error": "No hay datos para exportar aún."}, status_code=404)

    def iter_csv():
        yield csv_content

    return StreamingResponse(
        iter_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=neurocolony_metrics.csv"},
    )


@app.post("/export/video")
async def export_video():
    if worker.frame_queue.empty():
        return JSONResponse({"error": "No hay frames capturados aún."}, status_code=404)

    run_id = str(uuid.uuid4())[:8]
    mp4_path = str(EXPORT_DIR / f"run_{run_id}.mp4")

    loop = asyncio.get_event_loop()
    success = await loop.run_in_executor(
        None, lambda: worker.build_mp4(mp4_path, fps=20)
    )

    if success:
        return JSONResponse({"status": "ok", "run_id": run_id, "path": mp4_path})
    return JSONResponse({"error": "Falló la generación del MP4."}, status_code=500)


@app.get("/export/video/{run_id}")
async def download_video(run_id: str):
    mp4_path = EXPORT_DIR / f"run_{run_id}.mp4"
    if not mp4_path.exists():
        return JSONResponse({"error": "Video no encontrado."}, status_code=404)
    return FileResponse(
        str(mp4_path),
        media_type="video/mp4",
        filename=f"neurocolony_{run_id}.mp4",
    )


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("simulation.api:app", host="0.0.0.0", port=8000, reload=False)
