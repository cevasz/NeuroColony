"""
simulation/worker.py
--------------------
Worker que corre el bucle de simulación en un hilo dedicado.
Produce snapshots JSON (→ WebSocket) y frames RGB (→ export MP4).
"""

import threading
import time
import json
import os
import sys
import queue
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from env.grid import EnvironmentFields
from simulation.colony import Colony


# ── Mock idéntico al de runner.py para no depender de pygame ──────────────────
class MockEnvFields:
    def __init__(self, initial_nutrients: float = 5000.0):
        self.center = np.array([50.0, 50.0])
        self.nutrients_pool = initial_nutrients

    def get_observation(self, x, y):
        if self.nutrients_pool <= 0.0:
            return [0.0, 0.0, 1.0, 0.0]
        dist = np.linalg.norm(np.array([x, y]) - self.center)
        nf = min(1.0, self.nutrients_pool / 1000.0)
        glucose = max(0.0, 1.0 - (dist / 100.0)) * nf
        grad_g = 0.5 * nf if dist > 0 else 0.0
        return [glucose, grad_g, 1.0, 0.0]

    def consume(self, x, y, amount):
        if self.nutrients_pool <= 0.0:
            return 0.0
        dist = np.linalg.norm(np.array([x, y]) - self.center)
        if dist < 60.0:
            consumed = min(self.nutrients_pool, amount)
            self.nutrients_pool -= consumed
            return consumed
        return 0.0

    def step(self):
        pass

    @property
    def nutrients(self):
        return self.nutrients_pool

    @property
    def center(self):
        return self._center

    @center.setter
    def center(self, v):
        self._center = v

    def get_glucose_array(self):
        """Devuelve array 2D de concentración de glucosa (para render)."""
        arr = np.zeros((100, 100), dtype=np.float32)
        cx, cy = int(self.center[0]), int(self.center[1])
        for i in range(100):
            for j in range(100):
                dist = np.sqrt((j - cx) ** 2 + (i - cy) ** 2)
                nf = min(1.0, self.nutrients_pool / 1000.0)
                arr[i, j] = max(0.0, 1.0 - (dist / 100.0)) * nf
        return arr


# ─────────────────────────────────────────────────────────────────────────────

class SimulationConfig:
    def __init__(
        self,
        initial_agents: int = 20,
        max_steps: int = 0,          # 0 = infinito
        dynamic_env: bool = True,
        speed_factor: int = 1,       # pasos por tick de WS
        dt: float = 0.01,
        model_path: str | None = None,
    ):
        self.initial_agents = initial_agents
        self.max_steps = max_steps
        self.dynamic_env = dynamic_env
        self.speed_factor = speed_factor
        self.dt = dt
        self.model_path = model_path


class SimulationWorker:
    """
    Gestiona el ciclo de simulación en un hilo separado.

    Produce:
      - `snapshot_queue`: cola de dicts JSON listos para enviar por WS.
      - `frame_queue`:    cola de arrays RGB (np.uint8) para export MP4.
    """

    SNAPSHOT_EVERY = 1   # pasos entre snapshots WS
    FRAME_EVERY = 3      # pasos entre frames capturados para MP4
    MAX_QUEUE_SIZE = 60  # limitar memoria

    def __init__(self):
        self.snapshot_queue: queue.Queue = queue.Queue(maxsize=self.MAX_QUEUE_SIZE)
        self.frame_queue: queue.Queue = queue.Queue(maxsize=500)

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()   # iniciar no pausado

        self.config: SimulationConfig = SimulationConfig()
        self.step_count: int = 0
        self.total_divisions: int = 0
        self.running: bool = False
        self.paused: bool = False
        self.latest_snapshot: dict | None = None

        # Métricas acumuladas para export CSV
        self.metrics_log: list[dict] = []

    # ── Control API ──────────────────────────────────────────────────────────

    def start(self, config: SimulationConfig | None = None):
        if config:
            self.config = config
        self.stop()               # asegurar hilo anterior muerto
        self._stop_event.clear()
        self._pause_event.set()
        self.step_count = 0
        self.total_divisions = 0
        self.metrics_log.clear()
        self.latest_snapshot = None
        # Vaciar colas
        self._drain(self.snapshot_queue)
        self._drain(self.frame_queue)
        self.running = True
        self.paused = False
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def pause(self):
        self._pause_event.clear()
        self.paused = True

    def resume(self):
        self._pause_event.set()
        self.paused = False

    def stop(self):
        self._stop_event.set()
        self._pause_event.set()   # desbloquear si estaba pausado
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)
        self.running = False
        self.paused = False

    def toggle_pause(self):
        if self.paused:
            self.resume()
        else:
            self.pause()

    @staticmethod
    def _drain(q: queue.Queue):
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break

    # ── Bucle principal ───────────────────────────────────────────────────────

    def _run_loop(self):
        cfg = self.config

        # Construir entorno
        if cfg.dynamic_env:
            env_fields = EnvironmentFields(size=(100, 100), dx=1.0, dt=cfg.dt)
        else:
            env_fields = MockEnvFields()

        # Cargar política RL opcional
        rl_policy = None
        if cfg.model_path:
            from stable_baselines3 import PPO
            rl_policy = PPO.load(cfg.model_path)

        colony = Colony(
            initial_agents=cfg.initial_agents,
            env_fields=env_fields,
            rl_policy=rl_policy,
        )

        step = 0

        while not self._stop_event.is_set():
            self._pause_event.wait()   # bloquear si pausado
            if self._stop_event.is_set():
                break

            # Avanzar N pasos según speed_factor
            for _ in range(max(1, cfg.speed_factor)):
                env_fields.step()
                colony.step(cfg.dt)
                step += 1

                if cfg.max_steps > 0 and step >= cfg.max_steps:
                    self._stop_event.set()
                    break

                if colony.get_population_stats()["N"] == 0:
                    self._stop_event.set()
                    break

            self.step_count = step
            self.total_divisions = colony.total_divisions

            # Producir snapshot
            snapshot = self._build_snapshot(colony, env_fields, step)
            self.metrics_log.append({
                "step": step,
                "N": snapshot["N"],
                "nutrients": snapshot["nutrients"],
                "divisions": snapshot["divisions"],
                "avg_energy": snapshot["avg_energy"],
            })

            self.latest_snapshot = snapshot

            # Ceder el paso a otros hilos (evita saturación de CPU / GIL)
            time.sleep(0.002)

            # Capturar frame RGB para MP4
            if step % self.FRAME_EVERY == 0:
                frame = self._render_frame(colony, env_fields, step)
                try:
                    self.frame_queue.put_nowait(frame)
                except queue.Full:
                    pass  # descartar frame si cola llena

        self.running = False

    # ── Builders ──────────────────────────────────────────────────────────────

    def _build_snapshot(self, colony, env_fields, step: int) -> dict:
        stats = colony.get_population_stats()
        N = stats["N"]

        agents_data = []
        energies = []
        for a in colony.agents:
            energies.append(float(a.energy))
            # Obtener datos de la bacteria
            act = getattr(a, "last_action", 0)
            chey = float(a.internal_state[0]) if a.internal_state is not None else 0.0
            ppg = float(a.internal_state[1]) if a.internal_state is not None else 0.0
            agents_data.append({
                "id": int(a.id),
                "x": float(a.position[0]),
                "y": float(a.position[1]),
                "e": round(float(a.energy), 3),
                "l": round(float(a.length), 2),
                "o": round(float(a.orientation), 3),
                "a": int(act),
                "chey": round(chey, 3),
                "ppg": round(ppg, 3),
                "age": int(a.age),
            })

        # Concentración de glucosa submuestreada a 50×50
        try:
            if hasattr(env_fields, "glucose_grid"):
                raw = env_fields.glucose_grid.grid  # (100,100)
                glucose_map = raw[::2, ::2].tolist()
            else:
                glucose_map = env_fields.get_glucose_array()[::2, ::2].tolist()
        except Exception:
            glucose_map = []

        # Concentración de oxígeno submuestreada a 50×50
        try:
            if hasattr(env_fields, "oxygen_grid"):
                raw_ox = env_fields.oxygen_grid.grid  # (100,100)
                oxygen_map = raw_ox[::2, ::2].tolist()
            else:
                oxygen_map = []
        except Exception:
            oxygen_map = []

        return {
            "step": step,
            "N": N,
            "nutrients": round(float(env_fields.nutrients), 2),
            "divisions": colony.total_divisions,
            "avg_energy": round(float(np.mean(energies)) if energies else 0.0, 3),
            "spatial_center": list(stats.get("spatial_center", (50, 50))),
            "agents": agents_data,
            "glucose_map": glucose_map,
            "oxygen_map": oxygen_map,
        }

    def _render_frame(self, colony, env_fields, step: int) -> np.ndarray:
        """Genera array RGB 800×600 para export de video."""
        W, H = 800, 600
        frame = np.zeros((H, W, 3), dtype=np.uint8)

        # Fondo: heatmap glucosa (canal verde)
        try:
            if hasattr(env_fields, "glucose_grid"):
                g = env_fields.glucose_grid.grid
            else:
                g = env_fields.get_glucose_array()
            import cv2  # noqa: F401 — may not be available; fallback below
            g_resized = np.clip(g * 255, 0, 255).astype(np.uint8)
            # Stretch to frame size using numpy repeat
            g_h = np.repeat(np.repeat(g_resized, H // g_resized.shape[0] + 1, axis=0)[:H],
                            W // g_resized.shape[1] + 1, axis=1)[:H, :W]
            frame[:, :, 1] = (g_h * 0.35).astype(np.uint8)  # canal verde tenue
        except Exception:
            pass

        # Dibujar bacterias como círculos (3px) coloreados por energía
        sx = W / 100.0
        sy = H / 100.0
        for a in colony.agents:
            px = int(a.position[0] * sx)
            py = int(a.position[1] * sy)
            if 0 <= px < W and 0 <= py < H:
                e = float(a.energy)
                r = int((1.0 - e) * 220)
                b = int(e * 220)
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        if dx*dx + dy*dy <= 9:
                            fy, fx = py+dy, px+dx
                            if 0 <= fy < H and 0 <= fx < W:
                                frame[fy, fx] = [r, 30, b]

        return frame

    # ── Export helpers ────────────────────────────────────────────────────────

    def build_csv(self) -> str:
        """Retorna el contenido CSV de las métricas registradas."""
        lines = ["step,N,nutrients,divisions,avg_energy"]
        for m in self.metrics_log:
            lines.append(
                f"{m['step']},{m['N']},{m['nutrients']},{m['divisions']},{m['avg_energy']}"
            )
        return "\n".join(lines)

    def build_mp4(self, path: str, fps: int = 20) -> bool:
        """Consume frame_queue y exporta a MP4. Retorna True si tuvo éxito."""
        frames = []
        while not self.frame_queue.empty():
            try:
                frames.append(self.frame_queue.get_nowait())
            except queue.Empty:
                break

        if not frames:
            return False

        try:
            import imageio
            writer = imageio.get_writer(path, fps=fps, codec="libx264",
                                        quality=7, macro_block_size=1)
            for f in frames:
                writer.append_data(f)
            writer.close()
            return True
        except Exception as e:
            print(f"[MP4 Export Error] {e}")
            return False
