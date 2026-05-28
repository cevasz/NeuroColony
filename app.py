import random
from dataclasses import dataclass

import gradio as gr
import numpy as np
import torch

from env.grid import EnvironmentFields
from simulation.colony import Colony


CANVAS_SIZE = 700
WORLD_SIZE = 100.0


@dataclass
class RunMetrics:
    step: int
    population: int
    nutrients: float
    divisions: int
    avg_energy: float


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _draw_disk(img: np.ndarray, cx: int, cy: int, radius: int, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return

    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    img[y0:y1, x0:x1][mask] = color


def _draw_line(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, steps + 1).astype(int)
    ys = np.linspace(y0, y1, steps + 1).astype(int)
    for x, y in zip(xs, ys):
        _draw_disk(img, int(x), int(y), thickness, color)


def render_colony(env_fields: EnvironmentFields, colony: Colony) -> np.ndarray:
    glucose = env_fields.glucose_grid.grid
    glucose_norm = glucose / max(float(glucose.max()), 1e-6)
    field = np.repeat(np.repeat(glucose_norm, 7, axis=0), 7, axis=1)
    field = field[:CANVAS_SIZE, :CANVAS_SIZE]

    img = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
    img[:, :, 0] = (22 + field * 215).astype(np.uint8)
    img[:, :, 1] = (28 + field * 150).astype(np.uint8)
    img[:, :, 2] = (38 + field * 30).astype(np.uint8)

    for pos in range(0, CANVAS_SIZE, 35):
        img[pos : pos + 1, :, :] = np.maximum(img[pos : pos + 1, :, :], 48)
        img[:, pos : pos + 1, :] = np.maximum(img[:, pos : pos + 1, :], 48)

    scale = CANVAS_SIZE / WORLD_SIZE
    for agent in colony.agents:
        x = int(np.clip(agent.position[0] * scale, 0, CANVAS_SIZE - 1))
        y = int(np.clip(agent.position[1] * scale, 0, CANVAS_SIZE - 1))
        energy = float(getattr(agent, "energy", 1.0))
        if energy > 0.7:
            color = (72, 220, 190)
        elif energy > 0.35:
            color = (246, 200, 95)
        else:
            color = (246, 115, 125)

        orientation = float(getattr(agent, "orientation", 0.0))
        length = max(7, int(getattr(agent, "length", 1.0) * 9))
        dx = int(np.cos(orientation) * length)
        dy = int(np.sin(orientation) * length)

        _draw_disk(img, x, y, 11, (25, 55, 63))
        _draw_line(img, x - dx, y - dy, x + dx, y + dy, color, thickness=4)
        _draw_line(img, x - dx // 2, y - dy // 2, x + dx // 2, y + dy // 2, (242, 250, 255), thickness=1)

    return img


def build_metrics(step: int, colony: Colony, env_fields: EnvironmentFields) -> RunMetrics:
    population = len(colony.agents)
    if population:
        avg_energy = float(np.mean([agent.energy for agent in colony.agents]))
    else:
        avg_energy = 0.0
    return RunMetrics(
        step=step,
        population=population,
        nutrients=float(env_fields.nutrients),
        divisions=int(colony.total_divisions),
        avg_energy=avg_energy,
    )


def metrics_markdown(metrics: RunMetrics) -> str:
    return (
        f"**Paso:** {metrics.step}  \n"
        f"**Poblacion:** {metrics.population} bacterias  \n"
        f"**Nutrientes:** {metrics.nutrients:,.2f}  \n"
        f"**Divisiones:** {metrics.divisions}  \n"
        f"**Energia media:** {metrics.avg_energy:.3f}"
    )


def run_simulation(
    initial_agents: int,
    steps: int,
    speed: int,
    dt: float,
    seed: int,
):
    _set_seed(int(seed))
    env_fields = EnvironmentFields(size=(100, 100), dx=1.0, dt=float(dt))
    colony = Colony(initial_agents=int(initial_agents), env_fields=env_fields, rl_policy=None)

    render_every = max(1, int(speed))
    first_metrics = build_metrics(0, colony, env_fields)
    yield render_colony(env_fields, colony), metrics_markdown(first_metrics)

    for step in range(1, int(steps) + 1):
        env_fields.step()
        colony.step(float(dt))

        if step % render_every == 0 or step == int(steps) or not colony.agents:
            metrics = build_metrics(step, colony, env_fields)
            yield render_colony(env_fields, colony), metrics_markdown(metrics)

        if not colony.agents:
            break


with gr.Blocks(title="NeroColony") as demo:
    gr.Markdown(
        """
        # NeroColony
        Simulacion multiagente de colonias de *E. coli* con campo de glucosa,
        quimiotaxis, energia celular y division poblacional.
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            output_image = gr.Image(label="Campo de simulacion", height=720)
        with gr.Column(scale=1):
            initial_agents = gr.Slider(5, 80, value=25, step=1, label="Bacterias iniciales")
            steps = gr.Slider(100, 5000, value=1200, step=100, label="Pasos de simulacion")
            speed = gr.Slider(1, 50, value=10, step=1, label="Render cada N pasos")
            dt = gr.Slider(0.002, 0.02, value=0.01, step=0.001, label="dt")
            seed = gr.Number(value=27, precision=0, label="Semilla")
            run_button = gr.Button("Ejecutar simulacion", variant="primary")
            metrics = gr.Markdown()

    run_button.click(
        fn=run_simulation,
        inputs=[initial_agents, steps, speed, dt, seed],
        outputs=[output_image, metrics],
    )


if __name__ == "__main__":
    import os

    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    host = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    demo.queue().launch(server_name=host, server_port=port)
