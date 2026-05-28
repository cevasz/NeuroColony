import pygame
import numpy as np

try:
    import pygame_gui
    _HAS_PYGAME_GUI = True
except (ImportError, Exception):
    _HAS_PYGAME_GUI = False


class ColonyVisualizer:
    """Visualizador 2D con estadísticas en tiempo real.

    * Panel izquierdo: entorno (gradiente de glucosa) y agentes.
    * Panel derecho: gráfica dinámica de la métrica seleccionada.
    * Menú superior: dropdown mediante pygame_gui (si disponible) o teclas 1/2/3.
    """

    def __init__(self, width: int = 1200, height: int = 600, fps: int = 30):
        pygame.init()
        pygame.font.init()
        self.width = width
        self.height = height
        self.fps = fps
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("NeuroColony-EC: Simulacion 2D")
        self.clock = pygame.time.Clock()
        # Use default pygame font as fallback when system fonts are unavailable
        try:
            self.font = pygame.font.SysFont("Arial", 20)
            # Verify font works by doing a test render
            _ = self.font.render("test", True, (255, 255, 255))
        except Exception:
            self.font = pygame.font.Font(None, 22)

        self.metric_options = ["Poblacion", "Nutrientes", "Divisiones"]
        self.selected_metric = self.metric_options[0]

        # UI manager (pygame_gui) — opcional
        self.ui_manager = None
        self.dropdown = None
        if _HAS_PYGAME_GUI:
            self.ui_manager = pygame_gui.UIManager((self.width, self.height))
            self.dropdown = pygame_gui.elements.UIDropDownMenu(
                options_list=self.metric_options,
                starting_option=self.metric_options[0],
                relative_rect=pygame.Rect((self.width // 2 + 10, 10), (200, 30)),
                manager=self.ui_manager,
            )

        # Surface for the right-hand graph
        self.graph_surface = pygame.Surface((self.width // 2 - 20, self.height - 50))
        self.time_history: list = []
        self.metric_history: list = []

    def _draw_gradient(self, center, max_radius: int = 200) -> None:
        """Draw a smooth radial green gradient representing glucose concentration."""
        for radius in range(max_radius, 0, -20):
            intensity = int(255 * (1 - radius / max_radius))
            color = (0, intensity, 0, 150)
            circle_surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(circle_surf, color, (radius, radius), radius)
            self.screen.blit(circle_surf, (center[0] - radius, center[1] - radius))

    def _draw_agents(self, colony, scale_x: float, scale_y: float) -> None:
        """Render agents as blue circles."""
        for agent in colony.agents:
            px = int(agent.position[0] * scale_x)
            py = int(agent.position[1] * scale_y)
            if 0 <= px < self.width // 2 and 0 <= py < self.height:
                pygame.draw.circle(self.screen, (0, 0, 0), (px + 2, py + 2), 4)
                pygame.draw.circle(self.screen, (100, 200, 255), (px, py), 3)

    def _get_selected_metric(self) -> str:
        """Return currently selected metric label."""
        if _HAS_PYGAME_GUI and self.dropdown is not None:
            opt = self.dropdown.selected_option
            # pygame_gui may return a tuple (label, id) depending on version
            if isinstance(opt, tuple):
                return opt[0]
            return opt
        return self.selected_metric

    def _update_metric_history(self, step: int, dt: float, colony, env_fields) -> None:
        """Append the selected metric value to the history lists."""
        selected = self._get_selected_metric()
        self.time_history.append(step * dt)
        if selected == "Poblacion":
            self.metric_history.append(colony.get_population_stats()["N"])
        elif selected == "Nutrientes":
            if hasattr(env_fields, "nutrients"):
                self.metric_history.append(float(env_fields.nutrients))
            else:
                self.metric_history.append(0.0)
        elif selected == "Divisiones":
            divs = sum(1 for a in colony.agents if getattr(a, "just_divided", False))
            self.metric_history.append(divs)
        else:
            self.metric_history.append(0)

    def _draw_graph(self) -> None:
        """Render time-series of the selected metric on the right panel."""
        self.graph_surface.fill((20, 20, 30))
        if len(self.metric_history) > 1:
            max_val = max(50, max(self.metric_history) * 1.2)
            gw = self.graph_surface.get_width()
            gh = self.graph_surface.get_height()
            n = len(self.metric_history)
            points = []
            for i, val in enumerate(self.metric_history):
                gx = int((i / max(n - 1, 1)) * (gw - 20)) + 10
                gy = gh - 10 - int((val / max_val) * (gh - 20))
                points.append((gx, gy))
            if len(points) >= 2:
                pygame.draw.lines(self.graph_surface, (200, 80, 80), False, points, 2)
        title_surf = self.font.render(self._get_selected_metric(), True, (220, 220, 220))
        self.graph_surface.blit(title_surf, (10, 10))
        self.screen.blit(self.graph_surface, (self.width // 2 + 10, 50))

    def _draw_metric_selector(self) -> None:
        """Draw simple text-based metric selector when pygame_gui is unavailable."""
        if _HAS_PYGAME_GUI:
            return
        x = self.width // 2 + 10
        for i, opt in enumerate(self.metric_options):
            color = (255, 220, 50) if opt == self.selected_metric else (160, 160, 160)
            try:
                label = self.font.render(f"[{i+1}] {opt}", True, color)
                if label is not None:
                    self.screen.blit(label, (x + i * 140, 12))
            except Exception:
                pass

    def draw(self, colony, env_fields, step: int, dt: float) -> None:
        """Main rendering routine called each simulation step."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit(0)
            # Keyboard metric selector fallback
            if not _HAS_PYGAME_GUI and event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    self.selected_metric = self.metric_options[0]
                elif event.key == pygame.K_2:
                    self.selected_metric = self.metric_options[1]
                elif event.key == pygame.K_3:
                    self.selected_metric = self.metric_options[2]
            if _HAS_PYGAME_GUI and self.ui_manager:
                self.ui_manager.process_events(event)

        self.screen.fill((20, 20, 20))

        # LEFT PANEL – environment + agents
        left_rect = pygame.Rect(0, 0, self.width // 2, self.height)
        pygame.draw.rect(self.screen, (25, 25, 30), left_rect)
        center_x = self.width // 4
        center_y = self.height // 2
        self._draw_gradient((center_x, center_y), max_radius=180)
        scale_x = (self.width // 2) / 100.0
        scale_y = self.height / 100.0
        self._draw_agents(colony, scale_x, scale_y)

        # UI dropdown or fallback selector
        if _HAS_PYGAME_GUI and self.ui_manager:
            self.ui_manager.update(0)
            self.ui_manager.draw_ui(self.screen)
        else:
            self._draw_metric_selector()

        # RIGHT PANEL – real-time graph
        self._update_metric_history(step, dt, colony, env_fields)
        self._draw_graph()

        # HUD
        stats = colony.get_population_stats()
        hud = self.font.render(
            f"Paso: {step} | Agentes: {stats['N']}", True, (255, 255, 255)
        )
        self.screen.blit(hud, (15, 15))

        pygame.display.flip()
        self.clock.tick(self.fps)

    def close(self) -> None:
        pygame.quit()
