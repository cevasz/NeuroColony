---
title: NeroColony
emoji: 🦠
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

<div align="center">

# NeuroColony-EC

  
**Simulación Multiagente de Colonias de *Escherichia coli***<br>
*Combinando Aprendizaje por Refuerzo, Neural ODEs y LSTM*

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-8A2BE2)](https://stable-baselines3.readthedocs.io/)

</div>

---

## 🔬 Descripción del Proyecto

**NeuroColony-EC** es un framework de simulación biofísica avanzada que modela el comportamiento colectivo y la quimiotaxis de bacterias *E. coli*. El sistema integra tres pilares fundamentales de la Inteligencia Artificial moderna para replicar mecanismos biológicos:

1.  **Aprendizaje por Refuerzo (PPO):** Controla la toma de decisiones cinemáticas (*Run vs Tumble*) basado en gradientes químicos.
2.  **Neural ODEs (PI-NODE):** Modela la dinámica de señalización intracelular (proteína CheY-P) mediante ecuaciones diferenciales aprendidas.
3.  **LSTM de División:** Evalúa el historial metabólico y de estrés para determinar el momento óptimo de fisión celular.

---

## 🚀 Hugging Face Space

Este repositorio está preparado como un **Gradio Space**. En Hugging Face se ejecuta `app.py`, donde se puede observar la simulación de la colonia y sus métricas principales.

La versión FastAPI/WebSocket fue retirada; el Space usa una interfaz Gradio más simple para desplegar la simulación.

---

## 🚀 Ejecución local

La versión web del simulador fue retirada. El proyecto se ejecuta como simulación Python local con salida por consola y visualización opcional en Pygame.

### Requisitos
El archivo `requirements.txt` incluye todas las dependencias necesarias:
- `torch`, `torchdiffeq`
- `stable-baselines3`
- `numpy`, `scipy`, `pygame`, `gradio`

### Simulación
```bash
python -m simulation.runner --agents 50 --steps 100000 --render True
```

---

## 🛠 Estructura del Código

- `agents/`: Definición de la entidad `Bacterium`.
- `env/`: Motores de difusión física (FDM) para glucosa y oxígeno.
- `modules/`: Implementaciones de RL, Neural ODE y LSTM.
- `simulation/`: Núcleo de la simulación y visualizador Pygame.
- `validation/`: Scripts para análisis de resultados y métricas biológicas.

---

## 📜 Licencia

Este proyecto se distribuye bajo la licencia MIT. Ver el archivo `LICENSE` para más detalles.
