<div align="center">
  
#  NeuroColony-EC
  
**Simulación Multiagente de Colonias de *Escherichia coli***<br>
*Combinando Aprendizaje por Refuerzo, Neural ODEs y LSTM*

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-8A2BE2)](https://stable-baselines3.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

---

##  Descripción del Proyecto

**NeuroColony-EC** es un simulador multiagente avanzado diseñado para estudiar el comportamiento de quimiotaxis y crecimiento poblacional de la bacteria *Escherichia coli*. 

A diferencia de los simuladores tradicionales basados puramente en reglas biofísicas, este proyecto integra técnicas de **Inteligencia Artificial** de vanguardia para modelar diferentes escalas del comportamiento celular:

1. **Aprendizaje por Refuerzo (RL)**: Navegación y quimiotaxis (*Run-and-Tumble*).
2. **Neural ODEs**: Dinámica molecular y señalización interna (CheA/CheY).
3. **Redes LSTM**: Predicción del ciclo de división celular y crecimiento.

---

##  Arquitectura Modular

El proyecto está dividido en tres módulos principales de Machine Learning, gobernados por un entorno de simulación espacial 2D:

###  Módulo 1: Quimiotaxis RL (`modules/rl_agent`)
- El agente aprende a navegar gradientes de nutrientes (glucosa) evadiendo zonas de bajo oxígeno.
- Entrenado utilizando **PPO** (Proximal Policy Optimization).
- El espacio de acción define la duración del *run* y la probabilidad de *tumble*.

###  Módulo 2: Señalización Interna (`modules/neural_ode`)
- Simula la red de fosforilación de CheY utilizando ecuaciones diferenciales ordinarias neuronales (**Neural ODEs**).
- Implementa una arquitectura *Physics-Informed* (PI-NODE) para respetar la conservación de masa.
- Calibrado mediante un modelo cinético biofísico de señalización (Spiro et al., 1997) adaptado y parametrizado con los rangos dinámicos y escalas temporales inspirados por el set de datos de transcriptómica real NCBI GEO GSE4513, garantizando total transparencia metodológica y rigor científico.

###  Módulo 3: División Celular (`modules/lstm_division`)
- Un modelo de series temporales **LSTM** predice el momento exacto de la bipartición basándose en la historia metabólica y el tamaño celular.
- Valida la hipótesis del *Adder Model* (Taheri-Araghi et al., 2015).

---

##  Estructura del Repositorio

```text
neurocolony-ec/
├── agents/              # Entidad Bacterium (acopla RL + ODE + LSTM)
├── configs/             # Hiperparámetros biológicos (default.yaml)
├── env/                 # Difusión FDM de EDPs, grilla y Gym wrapper
├── models/              # Política PPO entrenada (ppo_chemotaxis_final.zip)
├── modules/             # Implementaciones de ML
│   ├── lstm_division/   # Predicción de división
│   ├── neural_ode/      # Dinámica CheA/CheY
│   └── rl_agent/        # Políticas de Quimiotaxis
├── portfolio_deployment/# Visor web autocontenido (index.html) y sus generadores
├── simulation/          # Bucle principal y renderizado Pygame
├── tests/               # Pruebas unitarias y de integración
└── validation/          # Scripts de validación estadística vs Biología
```

---

##  Instalación y Configuración

Se recomienda el uso de `conda` o un entorno virtual (`venv`/`uv`) para manejar las dependencias.

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/cevasz/Proyecto_Microorganismos.git
   cd Proyecto_Microorganismos
   ```

2. **Crear entorno virtual e instalar dependencias:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Verificar instalación:**
   ```bash
   python -c "import torch, torchdiffeq, stable_baselines3; print(' Entorno configurado correctamente')"
   ```

---

##  Uso

Todos los parámetros físicos y biológicos están centralizados en `configs/default.yaml`.

```bash
# Colonia con la política PPO entrenada y visualización Pygame
python -m simulation.runner --agents 50 --steps 100000 --render true \
    --model models/ppo_chemotaxis_final.zip

# Sin ventana, solo métricas (se guardan en runs/<id>/metrics.jsonl)
python -m simulation.runner --agents 10 --steps 50000

# Entrenar el modelo de división celular
python -m modules.lstm_division.trainer

# Repetir la validación estadística
python -m validation.run_length_dist

# Pruebas
python -m pytest tests/
```

| Opción | Por defecto | |
|---|---|---|
| `--agents` | 10 | Bacterias iniciales |
| `--steps` | 50000 | Pasos de simulación |
| `--render` | false | Ventana Pygame |
| `--model` | — | Política PPO preentrenada (`.zip`) |
| `--dynamic-env` | true | Difusión de nutrientes con EDPs reales (FDM) |
| `--save-video` | false | Exporta la simulación a MP4 |

### Visor web

`portfolio_deployment/index.html` es un visor autocontenido: se abre directamente en
el navegador, sin servidor. Tiene dos vistas:

- **Colonia:** el plato de 100×100 µm con el campo de glucosa y dos escenarios que se
  pueden alternar, *quimiotaxis PPO* (la colonia sube el gradiente y prolifera) y
  *colapso aleatorio* (sin quimiotaxis la población se extingue).
- **Célula:** un corte esquemático animado con la telemetría interna CheA/CheY.

Instrucciones para publicarlo en Hugging Face Spaces: [`portfolio_deployment/DEPLOY.md`](portfolio_deployment/DEPLOY.md).

---

##  Validación frente a datos experimentales

`validation/run_length_dist.py` compara la duración de los *runs* del agente con la
distribución exponencial medida por Berg & Brown (1972, μ = 0,86 s).

<div align="center">
<img src="validation/results/run_length_histogram.png" alt="Distribución de run lengths: agente RL frente a Berg & Brown" width="640">
</div>

**Resultado actual: el agente no reproduce la distribución biológica.** Sobre 24.836 *runs*
completos (200 trayectorias), la mediana es de 1,44 s y la media de 2,68 s, frente a los
0,86 s medidos; KS = 0,79, p ≈ 0. La política elige casi siempre la misma duración, así que
sus *runs* son múltiplos de 1,44 s en lugar de seguir una exponencial. El siguiente paso es
añadir a la recompensa un término de verosimilitud frente a esa distribución.

## Alcance y limitaciones

- La política se entrenó en un entorno simplificado, donde cada *run* avanza ya en la
  dirección del gradiente. En la colonia recibe el gradiente real de glucosa, pero no la
  orientación de la bacteria: ahí solo regula cuándo girar.
- Los pesos de la LSTM y de la Neural ODE no están en el repositorio. Sin entrenarlos, la
  colonia los usa con valores aleatorios (y lo avisa al arrancar).
- La Neural ODE y la LSTM se entrenan con datos sintéticos calibrados con la bibliografía,
  no con mediciones directas.

---

##  Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Siéntete libre de usarlo, modificarlo y distribuirlo.

---
<div align="center">
  <i>Desarrollado para el avance de la Biología Computacional • 2026</i>
</div>
