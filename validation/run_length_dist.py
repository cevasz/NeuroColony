import os
import json
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from env.environment import BacteriumEnv

# Configuración biológica de Berg & Brown 1972
MU_RUN_EXP = 0.86 # s

def main():
    os.makedirs("validation/results", exist_ok=True)
    
    print("Cargando modelo y entorno...")
    try:
        model = PPO.load("models/ppo_chemotaxis_final.zip")
    except Exception as e:
        print("Modelo no encontrado. Asegúrate de haber ejecutado el entrenamiento primero.")
        return

    # Usar entornos en paralelo para acelerar la extracción de trayectorias
    n_envs = 20
    env = make_vec_env(BacteriumEnv, n_envs=n_envs)
    
    n_trajectories, n_steps = 200, 500
    print(f"Simulando {n_trajectories} trayectorias de {n_steps} pasos...")
    rng = np.random.default_rng(0)
    np.random.seed(0)

    # Un run es lo que ocurre entre dos tumbles: los pasos seguidos sin tumble se suman.
    runs = []
    for _ in range(n_trajectories // n_envs):
        obs = env.reset()
        current = np.zeros(n_envs)
        for _ in range(n_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = env.step(action)
            duration = (np.clip(action[:, 0], -1, 1) + 1.0) / 2.0 * 2.9 + 0.1
            tumble = rng.random(n_envs) < (np.clip(action[:, 1], -1, 1) + 1.0) / 2.0
            runs.extend(current[tumble & (current > 0)])
            current = np.where(tumble, 0.0, current + duration)
        # El run abierto al final está censurado: no se conoce su duración y no se cuenta.

    if len(runs) < 30:
        print(f"Solo {len(runs)} runs completos: la política casi no hace tumble y no hay distribución que comparar.")
        return
    all_run_durations = np.array(runs)

    ks_stat, p_value = stats.kstest(all_run_durations, 'expon', args=(0, MU_RUN_EXP))
    success = bool(p_value > 0.05)

    results = {
        "n_runs": len(all_run_durations),
        "mean_run_duration_RL": float(all_run_durations.mean()),
        "median_run_duration_RL": float(np.median(all_run_durations)),
        "mean_run_duration_Bio": MU_RUN_EXP,
        "ks_statistic": float(ks_stat),
        "ks_p_value": float(p_value),
        "success": success
    }
    
    # Escribir reporte JSON
    with open("validation/results/run_length_report.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Resultados: media={results['mean_run_duration_RL']:.2f} s, KS={ks_stat:.3f}, p-value={p_value:.4g}, Exito={success}")
    
    print("Generando figura...")
    plt.figure(figsize=(10, 6))
    
    # Histograma de trayectorias RL
    plt.hist(all_run_durations, bins=50, density=True, alpha=0.6, color='#2c7bb6', label='Agente RL')
    
    # Prior biológico
    max_val = max(all_run_durations)
    x = np.linspace(0, max_val, 200)
    pdf_bio = stats.expon.pdf(x, scale=MU_RUN_EXP)
    plt.plot(x, pdf_bio, lw=2.5, color='#d7191c', label=rf'Berg & Brown 1972 ($\mu={MU_RUN_EXP}$s)')
    
    plt.fill_between(x, stats.expon.pdf(x, scale=MU_RUN_EXP*0.8), stats.expon.pdf(x, scale=MU_RUN_EXP*1.2), 
                     color='#fdae61', alpha=0.3, label=r'Media biológica ±20 %')
                     
    plt.title("Distribución de Run Lengths: Política RL vs Datos Experimentales", fontsize=14)
    plt.xlabel("Duración del Run (s)", fontsize=12)
    plt.ylabel("Densidad de Probabilidad", fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig("validation/results/run_length_histogram.png", dpi=150)
    print("Validación completada. Resultados en validation/results/")

if __name__ == "__main__":
    main()
