import subprocess
import time
import sys

# Duración total de 1 hora en segundos
TOTAL_DURATION = 3600
start_time = time.time()

print(f"[START] Iniciando bucle de simulación de 1 hora...")
print(f"Hora de inicio: {time.strftime('%Y-%m-%d %H:%M:%S')}")

run_count = 1
while True:
    elapsed = time.time() - start_time
    if elapsed >= TOTAL_DURATION:
        break
        
    remaining = TOTAL_DURATION - elapsed
    print(f"\n[Ejecución #{run_count}] Tiempo restante: {remaining:.1f} segundos.")
    
    # Calcular pasos estimados para cubrir el tiempo restante (~13.5 ms por paso)
    steps_needed = int(remaining / 0.0135)
    if steps_needed < 100:
        break
        
    print(f"Lanzando simulación con {steps_needed} pasos y 50 agentes...")
    
    try:
        # Ejecutar el runner de la simulación
        result = subprocess.run([
            "./venv/bin/python", "-m", "simulation.runner",
            "--agents", "50",
            "--steps", str(steps_needed),
            "--render", "True"
        ])
        
        # Si la simulación salió por extinción (código de salida 10)
        if result.returncode == 10:
            print("[INFO] Colonia extinguida. Reiniciando simulación automáticamente para continuar...")
        # Si el usuario cerró la ventana manualmente o el proceso terminó con éxito
        elif result.returncode == 0:
            print("[INFO] Ventana cerrada por el usuario o simulación completada. Deteniendo bucle.")
            break
        else:
            print(f"[WARN] La simulación terminó con código {result.returncode}. Saliendo...")
            break
            
    except KeyboardInterrupt:
        print("\n[INFO] Interrupción detectada. Saliendo...")
        break
    except Exception as e:
        print(f"[ERROR] Ocurrió un error al ejecutar la simulación: {e}")
        break
        
    run_count += 1
    # Pausa corta antes del reinicio automático
    time.sleep(2)

print(f"\n[FIN] Bucle de 1 hora finalizado a las {time.strftime('%Y-%m-%d %H:%M:%S')}.")
