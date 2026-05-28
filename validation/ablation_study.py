import torch
import numpy as np
import matplotlib.pyplot as plt
from modules.neural_ode.pi_node import PINode

def run_ablation():
    print("Iniciando Estudio de Ablación: PI-NODE vs Plain Neural ODE...")
    
    # Configuraciones
    state_dim = 4
    hidden_dim = 64
    t_span = torch.tensor([0.0, 1.0])
    z0 = torch.rand(10, state_dim) # 10 muestras aleatorias
    
    # 1. PI-NODE (con restricciones)
    pi_node = PINode(state_dim, hidden_dim, lambda_mass=0.1, lambda_mm=0.1)
    
    # 2. Plain Neural ODE (restricciones desactivadas)
    plain_node = PINode(state_dim, hidden_dim, lambda_mass=0.0, lambda_mm=0.0)
    
    # Simular una "verdadera" trayectoria ficticia (ground truth)
    z_true = z0 + torch.randn_like(z0) * 0.1
    
    # Calcular pérdidas
    with torch.no_grad():
        # Forward PI-NODE
        z_pi = pi_node(z0, t_span)[-1]
        loss_pi, mse_pi, phys_pi = pi_node.compute_loss(z_pi, z_true)
        
        # Forward Plain
        z_plain = plain_node(z0, t_span)[-1]
        loss_plain, mse_plain, phys_plain = plain_node.compute_loss(z_plain, z_true)
        
    print(f"PI-NODE -> Physics Loss: {phys_pi:.6f}")
    print(f"Plain   -> Physics Loss: {phys_plain:.6f}")
    
    # Generar Figura
    labels = ['Plain Neural ODE', 'PI-NODE (Ours)']
    phys_losses = [phys_plain.item(), phys_pi.item()]
    
    plt.figure(figsize=(8, 5))
    plt.bar(labels, phys_losses, color=['#e41a1c', '#377eb8'], alpha=0.8)
    plt.yscale('log')
    plt.ylabel('Pérdida de Consistencia Física (Log Scale)')
    plt.title('Ablation Study: Impacto de las Restricciones de Física')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    os.makedirs("validation/results", exist_ok=True)
    plt.savefig("validation/results/ablation_physics_loss.png", dpi=300)
    print("[OK] Figura de ablación guardada en validation/results/ablation_physics_loss.png")

if __name__ == "__main__":
    import os
    run_ablation()
