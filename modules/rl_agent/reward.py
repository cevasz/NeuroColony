import numpy as np

class RewardManager:
    """
    Centralized manager for biological reward calculation.
    Balances nutrient acquisition, energy expenditure, and environmental stressors.
    """
    def __init__(self, alpha=1.0, beta=0.1, gamma=0.5, delta=0.2):
        """
        Args:
            alpha (float): Weight for nutrient consumption.
            beta (float): Weight for energy costs (metabolism + movement).
            gamma (float): Weight for environmental stressors (e.g., oxygen).
            delta (float): Weight for survival/longevity.
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def compute_reward(self, agent_state, env_obs, metabolic_cost, consumed_nutrients):
        """
        Calculates the total reward for a single step.
        
        Args:
            agent_state (dict): Current physiological state (energy, age, etc.).
            env_obs (list): Observation from EnvironmentFields [glucose, grad_g, oxygen, grad_o].
            metabolic_cost (float): Energy spent in the current step.
            consumed_nutrients (float): Mass of nutrients absorbed.
        """
        # 1. Nutrient Reward: Positive reinforcement for feeding
        r_nutrients = self.alpha * consumed_nutrients * 20.0
        
        # 2. Metabolic Penalty: Negative reinforcement for wasting energy
        r_metabolism = -self.beta * metabolic_cost
        
        # 3. Environmental Stress: Penalty for low oxygen zones
        oxygen_level = env_obs[2]
        r_stress = 0.0
        if oxygen_level < 0.3:
            r_stress = -self.gamma * (0.3 - oxygen_level)
            
        # 4. Survival Bonus: Encourages staying alive and healthy
        energy = agent_state.get('energy', 0.0)
        r_survival = self.delta if energy > 0.2 else -self.delta
        
        total_reward = r_nutrients + r_metabolism + r_stress + r_survival
        
        return float(total_reward), {
            "r_nutrients": r_nutrients,
            "r_metabolism": r_metabolism,
            "r_stress": r_stress,
            "r_survival": r_survival
        }
