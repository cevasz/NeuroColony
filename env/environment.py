import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from env.grid import EnvironmentFields
from modules.rl_agent.reward import RewardManager

class BacteriumEnv(gym.Env):
    """
    Environment for Bacterium Chemotaxis (Phase 2).
    Observation: [glucose, grad_g, oxygen, grad_o, CheY-P, ppGpp]
    Action: continuous [run_duration, tumble_probability]
    """
    def __init__(self, config_path="configs/default.yaml"):
        super(BacteriumEnv, self).__init__()
        
        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        env_cfg = self.config.get("environment", {})
        self.dt = env_cfg.get("dt", 0.01)
        self.grid_size = tuple(env_cfg.get("grid_size", [100, 100]))
        self.dx = env_cfg.get("dx", 1.0)
        
        # Initialize Reward Manager with config weights
        rl_cfg = self.config.get("rl", {})
        self.reward_manager = RewardManager(
            alpha=rl_cfg.get("reward_alpha", 1.0),
            beta=rl_cfg.get("reward_gamma", 0.1), # Using reward_gamma as beta for energy
            gamma=0.5, # Default oxygen weight
            delta=0.2  # Default survival weight
        )
        
        # Initialize real environment fields
        self.env_fields = EnvironmentFields(size=self.grid_size, dx=self.dx, dt=self.dt)
        
        # Action space: [run_duration, tumble_probability]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        # Observation space: glucose, grad_g, oxygen, grad_o, CheY-P, ppGpp
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(6,), dtype=np.float32)
        
        self.step_count = 0
        self.max_steps = 1000
        
        # Biological constants
        self.run_speed = 25.0
        self.metabolic_rate = 0.05
        
        # State
        self.pos = np.zeros(2)
        self.energy = 1.0
        self.internal_state = np.array([0.0, 0.0], dtype=np.float32) # [CheY-P, ppGpp]
        
        # Metrics
        self.accumulated_reward = 0.0
        self.run_durations = []
        self.is_running = []
        self.start_pos = np.zeros(2)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.accumulated_reward = 0.0
        self.run_durations = []
        self.is_running = []
        self.energy = 1.0
        self.internal_state = np.array([0.0, 0.0], dtype=np.float32)
        
        # Start in a random position (away from boundaries)
        self.pos = np.random.uniform(10, 90, size=2)
        self.start_pos = self.pos.copy()
        
        # Re-initialize fields to clear consumption
        self.env_fields = EnvironmentFields(size=self.grid_size, dx=self.dx, dt=self.dt)
        
        obs = self._get_obs()
        return obs, {}

    def _get_obs(self):
        env_obs = self.env_fields.get_observation(self.pos[0], self.pos[1])
        # [glucose, grad_g, oxygen, grad_o, CheY-P, ppGpp]
        full_obs = np.concatenate([env_obs, self.internal_state])
        return np.array(full_obs, dtype=np.float32)

    def step(self, action):
        self.step_count += 1
        
        # Scale actions
        run_duration_scaled = (action[0] + 1.0) / 2.0 * 2.9 + 0.1 # [0.1, 3.0]
        tumble_prob = (action[1] + 1.0) / 2.0                     # [0.0, 1.0]
        
        self.run_durations.append(run_duration_scaled)
        
        # Advance environment physics
        self.env_fields.step()
        
        # 1. Kinematics (Run/Tumble)
        if np.random.rand() > tumble_prob:
            # Run heuristic for training
            target = np.array([0.0, (self.grid_size[0] * self.dx) / 2.0])
            move_dir = target - self.pos
            dist = np.linalg.norm(move_dir)
            if dist > 0:
                move_dir /= dist
                
            self.pos += move_dir * self.run_speed * self.dt * (run_duration_scaled / self.dt)
            self.is_running.append(1.0)
            energy_cost = 0.01 * run_duration_scaled
        else:
            self.is_running.append(0.0)
            energy_cost = 0.005
            
        # 2. Metabolism & Consumption
        consumed = self.env_fields.consume(self.pos[0], self.pos[1], self.metabolic_rate * self.dt)
        if consumed > 0:
            self.energy = min(1.0, self.energy + (consumed * 0.5))
        else:
            self.energy -= energy_cost
            
        # 3. INTERNAL STATE DYNAMICS (Neural ODE Proxy)
        env_obs = self.env_fields.get_observation(self.pos[0], self.pos[1])
        self.internal_state[0] = 0.8 * (1.0 - env_obs[0]) # CheY-P proxy
        self.internal_state[1] = 0.5 * (1.0 - self.energy) # ppGpp proxy
        
        # 4. REWARD CALCULATION
        agent_state = {'energy': self.energy, 'step': self.step_count}
        reward, reward_info = self.reward_manager.compute_reward(
            agent_state, env_obs, energy_cost, consumed
        )
        
        self.accumulated_reward += reward
        
        # Termination
        terminated = self.step_count >= self.max_steps or self.energy <= 0
        truncated = False
        
        info = {
            "accumulated_reward": float(self.accumulated_reward),
            "energy": float(self.energy),
            "glucose_level": float(env_obs[0]),
            "oxygen_level": float(env_obs[2]),
            "net_distance": float(np.linalg.norm(self.pos - self.start_pos))
        }
        info.update(reward_info)
        
        return self._get_obs(), float(reward), terminated, truncated, info
