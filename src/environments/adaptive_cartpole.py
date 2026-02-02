import gymnasium as gym
import numpy as np

class AdaptiveCartPoleEnv(gym.Wrapper):
    """
    A wrapper for the CartPole environment that allows for dynamic modification
    of physics parameters such as gravity, mass, and pole length.
    """
    def __init__(self, env_id="CartPole-v1", **kwargs):
        env = gym.make(env_id, **kwargs)
        super().__init__(env)
        self.default_params = self.get_current_params()
    
    def get_current_params(self):
        """Returns a dictionary of the current physics parameters."""
        base_env = self.env.unwrapped
        return {
            "gravity": getattr(base_env, "gravity", 9.8),
            "masscart": getattr(base_env, "masscart", 1.0),
            "masspole": getattr(base_env, "masspole", 0.1),
            "length": getattr(base_env, "length", 0.5), # This is actually half the length
            "force_mag": getattr(base_env, "force_mag", 10.0),
            "tau": getattr(base_env, "tau", 0.02)
        }

    def change_parameters(self, **kwargs):
        """
        Updates the physics parameters of the environment.
        Expected keys: gravity, masscart, masspole, length, force_mag, tau.
        """
        base_env = self.env.unwrapped
        for key, value in kwargs.items():
            if hasattr(base_env, key):
                setattr(base_env, key, value)
            else:
                print(f"Warning: Parameter {key} not found in environment.")
        
        # Recompute derived quantities
        # Total mass is needed for dynamics
        if hasattr(base_env, "masscart") and hasattr(base_env, "masspole"):
            base_env.total_mass = base_env.masspole + base_env.masscart
        
        # Polemass_length is used in the physics equations
        if hasattr(base_env, "masspole") and hasattr(base_env, "length"):
            base_env.polemass_length = base_env.masspole * base_env.length

    def reset_to_default(self):
        """Resets all physics parameters to their original values."""
        self.change_parameters(**self.default_params)
    
    def step(self, action):
        return self.env.step(action)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)
