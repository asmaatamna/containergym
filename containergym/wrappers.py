import gymnasium as gym


# Minimal wrapper to use along EvalCallback that resets eval envs using seeds from a sequence passed as a list
class ReseedOnReset(gym.Wrapper):
    def __init__(self, env, seeds):
        super().__init__(env)
        self._seeds = list(seeds)
        self._i = 0

    # Gymnasium reset signature
    def reset(self, seed=None, options=None):
        # Only inject seed if caller didn't supply one
        if seed is None and self._seeds:
            seed = self._seeds[self._i % len(self._seeds)]
            self._i += 1
        return self.env.reset(seed=seed, options=options)
