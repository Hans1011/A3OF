"""Hardware-independent convergence monitor for one optimization run."""
import math

KEYS = ("SW", "SCW", "SCO", "OT", "SO", "Ion")


class ConvergenceMonitor:
    def __init__(self, hamming_threshold, reward_threshold, consecutive=3):
        for name, val in (("HAMMING_THRESHOLD", hamming_threshold),
                          ("REWARD_DISTANCE_THRESHOLD", reward_threshold)):
            if val is None or isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0:
                raise ValueError(f"Set a positive finite {name} in stopping_config.py")
        if not isinstance(consecutive, int) or isinstance(consecutive, bool) or consecutive <= 0:
            raise ValueError("consecutive must be a positive integer")
        self.hamming_threshold = float(hamming_threshold)
        self.reward_threshold = float(reward_threshold)
        self.required = consecutive
        self.previous = None
        self.streak = 0
        self.best = None

    def update(self, params, reward, row_index):
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError("Reward must be finite")
        recipe = {k: params[k] for k in KEYS}
        if self.best is None or reward > self.best["reward"]:
            self.best = {"recipe": recipe.copy(), "reward": reward, "row_index": int(row_index)}
        hd = rd = None
        qualifies = False
        if self.previous is not None:
            prev_recipe, prev_reward = self.previous
            hd = sum(recipe[k] != prev_recipe[k] for k in KEYS)
            rd = abs(reward - prev_reward)
            qualifies = hd < self.hamming_threshold and rd < self.reward_threshold
            self.streak = self.streak + 1 if qualifies else 0
        self.previous = (recipe.copy(), reward)
        return {"row_index": int(row_index), "hamming_distance": hd,
                "reward_distance": rd, "qualifies": bool(qualifies),
                "consecutive": self.streak, "stop": self.streak >= self.required,
                "best_new_trial": self.best.copy()}
