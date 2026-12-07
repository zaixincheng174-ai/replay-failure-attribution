"""Frozen bounded agent environments. Each prompt is a function of observable history."""

from dataclasses import dataclass
import numpy as np
from solver import AgentTreeInstance, history_levels


@dataclass
class Scenario:
    seed: int
    menus: tuple
    shocks: tuple
    prompts: dict
    masks: dict
    y: np.ndarray
    metadata: dict

    def tree(self, kernels):
        return AgentTreeInstance(self.menus, self.shocks, kernels, self.masks, self.y)


def scenario(seed, menus, shocks, edits, observation, evaluate, metadata):
    histories = history_levels(menus, tuple(map(len, shocks)))
    prompts = {}
    masks = {}
    for w, instructions in edits.items():
        prompts[w] = []
        masks[w] = []
        for t, hs in enumerate(histories[:-1]):
            guide = instructions.get(t, edits["orig"][t])
            level = [f"{observation(t, h)}\n{guide}\nReturn the single action letter." for h in hs]
            mask = np.full(len(hs), w != "orig" and t not in instructions, dtype=bool)
            if mask.any():
                assert level == prompts["orig"][t]
            prompts[w].append(level)
            masks[w].append(mask)
    y = np.array([evaluate(h) for h in histories[-1]], int)
    return Scenario(seed, menus, shocks, prompts, masks, y, metadata)
