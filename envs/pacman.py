import gymnasium as gym
import ale_py

from gymnasium.wrappers import ResizeObservation
from gymnasium.wrappers import FrameStackObservation
from gymnasium.wrappers import GrayscaleObservation


def make_env(env_id="ALE/MsPacman-v5"):
    gym.register_envs(ale_py)

    env = gym.make(env_id, render_mode="rgb_array")

    # 1. Resize: (210, 160, 3) -> (84, 84, 3)
    env = ResizeObservation(env, (84, 84))

    # 2. Grayscale: (84, 84, 3) -> (84, 84, 1)
    env = GrayscaleObservation(env, keep_dim=False)

    # 3. Stack frames
    env = FrameStackObservation(env, stack_size=4)

    return env