from stable_baselines3 import DQN

def build_agent(env):
    return DQN(
        "CnnPolicy", 
        env, 
        verbose=1, 
        buffer_size=50000,
        learning_starts=1000
    )