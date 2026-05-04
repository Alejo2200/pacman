from stable_baselines3 import PPO

def build_agent(env):
    return PPO(
        "CnnPolicy", 
        env, 
        verbose=1
    )