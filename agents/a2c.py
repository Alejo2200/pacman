from stable_baselines3 import A2C

def build_agent(env):
    return A2C(
        "CnnPolicy", 
        env, 
        verbose=1
    )