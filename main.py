from agents.q_learning import build_agent as build_agent_qlearning
from agents.dqn import build_agent as build_agent_dqn
from agents.ppo import build_agent as build_agent_ppo
from agents.a2c import build_agent as build_agent_a2c
from envs.pacman import make_env
from test import make_test
from train import make_train


env = make_env("ALE/MsPacman-v5")

algos = [
    #{   
    #    "name": "QLearning",
    #    "model": build_agent_qlearning(env),
    #    "meta": {
    #        "learn": {}
    #    }
    #},
    {
        "name": "DQN",
        "model": build_agent_dqn(env),
        "meta": {
            "learn": {
                "total_timesteps": 100_000,
                "progress_bar":True
            }
        }
    },
    {
        "name": "A2C",
        "model": build_agent_a2c(env),
        "meta": {
            "learn": {
                "total_timesteps": 100_000,
                "progress_bar":True
            }
        }
    },
    {
        "name": "PPO",
        "model": build_agent_ppo(env),
        "meta": {
            "learn": {
                "total_timesteps": 100_000,
                "progress_bar":True
            }
        }
    }
    
]

print("Training the algorithms")
make_train(algos)

print("Test the algorithms")
make_test(algos, env)



    
    