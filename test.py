from stable_baselines3.common.evaluation import evaluate_policy

def make_test(algos, env):
    for algo in algos:
        algo_name = algo.get("name")
        algo = algo.get("model")
        
        model = algo.load(f"models/{algo_name}", env=env)
        
        mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10)
        
        print(f"mean_reward {mean_reward}")
        print(f"std_reward {std_reward}")
        
        vec_env = model.get_env()
        obs = vec_env.reset()
        for i in range(1000):
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, info = vec_env.step(action)
            vec_env.render("human")