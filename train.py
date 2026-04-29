def make_train(algos):
    for algo in algos:
        algo_name = algo.get("name")
        print(f"Training model {algo_name}")
        
        params_learn = algo.get("meta").get("learn")
        
        model = algo.get("model")
        
        model.learn(**params_learn)
        model.save(f"models/{algo_name}")
    