import numpy as np

class QLearning:
    def __init__(self, episodes, env, epsilon, alpha, gamma):
        self.episodes = episodes
        self.env = env
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        
        self.Q = np.zeros((env.observation_space.n, env.action_space.n))
    
    def learn(self):
        rewards = []
        
        for i in range(self.episodes):
            state, _ = self.env.reset()
            total_reward = 0
            done = False

            while not done:
                if np.random.uniform(0, 1) < self.epsilon:
                    action = self.env.action_space.sample()  # Explorar
                else:
                    action = np.argmax(self.Q[state, :])     # Explotar

                new_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                self.Q[state, action] = self.Q[state, action] + self.alpha * (
                    reward + self.gamma * np.max(self.Q[new_state, :]) - self.Q[state, action]
                )

                state = new_state
                total_reward += reward

            rewards.append(total_reward)

        return rewards

    
    def predict(self, state):
        return np.argmax(self.Q[state, :])
    

def build_agent(env):
    return QLearning(
        episodes=100,
        env=env,
        epsilon=0.1,
        alpha=0.8,
        gamma=0.95
    )