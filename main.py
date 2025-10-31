from env.pacman_env import PacManEnv
from agent.q_learning_agent import QLearningAgent
import time

env = PacManEnv()
agent = QLearningAgent(actions=[0, 1, 2, 3])

for episode in range(1000):
    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = agent.select_action(state, env)
        next_state, reward, done = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward

        if episode % 100 == 0:  
            env.render()
            time.sleep(0.1)

    print(f"Episode {episode} | Reward: {total_reward} | ε: {agent.epsilon:.3f}")