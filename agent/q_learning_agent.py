import numpy as np
from collections import defaultdict
GRID_SIZE = 20


class QLearningAgent:
    def __init__(self, actions, alpha=0.1, gamma=0.99, epsilon=0.2, epsilon_decay=0.995, min_epsilon=0.01):
        self.q_table = defaultdict(lambda: np.zeros(len(actions)))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.actions = actions 

    def select_action(self, state, env=None):
        if np.random.rand() < self.epsilon:
            if env:  
                valid_actions = self._get_valid_actions(state, env)
                return np.random.choice(valid_actions)
            return np.random.choice(self.actions)
        
        if env: 
            valid_actions = self._get_valid_actions(state, env)
            if not valid_actions:
                return np.random.choice(self.actions)
            q_values = [self.q_table[state][a] for a in valid_actions]
            return valid_actions[np.argmax(q_values)]
        
        return np.argmax(self.q_table[state])

    def _get_valid_actions(self, state, env):
        pac_x, pac_y = state[:2]
        valid_actions = []
        
        for action in self.actions:
            dx, dy = [(0,-1), (0,1), (-1,0), (1,0)][action]
            new_x, new_y = pac_x + dx, pac_y + dy
            
            if (0 <= new_x < GRID_SIZE and 
                0 <= new_y < GRID_SIZE and 
                not env.walls[new_x, new_y]):
                valid_actions.append(action)
                
        return valid_actions if valid_actions else self.actions

    def update(self, state, action, reward, next_state, done):
        q_next = 0 if done else np.max(self.q_table[next_state])
        self.q_table[state][action] += self.alpha * (
            reward + self.gamma * q_next - self.q_table[state][action])
        if done:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
