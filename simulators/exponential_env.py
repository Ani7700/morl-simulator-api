import numpy as np
import matplotlib.pyplot as plt


class ExponentialEnv:
    def __init__(self, initial_state=1.0, growth_rate=0.1, max_steps=100):
        self.initial_state = initial_state
        self.growth_rate = growth_rate
        self.max_steps = max_steps
        self.state = None
        self.steps = 0

    def reset(self):
        self.state = self.initial_state
        self.steps = 0
        return self.state

    def step(self, action):
        # Clip action to [0, 3]
        action = np.clip(action, 0, 3)
        # Exponential growth
        new_state = self.state + np.exp(3 - action) - 1
        # Calculate new reward
        reward = -(new_state - self.state)
        self.state = new_state
        self.steps += 1
        done = self.steps >= self.max_steps
        info = {}
        return self.state, reward, done, info

    def render(self):
        print(f"Step: {self.steps}, State: {self.state:.4f}")

def plot_env_trajectory(env, policy=None, steps=100):
    """
    Simulate the environment and plot the state trajectory.
    policy: function(state, step) -> action. If None, uses random actions.
    """
    states = []
    actions = []
    rewards = []
    state = env.reset()
    for t in range(steps):
        if policy is None:
            action = np.random.uniform(0, 3)
        else:
            action = policy(state, t)
        states.append(state)
        actions.append(action)
        state, reward, done, info = env.step(action)
        rewards.append(reward)
        if done:
            break
    plt.figure(figsize=(10, 5))
    plt.subplot(2, 1, 1)
    plt.plot(states, label='State')
    plt.ylabel('State Value')
    plt.title('ExponentialEnv Trajectory')
    plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot(actions, label='Action', color='orange')
    plt.ylabel('Action Value')
    plt.xlabel('Step')
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    env = ExponentialEnv()
    print("Running ExponentialEnv with random actions...")
    plot_env_trajectory(env, steps=100)
