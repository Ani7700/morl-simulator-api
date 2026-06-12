import matplotlib.pyplot as plt
import numpy as np
from sde_simulator import SDESimEnv


population = 10000
T = 200  # number of days
dt = 1.0  # daily step for plotting
closure_policy = [0]  #[0] * 50 + [0.5] * 50 + [0] * 50 + [1.0] * 50  # Example: wave-like closure


env = SDESimEnv(population=population, T=T, dt=dt)
S, H, I, Q, D = env.reset()
results = {
    'day': [],
    'S': [],
    'H': [],
    'I': [],
    'Q': [],
    'D': [],
    'closure': [],
}

for day in range(T):
    closure = closure_policy[day] if day < len(closure_policy) else 0
    intervention = (closure, 0, 0)
    (S, H, I, Q, D), _, _ = env.step(intervention, S, H, I, Q, D)
    results['day'].append(day)
    results['S'].append(S)
    results['H'].append(H)
    results['I'].append(I)
    results['Q'].append(Q)
    results['D'].append(D)
    results['closure'].append(closure)


days = np.array(results['day'])
S = np.array(results['S'])
H = np.array(results['H'])
I = np.array(results['I'])
Q = np.array(results['Q'])
D = np.array(results['D'])
closure = np.array(results['closure'])


fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(days, S, label='Susceptible')
ax1.plot(days, H, label='Recovered')
ax1.plot(days, I, label='Infected')
ax1.plot(days, Q, label='Quarantined')
ax1.plot(days, D, label='Deaths')
ax1.set_xlabel('Day')
ax1.set_ylabel('Count')
ax1.grid(True)

lines = ax1.get_lines()
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper right')

plt.title('SDE Simulation')
plt.tight_layout()
plt.show()
