import numpy as np
import matplotlib.pyplot as plt
from sde_simulator import SDESimEnv

# Set up the simulator
population = 1000
T = 100
dt = 1e-2
sim = SDESimEnv(population=population, T=T, dt=dt)

interventions = (0, 0, 0)

# Initial state
state = sim.reset()
S, H, I, Q, D = state

timesteps = int(T/dt)
new_cases = []
new_deaths = []
prev_I = I
prev_D = D

for t in range(timesteps):
    next_state, _, _ = sim.step(interventions, S, H, I, Q, D)
    S, H, I, Q, D = next_state
    cases = max(I - prev_I, 0)
    deaths = max(D - prev_D, 0)
    new_cases.append(cases)
    new_deaths.append(deaths)
    prev_I = I
    prev_D = D

plt.figure(figsize=(12, 5))
# Thin the measurements to one per day
steps_per_day = int(1/dt)
days = np.arange(0, len(new_cases), steps_per_day)
daily_cases = np.array(new_cases)[days]
daily_deaths = np.array(new_deaths)[days]

plt.subplot(1, 2, 1)
daily_cases = np.divide(daily_cases, dt)
plt.plot(np.arange(len(daily_cases)), daily_cases, label='New Cases', color='b')
plt.xlabel('Day')
plt.ylabel('Count')
plt.title('Simulated New Cases')
plt.legend()

plt.subplot(1, 2, 2)
daily_deaths = np.divide(daily_deaths, dt)
plt.plot(np.arange(len(daily_deaths)), daily_deaths, label='New Deaths', color='r')
plt.xlabel('Day')
plt.ylabel('Count')
plt.title('Simulated New Deaths')
plt.legend()

plt.tight_layout()
plt.show()
