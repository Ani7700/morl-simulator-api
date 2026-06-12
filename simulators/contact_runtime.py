import time
import numpy as np
import matplotlib.pyplot as plt
from simulators.contact_simulator import Env

def measure_times():
    sizes = list(range(10, 101, 10))
    pop_density = 40
    init_times = []
    sim_times = []
    day_limit = 50
    for size in sizes:
        print(f"Testing grid size: {size}x{size}")
        # Measure initialization time
        t0 = time.time()
        env = Env(
            height=size,
            width=size,
            population_density=pop_density,
            infected_ratio=0.01,
            boundary=0,
            beta=np.inf,
            prob=0.6,
            day_step=5,
            day_limit=day_limit,
            death_distribution=[0.03, 0.97],
            cure_after=14,
            infect_after=2,
            travel_rate=0.01,
        )
        state = env.reset(seed=0, verbose=False)
        t1 = time.time()
        print("Initialization done.")
        init_times.append(t1 - t0)
        # Measure simulation time
        done = False
        logs = []
        t2 = time.time()
        while not done:
            _, _, done, log = env.step([0, 0, 0, 0])
            logs.append(log.copy())
        t3 = time.time()
        print("Simulation finished.")
        sim_times.append(t3 - t2)
    return sizes, init_times, sim_times

def plot_times(sizes, init_times, sim_times):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(sizes, init_times, 'b')
    plt.xlabel('Grid Length')
    plt.ylabel('Initialization Time (s)')
    plt.title('Initialization Time vs. Grid Size')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(sizes, sim_times, 'r')
    plt.xlabel('Grid Length')
    plt.ylabel('Simulation Time (s)')
    plt.title('Simulation Time vs. Grid Size')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    sizes, init_times, sim_times = measure_times()
    plot_times(sizes, init_times, sim_times)
