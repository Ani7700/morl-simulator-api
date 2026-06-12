import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def simulate_covid(length_km: float,
                   width_km: float,
                   density_per_km2: float,
                   R0: float,
                   generation_time: float,
                   IFR: float,
                   recovery_time: float,
                   I0: float,
                   containment: list,
                   health: list,
                   day_limit: int) -> pd.DataFrame:

    # Total population
    N = length_km * width_km * density_per_km2

    # Initial compartments
    S = N - I0
    I = float(I0)
    R = 0.0
    cumulative_infected = float(I0)
    deaths = 0.0

    beta_base = R0 / generation_time
    records = []

    for day in range(day_limit):
        # Stop early if no active infections remain
        if I <= 0:
            records.append({
                'day': day,
                'susceptible': S,
                'infected': 0.0,
                'recovered': R,
                'cumulative_infected': cumulative_infected,
                'deaths': deaths,
                'containment': containment[day] if day < len(containment) else 0,
                'health': health[day] if day < len(health) else 0
            })
            break

        # Combine containment and health severities (clamped)
        total_severity = containment[day] + health[day]
        # Effective transmission rate (no negative)
        eff_beta = beta_base * max(0.0, 1 - total_severity / 10)

        # Expected new infections
        expected_new_inf = eff_beta * S * I / N
        # Draw new infections from Poisson, but cannot exceed S
        new_inf = np.random.poisson(expected_new_inf)
        new_inf = min(new_inf, S)

        # Expected recoveries
        p_recovery = 1.0 / recovery_time
        # Draw recoveries from Binomial, cannot exceed I
        new_recov = np.random.binomial(int(I), p_recovery) if I > 0 else 0

        # Deaths as before (fraction of new infections)
        new_deaths = new_inf * IFR

        # Update compartments
        S -= new_inf
        I += new_inf - new_recov - new_deaths
        R += new_recov
        cumulative_infected += new_inf
        deaths += new_deaths

        # Record today's values
        records.append({
            'day': day,
            'susceptible': S,
            'infected': I,
            'recovered': R,
            'cumulative_infected': cumulative_infected,
            'deaths': deaths,
            'containment': containment[day],
            'health': health[day]
        })

    return pd.DataFrame(records)


def plot_simulation(df: pd.DataFrame):
    _, ax1 = plt.subplots()

    # Left axis: compartments
    ax1.plot(df['day'], df['susceptible'], label='Susceptible', color='b')
    ax1.plot(df['day'], df['infected'], label='Infected', color='r')
    ax1.plot(df['day'], df['recovered'], label='Recovered', color='g')
    # ax1.plot(df['day'], df['cumulative_infected'], label='Cumulative Infected')
    # ax1.plot(df['day'], df['deaths'], label='Deaths')
    ax1.set_xlabel('Day')
    ax1.set_ylabel('Count')
    ax1.grid(True)

    # Combined legend
    lines = ax1.get_lines()
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')

    plt.title('SIR Simulation')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Test schedule: wave‐like containment policy
    containment_schedule = [0]*50 + [1]*50 + [0]*50 + [2]*50 + [10]
    day_limit = len(containment_schedule)

    # Example health policy: moderate ongoing measures
    health_schedule = [3]*day_limit

    # Example country & disease parameters
    length_km = 50.0  # km
    width_km = 50.0  # km
    density_per_km2 = 40.  # people per km²
    R0 = 2.5
    generation_time = 5.0  # days
    IFR = 0.005  # 0.5%
    recovery_time = 14.0  # days
    I0 = 10.0  # initial infections

    # Run simulation and plot
    df = simulate_covid(
        length_km, width_km, density_per_km2,
        R0, generation_time, IFR, recovery_time, I0,
        containment_schedule,
        health_schedule,
        day_limit
    )
    plot_simulation(df)
