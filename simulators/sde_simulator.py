import numpy as np
import random


# Discretize closure intervention intensities: 0 (none) to 10 (max)
ACTIONS = list(range(11))


class SDESimEnv:
    def __init__(self, population=68_000, T=160.0, dt=1e-4, divide_by_population=False):
        self.population = population
        self.params = {
                'w': 0.0000466,   # rate of recruitment for S (birth rate per day)
                'sigma': 0.020,   # rate of disease transmission
                'a': 0.000027,     # natural death rate per day
                'nu': 0.0014,     # Covid death rate per day of having the infection
                'beta': 0.0,    # rate of recruitment of S from H (vaccination rate)
                'delta': 0.01,  # rate of disease transmission of H (vaccinated or recovered individuals)
                'phi': 0.14,      # recovery rate of individuals in I per day (assuming 7 day infection)
                'mu': 10,          # number of daily interaction
                'rho': 0.02,         # rate of infected going into quarantine
        }

        eps = 1e-1
        self.noise = {'omega1': eps*0.1, 'omega2': eps*0.1, 'omega3': eps, 'omega4': eps, 'omega5': eps}
        self.T = T
        self.dt = dt
        initial_infected = round(random.uniform(0.1, 20), 1)
        initial_infected = 1000
        self.initial_conditions = (self.population, 0, initial_infected, 0, 0)
        self.divide_by_population = divide_by_population
        if self.divide_by_population:
            self.initial_conditions = tuple(x / self.population for x in self.initial_conditions)

        self.S, self.H, self.I, self.Q, self.D = self.reset()
        # S == susceptible
        # H == vaccinated or recovered
        # I == infected
        # Q == quarantined
        # D == died from Covid


    def reset(self):
        self.S, self.H, self.I, self.Q, self.D = self.initial_conditions
        return self.initial_conditions


    def step(self, interventions, S, H, I, Q, D):
        if self.divide_by_population:
          S *= self.population
          H *= self.population
          I *= self.population
          Q *= self.population
          D *= self.population

        # Wiener increments
        dW1 = np.random.randn() * np.sqrt(self.dt)
        dW2 = np.random.randn() * np.sqrt(self.dt)
        dW3 = np.random.randn() * np.sqrt(self.dt)
        dW4 = np.random.randn() * np.sqrt(self.dt)
        dW5 = np.random.randn() * np.sqrt(self.dt)

        # TODO: comment this out to re-introduce noise
        # dW1 = dW2 = dW3 = dW4 =  dW5 = 0

        closure, health_V, health_Q = interventions
        # closure = interventions
        # # closure = interventions / max(ACTIONS)  # TODO: debug hack to get closure as [0, 1]
        # economic, health = 0, 0  # For now, only closure interventions are considered

        # I = I * (1 - closure)  # TODO: debug

        # Closure policies should effect sigma, delta
        # sigma_new = self.params['sigma'] * (1 - closure / max(ACTIONS))  # allow complete closure
        # delta_new = self.params['delta'] * (1 - closure / max(ACTIONS))  # allow complete closure
        sigma_new = self.params['mu']*self.params['sigma'] / (1 + closure/5) # number of daily close contacts x proportion of those contacts being with someone infected x chance of infection
        delta_new = self.params['mu']*self.params['delta'] / (1 + closure/5) # As above, but lower change of infection given contact occured

        # Economic policies do not effect tranmission directly

        # Health policies should effect beta only
        beta_new = self.params['beta'] + (health_V)/2000
        rho_new = self.params['rho']*(health_Q)/2

        # Equations from modified from the paper
        pct_infected = I / max(1, S+H+I+Q)

        dS_det_pos = self.params['w'] * (S+H+I+Q) # people being born
        dS_det_neg = sigma_new * S * pct_infected + (self.params['a'] + beta_new) * S # people get infected, die of natural causes, of get vaccinated.
        dH_det_pos = beta_new * S + self.params['phi'] * I + self.params['phi'] * Q # people get vaccinated, or heal from infection (from I and Q)
        dH_det_neg = delta_new * H * pct_infected + self.params['a'] * H # people get infected, die of natural causes.
        dI_det_pos = sigma_new * S * pct_infected + delta_new * H * pct_infected # people get infected, from S or H.
        dI_det_neg = (self.params['a'] + self.params['nu'] + self.params['phi'] + rho_new) * I # people die of natural causes, die of covid, heal or go to Q.
        dQ_det_pos = rho_new * I # people from I going into quarantine
        dQ_det_neg = (self.params['a'] + self.params['nu'] + self.params['phi']) * Q # people die of natural causes, die of covid, heal
        dD_det_pos = self.params['nu'] * I +  self.params['nu'] * Q # people die of covid (from I or Q)
        dD_det_neg = 0.
        
        # dS_det = dS_det_pos - dS_det_neg
        # dH_det = dH_det_pos - dH_det_neg
        # dI_det = dI_det_pos - dI_det_neg
        # dQ_det = dQ_det_pos - dQ_det_neg

        np.seterr(all='raise')

        noise_S = self.noise['omega1'] * S * dW1
        noise_H = self.noise['omega2'] * H * dW2
        noise_I = self.noise['omega3'] * I * dW3
        noise_Q = self.noise['omega4'] * Q * dW4
        noise_D = self.noise['omega5'] * Q * dW5
        # noise_S = self.noise['omega1'] * np.sqrt(S) * dW1
        # noise_H = self.noise['omega2'] * np.sqrt(H) * dW2
        # noise_I = self.noise['omega3'] * np.sqrt(I) * dW3
        # noise_Q = self.noise['omega4'] * np.sqrt(Q) * dW4

        # Euler–Maruyama update
        # S = max(S + dS_det * self.dt + self.noise['omega1'] * S * dW1, 0)
        # H = max(H + dH_det * self.dt + self.noise['omega2'] * H * dW2, 0)
        # I = max(I + dI_det * self.dt + self.noise['omega3'] * I * dW3, 0)
        # Q = max(Q + dQ_det * self.dt + self.noise['omega4'] * Q * dW4, 0)

        dS_pos = dS_det_pos * self.dt + np.maximum(0., noise_S)
        dS_neg = dS_det_neg * self.dt - np.minimum(0., noise_S)
        dH_pos = dH_det_pos * self.dt + np.maximum(0., noise_H)
        dH_neg = dH_det_neg * self.dt - np.minimum(0., noise_H)
        dI_pos = dI_det_pos * self.dt + np.maximum(0., noise_I)
        dI_neg = dI_det_neg * self.dt - np.minimum(0., noise_I)
        dQ_pos = dQ_det_pos * self.dt + np.maximum(0., noise_Q)
        dQ_neg = dQ_det_neg * self.dt - np.minimum(0., noise_Q)
        dD_pos = dD_det_pos * self.dt + np.maximum(0., noise_D)
        dD_neg = dD_det_neg * self.dt - np.minimum(0., noise_D)

        S = max(S + dS_pos - dS_neg, 0)
        H = max(H + dH_pos - dH_neg, 0)
        I = max(I + dI_pos - dI_neg, 0)
        Q = max(Q + dQ_pos - dQ_neg, 0)
        D = max(D + dD_pos - dD_neg, 0)


        if self.divide_by_population:
          S /= self.population
          H /= self.population
          I /= self.population
          Q /= self.population
          D /= self.population

        self.S, self.H, self.I, self.Q, self.D = S, H, I, Q, D

        return (S, H, I, Q, D), (dS_pos, dH_pos, dI_pos, dQ_pos, dD_pos), (dS_neg, dH_neg, dI_neg, dQ_neg, dD_neg)
    

    def economic_impact(self, interventions):
      closure, _, health_Q = interventions
      # return closure * 0.75 + health_Q * 0.25
      # return 0.5 * closure + 0.05 * health_Q ** 2
      percent_infected = self.I / self.population
      return closure + 5 * health_Q * percent_infected
       