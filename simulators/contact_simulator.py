from matplotlib import pyplot as plt
import numpy as np
import random
from random import Random

random = Random()

class Person:
    # Configured according to COVID; divided by 2 for speed-up
    cure_after = 7         # number of days until recovery/death check
    infectionSpread = 1     # number of days before a newly infected can infect others
    death_distribution = [0.03, 0.97]  # death rate, survival rate

    def __init__(self, beta):
        self.alive = True
        self.isCured = False
        self.infectionDay = 0  # number of days since infection
        self.pos = None        # position on the grid
        self.beta = beta       # number of people this person can still infect

    def daily_process(self):
        """
        Called each day for an infected individual. Once infectionDay >= cure_after,
        determines if the person dies or recovers, based on death_distribution.
        Returns 'dead', 'cured', or None if still in infection period.
        """
        if self.infectionDay >= 1:
            self.infectionDay += 1

        if self.infectionDay >= self.cure_after:
            # Determine death or cure via weighted random
            should_die = random.choices(
                population=[True, False],
                weights=self.death_distribution,
                k=1
            )[0]
            if should_die:
                self.alive = False
                self.infectionDay = 0
                self.isCured = True
                return 'dead'
            else:
                self.infectionDay = 0
                self.isCured = True
                return 'cured'
        return None

    def makeInfected(self):
        """Begin infection; sets infectionDay to 1."""
        self.infectionDay = 1

    def makeInstantInfected(self):
        """Infect instantly by setting infectionDay to infectionSpread."""
        self.infectionDay = self.infectionSpread

    def isInfected(self):
        return self.infectionDay >= 1

    def canInfect(self):
        return self.infectionDay >= self.infectionSpread

    def movement_economy(self, moves, multiplier=1):
        """
        Computes an economy impact value based on number of moves
        (more movement = better economy). Multiplier integrates any
        restrictions by reducing movement.
        """
        return moves * multiplier * random.uniform(0.7, 0.9)


class Env:
    def __init__(self, **kwargs):
        """
        Initialize the epidemic environment on a 2D grid.
        """
        self.height = int(kwargs['height'])
        self.width = int(kwargs['width'])
        self.area = self.height * self.width

        if 'population_density' in kwargs:
            self.pd = kwargs['population_density']
            self.population = int(self.pd * self.area)
        else:
            self.population = int(kwargs['population'])
            self.pd = self.population / self.area

        self.first_infected = int(np.ceil(self.population * kwargs['infected_ratio']))
        self.boundary = int(kwargs['boundary'])
        self.beta = kwargs.get('beta', np.inf)
        self.prob = kwargs['prob']
        self.day_step = kwargs['day_step']
        self.days = kwargs['day_limit']

        # Set class-level Person parameters
        if 'death_distribution' in kwargs:
            Person.death_distribution = kwargs['death_distribution']
        if 'cure_after' in kwargs:
            Person.cure_after = kwargs['cure_after']
        if 'infect_after' in kwargs:
            Person.infectionSpread = kwargs['infect_after']

        self.travel_rate = kwargs['travel_rate']

        # # CHANGED: build per-day policy schedules (allow list-of-length-days or scalar)
        # def _build_schedule(x, name):
        #     if isinstance(x, (list, tuple)):
        #         assert len(x) == self.days, \
        #             f"{name} schedule must be length {self.days}"
        #         return list(x)
        #     else:
        #         return [x] * self.days

        # self.containment_policies = _build_schedule(kwargs['containment_policies'], "containment")
        # self.travel_policies      = _build_schedule(kwargs['travel_policies'],      "travel")
        # self.health_policies      = _build_schedule(kwargs['health_policies'],      "health")

        # keep base probability for daily recalculation
        self.base_prob = self.prob

        # Direction vectors for movement (including staying put)
        self.obj = {'empty': -1}
        self.moves = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1),  (0, 0),  (0, 1),
                      (1, -1),  (1, 0),  (1, 1)]

        # Observation-space bounds
        self.observation_space_high = np.array([self.days,
                                                self.population,
                                                self.day_step * self.population * 0.9],
                                               dtype=np.float32)
        self.observation_space_low = np.array([0,
                                               0,
                                               0.25 * self.population / 2],
                                              dtype=np.float32)

        # Placeholders for stateful data structures
        self.graph = None
        self.person = None
        self.infected_id = None
        self.infection_graph = None
        self.total_infected = None
        self.total_cured = None
        self.total_death = None
        self.day = None
        self.log = None
        self.travel = 0
        self.closure = 0

    def _place_person(self, high_x, high_y, size, low_x=0, low_y=0):
        person_pos = np.zeros((size, 2), dtype=int)
        pos_found = 0
        while pos_found < size:
            x = random.randint(low_x, high_x - 1)
            y = random.randint(low_y, high_y - 1)
            if self.graph[x][y] == self.obj['empty']:
                person_pos[pos_found, 0] = x
                person_pos[pos_found, 1] = y
                pos_found += 1
        return person_pos

    def _gen_population(self):
        self.population -= self.population % 5
        size = self.population
        person_positions = self._place_person(self.height, self.width, size)
        self.person = [Person(self.beta) for _ in range(self.population)]
        for idx in range(self.population):
            x, y = person_positions[idx]
            self.graph[x][y] = idx
            self.person[idx].pos = [x, y]

    def _is_valid(self, pos):
        x, y = pos
        return 0 <= x < self.height and 0 <= y < self.width

    def _move_person(self, idx):
        if not self.person[idx].alive:
            return
        if np.random.random() <= self.travel_rate * (1 - self.travel) \
           and not self.person[idx].isInfected():
            self.person[idx].makeInfected()

        while True:
            d = random.randint(0, len(self.moves) - 1)
            if d == 4:  # stay in place
                return
            dx, dy = self.moves[d]
            new_x = self.person[idx].pos[0] + dx
            new_y = self.person[idx].pos[1] + dy
            if not self._is_valid((new_x, new_y)):
                continue
            occupant = self.graph[new_x][new_y]
            if occupant >= 0 and self.person[idx].isInfected():
                self._try_infect(idx, occupant)
                return
            if occupant == self.obj['empty']:
                old_x, old_y = self.person[idx].pos
                self.graph[old_x][old_y] = self.obj['empty']
                self.person[idx].pos = [new_x, new_y]
                self.graph[new_x][new_y] = idx
                return

    def _move_population(self):
        steps = int(self.day_step * (1 - self.closure))
        for _ in range(steps):
            for idx in range(self.population):
                self._move_person(idx)
        for idx in range(self.population):
            person = self.person[idx]
            if person.canInfect() or not person.alive:
                continue
            self.log['economy'] += person.movement_economy(moves=steps)

    def _iter_pos(self, pos):
        for dx, dy in self.moves:
            new_x = pos[0] + dx
            new_y = pos[1] + dy
            if self._is_valid((new_x, new_y)):
                yield new_x, new_y

    def _check_surrounding(self, idx):
        for new_x, new_y in self._iter_pos(self.person[idx].pos):
            occupant = self.graph[new_x][new_y]
            if occupant >= 0:
                target = self.person[occupant]
                if not target.isInfected() and not target.isCured:
                    state = random.choices([True, False],
                                           weights=[self.prob, 1 - self.prob])[0]
                    if state:
                        target.makeInfected()
                        self.log['infected'] += 1
                        self.infected_id.add(occupant)
                        self.infection_graph[idx].append(occupant)
                        self.person[idx].beta -= 1
                        if self.person[idx].beta > 0:
                            return

    def _try_infect(self, idx0, idx1):
        if self.person[idx0].beta <= 0:
            return
        target = self.person[idx1]
        if not target.isInfected() and not target.isCured:
            state = random.choices([True, False],
                                   weights=[self.prob, 1 - self.prob])[0]
            if state:
                target.makeInfected()
                self.log['infected'] += 1
                self.infected_id.add(idx1)
                self.infection_graph[idx0].append(idx1)
                self.person[idx0].beta -= 1

    def reset_env(self, seed=None, verbose=False):
        if seed is not None:
            random.seed(seed)

        self.day = 1
        self.total_infected = 0
        self.total_cured = 0
        self.total_death = 0
        self.graph = [[self.obj['empty']] * self.width for _ in range(self.height)]
        self.infected_id = set()
        self._gen_population()
        self.infection_graph = [[] for _ in range(self.population)]
        self._infect_random()

        if verbose:
            print('Total Area:', self.area)
            print('Total Population:', self.population)
            print('First Infected:', len(self.infected_id))

    def _infect_random(self):
        initial = random.sample(range(self.population), self.first_infected)
        for idx in initial:
            self.person[idx].makeInstantInfected()
            self.infected_id.add(idx)


    def runDay(self, action):
        day_idx = self.day - 1
        self.closure = action[0]/10

        # Travel policy reduction
        self.travel = action[3]/10

        # Health policy reduction
        self.prob = self.base_prob * (1 - action[1]/10)

        # TODO: Econ policies action[2]

        self.log = {
            "day": day_idx + 1,
            "infected": 0,
            "death": 0,
            "cured": 0,
            "active_cases": 0,
            "economy": 0
        }

        # move population and spread infection
        self._move_population()

        # process outcomes
        to_remove = []
        for idx in list(self.infected_id):
            result = self.person[idx].daily_process()
            if result is None:
                continue
            to_remove.append(idx)
            if result == 'dead':
                x, y = self.person[idx].pos
                self.graph[x][y] = self.obj['empty']
                self.log['death'] += 1
            else:
                self.log['cured'] += 1

        for idx in to_remove:
            self.infected_id.remove(idx)

        self.log['active_cases'] = len(self.infected_id)
        # newly infected is current active minus cured/dead today
        self.log['infected'] = len(self.infected_id) - self.log['cured'] - self.log['death']
        self.total_infected += self.log['infected']

        # compute R0 metrics
        R0_count, R00_count = 0, 0
        for idx in range(self.population):
            if len(self.infection_graph[idx]) > 0 and idx in self.infected_id:
                R0_count += 1
            if len(self.infection_graph[idx]) > 0:
                R00_count += 1

        R00 = (self.total_infected / R00_count) if R00_count else 0
        R0  = (len(self.infected_id) / R0_count) if R0_count else 0

        self.day += 1
        self.log['R0']  = R0
        self.log['R00'] = R00
        self.total_cured += self.log['cured']
        self.total_death += self.log['death']

        return self.log

    def get_state(self):
        max_infected = self.observation_space_high[1]
        max_economy  = self.observation_space_high[2]
        return np.array([
            self.log['active_cases'] / max_infected,
            self.log['infected']      / max_infected,
            self.total_cured          / max_infected,
            self.total_death          / max_infected,
            self.log['economy']       / max_economy,
            self.log['R0']
        ], dtype=np.float32)

    def step(self, action):
        log = self.runDay(action=action)
        reward = -self.log['infected']
        done = (log['active_cases'] == 0) or (self.day >= self.days)
        return self.get_state(), reward, done, log

    def reset(self, seed=None, verbose=False):
        self.reset_env(seed, verbose)
        _ = self.runDay(action=[0, 0, 0, 0])
        return self.get_state()
    

def plot_infections_and_deaths(logs):
    new_infected = [log['infected'] for log in logs]
    new_deaths = [log['death'] for log in logs]
    days = np.arange(1, len(logs) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(days, new_infected, label='New Infections', color='b')
    plt.plot(days, new_deaths, label='New Deaths', color='r')
    plt.xlabel('Day')
    plt.ylabel('Count')
    plt.title('New Infections and Deaths Over Time')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    day_limit = 50
    env = Env(
        height=50,
        width=50,
        population_density=40,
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

    state = env.reset(seed=0, verbose=True)

    done = False
    day_count = 0
    logs = []
    while not done:
        next_state, reward, done, log = env.step([0, 0, 0, 0])
        day_count += 1
        logs.append(log.copy())
        print(
            f"Day {day_count:3d} | "
            f"New Infected: {log['infected']:3d} | "
            f"Active Cases: {log['active_cases']:3d} | "
            f"New Deaths: {log['death']:3d} | "
            f"Economy: {log['economy']:.1f}"
        )

    print("\nSimulation finished.")
    print(f"Total infected over all days: {env.total_infected}")
    print(f"Total recovered: {env.total_cured}")
    print(f"Total death: {env.total_death}")

    # Plot new infections and deaths over time
    plot_infections_and_deaths(logs)
