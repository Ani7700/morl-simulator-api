from sde_simulator import SDESimEnv
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt


# Test the simulator

population_size = 68000
env = SDESimEnv(population=population_size, dt=1e-4, divide_by_population=True)

all_states = {}
all_deltas_pos = {}
all_deltas_neg = {}
# for action in [0., 5.,]:  # actions are integers {0, ..., 10}
for action in [(0.,0.,0), (0.,0.,10.)]:  # actions are integers {0, ..., 10}
  print(f'starting {action=}')
  state = env.reset()
  states = [state]
  deltas_pos = []
  deltas_neg = []
  for _ in tqdm(range(560_000)):
  # for _ in tqdm(range(100_000)):
    state, delta_pos, delta_neg = env.step(action, *state)  # always play given action
    states.append(state)
    deltas_pos.append(delta_pos)
    deltas_neg.append(delta_neg)
  states = np.asarray(states)
  deltas_pos = np.asarray(deltas_pos)
  deltas_neg = np.asarray(deltas_neg)

  all_states[action] = states
  all_deltas_pos[action] = deltas_pos
  all_deltas_neg[action] = deltas_neg


# Fit to data

fig, axes = plt.subplots(2, 3, figsize=(8 * 4 / 3, 6 * 4 / 3), sharex=True)

steps_per_day = round(1 / env.dt)

for idx, (action, deltas_pos) in enumerate(all_deltas_pos.items()):
  if len(deltas_pos) % steps_per_day != 0:
    print('WARNING: last day not fully simulated, dropping it!')
    deltas_pos = deltas_pos[:-(len(deltas_pos) % steps_per_day)]

  daily_deltas_pos = deltas_pos.reshape(
      (-1, steps_per_day, deltas_pos.shape[1])
  ).sum(axis=1)
  days = np.arange(daily_deltas_pos.shape[0])

  for i, (ax, lbl) in enumerate(zip(axes.flat, ['S', 'H', 'I', 'Q', 'D'])):
    y_data = daily_deltas_pos[:, i]

    ax.plot(
        days,
        y_data,
        label=f'{action=}',
        linestyle='-',
        color=f'C{idx}',
    )

    # Exponential Fit Logic
    mask = y_data > 0
    if np.sum(mask) > 1:
      coeffs = np.polyfit(days[mask], np.log(y_data[mask]), 1)
      y_fit = np.exp(coeffs[1]) * np.exp(coeffs[0] * days)

      # Plot the fit on the selected subplot axis
      ax.plot(
          days,
          y_fit,
          linestyle='--',
          color=f'C{idx}',
          # label=f'{action} fit'
          label=f'{np.exp(coeffs[1]):.2g} * e^({coeffs[0]:.2g} * days)'
      )

    # --- START: SET SUBPLOT-SPECIFIC LABELS AND SCALES ---
    ax.set_title(f'Category: {lbl}')
    ax.set_yscale('log')
    ax.set_ylabel("Count (log scale)")
    ax.grid(True, which="both", ls="--", linewidth=0.5)
    # --- END: SET SUBPLOT-SPECIFIC LABELS AND SCALES ---


for ax in axes.flat:
  ax.legend(loc='best')

plt.xlabel("Days")

plt.tight_layout()
plt.subplots_adjust(top=0.94)
plt.show()


# Simulate with predefined actions
steps_per_day = round(1 / env.dt)

# start_day: action
actions = {
    0: (0,0,0),
    15: (0,0,0),
    30: (10,0,0),
}
scaled_actions = {k: actions[k] for k in sorted(actions.keys())}  # shallow copy
scaled_actions = {k * steps_per_day: v for k, v in scaled_actions.items()}

state = env.reset()
states = [state]
deltas_pos = []
deltas_neg = []
current_action_key = 0
# for step in tqdm(range(560_000)):
# for step in tqdm(range(100_000)):
for step in tqdm(range(560_000)):
  if step in scaled_actions:
    current_action_key = step
  action = scaled_actions[current_action_key]
  # action = (closure, health_V, health_Q)
  state, delta_pos, delta_neg = env.step(action, *state)  # always play given action
  states.append(state)
  deltas_pos.append(delta_pos)
  deltas_neg.append(delta_neg)
states = np.asarray(states)
deltas_pos = np.asarray(deltas_pos)
deltas_neg = np.asarray(deltas_neg)

if current_action_key != max(scaled_actions.keys()):
  print('WARNING: you supplied actions for more days than were simulated!')


for i, lbl in enumerate(['S', 'H', 'I', 'Q','D']):
  # if lbl != 'I':
  #   continue

#  linestyle = (
#      '-' if action > 5. else
#      '--' if 5. >= action > 0. else
#      ':'
#  )
  plt.plot(
      states[:, 2] * population_size,
#      label=lbl if action > 0. else None,
#      linestyle='-' if action > 0. else '--',
      #color=f'C{i}',
  )

# plt.xscale('log')
# plt.yscale('log')

plt.grid(which='both', linestyle=':')
# plt.legend(loc='best')
plt.show()
