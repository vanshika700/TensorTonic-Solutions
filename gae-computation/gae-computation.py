def gae(rewards, values, gamma=0.99, lam=0.95):
    T = len(rewards)
    advantages = [0.0] * T
    running_gae = 0.0

    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running_gae = delta + gamma * lam * running_gae
        advantages[t] = float(running_gae)

    return advantages
