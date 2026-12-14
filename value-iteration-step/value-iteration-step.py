def value_iteration_step(
    values: list[float],
    transitions: list[list[list[float]]],
    rewards: list[list[float]],
    gamma: float,
) -> list[float]:
    num_states = len(values)
    num_actions = len(rewards[0]) if num_states > 0 else 0
    updated_values: list[float] = []

    for s in range(num_states):
        best_action_value = float("-inf")
        for a in range(num_actions):
            expected_next_value = sum(
                transitions[s][a][s_next] * values[s_next]
                for s_next in range(num_states)
            )
            q_sa = rewards[s][a] + gamma * expected_next_value
            if q_sa > best_action_value:
                best_action_value = q_sa
        updated_values.append(float(best_action_value))

    return updated_values
