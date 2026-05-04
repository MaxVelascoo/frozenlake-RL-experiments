import gymnasium as gym
import numpy as np
import time
import csv
import json
from pathlib import Path


# =========================
# CONFIGURACIÓN
# =========================

MAPS = ["4x4", "8x8"]

SUCCESS_RATES = {
    "bajo": 1.0 / 3.0,
    "medio": 0.66,
    "alto": 0.90,
}

SEEDS = [0, 1, 2, 3, 4]

# Número de muestras por cada par (estado, acción)
# Cuanto más alto, mejor estimación, pero más tiempo.
SAMPLES_PER_STATE_ACTION_BY_MAP = {
    "4x4": 2_000,
    "8x8": 2_000,
}

GAMMA = 0.99
THETA = 1e-10
MAX_VALUE_ITERATIONS = 100_000

EVAL_EPISODES = 1_000

RESULTS_DIR = Path("results_model_based")
RESULTS_DIR.mkdir(exist_ok=True)


# =========================
# MUESTREO DEL MODELO
# =========================

def sample_transition_from_model(P_sa):
    """
    Muestrea una transición a partir de la lista P[s][a] de Gymnasium.

    Cada elemento de P_sa tiene la forma:
        (probabilidad, next_state, reward, terminated)
    """

    probabilities = np.array([transition[0] for transition in P_sa], dtype=np.float64)
    probabilities = probabilities / probabilities.sum()

    idx = np.random.choice(len(P_sa), p=probabilities)

    prob, next_state, reward, terminated = P_sa[idx]

    return next_state, reward, terminated


def estimate_model_by_direct_sampling(map_name, success_rate, seed):
    """
    Estimación directa model-based.

    Para cada par (estado, acción), se generan múltiples muestras de transición.
    A partir de estas muestras se estiman:

        P_hat(s' | s, a)
        R_hat(s, a, s')

    Esta versión evita el problema de baja cobertura de estados cuando se explora
    mediante episodios normales.
    """

    np.random.seed(seed)

    env = gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=True,
        success_rate=success_rate,
    )

    P_real = env.unwrapped.P

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    samples_per_pair = SAMPLES_PER_STATE_ACTION_BY_MAP[map_name]

    transition_counts = np.zeros((n_states, n_actions, n_states), dtype=np.float64)
    reward_sums = np.zeros((n_states, n_actions, n_states), dtype=np.float64)
    terminal_counts = np.zeros((n_states, n_actions, n_states), dtype=np.float64)

    state_action_counts = np.zeros((n_states, n_actions), dtype=np.float64)

    start_time = time.time()

    for state in range(n_states):
        for action in range(n_actions):
            for _ in range(samples_per_pair):
                next_state, reward, terminated = sample_transition_from_model(
                    P_real[state][action]
                )

                transition_counts[state, action, next_state] += 1.0
                reward_sums[state, action, next_state] += reward

                if terminated:
                    terminal_counts[state, action, next_state] += 1.0

                state_action_counts[state, action] += 1.0

    estimation_time = time.time() - start_time

    env.close()

    return (
        transition_counts,
        reward_sums,
        terminal_counts,
        state_action_counts,
        estimation_time,
    )


# =========================
# CONSTRUCCIÓN DE P_hat, R_hat Y T_hat
# =========================

def build_estimated_model(
    transition_counts,
    reward_sums,
    terminal_counts,
    state_action_counts,
):
    """
    Construye el modelo estimado a partir de frecuencias.

    P_hat[s,a,s'] = frecuencia estimada de transición.
    R_hat[s,a,s'] = recompensa media observada.
    T_hat[s,a,s'] = probabilidad estimada de terminación en la transición.
    """

    n_states, n_actions, _ = transition_counts.shape

    P_hat = np.zeros((n_states, n_actions, n_states), dtype=np.float64)
    R_hat = np.zeros((n_states, n_actions, n_states), dtype=np.float64)
    T_hat = np.zeros((n_states, n_actions, n_states), dtype=np.float64)

    for state in range(n_states):
        for action in range(n_actions):
            count_sa = state_action_counts[state, action]

            if count_sa == 0:
                # No debería ocurrir con este método, pero dejamos fallback seguro.
                P_hat[state, action, :] = 1.0 / n_states
                R_hat[state, action, :] = 0.0
                T_hat[state, action, :] = 0.0
                continue

            P_hat[state, action, :] = transition_counts[state, action, :] / count_sa

            for next_state in range(n_states):
                count_sas = transition_counts[state, action, next_state]

                if count_sas > 0:
                    R_hat[state, action, next_state] = (
                        reward_sums[state, action, next_state] / count_sas
                    )

                    T_hat[state, action, next_state] = (
                        terminal_counts[state, action, next_state] / count_sas
                    )
                else:
                    R_hat[state, action, next_state] = 0.0
                    T_hat[state, action, next_state] = 0.0

    return P_hat, R_hat, T_hat


# =========================
# VALUE ITERATION SOBRE MODELO ESTIMADO
# =========================

def value_iteration_on_estimated_model(P_hat, R_hat, T_hat):
    """
    Ejecuta iteración de valor sobre el modelo estimado.
    """

    n_states, n_actions, _ = P_hat.shape

    V = np.zeros(n_states)
    delta_history = []

    start_time = time.time()

    for iteration in range(1, MAX_VALUE_ITERATIONS + 1):
        delta = 0.0
        new_V = np.copy(V)

        for state in range(n_states):
            action_values = []

            for action in range(n_actions):
                q_value = 0.0

                for next_state in range(n_states):
                    prob = P_hat[state, action, next_state]
                    reward = R_hat[state, action, next_state]
                    terminal_prob = T_hat[state, action, next_state]

                    q_value += prob * (
                        reward + GAMMA * V[next_state] * (1.0 - terminal_prob)
                    )

                action_values.append(q_value)

            best_value = max(action_values)
            new_V[state] = best_value
            delta = max(delta, abs(V[state] - best_value))

        V = new_V
        delta_history.append(delta)

        if delta < THETA:
            break

    planning_time = time.time() - start_time
    final_delta = delta_history[-1]

    policy = extract_policy_from_estimated_model(P_hat, R_hat, T_hat, V)

    return V, policy, iteration, final_delta, planning_time, delta_history


def extract_policy_from_estimated_model(P_hat, R_hat, T_hat, V):
    """
    Extrae una política greedy a partir del modelo estimado.
    """

    n_states, n_actions, _ = P_hat.shape

    policy = np.zeros(n_states, dtype=int)

    for state in range(n_states):
        action_values = []

        for action in range(n_actions):
            q_value = 0.0

            for next_state in range(n_states):
                prob = P_hat[state, action, next_state]
                reward = R_hat[state, action, next_state]
                terminal_prob = T_hat[state, action, next_state]

                q_value += prob * (
                    reward + GAMMA * V[next_state] * (1.0 - terminal_prob)
                )

            action_values.append(q_value)

        policy[state] = int(np.argmax(action_values))

    return policy


# =========================
# EVALUACIÓN EN EL ENTORNO REAL
# =========================

def evaluate_policy(policy, map_name, success_rate, seed, eval_episodes=EVAL_EPISODES):
    env = gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=True,
        success_rate=success_rate,
    )

    wins = 0
    total_steps = 0

    start_time = time.time()

    for ep in range(eval_episodes):
        state, _ = env.reset(seed=10_000 + seed + ep)
        done = False
        steps = 0

        while not done:
            action = int(policy[state])
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1

        wins += reward
        total_steps += steps

    eval_time = time.time() - start_time
    avg_steps = total_steps / eval_episodes

    env.close()

    return wins / eval_episodes, avg_steps, eval_time


# =========================
# MÉTRICAS DEL MODELO
# =========================

def compute_model_coverage(state_action_counts):
    total_pairs = state_action_counts.size
    visited_pairs = np.sum(state_action_counts > 0)

    return visited_pairs / total_pairs, int(visited_pairs), int(total_pairs)


def compute_transition_error_against_real_model(P_hat, map_name, success_rate):
    """
    Métrica auxiliar: compara P_hat con el modelo real del entorno.

    Esto es solo para análisis experimental, no para construir la política.
    """

    env = gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=True,
        success_rate=success_rate,
    )

    P_real = env.unwrapped.P

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    errors = []

    for state in range(n_states):
        for action in range(n_actions):
            p_real_vec = np.zeros(n_states)

            for prob, next_state, reward, terminated in P_real[state][action]:
                p_real_vec[next_state] += prob

            error = np.mean(np.abs(P_hat[state, action, :] - p_real_vec))
            errors.append(error)

    env.close()

    return float(np.mean(errors)), float(np.max(errors))


# =========================
# GUARDADO AUXILIAR
# =========================

def save_delta_history(map_name, success_label, seed, delta_history):
    filename = RESULTS_DIR / (
        f"delta_history_model_based_{map_name}_{success_label}_seed{seed}.csv"
    )

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "delta"])

        for i, delta in enumerate(delta_history, start=1):
            writer.writerow([i, delta])


def save_policy_and_values(map_name, success_label, seed, V, policy):
    filename = RESULTS_DIR / (
        f"policy_model_based_{map_name}_{success_label}_seed{seed}.csv"
    )

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["state", "value", "policy_action"])

        for state in range(len(V)):
            writer.writerow([state, V[state], int(policy[state])])


def save_model_counts(map_name, success_label, seed, transition_counts):
    filename = RESULTS_DIR / (
        f"transition_counts_model_based_{map_name}_{success_label}_seed{seed}.csv"
    )

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["state", "action", "next_state", "count"])

        n_states, n_actions, _ = transition_counts.shape

        for state in range(n_states):
            for action in range(n_actions):
                for next_state in range(n_states):
                    count = transition_counts[state, action, next_state]
                    if count > 0:
                        writer.writerow([state, action, next_state, count])


# =========================
# EXPERIMENTOS
# =========================

def run_experiments():
    individual_results = []
    summary_results = []

    for map_name in MAPS:
        for success_label, success_rate in SUCCESS_RATES.items():

            print("=" * 70)
            print(
                f"Configuración: mapa={map_name}, "
                f"success_rate={success_label} ({success_rate})"
            )

            config_results = []

            for seed in SEEDS:
                print(f"  Ejecutando seed={seed}...")

                (
                    transition_counts,
                    reward_sums,
                    terminal_counts,
                    state_action_counts,
                    estimation_time,
                ) = estimate_model_by_direct_sampling(
                    map_name=map_name,
                    success_rate=success_rate,
                    seed=seed,
                )

                P_hat, R_hat, T_hat = build_estimated_model(
                    transition_counts=transition_counts,
                    reward_sums=reward_sums,
                    terminal_counts=terminal_counts,
                    state_action_counts=state_action_counts,
                )

                (
                    V,
                    policy,
                    planning_iterations,
                    final_delta,
                    planning_time,
                    delta_history,
                ) = value_iteration_on_estimated_model(
                    P_hat=P_hat,
                    R_hat=R_hat,
                    T_hat=T_hat,
                )

                eval_success, avg_steps, eval_time = evaluate_policy(
                    policy=policy,
                    map_name=map_name,
                    success_rate=success_rate,
                    seed=seed,
                    eval_episodes=EVAL_EPISODES,
                )

                model_coverage, visited_pairs, total_pairs = compute_model_coverage(
                    state_action_counts
                )

                mean_transition_error, max_transition_error = (
                    compute_transition_error_against_real_model(
                        P_hat=P_hat,
                        map_name=map_name,
                        success_rate=success_rate,
                    )
                )

                total_time = estimation_time + planning_time

                result = {
                    "algorithm": "Direct Estimation Model-Based",
                    "map_name": map_name,
                    "success_rate_label": success_label,
                    "success_rate": success_rate,
                    "seed": seed,

                    "samples_per_state_action": SAMPLES_PER_STATE_ACTION_BY_MAP[map_name],
                    "total_state_action_pairs": total_pairs,
                    "visited_state_action_pairs": visited_pairs,
                    "model_coverage_rate": model_coverage,
                    "model_coverage_percentage": model_coverage * 100,

                    "mean_transition_l1_error": mean_transition_error,
                    "max_transition_l1_error": max_transition_error,

                    "gamma": GAMMA,
                    "theta": THETA,
                    "max_value_iterations": MAX_VALUE_ITERATIONS,
                    "planning_iterations": planning_iterations,
                    "final_delta": final_delta,

                    "estimation_time_seconds": estimation_time,
                    "planning_time_seconds": planning_time,
                    "total_training_time_seconds": total_time,

                    "eval_episodes": EVAL_EPISODES,
                    "eval_success_rate": eval_success,
                    "eval_success_percentage": eval_success * 100,
                    "avg_eval_steps": avg_steps,
                    "eval_time_seconds": eval_time,
                }

                individual_results.append(result)
                config_results.append(result)

                save_delta_history(
                    map_name=map_name,
                    success_label=success_label,
                    seed=seed,
                    delta_history=delta_history,
                )

                save_policy_and_values(
                    map_name=map_name,
                    success_label=success_label,
                    seed=seed,
                    V=V,
                    policy=policy,
                )

                save_model_counts(
                    map_name=map_name,
                    success_label=success_label,
                    seed=seed,
                    transition_counts=transition_counts,
                )

                print(
                    f"    Éxito: {eval_success * 100:.2f}% | "
                    f"Cobertura modelo: {model_coverage * 100:.2f}% | "
                    f"Error medio P: {mean_transition_error:.6f} | "
                    f"Iter. planificación: {planning_iterations} | "
                    f"Tiempo total: {total_time:.2f}s"
                )

            success_values = [
                r["eval_success_percentage"] for r in config_results
            ]

            total_time_values = [
                r["total_training_time_seconds"] for r in config_results
            ]

            estimation_time_values = [
                r["estimation_time_seconds"] for r in config_results
            ]

            planning_time_values = [
                r["planning_time_seconds"] for r in config_results
            ]

            planning_iteration_values = [
                r["planning_iterations"] for r in config_results
            ]

            transition_error_values = [
                r["mean_transition_l1_error"] for r in config_results
            ]

            max_transition_error_values = [
                r["max_transition_l1_error"] for r in config_results
            ]

            coverage_values = [
                r["model_coverage_percentage"] for r in config_results
            ]

            avg_steps_values = [
                r["avg_eval_steps"] for r in config_results
            ]

            summary = {
                "algorithm": "Direct Estimation Model-Based",
                "map_name": map_name,
                "success_rate_label": success_label,
                "success_rate": success_rate,
                "num_seeds": len(SEEDS),

                "samples_per_state_action": SAMPLES_PER_STATE_ACTION_BY_MAP[map_name],
                "gamma": GAMMA,
                "theta": THETA,
                "max_value_iterations": MAX_VALUE_ITERATIONS,
                "eval_episodes": EVAL_EPISODES,

                "mean_success_percentage": float(np.mean(success_values)),
                "std_success_percentage": float(np.std(success_values)),
                "best_success_percentage": float(np.max(success_values)),
                "worst_success_percentage": float(np.min(success_values)),

                "mean_total_training_time_seconds": float(np.mean(total_time_values)),
                "std_total_training_time_seconds": float(np.std(total_time_values)),
                "best_total_training_time_seconds": float(np.min(total_time_values)),
                "worst_total_training_time_seconds": float(np.max(total_time_values)),

                "mean_estimation_time_seconds": float(np.mean(estimation_time_values)),
                "std_estimation_time_seconds": float(np.std(estimation_time_values)),

                "mean_planning_time_seconds": float(np.mean(planning_time_values)),
                "std_planning_time_seconds": float(np.std(planning_time_values)),

                "mean_planning_iterations": float(np.mean(planning_iteration_values)),
                "std_planning_iterations": float(np.std(planning_iteration_values)),

                "mean_model_coverage_percentage": float(np.mean(coverage_values)),
                "std_model_coverage_percentage": float(np.std(coverage_values)),

                "mean_transition_l1_error": float(np.mean(transition_error_values)),
                "std_transition_l1_error": float(np.std(transition_error_values)),
                "mean_max_transition_l1_error": float(np.mean(max_transition_error_values)),

                "mean_avg_eval_steps": float(np.mean(avg_steps_values)),
                "std_avg_eval_steps": float(np.std(avg_steps_values)),
            }

            summary_results.append(summary)

            print("  RESUMEN CONFIGURACIÓN")
            print(f"    Media éxito: {summary['mean_success_percentage']:.2f}%")
            print(f"    Std éxito: {summary['std_success_percentage']:.2f}%")
            print(f"    Mejor: {summary['best_success_percentage']:.2f}%")
            print(f"    Peor: {summary['worst_success_percentage']:.2f}%")
            print(f"    Cobertura media modelo: {summary['mean_model_coverage_percentage']:.2f}%")
            print(f"    Error medio P: {summary['mean_transition_l1_error']:.6f}")
            print(f"    Tiempo medio total: {summary['mean_total_training_time_seconds']:.2f}s")
            print(f"    Iteraciones planificación medias: {summary['mean_planning_iterations']:.2f}")

    save_results(individual_results, summary_results)


# =========================
# GUARDADO FINAL
# =========================

def save_results(individual_results, summary_results):
    individual_csv = RESULTS_DIR / "model_based_individual_results.csv"
    summary_csv = RESULTS_DIR / "model_based_summary_results.csv"

    individual_json = RESULTS_DIR / "model_based_individual_results.json"
    summary_json = RESULTS_DIR / "model_based_summary_results.json"

    with open(individual_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=individual_results[0].keys())
        writer.writeheader()
        writer.writerows(individual_results)

    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_results[0].keys())
        writer.writeheader()
        writer.writerows(summary_results)

    with open(individual_json, "w") as f:
        json.dump(individual_results, f, indent=4)

    with open(summary_json, "w") as f:
        json.dump(summary_results, f, indent=4)

    print("=" * 70)
    print("EXPERIMENTOS TERMINADOS")
    print(f"Resultados individuales CSV: {individual_csv}")
    print(f"Resumen CSV: {summary_csv}")
    print(f"Resultados individuales JSON: {individual_json}")
    print(f"Resumen JSON: {summary_json}")


# =========================
# RENDER OPCIONAL
# =========================

def render_policy(policy, map_name="4x4", success_rate=0.9, episodes=3):
    env = gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=True,
        success_rate=success_rate,
        render_mode="human",
    )

    for _ in range(episodes):
        state, _ = env.reset()
        done = False

        while not done:
            action = int(policy[state])
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    env.close()


if __name__ == "__main__":
    run_experiments()