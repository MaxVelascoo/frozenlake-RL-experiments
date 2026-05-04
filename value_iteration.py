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

# La iteración de valor no depende de semillas durante el cálculo de la política,
# pero sí usamos varias seeds para evaluar la política en el entorno estocástico.
SEEDS = [0, 1, 2, 3, 4]

GAMMA = 0.99
THETA = 1e-10
MAX_ITERATIONS = 100_000

EVAL_EPISODES = 1_000

RESULTS_DIR = Path("results_value_iteration")
RESULTS_DIR.mkdir(exist_ok=True)


# =========================
# ITERACIÓN DE VALOR
# =========================

def run_value_iteration(map_name, success_rate):
    """
    Ejecuta iteración de valor usando el modelo exacto del entorno.

    Devuelve:
        V: función de valor final
        policy: política greedy final
        iterations: número de iteraciones realizadas
        final_delta: diferencia máxima final entre V_k y V_{k+1}
        total_time: tiempo total de cómputo
        delta_history: evolución de delta por iteración
    """

    env = gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=True,
        success_rate=success_rate,
    )

    # Acceso al modelo de transición del entorno
    P = env.unwrapped.P

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    V = np.zeros(n_states)
    delta_history = []

    start_time = time.time()

    for iteration in range(1, MAX_ITERATIONS + 1):
        delta = 0.0
        new_V = np.copy(V)

        for state in range(n_states):
            action_values = []

            for action in range(n_actions):
                q_value = 0.0

                for prob, next_state, reward, terminated in P[state][action]:
                    q_value += prob * (
                        reward + GAMMA * V[next_state] * (not terminated)
                    )

                action_values.append(q_value)

            best_value = max(action_values)
            new_V[state] = best_value
            delta = max(delta, abs(V[state] - best_value))

        V = new_V
        delta_history.append(delta)

        if delta < THETA:
            break

    total_time = time.time() - start_time
    final_delta = delta_history[-1]

    policy = extract_policy(
        P=P,
        V=V,
        n_states=n_states,
        n_actions=n_actions,
    )

    env.close()

    return V, policy, iteration, final_delta, total_time, delta_history


def extract_policy(P, V, n_states, n_actions):
    """
    Extrae una política greedy a partir de la función de valor V.
    """

    policy = np.zeros(n_states, dtype=int)

    for state in range(n_states):
        action_values = []

        for action in range(n_actions):
            q_value = 0.0

            for prob, next_state, reward, terminated in P[state][action]:
                q_value += prob * (
                    reward + GAMMA * V[next_state] * (not terminated)
                )

            action_values.append(q_value)

        policy[state] = int(np.argmax(action_values))

    return policy


# =========================
# EVALUACIÓN
# =========================

def evaluate_policy(policy, map_name, success_rate, seed, eval_episodes=EVAL_EPISODES):
    """
    Evalúa una política fija en el entorno estocástico.
    """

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
# GUARDADO AUXILIAR
# =========================

def save_policy_and_values(map_name, success_label, V, policy):
    """
    Guarda función de valor y política final por estado.
    """

    filename = RESULTS_DIR / f"policy_value_iteration_{map_name}_{success_label}.csv"

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["state", "value", "policy_action"])

        for state in range(len(V)):
            writer.writerow([state, V[state], int(policy[state])])


def save_delta_history(map_name, success_label, delta_history):
    """
    Guarda la evolución de delta durante iteración de valor.
    """

    filename = RESULTS_DIR / f"delta_history_value_iteration_{map_name}_{success_label}.csv"

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "delta"])

        for i, delta in enumerate(delta_history, start=1):
            writer.writerow([i, delta])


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

            V, policy, iterations, final_delta, planning_time, delta_history = run_value_iteration(
                map_name=map_name,
                success_rate=success_rate,
            )

            save_policy_and_values(
                map_name=map_name,
                success_label=success_label,
                V=V,
                policy=policy,
            )

            save_delta_history(
                map_name=map_name,
                success_label=success_label,
                delta_history=delta_history,
            )

            config_results = []

            print(
                f"  Política calculada | "
                f"Iteraciones: {iterations} | "
                f"Delta final: {final_delta:.3e} | "
                f"Tiempo planificación: {planning_time:.6f}s"
            )

            for seed in SEEDS:
                eval_success, avg_steps, eval_time = evaluate_policy(
                    policy=policy,
                    map_name=map_name,
                    success_rate=success_rate,
                    seed=seed,
                    eval_episodes=EVAL_EPISODES,
                )

                result = {
                    "algorithm": "Value Iteration",
                    "map_name": map_name,
                    "success_rate_label": success_label,
                    "success_rate": success_rate,
                    "seed": seed,
                    "gamma": GAMMA,
                    "theta": THETA,
                    "max_iterations": MAX_ITERATIONS,
                    "iterations_to_convergence": iterations,
                    "final_delta": final_delta,
                    "planning_time_seconds": planning_time,
                    "eval_episodes": EVAL_EPISODES,
                    "eval_success_rate": eval_success,
                    "eval_success_percentage": eval_success * 100,
                    "avg_eval_steps": avg_steps,
                    "eval_time_seconds": eval_time,
                }

                individual_results.append(result)
                config_results.append(result)

                print(
                    f"    Seed={seed} | "
                    f"Éxito: {eval_success * 100:.2f}% | "
                    f"Pasos medios: {avg_steps:.2f} | "
                    f"Tiempo eval: {eval_time:.3f}s"
                )

            success_values = [
                r["eval_success_percentage"] for r in config_results
            ]

            eval_time_values = [
                r["eval_time_seconds"] for r in config_results
            ]

            avg_steps_values = [
                r["avg_eval_steps"] for r in config_results
            ]

            summary = {
                "algorithm": "Value Iteration",
                "map_name": map_name,
                "success_rate_label": success_label,
                "success_rate": success_rate,
                "num_seeds": len(SEEDS),
                "gamma": GAMMA,
                "theta": THETA,
                "max_iterations": MAX_ITERATIONS,
                "iterations_to_convergence": iterations,
                "final_delta": final_delta,
                "planning_time_seconds": planning_time,
                "eval_episodes": EVAL_EPISODES,

                "mean_success_percentage": float(np.mean(success_values)),
                "std_success_percentage": float(np.std(success_values)),
                "best_success_percentage": float(np.max(success_values)),
                "worst_success_percentage": float(np.min(success_values)),

                "mean_eval_time_seconds": float(np.mean(eval_time_values)),
                "std_eval_time_seconds": float(np.std(eval_time_values)),

                "mean_avg_eval_steps": float(np.mean(avg_steps_values)),
                "std_avg_eval_steps": float(np.std(avg_steps_values)),
            }

            summary_results.append(summary)

            print("  RESUMEN CONFIGURACIÓN")
            print(f"    Media éxito: {summary['mean_success_percentage']:.2f}%")
            print(f"    Std éxito: {summary['std_success_percentage']:.2f}%")
            print(f"    Mejor: {summary['best_success_percentage']:.2f}%")
            print(f"    Peor: {summary['worst_success_percentage']:.2f}%")
            print(f"    Iteraciones convergencia: {iterations}")
            print(f"    Tiempo planificación: {planning_time:.6f}s")

    save_results(individual_results, summary_results)


# =========================
# GUARDADO FINAL
# =========================

def save_results(individual_results, summary_results):
    individual_csv = RESULTS_DIR / "value_iteration_individual_results.csv"
    summary_csv = RESULTS_DIR / "value_iteration_summary_results.csv"

    individual_json = RESULTS_DIR / "value_iteration_individual_results.json"
    summary_json = RESULTS_DIR / "value_iteration_summary_results.json"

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