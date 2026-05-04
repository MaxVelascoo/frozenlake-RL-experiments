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

EPISODES_BY_MAP = {
    "4x4": 50_000,
    "8x8": 300_000,
}

# Evaluación final tras entrenar
EVAL_EPISODES = 1_000

# Evaluación periódica para medir convergencia
CONVERGENCE_EVAL_EPISODES = 200

EVAL_INTERVAL_BY_MAP = {
    "4x4": 1_000,
    "8x8": 5_000,
}

ALPHA = 0.05
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.99998

# Ahora este umbral se aplica sobre evaluaciones greedy, no sobre entrenamiento con exploración
CONVERGENCE_THRESHOLD = 0.70

RESULTS_DIR = Path("results_qlearning_final")
RESULTS_DIR.mkdir(exist_ok=True)


# =========================
# EVALUACIÓN
# =========================

def evaluate_policy(
    Q,
    map_name,
    success_rate,
    seed,
    eval_episodes=EVAL_EPISODES,
):
    """
    Evalúa la política greedy inducida por Q.
    No usa exploración epsilon-greedy.
    """
    env = gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=True,
        success_rate=success_rate,
    )

    wins = 0

    for ep in range(eval_episodes):
        state, _ = env.reset(seed=10_000 + seed + ep)
        done = False

        while not done:
            action = int(np.argmax(Q[state]))
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        wins += reward

    env.close()

    return wins / eval_episodes


# =========================
# Q-LEARNING
# =========================

def train_q_learning(map_name, success_rate, seed):
    np.random.seed(seed)

    env = gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=True,
        success_rate=success_rate,
    )

    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    Q = np.zeros((n_states, n_actions))

    episodes = EPISODES_BY_MAP[map_name]
    eval_interval = EVAL_INTERVAL_BY_MAP[map_name]

    epsilon = EPSILON_START

    training_success_history = []
    eval_history = []

    convergence_episode = None
    convergence_success_rate = None

    start_time = time.time()

    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        done = False
        final_reward = 0

        while not done:
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(Q[state]))

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            Q[state, action] += ALPHA * (
                reward + GAMMA * np.max(Q[next_state]) - Q[state, action]
            )

            state = next_state
            final_reward = reward

        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        training_success_history.append(final_reward)

        # =====================================================
        # NUEVA MEDICIÓN DE CONVERGENCIA
        # =====================================================
        # Cada cierto número de episodios evaluamos la política
        # greedy sin exploración. Si supera el umbral, marcamos
        # ese episodio como convergencia.
        # =====================================================
        if (ep + 1) % eval_interval == 0:
            current_eval_success = evaluate_policy(
                Q=Q,
                map_name=map_name,
                success_rate=success_rate,
                seed=seed + ep,
                eval_episodes=CONVERGENCE_EVAL_EPISODES,
            )

            eval_history.append({
                "episode": ep + 1,
                "eval_success_rate": current_eval_success,
                "eval_success_percentage": current_eval_success * 100,
                "epsilon": epsilon,
            })

            if (
                convergence_episode is None
                and current_eval_success >= CONVERGENCE_THRESHOLD
            ):
                convergence_episode = ep + 1
                convergence_success_rate = current_eval_success

    total_training_time = time.time() - start_time
    avg_time_per_episode = total_training_time / episodes

    env.close()

    return (
        Q,
        training_success_history,
        eval_history,
        total_training_time,
        avg_time_per_episode,
        convergence_episode,
        convergence_success_rate,
    )


# =========================
# EXPERIMENTOS
# =========================

def run_experiments():
    individual_results = []
    summary_results = []

    for map_name in MAPS:
        for success_label, success_rate in SUCCESS_RATES.items():

            config_results = []

            print("=" * 70)
            print(
                f"Configuración: mapa={map_name}, "
                f"success_rate={success_label} ({success_rate})"
            )

            for seed in SEEDS:
                print(f"  Ejecutando seed={seed}...")

                (
                    Q,
                    training_success_history,
                    eval_history,
                    total_time,
                    avg_time_ep,
                    convergence_ep,
                    convergence_success_rate,
                ) = train_q_learning(
                    map_name=map_name,
                    success_rate=success_rate,
                    seed=seed,
                )

                final_eval_success = evaluate_policy(
                    Q=Q,
                    map_name=map_name,
                    success_rate=success_rate,
                    seed=seed,
                    eval_episodes=EVAL_EPISODES,
                )

                result = {
                    "algorithm": "Q-Learning",
                    "map_name": map_name,
                    "success_rate_label": success_label,
                    "success_rate": success_rate,
                    "seed": seed,
                    "episodes": EPISODES_BY_MAP[map_name],
                    "alpha": ALPHA,
                    "gamma": GAMMA,
                    "epsilon_start": EPSILON_START,
                    "epsilon_min": EPSILON_MIN,
                    "epsilon_decay": EPSILON_DECAY,
                    "eval_episodes": EVAL_EPISODES,
                    "convergence_eval_episodes": CONVERGENCE_EVAL_EPISODES,
                    "eval_interval": EVAL_INTERVAL_BY_MAP[map_name],
                    "convergence_threshold": CONVERGENCE_THRESHOLD,
                    "eval_success_rate": final_eval_success,
                    "eval_success_percentage": final_eval_success * 100,
                    "total_training_time_seconds": total_time,
                    "avg_time_per_episode_seconds": avg_time_ep,
                    "convergence_episode": convergence_ep,
                    "convergence_success_rate": convergence_success_rate,
                    "convergence_success_percentage": (
                        convergence_success_rate * 100
                        if convergence_success_rate is not None
                        else None
                    ),
                }

                individual_results.append(result)
                config_results.append(result)

                # Historial de éxito durante entrenamiento
                training_history_filename = RESULTS_DIR / (
                    f"training_history_qlearning_{map_name}_{success_label}_seed{seed}.csv"
                )

                with open(training_history_filename, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["episode", "training_success"])
                    for i, success in enumerate(training_success_history):
                        writer.writerow([i + 1, success])

                # Historial de evaluaciones greedy periódicas
                eval_history_filename = RESULTS_DIR / (
                    f"eval_history_qlearning_{map_name}_{success_label}_seed{seed}.csv"
                )

                with open(eval_history_filename, "w", newline="") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=[
                            "episode",
                            "eval_success_rate",
                            "eval_success_percentage",
                            "epsilon",
                        ],
                    )
                    writer.writeheader()
                    writer.writerows(eval_history)

                print(
                    f"    Éxito final: {final_eval_success * 100:.2f}% | "
                    f"Tiempo: {total_time:.2f}s | "
                    f"Convergencia: {convergence_ep} | "
                    f"Éxito en convergencia: "
                    f"{convergence_success_rate * 100:.2f}%"
                    if convergence_success_rate is not None
                    else (
                        f"    Éxito final: {final_eval_success * 100:.2f}% | "
                        f"Tiempo: {total_time:.2f}s | "
                        f"Convergencia: None"
                    )
                )

            success_values = [
                r["eval_success_percentage"] for r in config_results
            ]

            time_values = [
                r["total_training_time_seconds"] for r in config_results
            ]

            convergence_values = [
                r["convergence_episode"]
                for r in config_results
                if r["convergence_episode"] is not None
            ]

            convergence_success_values = [
                r["convergence_success_percentage"]
                for r in config_results
                if r["convergence_success_percentage"] is not None
            ]

            summary = {
                "algorithm": "Q-Learning",
                "map_name": map_name,
                "success_rate_label": success_label,
                "success_rate": success_rate,
                "num_seeds": len(SEEDS),
                "episodes": EPISODES_BY_MAP[map_name],
                "alpha": ALPHA,
                "gamma": GAMMA,
                "epsilon_start": EPSILON_START,
                "epsilon_min": EPSILON_MIN,
                "epsilon_decay": EPSILON_DECAY,
                "eval_episodes": EVAL_EPISODES,
                "convergence_eval_episodes": CONVERGENCE_EVAL_EPISODES,
                "eval_interval": EVAL_INTERVAL_BY_MAP[map_name],
                "convergence_threshold": CONVERGENCE_THRESHOLD,

                "mean_success_percentage": float(np.mean(success_values)),
                "std_success_percentage": float(np.std(success_values)),
                "best_success_percentage": float(np.max(success_values)),
                "worst_success_percentage": float(np.min(success_values)),

                "mean_training_time_seconds": float(np.mean(time_values)),
                "std_training_time_seconds": float(np.std(time_values)),
                "best_training_time_seconds": float(np.min(time_values)),
                "worst_training_time_seconds": float(np.max(time_values)),

                "mean_convergence_episode": (
                    float(np.mean(convergence_values))
                    if convergence_values else None
                ),
                "std_convergence_episode": (
                    float(np.std(convergence_values))
                    if convergence_values else None
                ),
                "mean_convergence_success_percentage": (
                    float(np.mean(convergence_success_values))
                    if convergence_success_values else None
                ),
                "num_converged_runs": len(convergence_values),
            }

            summary_results.append(summary)

            print("  RESUMEN CONFIGURACIÓN")
            print(f"    Media éxito final: {summary['mean_success_percentage']:.2f}%")
            print(f"    Std éxito final: {summary['std_success_percentage']:.2f}%")
            print(f"    Mejor: {summary['best_success_percentage']:.2f}%")
            print(f"    Peor: {summary['worst_success_percentage']:.2f}%")
            print(f"    Runs convergidos: {summary['num_converged_runs']}/{len(SEEDS)}")
            print(f"    Episodio medio convergencia: {summary['mean_convergence_episode']}")

    save_results(individual_results, summary_results)


# =========================
# GUARDADO
# =========================

def save_results(individual_results, summary_results):
    individual_csv = RESULTS_DIR / "qlearning_individual_results.csv"
    summary_csv = RESULTS_DIR / "qlearning_summary_results.csv"

    individual_json = RESULTS_DIR / "qlearning_individual_results.json"
    summary_json = RESULTS_DIR / "qlearning_summary_results.json"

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

def render_policy(Q, map_name="4x4", success_rate=0.9, episodes=3):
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
            action = int(np.argmax(Q[state]))
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    env.close()


if __name__ == "__main__":
    run_experiments()