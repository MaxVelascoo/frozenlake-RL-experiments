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
    "4x4": 200_000,
    "8x8": 500_000,
}

# Evaluación final tras entrenar
EVAL_EPISODES = 1_000

# Evaluación periódica para medir convergencia
CONVERGENCE_EVAL_EPISODES = 200

EVAL_INTERVAL_BY_MAP = {
    "4x4": 2_000,
    "8x8": 10_000,
}

ALPHA = 0.001
GAMMA = 0.99

# El umbral se aplica sobre evaluaciones greedy de la política inducida por theta
CONVERGENCE_THRESHOLD = 0.70

# Límite de pasos por episodio para evitar trayectorias infinitas en mapas grandes
# antes de que la política haya aprendido. FrozenLake ya trunca por defecto
# (100 pasos en 4x4, 200 en 8x8), pero lo mantenemos explícito por claridad.
MAX_STEPS_BY_MAP = {
    "4x4": 100,
    "8x8": 200,
}

RESULTS_DIR = Path("results_reinforce")
RESULTS_DIR.mkdir(exist_ok=True)


# =========================
# UTILIDADES DE POLÍTICA
# =========================

def softmax(x):
    """Softmax numéricamente estable sobre la última dimensión."""
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def policy_probs(theta, state):
    """Devuelve la distribución de probabilidad π(·|s) inducida por theta."""
    return softmax(theta[state])


# =========================
# EVALUACIÓN
# =========================

def evaluate_policy(
    theta,
    map_name,
    success_rate,
    seed,
    eval_episodes=EVAL_EPISODES,
    stochastic=False,
):
    """
    Evalúa la política inducida por theta.
    Por defecto usa la política greedy (argmax). Si stochastic=True,
    muestrea según softmax(theta[s]), que es la política que REINFORCE
    está optimizando realmente.
    """
    env = gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=True,
        success_rate=success_rate,
    )

    n_actions = env.action_space.n
    rng = np.random.RandomState(seed)

    wins = 0

    for ep in range(eval_episodes):
        state, _ = env.reset(seed=10_000 + seed + ep)
        done = False

        while not done:
            if stochastic:
                probs = policy_probs(theta, state)
                action = int(rng.choice(n_actions, p=probs))
            else:
                action = int(np.argmax(theta[state]))
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        wins += reward

    env.close()

    return wins / eval_episodes


# =========================
# REINFORCE
# =========================

def train_reinforce(map_name, success_rate, seed):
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

    # Parámetros de la política (tabla softmax)
    theta = np.zeros((n_states, n_actions))

    episodes = EPISODES_BY_MAP[map_name]
    eval_interval = EVAL_INTERVAL_BY_MAP[map_name]
    max_steps = MAX_STEPS_BY_MAP[map_name]

    training_success_history = []
    eval_history = []

    convergence_episode = None
    convergence_success_rate = None

    # Baseline global móvil (media exponencial del retorno por episodio)
    # Reduce mucho más la varianza que una baseline por-episodio cuando
    # la recompensa es escasa (la mayoría de retornos son 0).
    baseline = 0.0
    BASELINE_DECAY = 0.99

    start_time = time.time()

    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        done = False
        final_reward = 0

        # Buffer de la trayectoria del episodio
        states = []
        actions = []
        rewards = []

        steps = 0

        while not done and steps < max_steps:
            # Muestrear acción según la política softmax
            probs = policy_probs(theta, state)
            action = int(np.random.choice(n_actions, p=probs))

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            states.append(state)
            actions.append(action)
            rewards.append(reward)

            state = next_state
            final_reward = reward
            steps += 1

        # =====================================================
        # ACTUALIZACIÓN REINFORCE (Monte Carlo)
        # =====================================================
        # 1) Calcular retornos descontados G_t hacia atrás
        # 2) Restar baseline global móvil para reducir varianza
        # 3) Gradient ascent sobre log π(a_t|s_t)
        #    ∇θ log π(a|s) = e_a - π(·|s)
        #    => θ[s,a]   += α * (G - b) * (1 - π(a|s))
        #       θ[s,a']  -= α * (G - b) *   π(a'|s)    para a' ≠ a
        # =====================================================
        T = len(rewards)
        if T > 0:
            returns = np.zeros(T)
            G = 0.0
            for t in reversed(range(T)):
                G = rewards[t] + GAMMA * G
                returns[t] = G

            advantages = returns - baseline

            for t in range(T):
                s_t = states[t]
                a_t = actions[t]
                adv = advantages[t]

                probs = policy_probs(theta, s_t)
                # Gradient ascent vectorial sobre toda la fila theta[s_t]
                grad = -probs.copy()
                grad[a_t] += 1.0
                theta[s_t] += ALPHA * adv * grad

            # Actualizar baseline con el retorno inicial del episodio (G_0)
            baseline = BASELINE_DECAY * baseline + (1 - BASELINE_DECAY) * returns[0]

        training_success_history.append(final_reward)

        # =====================================================
        # EVALUACIÓN PERIÓDICA DE CONVERGENCIA
        # =====================================================
        # Evaluamos la política greedy (argmax) sin estocasticidad
        # de muestreo. Si supera el umbral, marcamos convergencia.
        # =====================================================
        if (ep + 1) % eval_interval == 0:
            current_eval_success = evaluate_policy(
                theta=theta,
                map_name=map_name,
                success_rate=success_rate,
                seed=seed + ep,
                eval_episodes=CONVERGENCE_EVAL_EPISODES,
            )

            eval_history.append({
                "episode": ep + 1,
                "eval_success_rate": current_eval_success,
                "eval_success_percentage": current_eval_success * 100,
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
        theta,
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
                    theta,
                    training_success_history,
                    eval_history,
                    total_time,
                    avg_time_ep,
                    convergence_ep,
                    convergence_success_rate,
                ) = train_reinforce(
                    map_name=map_name,
                    success_rate=success_rate,
                    seed=seed,
                )

                final_eval_success = evaluate_policy(
                    theta=theta,
                    map_name=map_name,
                    success_rate=success_rate,
                    seed=seed,
                    eval_episodes=EVAL_EPISODES,
                )

                result = {
                    "algorithm": "REINFORCE",
                    "map_name": map_name,
                    "success_rate_label": success_label,
                    "success_rate": success_rate,
                    "seed": seed,
                    "episodes": EPISODES_BY_MAP[map_name],
                    "alpha": ALPHA,
                    "gamma": GAMMA,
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
                    f"training_history_reinforce_{map_name}_{success_label}_seed{seed}.csv"
                )

                with open(training_history_filename, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["episode", "training_success"])
                    for i, success in enumerate(training_success_history):
                        writer.writerow([i + 1, success])

                # Historial de evaluaciones greedy periódicas
                eval_history_filename = RESULTS_DIR / (
                    f"eval_history_reinforce_{map_name}_{success_label}_seed{seed}.csv"
                )

                with open(eval_history_filename, "w", newline="") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=[
                            "episode",
                            "eval_success_rate",
                            "eval_success_percentage",
                        ],
                    )
                    writer.writeheader()
                    writer.writerows(eval_history)

                if convergence_success_rate is not None:
                    print(
                        f"    Éxito final: {final_eval_success * 100:.2f}% | "
                        f"Tiempo: {total_time:.2f}s | "
                        f"Convergencia: {convergence_ep} | "
                        f"Éxito en convergencia: "
                        f"{convergence_success_rate * 100:.2f}%"
                    )
                else:
                    print(
                        f"    Éxito final: {final_eval_success * 100:.2f}% | "
                        f"Tiempo: {total_time:.2f}s | "
                        f"Convergencia: None"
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
                "algorithm": "REINFORCE",
                "map_name": map_name,
                "success_rate_label": success_label,
                "success_rate": success_rate,
                "num_seeds": len(SEEDS),
                "episodes": EPISODES_BY_MAP[map_name],
                "alpha": ALPHA,
                "gamma": GAMMA,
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
    individual_csv = RESULTS_DIR / "reinforce_individual_results.csv"
    summary_csv = RESULTS_DIR / "reinforce_summary_results.csv"

    individual_json = RESULTS_DIR / "reinforce_individual_results.json"
    summary_json = RESULTS_DIR / "reinforce_summary_results.json"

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

def render_policy(theta, map_name="4x4", success_rate=0.9, episodes=3):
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
            action = int(np.argmax(theta[state]))
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    env.close()


if __name__ == "__main__":
    run_experiments()