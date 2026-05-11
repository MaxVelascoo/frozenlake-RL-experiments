import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)


# =========================
# CARGA DE DATOS
# =========================

qlearning = pd.read_csv(RESULTS_DIR / "qlearning_summary_results.csv")
value_iteration = pd.read_csv(RESULTS_DIR / "value_iteration_summary_results.csv")
direct_estimation = pd.read_csv(RESULTS_DIR / "model_based_summary_results.csv")
reinforce = pd.read_csv(RESULTS_DIR / "reinforce_summary_results.csv")


# =========================
# NORMALIZAR COLUMNAS
# =========================

reinforce_plot = pd.DataFrame({
    "algorithm": "REINFORCE",
    "map_name": reinforce["map_name"],
    "success_rate_label": reinforce["success_rate_label"],
    "success": reinforce["mean_success_percentage"],
    "time": reinforce["mean_training_time_seconds"],
})

qlearning_plot = pd.DataFrame({
    "algorithm": "Q-Learning",
    "map_name": qlearning["map_name"],
    "success_rate_label": qlearning["success_rate_label"],
    "success": qlearning["mean_success_percentage"],
    "time": qlearning["mean_training_time_seconds"],
})

value_iteration_plot = pd.DataFrame({
    "algorithm": "Iteración de valor",
    "map_name": value_iteration["map_name"],
    "success_rate_label": value_iteration["success_rate_label"],
    "success": value_iteration["mean_success_percentage"],
    "time": value_iteration["planning_time_seconds"],
})

direct_estimation_plot = pd.DataFrame({
    "algorithm": "Estimación directa",
    "map_name": direct_estimation["map_name"],
    "success_rate_label": direct_estimation["success_rate_label"],
    "success": direct_estimation["mean_success_percentage"],
    "time": direct_estimation["mean_total_training_time_seconds"],
})

df = pd.concat(
    [value_iteration_plot, direct_estimation_plot, qlearning_plot, reinforce_plot],
    ignore_index=True
)

df["configuration"] = df["map_name"] + " " + df["success_rate_label"]

configuration_order = [
    "4x4 bajo",
    "4x4 medio",
    "4x4 alto",
    "8x8 bajo",
    "8x8 medio",
    "8x8 alto",
]

algorithm_order = [
    "Iteración de valor",
    "Estimación directa",
    "Q-Learning",
    "REINFORCE",
]

df["configuration"] = pd.Categorical(
    df["configuration"],
    categories=configuration_order,
    ordered=True
)

df["algorithm"] = pd.Categorical(
    df["algorithm"],
    categories=algorithm_order,
    ordered=True
)

df = df.sort_values(["configuration", "algorithm"])


# =========================
# GRÁFICA 1: ÉXITO MEDIO
# =========================

pivot_success = df.pivot(
    index="configuration",
    columns="algorithm",
    values="success"
)

ax = pivot_success.plot(
    kind="bar",
    figsize=(11, 5),
    width=0.8
)

ax.set_xlabel("Configuración del entorno")
ax.set_ylabel("Éxito medio (%)")
ax.set_title("Comparación del porcentaje de éxito por algoritmo")
ax.set_ylim(0, 100)
ax.legend(title="Algoritmo")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(FIGURES_DIR / "success_comparison.png", dpi=300)
plt.close()


# =========================
# GRÁFICA 2: TIEMPO EN ESCALA LOGARÍTMICA
# =========================

pivot_time = df.pivot(
    index="configuration",
    columns="algorithm",
    values="time"
)

ax = pivot_time.plot(
    kind="bar",
    figsize=(11, 5),
    width=0.8,
    logy=True
)

ax.set_xlabel("Configuración del entorno")
ax.set_ylabel("Tiempo medio (s, escala logarítmica)")
ax.set_title("Comparación del tiempo de cómputo por algoritmo")
ax.legend(title="Algoritmo")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(FIGURES_DIR / "time_comparison_log.png", dpi=300)
plt.close()


print("Gráficas generadas:")
print(FIGURES_DIR / "success_comparison.png")
print(FIGURES_DIR / "time_comparison_log.png")