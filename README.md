# FrozenLake RL Experiments

Este repositorio contiene varios experimentos de Aprendizaje por Refuerzo (Reinforcement Learning) sobre el entorno de FrozenLake. 

## Ejecutar los experimentos

Para ejecutar los distintos algoritmos implementados y generar sus respectivos resultados, simplemente debes correr cada fichero Python de manera individual.

Dependiendo del entorno virtual o configuración de tu sistema, puedes usar `python` o `python3`:

```bash
python model_based.py
python q_learning.py
python reinforce.py
python value_iteration.py
```

Cada uno de estos scripts ejecutará el experimento correspondiente y guardará los resultados en sus respectivos directorios (por ejemplo, `results_qlearning_final`, `results_reinforce`, etc.).

## Visualizar los resultados

Una vez hayas ejecutado los experimentos que te interesen y se hayan generado los datos, puedes usar el script de visualización para generar las gráficas:

```bash
python plot_results.py
```

Este script leerá los datos almacenados en las carpetas de resultados y generará las figuras correspondientes, que se guardarán en la carpeta `figures/`.
