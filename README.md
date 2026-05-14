# Práctica 2 - Modelado

Este repositorio contiene la parte de modelado de la Práctica 2 de la asignatura de Modelización de Datos.

El objetivo principal es construir un flujo completo de modelado para detección de impago, incorporando:

1. Optimización automática de hiperparámetros con Optuna.
2. Comparación entre modelos balanceados y no balanceados.
3. Diagnóstico de calibración de probabilidades.
4. Medida de incertidumbre mediante intervalos de probabilidad.
5. Política de derivación a un agente humano.
6. Persistencia del modelo final para ser utilizado posteriormente por una API.

---

## Estructura del repositorio


```text
practica2-modelado/
│
├── data/
│   ├── df_train_small.csv
│   ├── df_test_small.csv
│   ├── variables_withExperts.xlsx
│   └── variables_withoutExperts.xlsx
│
├── artifacts/
│   ├── preprocessor.pkl
│   ├── filter.pkl
│   ├── practica2_model.pkl
│   └── feature_schema.json
│
├── notebooks/
│   └── practica2_notebook.ipynb
│
├── src/
│   ├── preprocessing/
│   │   └── base_preprocessing.py
│   ├── filtering/
│   │   └── base_filtering.py
│   └── modeling/
│       └── practica2_model.py
│
├── pyproject.toml
├── uv.lock
└── README.md
```


---

## Datos y artefactos utilizados

La práctica parte de los artefactos generados en la Práctica 1:

- `preprocessor.pkl`: objeto de preprocesamiento ya ajustado.
- `filter.pkl`: objeto de filtrado de variables ya ajustado.

Estos objetos se cargan directamente con `joblib.load` y se aplican mediante `.transform()`. No se vuelve a ajustar ni el preprocesador ni el filtro.

Los datasets utilizados son:

- `data/df_train_small.csv`
- `data/df_test_small.csv`

La variable objetivo es:

```text
loan_status
```

donde:

```text
Fully Paid  → 0
Charged Off → 1
```

---

## Entorno de ejecución

El proyecto utiliza `uv` como gestor de dependencias.

Para instalar las dependencias desde la raíz del repositorio:

```bash
uv sync
```

Si fuera necesario reconstruir el entorno desde cero, se pueden instalar las dependencias principales con:

```bash
uv add pandas numpy scikit-learn matplotlib joblib openpyxl optuna catboost feature-engine skrub sentence-transformers ipykernel
```

Para registrar el kernel de Jupyter:

```bash
uv run python -m ipykernel install --user --name practica2-modelado --display-name "Python practica2-modelado"
```

Después, en VS Code o Jupyter, se debe seleccionar el kernel:

```text
Python practica2-modelado
```

---

## Ejecución del notebook

El notebook principal se encuentra en:

```text
notebooks/practica2_notebook.ipynb
```

Para reproducir la práctica:

1. Abrir el notebook en VS Code o Jupyter.
2. Seleccionar el kernel `Python practica2-modelado`.
3. Ejecutar todas las celdas en orden.

En VS Code puede ejecutarse con la opción:

```text
Jupyter: Restart Kernel and Run All Cells
```

o pulsando el botón:

```text
Ejecutar todo
```

---

## Modelos entrenados

Se optimizan dos modelos de clasificación:

1. `CatBoostClassifier`
2. `HistGradientBoostingClassifier`

Para cada modelo se entrenan dos versiones:

- Sin tratamiento del desbalanceo.
- Con tratamiento del desbalanceo.

En total se comparan cuatro modelos:

```text
CatBoost_no_balanceado
CatBoost_balanceado
HGB_no_balanceado
HGB_balanceado
```

La optimización de hiperparámetros se realiza con Optuna, usando:

- `TPESampler`
- `HyperbandPruner`
- métrica objetivo: `Log Loss`

Se utiliza `Log Loss` porque penaliza probabilidades mal asignadas y permite valorar tanto la capacidad predictiva como la calidad probabilística del modelo.

---

## Métricas calculadas

Para cada modelo se calculan las siguientes métricas sobre test:

- Accuracy
- Precision
- Recall
- F1
- MCC
- ROC-AUC
- PR-AUC
- Log Loss
- Brier Score
- Expected Calibration Error

El modelo ganador se selecciona atendiendo principalmente al menor valor de `Log Loss`.

---

## Calibración

Después de seleccionar el modelo ganador, se realiza un diagnóstico de calibración mediante:

- Reliability diagram
- Log Loss
- Brier Score
- Expected Calibration Error

Se comparan tres opciones:

1. Modelo sin calibrar.
2. Calibración mediante `sigmoid`.
3. Calibración mediante `isotonic`.

En función de los resultados obtenidos, se decide no aplicar calibración final, ya que no se observa una mejora clara y simultánea en Log Loss, Brier Score y ECE.

---

## Incertidumbre y derivación a agente

Para medir la incertidumbre de cada predicción se utiliza un ensemble bootstrap.

El procedimiento consiste en entrenar varios modelos sobre muestras bootstrap del conjunto de entrenamiento y obtener, para cada observación, varias probabilidades estimadas.

A partir de estas probabilidades se construye un intervalo:

```text
[p_low, p_high]
```

La anchura del intervalo se calcula como:

```text
p_high - p_low
```

La política de derivación es:

```text
si p_high - p_low > 0.2  → decision = "agent"
si p_high - p_low <= 0.2 → decision = "auto"
```

Este enfoque proporciona una medida empírica de incertidumbre individual. No se trata de conformal prediction puro, ya que no proporciona una garantía formal de cobertura marginal, pero permite construir una política práctica de derivación a agente.

---

## Artefactos generados

Al final del notebook se generan los siguientes archivos:

```text
artifacts/practica2_model.pkl
artifacts/feature_schema.json
```

El archivo `practica2_model.pkl` contiene el objeto final del modelo, con los métodos:

```python
predict(X)
predict_proba(X)
predict_interval(X)
predict_with_decision(X)
```

El archivo `feature_schema.json` contiene información sobre:

- columnas originales,
- columnas procesadas,
- variable objetivo,
- clase positiva,
- modelo seleccionado,
- umbral de clasificación,
- umbral de incertidumbre,
- método usado para construir intervalos.

---

## Ejemplo de uso del modelo guardado

```python
import joblib

model = joblib.load("artifacts/practica2_model.pkl")

predicciones = model.predict_with_decision(X_test.iloc[:5])

print(predicciones)
```

La salida tiene la forma:

```text
p_default | p_low | p_high | decision | reason
```

donde:

- `p_default`: probabilidad estimada de impago.
- `p_low`: límite inferior del intervalo.
- `p_high`: límite superior del intervalo.
- `decision`: `"auto"` o `"agent"`.
- `reason`: motivo de la decisión.

---

## Reproducibilidad

Se fija la semilla aleatoria:

```python
RANDOM_STATE = 42
```

El entorno queda definido mediante:

```text
pyproject.toml
uv.lock
```

Esto permite reproducir la ejecución en local usando `uv`.

---

## Resultado final

El notebook genera un modelo final listo para ser consumido por el segundo repositorio de la práctica, correspondiente a la API local con FastAPI.

El flujo final es:

```text
datos crudos
→ preprocessor.transform
→ filter.transform
→ practica2_model.predict_proba
→ practica2_model.predict_interval
→ decisión auto/agent
```