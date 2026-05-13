# Detección de Fraude en Transacciones Financieras

Pipeline end-to-end de **Machine Learning** para detectar transacciones fraudulentas en un dataset sintético de 500 000 operaciones. Cubre todo el ciclo: **EDA → Feature Engineering → Modelado → Evaluación**, con énfasis en métricas sensibles al costo del negocio (no solo accuracy).

## Resumen

| Aspecto | Detalle |
|---|---|
| **Dataset** | 500 000 transacciones sintéticas en USD |
| **Variable objetivo** | `is_fraud` (clasificación binaria, fuertemente desbalanceada) |
| **Modelos comparados** | Regresión Logística, Random Forest, XGBoost, LightGBM, redes neuronales |
| **Métricas clave** | Precision, Recall, F1, ROC-AUC, PR-AUC, costo esperado |
| **Técnicas de balanceo** | SMOTE, undersampling, class_weight, threshold tuning |

## Estructura

```
.
├── fraude_deteccion.ipynb   # Notebook principal del análisis completo
├── fraude_deteccion.md      # Versión Markdown (jupytext) para diff/review
├── MLfraud.ipynb            # Iteración previa con modelos clásicos
└── _build_notebook.py       # Script que genera el notebook desde plantilla
```

## Cómo correr

### 1. Conseguir el dataset

El CSV (~260 MB) no está incluido en el repo. Tienes dos opciones:

- **Generar uno sintético** con `sklearn.datasets.make_classification` o `Faker` (ver `_build_notebook.py`).
- **Bajar uno equivalente** desde Kaggle (`creditcard fraud detection`, `IEEE-CIS Fraud Detection`, etc.).

Coloca el archivo como `synthetic_fraud_data_USD.csv` en la raíz del repo o ajusta la ruta en la primera celda del notebook.

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 3. Abrir el notebook

```bash
jupyter notebook fraude_deteccion.ipynb
```

## Highlights del análisis

- **EDA con foco en desbalance**: distribuciones por clase, correlaciones, patrones temporales.
- **Feature engineering**: variables derivadas de monto, frecuencia, distancia geográfica y comportamiento del usuario.
- **Modelado iterativo**: comparación honesta de baselines vs gradient boosting vs deep learning.
- **Evaluación realista**: métricas de costo (no solo F1), curvas PR (no solo ROC), análisis de threshold óptimo.
- **Interpretabilidad**: SHAP para explicar predicciones individuales y globales.

## Tecnologías

- **Python 3.10+**
- **pandas, NumPy** — manipulación de datos
- **scikit-learn** — modelos clásicos y métricas
- **XGBoost, LightGBM** — gradient boosting
- **imbalanced-learn** — técnicas de balanceo
- **matplotlib, seaborn** — visualización
- **SHAP** — explicabilidad
- **Jupyter** — entorno de análisis

## Licencia

MIT
