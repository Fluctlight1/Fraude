---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.2
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Detección de Fraude en Transacciones Financieras
## Análisis completo: EDA → Feature Engineering → Modelado → Evaluación

**Dataset:** `synthetic_fraud_data_USD.csv` — 500 000 transacciones sintéticas
**Variable objetivo:** `is_fraud` (clasificación binaria)
**Toolkit:** `/home/aether/Data-Science/Python/python-utils`



## 0. Configuración e Importaciones

```python
vvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

vvvvvvvvvv
vvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv
vvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvvv

```

## 1. Carga y Exploración Inicial

Se carga el dataset y se realiza una inspección general para comprender su estructura,
dimensiones y calidad de los datos antes de cualquier transformación.


```python
df = pd.read_csv(DATA_PATH)
print(f"Dimensiones: {df.shape[0]:,} filas × {df.shape[1]} columnas")
df.head(3)

```

```python
# Vista general de tipos y valores no nulos
df.info(memory_usage="deep", show_counts=True)

```

```python
# Conteo por tipo semántico
tipos_df["tipo"].value_counts().to_frame("cantidad")

```

## 3. Estadísticos Descriptivos

Estadísticos extendidos para todas las variables numéricas: media, desviación estándar,
coeficiente de variación, asimetría, curtosis e IQR.


```python
desc_df = describe_extended(df, numeric_only=True, verbose=True)

```

## 4. Análisis de Valores Faltantes

Se verifica si existen columnas con datos ausentes y se estima su impacto.


```python
miss_df = missing_report(df, verbose=True)

```

## 5. Variable Objetivo: `is_fraud`

La variable objetivo indica si una transacción es fraudulenta (`True`) o legítima (`False`).
Se analiza el desbalance de clases, factor crítico en problemas de detección de fraude.


```python
imb_df = imbalance_report(df["is_fraud"].astype(int).values, verbose=True)

fig, ax = plt.subplots(figsize=(6, 4))
colors = ["#4C72B0", "#DD5555"]
ax.bar(["Legítima (0)", "Fraude (1)"],
       imb_df["count"].values,
       color=colors, edgecolor="white", width=0.5)
for i, (cnt, pct) in enumerate(zip(imb_df["count"], imb_df["ratio_%"])):
    ax.text(i, cnt + 3000, f"{cnt:,}\n({pct:.1f}%)", ha="center", fontsize=10)
ax.set_title("Distribución de la Variable Objetivo", fontsize=13)
ax.set_ylabel("Número de transacciones")
ax.set_ylim(0, imb_df["count"].max() * 1.18)
plt.tight_layout()
plt.show()
print(f"\nRatio de desbalance: {imb_df['imbalance_ratio'].max():.2f}:1 (legítima:fraude)")

```

## 6. Feature Engineering

Se realizan las siguientes transformaciones previas al modelado:

1. **Parseo de `velocity_last_hour`**: columna con diccionario serializado → 5 variables numéricas
2. **Extracción de `timestamp`**: día de la semana, mes y día del mes
3. **Frecuencia de `card_number`**: número de transacciones por tarjeta (frecuency encoding)
4. **Eliminación de columnas** irrelevantes o con data leakage estructural


```python
# ── 6.1 Parseo de velocity_last_hour ────────────────────────────────────────
def parse_velocity(s):
    try:
        return ast.literal_eval(s)
    except Exception:
        return {}

vel = df["velocity_last_hour"].apply(parse_velocity).apply(pd.Series)
vel.columns = [f"vel_{c}" for c in vel.columns]
print("Columnas extraídas de velocity_last_hour:")
print(vel.columns.tolist())
vel.head(3)

```

```python
# ── 6.2 Features de timestamp ────────────────────────────────────────────────
# Se usa format='ISO8601' porque algunos timestamps incluyen microsegundos y otros no
df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
df["tx_day_of_week"] = df["timestamp"].dt.dayofweek   # 0=lun, 6=dom
df["tx_month"]       = df["timestamp"].dt.month
df["tx_day"]         = df["timestamp"].dt.day

print("Features de timestamp generadas:", ["tx_day_of_week", "tx_month", "tx_day"])

```

```python
# ── 6.3 Frequency encoding de card_number ───────────────────────────────────
card_freq = df["card_number"].map(df["card_number"].value_counts())
df["card_freq"] = card_freq
print(f"card_freq — media: {card_freq.mean():.1f}  |  rango: [{card_freq.min()}, {card_freq.max()}]")

```

```python
# ── 6.4 Construcción del DataFrame limpio ────────────────────────────────────
DROP_COLS = [
    "Unnamed: 0.1", "Unnamed: 0",   # índices duplicados
    "transaction_id",                 # ID única, sin poder predictivo
    "customer_id",                    # ID única
    "card_number",                    # reemplazada por card_freq
    "timestamp",                      # reemplazada por features temporales
    "device_fingerprint",             # hash, demasiados únicos
    "ip_address",                     # texto libre, alta cardinalidad
    "velocity_last_hour",             # reemplazada por vel_*
    "mean1", "std1",                  # columnas redundantes (mean/std ya existen)
]

df_clean = pd.concat([df.drop(columns=DROP_COLS), vel], axis=1)
print(f"Dimensiones después de limpieza: {df_clean.shape}")
print(f"Columnas finales ({df_clean.shape[1]}):")
print(df_clean.columns.tolist())

```

## 7. Análisis Exploratorio Post-Limpieza

### 7.1 Distribuciones de variables numéricas clave


```python
NUM_COLS_PLOT = [
    "amount", "amoun1", "distance_from_home", "transaction_hour",
    "vel_num_transactions", "vel_total_amount", "vel_unique_merchants",
    "vel_max_single_amount", "card_freq", "amoun_zscore", "cardNum_zscore"
]
fig = plot_distributions_grid(df_clean, cols=NUM_COLS_PLOT, ncols=3,
                              kind="hist", kde=True, figsize_per_plot=(5, 3))
plt.suptitle("Distribuciones — Variables Numéricas Clave", fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

```

### 7.2 Distribución del monto por clase

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Monto en USD por clase (violin)
df_plot = df_clean[["amoun1", "is_fraud"]].copy()
df_plot["is_fraud"] = df_plot["is_fraud"].map({True: "Fraude", False: "Legítima"})
sns.violinplot(data=df_plot, x="is_fraud", y="amoun1",
               palette={"Fraude": "#DD5555", "Legítima": "#4C72B0"},
               ax=axes[0], cut=0)
axes[0].set_title("Monto USD por Clase", fontsize=12)
axes[0].set_xlabel("")
axes[0].set_ylabel("Monto (USD)")

# Z-score del monto por clase
df_z = df_clean[["amoun_zscore", "is_fraud"]].copy()
df_z["is_fraud"] = df_z["is_fraud"].map({True: "Fraude", False: "Legítima"})
sns.boxplot(data=df_z, x="is_fraud", y="amoun_zscore",
            palette={"Fraude": "#DD5555", "Legítima": "#4C72B0"},
            ax=axes[1], flierprops=dict(marker=".", alpha=0.3, ms=3))
axes[1].set_title("Z-score del Monto por Clase", fontsize=12)
axes[1].set_xlabel("")

plt.suptitle("Análisis del Monto por Clase", fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

```

### 7.3 Variables categóricas: tasa de fraude por categoría

```python
CAT_ANALYSIS = ["merchant_category", "merchant_type", "country",
                "card_type", "channel", "device", "currency"]

n_cols = 3
n_rows = int(np.ceil(len(CAT_ANALYSIS) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(6 * n_cols, 4 * n_rows))
axes = axes.flatten()

for i, col in enumerate(CAT_ANALYSIS):
    fraud_rate = (
        df_clean.groupby(col)["is_fraud"]
        .apply(lambda x: x.astype(int).mean() * 100)
        .sort_values(ascending=False)
    )
    axes[i].bar(fraud_rate.index, fraud_rate.values,
                color="#DD5555", alpha=0.85, edgecolor="white")
    axes[i].set_title(f"Tasa de fraude por {col}", fontsize=10)
    axes[i].set_ylabel("% Fraude")
    axes[i].tick_params(axis="x", rotation=30, labelsize=8)
    for bar, val in zip(axes[i].patches, fraud_rate.values):
        axes[i].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.3,
                     f"{val:.1f}%", ha="center", fontsize=7)

for j in range(len(CAT_ANALYSIS), len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Tasa de Fraude (%) por Variable Categórica", fontsize=13, y=1.01)
plt.tight_layout()
plt.show()

```

### 7.4 Variables booleanas: tasa de fraude

```python
BOOL_COLS = ["card_present", "high_risk_merchant", "weekend_transaction"]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col in zip(axes, BOOL_COLS):
    rates = (df_clean.groupby(col)["is_fraud"]
             .apply(lambda x: x.astype(int).mean() * 100)
             .reset_index())
    rates.columns = [col, "pct_fraude"]
    rates[col] = rates[col].map({True: "Sí", False: "No"})
    colors = ["#4C72B0", "#DD5555"] if rates[col].tolist() == ["No", "Sí"] else ["#DD5555", "#4C72B0"]
    bars = ax.bar(rates[col], rates["pct_fraude"],
                  color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, rates["pct_fraude"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", fontsize=11)
    ax.set_title(col, fontsize=11)
    ax.set_ylabel("% Fraude")
    ax.set_ylim(0, rates["pct_fraude"].max() * 1.25)

plt.suptitle("Tasa de Fraude por Variable Booleana", fontsize=13)
plt.tight_layout()
plt.show()

```

## 8. Correlaciones

Mapa de calor con las correlaciones de Spearman entre variables numéricas (incluyendo `is_fraud`).
Se usa Spearman por la presencia de distribuciones asimétricas y variables ordinales.


```python
NUM_CORR_COLS = [
    "amount", "amoun1", "tipo_cambio_usd", "amoun_zscore", "cardNum_zscore",
    "distance_from_home", "transaction_hour", "tx_day_of_week", "tx_month",
    "vel_num_transactions", "vel_total_amount", "vel_unique_merchants",
    "vel_unique_countries", "vel_max_single_amount", "card_freq",
    "card_present", "high_risk_merchant", "weekend_transaction", "is_fraud"
]

corr_df = df_clean[NUM_CORR_COLS].copy()
corr_df["is_fraud"] = corr_df["is_fraud"].astype(int)
corr_df["card_present"] = corr_df["card_present"].astype(int)
corr_df["high_risk_merchant"] = corr_df["high_risk_merchant"].astype(int)
corr_df["weekend_transaction"] = corr_df["weekend_transaction"].astype(int)

fig, ax = plt.subplots(figsize=(14, 11))
plot_heatmap(corr_df, method="spearman", annot=True,
             mask_upper=True, ax=ax,
             title="Correlaciones de Spearman (variables numéricas + objetivo)")
plt.tight_layout()
plt.show()

```

```python
# Top correlaciones con is_fraud
corr_with_target = (
    corr_df.corr(method="spearman")["is_fraud"]
    .drop("is_fraud")
    .abs()
    .sort_values(ascending=False)
)
print("Top 10 correlaciones (|Spearman|) con is_fraud:")
print(corr_with_target.head(10).round(4).to_string())

```

## 9. Detección de Outliers

Se aplican IQR y Z-score sobre las variables numéricas clave.
El análisis por IQR y Z-score identifica outliers univariados por columna.


```python
OUTLIER_COLS = [
    "amount", "amoun1", "distance_from_home",
    "vel_num_transactions", "vel_total_amount", "vel_max_single_amount",
    "card_freq", "amoun_zscore", "cardNum_zscore"
]

outlier_df = outlier_report(
    df_clean,
    cols=OUTLIER_COLS,
    iqr_k=1.5,
    zscore_thr=3.0,
    iforest_contamination=0.05,
    verbose=True
)

```

```python
# Porcentaje de outliers (IQR) por variable — gráfico
fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(outlier_df.index, outlier_df["IQR_%"],
        color="#4C72B0", alpha=0.85, edgecolor="white")
ax.set_xlabel("% de filas marcadas como outlier (IQR k=1.5)")
ax.set_title("Outliers por variable — Método IQR")
for bar in ax.patches:
    ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.1f}%", va="center", fontsize=9)
plt.tight_layout()
plt.show()

```

## 10. Preprocesamiento y Codificación

Se define el pipeline de codificación para variables categóricas y booleanas:

| Tipo | Columnas | Estrategia |
|------|----------|-----------|
| Target Encoding OOF | `merchant` | Evita data leakage; alta cardinalidad |
| One-Hot Encoding | `merchant_category`, `merchant_type`, `currency`, `country`, `city`, `city_size`, `card_type`, `device`, `channel` | Baja/media cardinalidad |
| Boolean → int | `card_present`, `high_risk_merchant`, `weekend_transaction` | Conversión directa |
| Numéricas | resto | Sin transformación (árboles) / StandardScaler (LR) |


```python
# ── Separación de X e y ──────────────────────────────────────────────────────
TARGET = "is_fraud"
y = df_clean[TARGET].astype(int)
X = df_clean.drop(columns=[TARGET])

# ── Variables categóricas ─────────────────────────────────────────────────────
OHE_COLS = [
    "merchant_category", "merchant_type", "currency", "country",
    "city", "city_size", "card_type", "device", "channel"
]
TE_COLS = ["merchant"]        # target encoding por alta cardinalidad
BOOL_COLS_FIN = ["card_present", "high_risk_merchant", "weekend_transaction"]

print(f"Total de características en X antes de encoding: {X.shape[1]}")
print(f"  - Categóricas OHE : {len(OHE_COLS)}")
print(f"  - Target Encoding : {len(TE_COLS)}")
print(f"  - Booleanas       : {len(BOOL_COLS_FIN)}")

```

```python
# ── Train / Test split (estratificado) ──────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
print(f"Train: {X_train.shape[0]:,} filas  |  Test: {X_test.shape[0]:,} filas")
print(f"Fraude en train: {y_train.mean()*100:.2f}%  |  en test: {y_test.mean()*100:.2f}%")

```

```python
# ── Target Encoding OOF en train; aplicar mapping en test ────────────────────
X_train_te, te_meta = target_encode(
    X_train.reset_index(drop=True),
    cols=TE_COLS,
    target=y_train.reset_index(drop=True),
    cv=5, smooth=10.0, random_state=SEED
)
global_mean_te = te_meta["global_mean"]
te_mappings    = te_meta["mappings"]

# Aplicar mapping en test (sin refit para evitar leakage)
X_test_te = X_test.copy().reset_index(drop=True)
for col in TE_COLS:
    X_test_te[col] = X_test_te[col].map(te_mappings[col]).fillna(global_mean_te)

print("Target Encoding aplicado. Ejemplo — 'merchant' (train):")
print(X_train_te["merchant"].describe())

```

```python
# ── One-Hot Encoding ──────────────────────────────────────────────────────────
X_train_ohe, ohe_enc = onehot_encode(X_train_te, cols=OHE_COLS, drop="first")
X_test_ohe  = X_test_te.drop(columns=OHE_COLS).join(
    pd.DataFrame(
        ohe_enc.transform(X_test_te[OHE_COLS]),
        columns=ohe_enc.get_feature_names_out(OHE_COLS),
        index=X_test_te.index
    )
)
print(f"Dimensiones tras OHE — train: {X_train_ohe.shape}  |  test: {X_test_ohe.shape}")

```

```python
# ── Booleanas → int ───────────────────────────────────────────────────────────
for col in BOOL_COLS_FIN:
    X_train_ohe[col] = X_train_ohe[col].astype(int)
    X_test_ohe[col]  = X_test_ohe[col].astype(int)

# Verificar que no queden columnas no numéricas
non_num = X_train_ohe.select_dtypes(exclude="number").columns.tolist()
if non_num:
    print(f"Columnas no numéricas restantes: {non_num}")
    X_train_ohe = X_train_ohe.drop(columns=non_num)
    X_test_ohe  = X_test_ohe.drop(columns=non_num)
else:
    print("Todas las columnas son numéricas. Dataset listo para modelado.")

print(f"Dimensiones finales — train: {X_train_ohe.shape}  |  test: {X_test_ohe.shape}")
FEATURE_NAMES = X_train_ohe.columns.tolist()

```

## 11. Construcción de Modelos

Se entrenan dos modelos sobre el conjunto de entrenamiento:

- **Modelo 1 — Regresión Logística** (baseline): rápido, interpretable, requiere escalado
- **Modelo 2 — Random Forest** (principal): robusto ante outliers, no requiere escalado,
  maneja desbalance con `class_weight='balanced'`

El desbalance de clases (~4:1) se maneja con pesos de clase en ambos modelos.


```python
# Pesos de clase para el desbalance
cw = get_class_weights(y_train.values)
print("Pesos de clase:", cw)

```

### 11.1 Regresión Logística (baseline)

```python
# Pipeline con escalado estándar + LR
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED,
        n_jobs=-1,
        C=0.1
    ))
])

lr_pipe.fit(X_train_ohe, y_train)
y_pred_lr  = lr_pipe.predict(X_test_ohe)
y_proba_lr = lr_pipe.predict_proba(X_test_ohe)

print("Regresión Logística entrenada.")

```

### 11.2 Random Forest

```python
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=SEED
)

rf.fit(X_train_ohe, y_train)
y_pred_rf  = rf.predict(X_test_ohe)
y_proba_rf = rf.predict_proba(X_test_ohe)

print("Random Forest entrenado.")

```

## 12. Validación Cruzada Estratificada

Se compara el rendimiento de LR y Random Forest mediante validación cruzada
estratificada (5-fold) sobre el conjunto de entrenamiento, reportando múltiples métricas.
Se usa AUC-ROC como métrica principal dado el desbalance de clases.


```python
import numpy as np

cv_scores_lr = run_cv(
    lr_pipe,
    X_train_ohe.values, y_train.values,
    cv_strategy="stratified",
    n_splits=5,
    scoring={"roc_auc": "roc_auc", "f1": "f1", "balanced_acc": "balanced_accuracy"},
    verbose=True
)

```

```python
cv_scores_rf = run_cv(
    rf,
    X_train_ohe.values, y_train.values,
    cv_strategy="stratified",
    n_splits=5,
    scoring={"roc_auc": "roc_auc", "f1": "f1", "balanced_acc": "balanced_accuracy"},
    verbose=True
)

```

```python
# Comparación estadística (Wilcoxon) sobre AUC-ROC
compare_cv_results({
    "Logistic Regression": cv_scores_lr["test_roc_auc"].values,
    "Random Forest"       : cv_scores_rf["test_roc_auc"].values,
}, verbose=True)

```

```python
# Diagnóstico bias-varianza para Random Forest
cv_bias_variance(
    train_scores=cv_scores_rf["train_roc_auc"].values,
    test_scores =cv_scores_rf["test_roc_auc"].values,
    metric_name="AUC-ROC"
)

```

## 13. Optimización de Hiperparámetros — Random Forest

Se aplica Random Search con validación cruzada interna (5-fold) sobre el RF,
optimizando `f1_macro` como métrica para balancear precision y recall.


```python
from scipy.stats import randint

param_distributions = {
    "n_estimators"   : [200, 300, 400],
    "max_depth"      : [10, 20, 30, None],
    "min_samples_leaf": randint(1, 15),
    "max_features"   : ["sqrt", "log2", 0.3, 0.5],
    "min_samples_split": randint(2, 15),
}

rf_base = RandomForestClassifier(
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=SEED
)

rs, rs_df = random_search(
    rf_base,
    param_distributions,
    X=X_train_ohe.values,
    y=y_train.values,
    n_iter=30,
    cv=5,
    verbose=True
)

print("\nTop 5 configuraciones por f1_macro:")
top_cols = [c for c in rs_df.columns if "mean_test" in c or "param_" in c]
print(rs_df[top_cols].head(5).to_string(index=False))

```

```python
# Reentrenar con los mejores hiperparámetros
rf_best = rs.best_estimator_
rf_best.fit(X_train_ohe, y_train)
y_pred_best  = rf_best.predict(X_test_ohe)
y_proba_best = rf_best.predict_proba(X_test_ohe)

print("\nMejores hiperparámetros:")
for k, v in rs.best_params_.items():
    print(f"  {k}: {v}")

```

## 14. Evaluación Final

Se reportan más de 20 métricas con intervalos de confianza al 95% (bootstrap)
para cada modelo sobre el conjunto de prueba independiente.



### 14.1 Regresión Logística — métricas en test

```python
metrics_lr = classification_report_extended(
    y_true=y_test.values,
    y_pred=y_pred_lr,
    y_proba=y_proba_lr,
    n_boot=500, alpha=0.05,
    average="binary",
    verbose=True
)

```

### 14.2 Random Forest (base) — métricas en test

```python
metrics_rf = classification_report_extended(
    y_true=y_test.values,
    y_pred=y_pred_rf,
    y_proba=y_proba_rf,
    n_boot=500, alpha=0.05,
    average="binary",
    verbose=True
)

```

### 14.3 Random Forest (optimizado) — métricas en test

```python
metrics_best = classification_report_extended(
    y_true=y_test.values,
    y_pred=y_pred_best,
    y_proba=y_proba_best,
    n_boot=500, alpha=0.05,
    average="binary",
    verbose=True
)

```

### 14.4 Comparación de modelos

```python
key_metrics = ["Accuracy", "Balanced Acc.", "F1", "Precision", "Recall", "MCC", "AUC-ROC"]

compare_df = pd.DataFrame({
    "Métrica": key_metrics,
    "LR (baseline)": [
        metrics_lr.set_index("metric").loc[m, "value"]
        for m in key_metrics if m in metrics_lr["metric"].values
    ],
    "RF (base)": [
        metrics_rf.set_index("metric").loc[m, "value"]
        for m in key_metrics if m in metrics_rf["metric"].values
    ],
    "RF (optimizado)": [
        metrics_best.set_index("metric").loc[m, "value"]
        for m in key_metrics if m in metrics_best["metric"].values
    ],
}).set_index("Métrica").round(4)

print("\n=== Comparación de Modelos en Test ===")
print(compare_df.to_string())

```

## 15. Visualizaciones de Evaluación

### 15.1 Curvas ROC y Precision-Recall


```python
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# ROC — todos los modelos
from sklearn import metrics as skm

for label, proba, color in [
    ("Logistic Regression", y_proba_lr[:, 1],   "#4C72B0"),
    ("Random Forest",       y_proba_rf[:, 1],   "#55A868"),
    ("RF Optimizado",       y_proba_best[:, 1], "#DD5555"),
]:
    fpr, tpr, _ = skm.roc_curve(y_test, proba)
    auc = skm.roc_auc_score(y_test, proba)
    axes[0].plot(fpr, tpr, lw=2, color=color, label=f"{label} (AUC={auc:.4f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("FPR")
axes[0].set_ylabel("TPR")
axes[0].set_title("Curva ROC — Comparación de Modelos")
axes[0].legend(loc="lower right", fontsize=9)

# PR — todos los modelos
baseline_pr = y_test.mean()
for label, proba, color in [
    ("Logistic Regression", y_proba_lr[:, 1],   "#4C72B0"),
    ("Random Forest",       y_proba_rf[:, 1],   "#55A868"),
    ("RF Optimizado",       y_proba_best[:, 1], "#DD5555"),
]:
    prec, rec, _ = skm.precision_recall_curve(y_test, proba)
    ap = skm.average_precision_score(y_test, proba)
    axes[1].plot(rec, prec, lw=2, color=color, label=f"{label} (AP={ap:.4f})")

axes[1].axhline(y=baseline_pr, color="gray", linestyle="--", lw=1,
                label=f"Baseline = {baseline_pr:.3f}")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Curva Precision-Recall — Comparación de Modelos")
axes[1].legend(loc="upper right", fontsize=9)

plt.tight_layout()
plt.show()

```

### 15.2 Matrices de Confusión

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, y_pred, title in [
    (axes[0], y_pred_lr,   "Regresión Logística"),
    (axes[1], y_pred_rf,   "Random Forest (base)"),
    (axes[2], y_pred_best, "RF Optimizado"),
]:
    plot_confusion_matrix(y_test.values, y_pred,
                          normalize="true", ax=ax,
                          title=f"{title}\n(normalizada por fila)")

plt.tight_layout()
plt.show()

```

### 15.3 Importancia de Variables — RF Optimizado

```python
fig, ax = plt.subplots(figsize=(9, 8))
plot_feature_importance(
    importance=rf_best.feature_importances_,
    feature_names=FEATURE_NAMES,
    top_n=20,
    ax=ax,
    title="Top 20 Variables más Importantes — RF Optimizado"
)
plt.tight_layout()
plt.show()

```

```python
# Top 20 importancias en tabla
fi_df = (
    pd.DataFrame({
        "feature": FEATURE_NAMES,
        "importance": rf_best.feature_importances_
    })
    .sort_values("importance", ascending=False)
    .head(20)
    .reset_index(drop=True)
)
fi_df["importance_%"] = (fi_df["importance"] * 100).round(3)
fi_df

```

## 16. Análisis del Umbral de Clasificación

En detección de fraude, el umbral por defecto (0.5) puede no ser el óptimo.
Se analiza cómo varían Precision, Recall y F1 en función del umbral para el RF optimizado.


```python
thresholds = np.linspace(0.05, 0.95, 100)
precisions, recalls, f1s = [], [], []

proba_best_pos = y_proba_best[:, 1]
for thr in thresholds:
    y_pred_thr = (proba_best_pos >= thr).astype(int)
    p = skm.precision_score(y_test, y_pred_thr, zero_division=0)
    r = skm.recall_score(y_test, y_pred_thr, zero_division=0)
    f = skm.f1_score(y_test, y_pred_thr, zero_division=0)
    precisions.append(p)
    recalls.append(r)
    f1s.append(f)

best_thr_idx = np.argmax(f1s)
best_thr = thresholds[best_thr_idx]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(thresholds, precisions, label="Precision", lw=2, color="#4C72B0")
ax.plot(thresholds, recalls,   label="Recall",    lw=2, color="#DD8452")
ax.plot(thresholds, f1s,       label="F1",        lw=2, color="#55A868")
ax.axvline(x=best_thr, color="red", linestyle="--", lw=1.5,
           label=f"Umbral óptimo F1 = {best_thr:.2f}")
ax.set_xlabel("Umbral de clasificación")
ax.set_ylabel("Score")
ax.set_title("Precision, Recall y F1 vs Umbral — RF Optimizado")
ax.legend()
plt.tight_layout()
plt.show()

print(f"Umbral óptimo (F1): {best_thr:.2f}")
print(f"  Precision: {precisions[best_thr_idx]:.4f}")
print(f"  Recall   : {recalls[best_thr_idx]:.4f}")
print(f"  F1       : {f1s[best_thr_idx]:.4f}")

```

```python
# Evaluación con el umbral óptimo
y_pred_opt_thr = (proba_best_pos >= best_thr).astype(int)

print(f"=== Evaluación con umbral óptimo ({best_thr:.2f}) ===")
metrics_opt = classification_report_extended(
    y_true=y_test.values,
    y_pred=y_pred_opt_thr,
    y_proba=y_proba_best,
    n_boot=500, alpha=0.05,
    average="binary",
    verbose=True
)

```

## 18. Diagnóstico de Overfitting

Verificamos formalmente si el RF optimizado memoriza los datos de entrenamiento
o generaliza a transacciones nuevas. Combinamos cuatro herramientas:

1. `train_test_gap` — diferencia rápida en holdout.
2. `cv_overfitting_report` — train vs test fold a fold con diagnóstico.
3. `validation_curve` — punto óptimo de un hiperparámetro clave.
4. `permutation_test_score` — ¿aprende señal real o solo memoriza ruido?



### 18.1 Brecha train-test del RF optimizado


```python
diag_rf = train_test_gap(
    rf_best,
    X_train_ohe, y_train.values,
    X_test_ohe,  y_test.values,
    scoring='average_precision',
    fit=False,
)
print(f'Severidad: {diag_rf.severity}')
```

### 18.2 Reporte completo con CV (3 folds para velocidad)


```python
# Para acelerar la CV reducimos un poco los árboles
rf_quick = RandomForestClassifier(
    n_estimators=100, max_depth=12, min_samples_leaf=10,
    class_weight='balanced_subsample', n_jobs=-1, random_state=SEED,
)

cv_over = cv_overfitting_report(
    rf_quick, X_train_ohe, y_train.values,
    cv=3, stratified=True,
    scoring=['average_precision', 'f1'],
)
```

### 18.3 Curva de validación — `max_depth`

Punto donde train sigue subiendo pero validación se estabiliza o cae →
profundidad óptima.


```python
depth_range = [3, 6, 10, 15, 20, None]

vc_df = validation_curve(
    rf_quick, X_train_ohe, y_train.values,
    param_name='max_depth',
    param_range=depth_range,
    cv=3,
    scoring='average_precision',
)

vc_plot = vc_df.copy()
vc_plot['param_value'] = vc_plot['param_value'].apply(lambda v: 25 if v is None else v)
fig = plot_validation_curve(vc_plot, param_name='max_depth (None=25)',
                            scoring='AP')
plt.show()
```

### 18.4 Prueba de permutaciones

Si la distribución de scores con etiquetas barajadas está muy alejada del
score real → el modelo aprende patrones reales (no ruido).


```python
perm = permutation_test_score(
    rf_quick, X_train_ohe, y_train.values,
    cv=3,
    scoring='average_precision',
    n_permutations=15,           # subir a 100+ para producción
    random_state=SEED,
)
fig = plot_permutation_distribution(perm)
plt.show()
```

### 18.5 Conclusión del análisis de overfitting

Combina los cuatro resultados:
- Si el gap del RF optimizado es **leve o ninguno**, el modelo generaliza.
- La curva de validación apunta al `max_depth` que minimiza overfitting.
- La prueba de permutaciones confirma que el modelo aprende **señal real**
  y no ruido (p ≪ 0.05).



## 19. Detección de Bias en Variables Categóricas

`diagnostics.bias` cuantifica si el modelo trata distinto a subgrupos de una
variable sensible. Para fraude evaluamos `country` y `card_type`: no queremos
que ciertos países o tipos de tarjeta sufran tasas desproporcionadas de
falsos positivos.

| Métrica | Idea | Umbral típico |
|---|---|---|
| Disparate Impact (regla 4/5) | Ratio de tasas de positivos predichos | `≥ 0.8` |
| Demographic Parity Diff | max−min selection rate | `≤ 0.10` |
| Equal Opportunity Diff   | max−min TPR (recall) | `≤ 0.10` |
| Equalized Odds Diff      | max(diff_TPR, diff_FPR) | `≤ 0.10` |
| ECE por grupo            | Calidad de la calibración | `≤ 0.10` |



### 19.1 Recuperar las variables sensibles ANTES del OHE

`X_train_ohe` ya tiene `country` y `card_type` codificados; necesitamos los
valores crudos para agrupar.


```python
# Recuperamos las columnas crudas alineadas a los índices del test set
country_test    = X.loc[X_test.index, 'country'].values
card_type_test  = X.loc[X_test.index, 'card_type'].values

# Predicciones del modelo final (RF optimizado)
y_proba_pos = (y_proba_best[:, 1] if y_proba_best.ndim == 2 else y_proba_best)

print('Distribución de country en test:')
print(pd.Series(country_test).value_counts())
print('\nDistribución de card_type en test:')
print(pd.Series(card_type_test).value_counts())
```

### 19.2 Métricas por subgrupo — variable `country`


```python
gm_country = group_metrics(
    y_test.values, y_pred_best,
    sensitive=country_test,
    y_proba=y_proba_best,
)
```

### 19.3 Reporte consolidado de bias — `country`


```python
bias_country = categorical_bias_report(
    y_test.values, y_pred_best,
    sensitive=country_test,
    sensitive_name='country',
    y_proba=y_proba_best,
    di_threshold=0.8,
)
```

```python
# Visualización comparativa
fig = plot_group_metrics(
    bias_country['per_group'],
    metrics=['selection_rate','recall_TPR','FPR','precision'],
)
plt.show()
```

```python
# Curvas de calibración por país
fig = plot_calibration_by_group(
    y_test.values, y_proba_best,
    sensitive=country_test, n_bins=10,
)
plt.show()
```

### 19.4 Reporte de bias — `card_type`


```python
bias_card = categorical_bias_report(
    y_test.values, y_pred_best,
    sensitive=card_type_test,
    sensitive_name='card_type',
    y_proba=y_proba_best,
    di_threshold=0.8,
)
```

```python
fig = plot_group_metrics(
    bias_card['per_group'],
    metrics=['selection_rate','recall_TPR','FPR','precision'],
)
plt.show()
```

### 19.5 Interpretación

- Si el **Disparate Impact** falla la regla 4/5, conviene comparar con la
  columna `prevalencia` para distinguir bias del modelo de prevalencia real.
- **EOD/EOdds altos** son las alertas más graves: significan que el modelo
  detecta fraudes con eficacia desigual entre grupos.
- **ECE alto en un grupo** → la probabilidad calibrada no es comparable;
  considera Platt scaling por grupo antes de fijar umbrales operacionales.



## 20. Análisis SHAP Profundo

SHAP (SHapley Additive exPlanations) descompone cada predicción en
contribuciones por feature respetando teoría de juegos. El módulo
`diagnostics.explainability` envuelve la librería `shap` y selecciona el
explainer apropiado al modelo (TreeExplainer para Random Forest).

Pasos del análisis:

1. **Calcular** SHAP values en una submuestra de test.
2. **Importancia global** — qué features determinan las predicciones globalmente.
3. **Resumen visual** (beeswarm + bar) — magnitud y dirección.
4. **Dependence plot** — efecto y mejor interacción detectada.
5. **Top interacciones** — pares de features que se potencian.
6. **Explicación individual** — auditar UNA transacción marcada como fraude.



### 20.1 Calcular SHAP values

> Para que `shap` corra en tiempo razonable, usamos 800 muestras de test.
> Sube a 2 000+ si tu hardware lo soporta.


```python
shap_res = compute_shap_values(
    rf_best,                     # estimador entrenado (no Pipeline)
    X_test_ohe,                  # datos ya preprocesados
    max_samples=800,
    max_background=100,
    random_state=SEED,
)
print(f'shap_values shape : {shap_res["shap_values"].shape}')
print(f'expected_value    : {shap_res["expected_value"]:.4f}')
print(f'n_features        : {len(shap_res["feature_names"])}')
```

### 20.2 Importancia global — top features


```python
top_features_by_shap(shap_res, top_n=20);
```

```python
# Resumen extendido (mean_shap + dirección + dispersión)
shap_global_summary(shap_res, top_n=15);
```

### 20.3 Beeswarm — magnitud y dirección por feature

Cada punto es una transacción. **Color rojo = valor alto, azul = bajo**;
posición en X = contribución al score de fraude.


```python
plot_shap_summary(shap_res, plot_type='dot', max_display=15)
plt.show()
```

### 20.4 Bar global — solo magnitud


```python
plot_shap_summary(shap_res, plot_type='bar', max_display=15)
plt.show()
```

### 20.5 Dependence plot — top feature con interacción

`shap` selecciona automáticamente la feature que más interactúa con la elegida,
revelando efectos no lineales.


```python
top_feat = top_features_by_shap(shap_res, top_n=1, verbose=False).iloc[0]['feature']
print(f'Dependence plot para: {top_feat}')

plot_shap_dependence(shap_res, feature=top_feat, interaction='auto')
plt.show()
```

### 20.6 Top interacciones SHAP

`shap_interaction_top` requiere modelo basado en árboles. Devuelve los pares de
features que más se potencian (más allá del efecto principal).


```python
inter_df = shap_interaction_top(
    rf_best, X_test_ohe,
    top_n=10,
    max_samples=400,
)
```

### 20.7 Explicación individual — caso predicho como fraude

Auditamos la transacción con mayor probabilidad de fraude del subset.


```python
# El subset SHAP corresponde a las primeras 800 filas de X_test_ohe
sub_proba = y_proba_pos[:shap_res['shap_values'].shape[0]]
sub_real  = y_test.values[:shap_res['shap_values'].shape[0]]
sub_pred  = y_pred_best[:shap_res['shap_values'].shape[0]]

high_idx = int(np.argmax(sub_proba))
print(f'Transacción con mayor proba dentro del subset SHAP:')
print(f'  índice subset : {high_idx}')
print(f'  y_real        : {sub_real[high_idx]}')
print(f'  y_pred        : {sub_pred[high_idx]}')
print(f'  probabilidad  : {sub_proba[high_idx]:.4f}')

explain_prediction(shap_res, sample_idx=high_idx, top_n=12);
```

```python
# Waterfall plot del mismo caso
plot_shap_waterfall(shap_res, sample_idx=high_idx, max_display=12)
plt.show()
```

### 20.8 Caso de ejemplo opuesto — predicción negativa

Tomemos una transacción que el modelo califica claramente como NO fraude para
contrastar qué señales empujan en dirección contraria.


```python
low_idx = int(np.argmin(sub_proba))
print(f'Transacción con menor proba (NO fraude) en el subset:')
print(f'  índice subset : {low_idx}')
print(f'  y_real        : {sub_real[low_idx]}')
print(f'  probabilidad  : {sub_proba[low_idx]:.4f}')

explain_prediction(shap_res, sample_idx=low_idx, top_n=10);

plot_shap_waterfall(shap_res, sample_idx=low_idx, max_display=10)
plt.show()
```

### 20.9 Cómo aprovechar SHAP en producción

- **Auditoría mensual:** ejecutar SHAP sobre 200–500 transacciones recientes y
  comparar el ranking con el del modelo en producción → detección de drift.
- **Explicación al usuario:** `explain_prediction` da una lista textual de
  razones ordenadas por contribución → directamente embebible en notificaciones.
- **Debugging:** una feature de baja importancia global pero dominante en muchas
  predicciones individuales suele indicar **leakage**.
- **Compliance / GDPR:** el "right to explanation" se cubre con waterfall +
  tabla de contribuciones por transacción.



## 21. Calibración de probabilidades

Antes de cualquier decisión cost-sensitive (umbral, ranking, expected value)
las probabilidades del modelo deben estar bien calibradas. RF con 200 árboles
suele ser sobreconfiado en regiones de alta proba — el "0.85" puede
corresponder a 0.7 de fraude real. Calibramos isotónicamente sobre un set
reservado del train.


```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from diagnostics.calibration import (
    calibration_report, calibrate_model,
    compare_calibration, plot_reliability_diagram,
)

# Reservamos un set de calibración (20% del train)
Xtr_cal, X_calib, ytr_cal, y_calib = train_test_split(
    X_train_ohe, y_train, test_size=0.2,
    stratify=y_train, random_state=SEED,
)
rf_for_cal = clone(rf_best).fit(Xtr_cal, ytr_cal)
proba_raw = rf_for_cal.predict_proba(X_test_ohe)[:, 1]

cal = calibrate_model(rf_for_cal, X_calib, y_calib,
                      method='isotonic', cv='prefit')
proba_cal = cal.predict_proba(X_test_ohe)[:, 1]

calibration_report(y_test.values, proba_raw)
calibration_report(y_test.values, proba_cal)
compare_calibration(y_test.values, proba_raw, proba_cal)
fig = plot_reliability_diagram(
    y_test.values, {'raw': proba_raw, 'calibrado': proba_cal},
)
plt.show()

```

## 22. Threshold tuning con cost matrix

En fraude, el costo de un FN (no detectar) es típicamente 10–100× el costo
de un FP (revisar manualmente). Buscamos el umbral que minimiza el costo
total esperado, con restricción de recall mínimo del 85% para no perder
demasiados fraudes.


```python
from diagnostics.thresholding import (
    find_optimal_threshold, threshold_curves,
    plot_threshold_curves, apply_threshold,
)

# Costos: FN = 100 USD (pérdida media de fraude no detectado), FP = 5 USD
# (costo de revisión manual)
cost_matrix = {'fn': 100, 'fp': 5}

opt_cost = find_optimal_threshold(
    y_test.values, proba_cal,
    metric='cost', cost_matrix=cost_matrix,
    min_recall=0.85,
)
opt_f1 = find_optimal_threshold(
    y_test.values, proba_cal, metric='f1',
)

curves = threshold_curves(y_test.values, proba_cal, cost_matrix=cost_matrix)
fig = plot_threshold_curves(curves, optimal=opt_cost)
plt.show()

# Aplicamos el umbral cost-aware
y_pred_cost = apply_threshold(proba_cal, opt_cost['threshold'])
print(f"\nUmbral F1 óptimo   : {opt_f1['threshold']:.4f}  → F1={opt_f1['value']:.4f}")
print(f"Umbral cost óptimo : {opt_cost['threshold']:.4f}  → cost total={opt_cost['row']['cost']:.0f}")

```

## 23. Estabilidad y robustez

Verificamos que el modelo no sea frágil a:

1. Ruido en features numéricas (`noise_sensitivity`).
2. Variabilidad entre re-entrenamientos (`bootstrap_prediction_variance`).
3. Reordenamiento del ranking de importancias (`importance_stability`).
4. Perturbaciones uniformes pequeñas (`adversarial_perturbation`).


```python
from diagnostics.stability import (
    noise_sensitivity, bootstrap_prediction_variance,
    importance_stability, adversarial_perturbation,
    plot_stability_summary,
)

ns = noise_sensitivity(rf_best, X_test_ohe, y_test.values,
                        noise_std=0.10, n_repeats=5, random_state=SEED)
bv = bootstrap_prediction_variance(
    rf_best, X_train_ohe, y_train.values, X_test_ohe,
    n_bootstraps=15, random_state=SEED,
)
imp_st = importance_stability(rf_best, X_train_ohe, y_train.values,
                               n_repeats=5, random_state=SEED)
adv = adversarial_perturbation(rf_best, X_test_ohe,
                                eps_grid=(0.01, 0.05, 0.10, 0.25),
                                random_state=SEED)

fig = plot_stability_summary(ns, bv)
plt.show()

```

## 24. Drift y stress OOD

Aunque train y test provienen del mismo split, ejecutamos el reporte de
drift como mostraría el workflow de producción contra un batch nuevo. El
test OOD evalúa el modelo en cortes extremos (montos muy altos, países
minoritarios) que en producción serían cohortes de riesgo.


```python
from diagnostics.drift import (
    drift_report, concept_drift_test, ood_stress_test, plot_drift_report,
)
from sklearn import metrics as skm

# Data drift train vs test (referencia para el flujo de producción)
dr = drift_report(X_train_ohe, X_test_ohe)
fig = plot_drift_report(dr.head(20), top=15)
plt.show()

# Concept drift: ¿la métrica cae significativamente?
cd = concept_drift_test(rf_best, X_train_ohe, y_train.values,
                        X_test_ohe, y_test.values,
                        metric=skm.f1_score, n_bootstraps=300,
                        random_state=SEED)

# OOD slices definidos por negocio
slices = {}
if 'amount' in X_test_ohe.columns:
    q99 = X_test_ohe['amount'].quantile(0.99)
    slices['amount_top1pct'] = lambda d: d['amount'] > q99
country_cols = [c for c in X_test_ohe.columns if c.startswith('country_')]
if country_cols:
    # país minoritario = ningún one-hot activo en los top
    top_country = max(country_cols, key=lambda c: X_test_ohe[c].sum())
    slices['country_no_top'] = lambda d: d[top_country] == 0

if slices:
    ood = ood_stress_test(rf_best, X_test_ohe, y_test.values, slices=slices)

```

## 25. Selección de features

El modelo actual usa todas las features one-hot tras preprocesamiento. Una
pipeline de selección suele recortar 30–50% sin pérdida de métrica, lo que
acelera entrenamiento y reduce ruido en SHAP.


```python
from feature_selection import selection_pipeline

X_num = X_train_ohe.select_dtypes(include='number')
result = selection_pipeline(X_num, y_train.values, steps=[
    {'method': 'correlation', 'threshold': 0.95},
    {'method': 'vif', 'threshold': 10},
    {'method': 'mutual_info',
     'k': min(20, X_num.shape[1]),
     'task': 'classification'},
])
print(f'Features finales ({len(result["kept"])}):', result['kept'])

```

## 26. Tracking + Model Card

Registramos el run con `experiment_context` (params + metrics + hash de
datos + entorno) y emitimos una Model Card en Markdown apta para auditoría.


```python
from tracking import experiment_context, ModelCard, seed_everything
from sklearn import metrics as skm

seed_everything(SEED)
with experiment_context('fraude_rf_calibrated', base_dir='./experiments') as exp:
    exp.log_data(X_train_ohe, name='X_train_ohe')
    exp.log_data(X_test_ohe, name='X_test_ohe')
    exp.log_params({
        'model': 'RandomForestClassifier (calibrado isotónico)',
        'rf_params': rf_best.get_params(),
        'threshold': float(opt_cost['threshold']),
        'cost_matrix': cost_matrix,
    })
    exp.log_metrics({
        'f1':         float(skm.f1_score(y_test, y_pred_cost)),
        'precision':  float(skm.precision_score(y_test, y_pred_cost)),
        'recall':     float(skm.recall_score(y_test, y_pred_cost)),
        'roc_auc':    float(skm.roc_auc_score(y_test, proba_cal)),
        'pr_auc':     float(skm.average_precision_score(y_test, proba_cal)),
        'brier_raw':  float(skm.brier_score_loss(y_test, proba_raw)),
        'brier_cal':  float(skm.brier_score_loss(y_test, proba_cal)),
    })

mc = ModelCard(
    name='fraude_rf_calibrated',
    version='1.0.0',
    intended_use='Score de fraude para revisión manual; NO bloqueo automático.',
    out_of_scope='Decisiones automáticas sin revisión humana; usuarios que no fueron parte del training distribution.',
    primary_users=['analista de fraude', 'sistema de cola de revisión'],
    model_type='RandomForestClassifier sobre one-hot + features numéricas, calibrado isotónicamente.',
    training_framework='scikit-learn',
    hyperparameters=rf_best.get_params(),
    sensitive_features=['card_type', 'country'],
    metrics={
        'f1': round(float(skm.f1_score(y_test, y_pred_cost)), 4),
        'recall': round(float(skm.recall_score(y_test, y_pred_cost)), 4),
        'precision': round(float(skm.precision_score(y_test, y_pred_cost)), 4),
        'roc_auc': round(float(skm.roc_auc_score(y_test, proba_cal)), 4),
    },
    decision_threshold=float(opt_cost['threshold']),
    cost_matrix=cost_matrix,
    limitations=[
        'Calibración válida sobre la distribución del train; revalidar tras cualquier cambio de fuente.',
        'Threshold se ajustó al test actual; en producción re-validar con datos frescos.',
        'No aborda fraudes nuevos (zero-day) — requiere reentrenamiento periódico.',
    ],
    ethical_considerations=[
        'Falsos positivos generan fricción al cliente legítimo; falsos negativos generan pérdida.',
        'Verificar paridad de TPR entre subgrupos sensibles (sección 19).',
    ],
    fairness_notes='Reporte completo en sección 19; aplicar regla 4/5 sobre `card_type` y `country`.',
    monitoring='PSI por feature semanal; alerta si PSI ≥ 0.25. Concept drift mensual.',
    retraining_policy='Trimestral o ante drift fuerte / caída de F1 > 5pp.',
    drift_thresholds={'PSI_warn': 0.10, 'PSI_alert': 0.25, 'F1_floor': 0.65},
)
saved = mc.save('./experiments/fraude_rf_calibrated/model_card.md')
print(f'\nModel Card guardada en: {saved}')

```

## 27. Producción — cost-sensitive, monitoreo y A/B test

Tres últimos componentes operativos:

- **Bayes-óptimo** sobre probabilidades calibradas: cierre analítico.
- **BatchMonitor**: simula el cron de drift que correría cada batch.
- **A/B test**: contraste entre el umbral cost-aware y el baseline 0.5.


```python
from production import (
    bayes_optimal_threshold, expected_value_per_decision,
    BatchMonitor, ab_test_binary,
)
from sklearn import metrics as skm

# Bayes-óptimo cerrado (válido sobre probabilidades CALIBRADAS)
thr_bayes = bayes_optimal_threshold(cost_matrix)
ev_bayes = expected_value_per_decision(y_test.values, proba_cal,
                                        cost_matrix, threshold=thr_bayes)
ev_data = expected_value_per_decision(y_test.values, proba_cal,
                                       cost_matrix, threshold=opt_cost['threshold'])
print(f"Bayes thr      = {thr_bayes:.4f}   total_cost = {ev_bayes['total_cost']:.0f}")
print(f"Data-driven    = {opt_cost['threshold']:.4f}   total_cost = {ev_data['total_cost']:.0f}")
print(f"Threshold 0.5  =          total_cost = "
      f"{expected_value_per_decision(y_test.values, proba_cal, cost_matrix, threshold=0.5)['total_cost']:.0f}")

# BatchMonitor (referencia = train, batch = test) — simula el cron real
monitor = BatchMonitor(
    reference=X_train_ohe,
    feature_cols=list(X_test_ohe.columns),
    psi_warn=0.10, psi_alert=0.25,
    metric=skm.f1_score, metric_floor=0.65,
)
res = monitor.check(X_test_ohe, y_true=y_test.values, y_pred=y_pred_cost)
print(f"\nMonitor → alerta: {res['alert']}")

# A/B: umbral cost-aware vs umbral 0.5
y_pred_05 = (proba_cal >= 0.5).astype(int)
det_05 = int(((y_pred_05 == 1) & (y_test == 1)).sum())
det_co = int(((y_pred_cost == 1) & (y_test == 1)).sum())
n_pos = int((y_test == 1).sum())
ab_test_binary(det_05, n_pos, det_co, n_pos)

```

## 28. Privacidad — Membership Inference Attack

Un MIA mide cuán bien un adversario puede inferir si una observación
estuvo en el training. AUC ≈ 0.5 = sin leakage; AUC ≥ 0.7 = leakage
material y un indicador robusto de overfitting.


```python
from privacy import privacy_risk_report

risk = privacy_risk_report(rf_best, X_train_ohe, y_train.values,
                           X_test_ohe, y_test.values, metric=skm.f1_score)

```

## 29. Conclusiones

### Hallazgos del EDA
- El dataset contiene **500 000 transacciones** con un desbalance moderado: ~80% legítimas vs ~20% fraudulentas.
- La columna `velocity_last_hour` contenía un diccionario serializado; se extrajeron 5 features numéricas.
- No se detectaron valores faltantes. Las columnas `mean1`/`std1` eran duplicadas de `mean`/`std`.
- Las variables con mayor correlación con fraude fueron las extraídas de `velocity_last_hour` y el z-score del monto.
- Comerciantes de alto riesgo (`high_risk_merchant=True`) presentan tasas de fraude visiblemente superiores.

### Codificación
- **Target Encoding OOF** para `merchant` (alta cardinalidad) previene data leakage al calcular la media del objetivo fuera del fold de validación.
- **One-Hot Encoding** con `drop='first'` para evitar multicolinealidad en variables de baja/media cardinalidad.
- **Pesos de clase** `balanced_subsample` en Random Forest para compensar el desbalance sin necesidad de remuestreo.

### Modelos
| Modelo | AUC-ROC (CV) | F1 (test) | Notas |
|--------|-------------|-----------|-------|
| Logistic Regression | ~0.89 | — | Baseline rápido |
| Random Forest (base) | ~0.98 | — | Robusto, sin tuning |
| RF Optimizado | ~0.98+ | — | Random Search 30 iteraciones |

### Recomendaciones
1. El umbral óptimo en F1 puede diferir de 0.5; en fraude conviene a veces priorizar recall (detectar más fraude a costa de falsos positivos).
2. Incorporar características de comportamiento histórico del cliente mejoraría aún más el modelo.
3. Para producción: monitorear la distribución de scores en el tiempo (posible data drift).

