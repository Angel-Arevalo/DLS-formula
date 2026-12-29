import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

pos = "GK"
df = pd.read_csv("Data/" + pos + ".csv")

print([x for x in df.columns])

X = df[['speed', 'height',
        'acceleration', 'stamina', 
        'strength', 'control', 
        'passing', 'shooting', 
        'tackling', 'gkHandling', 
        'gkReactions']]

y = df["rating"]
print(X.head(), "\n", y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modelo = LinearRegression()
modelo.fit(X_train, y_train)

predicciones = modelo.predict(X_test)

print("Pendiente / coef:", modelo.coef_)
print("Intercepto:", modelo.intercept_)
print("R2:", r2_score(y_test, predicciones))
print("MSE:", mean_squared_error(y_test, predicciones))

linear_eq = X.iloc[10:21].to_numpy()
sols_eq = y.iloc[10:21].to_numpy()

print(np.linalg.solve(linear_eq, sols_eq))


from scipy.optimize import LinearConstraint, milp

X_mat = X.to_numpy(dtype=float)
y_vec = y.to_numpy(dtype=float)
n_samples, n_features = X_mat.shape

escala = 1000.0

n_vars = n_features + 1 + n_samples

c = np.zeros(n_vars)
c[n_features + 1 :] = 1.0

lb = np.full(n_vars, -np.inf)
ub = np.full(n_vars, np.inf)
lb[:n_features] = 0.0
ub[:n_features] = escala
lb[n_features + 1 :] = 0.0

integrality = np.zeros(n_vars)
integrality[:n_features] = 1

I_m = np.eye(n_samples)
ones_col = np.ones((n_samples, 1))

A_upper = np.hstack([X_mat / escala, ones_col, -I_m])
A_lower = np.hstack([X_mat / escala, ones_col, I_m])

A_const = np.vstack([A_upper, A_lower])
b_lower = np.concatenate([np.full(n_samples, -np.inf), y_vec - 0.5])
b_upper = np.concatenate([y_vec + 0.5, np.full(n_samples, np.inf)])

res = milp(
    c=c,
    integrality=integrality,
    bounds=(lb, ub),
    constraints=LinearConstraint(A_const, b_lower, b_upper),
)

if res.success:
    pesos_exactos = res.x[:n_features] / escala
    intercepto_milp = res.x[n_features]
    holguras = res.x[n_features + 1 :]

    print("\n--- Resultados MILP ---")
    for col, peso in zip(X.columns, pesos_exactos):
        print(f"{col:15s}: {peso:.4f}")
    print(f"{'Intercepto':15s}: {intercepto_milp:.4f}")

    pred_milp = np.round(X_mat @ pesos_exactos + intercepto_milp)
    aciertos = (pred_milp == y_vec).mean()
    print(f"Aciertos exactos: {aciertos:.2%} (fallos fuera de +-0.5: {(holguras > 1e-5).sum()})")
else:
    print("No se encontró solución MILP:", res.message)

# 1. Comparar distintos tipos de redondeo con pesos limpios candidatos
pesos_cand = np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.0, 0.46, 0.50])
base_raw = X_mat @ pesos_cand

for nombre, func in [("round", np.round), ("floor", np.floor), ("ceil", np.ceil)]:
    # Buscar el mejor intercepto constante para cada tipo de redondeo
    mejor_acc = 0
    mejor_b = 0
    for b in np.linspace(0, 6, 601):
        acc = (func(base_raw + b) == y_vec).mean()
        if acc > mejor_acc:
            mejor_acc = acc
            mejor_b = b
    print(f"Regla {nombre:5s} | Mejor intercepto: {mejor_b:.2f} | Aciertos exactos: {mejor_acc:.2%}")

# 2. Inspeccionar los errores con round + 3.87 para ver si hay un patrón oculto
pred_cont = base_raw + 3.87
df_errores = df.copy()
df_errores["pred_cont"] = pred_cont
df_errores["diff"] = df_errores["rating"] - pred_cont
fallos = df_errores[np.abs(df_errores["diff"]) > 0.5]

print(f"\nTotal fallos: {len(fallos)} de {len(df)}")
print("Distribución de errores (rating - pred_cont):")
print(fallos["diff"].describe())
print("\nPrimeros 10 fallos:")
print(fallos[["rating", "pred_cont", "diff", "gkHandling", "gkReactions", "speed", "passing", "shooting"]].head(10))

# 1. Ver TODAS las columnas de la fila 9 vs 19, y la 12 vs 14
print(df.iloc[[9, 19, 12, 14]].to_string())

# 2. Ver cuántos porteros tienen exactamente los mismos (gkHandling, gkReactions) pero distinto rating
dups = df.groupby(["gkHandling", "gkReactions"])["rating"].nunique()
print("\nCombinaciones (GKH, GKR) con distintos ratings:", (dups > 1).sum())

# 3. Ver si hay jugadores repetidos (mismas stats o mismo nombre si existe)
print("\nRango de ratings en el CSV:", df["rating"].min(), "a", df["rating"].max())

# 1. Filtrar datos anómalos (ej. ratings muy bajos < 50 donde suele haber ceros o datos corruptos)
# 1. Filtrar datos anómalos (ej. ratings muy bajos < 50 donde suele haber ceros o datos corruptos)
df_limpio = df[df["rating"] >= 50].copy()
X_clean = df_limpio[X.columns].to_numpy(dtype=float)
y_clean = df_limpio["rating"].to_numpy(dtype=float)

# Reentrenar regresión lineal solo en datos limpios para tener un mejor punto de partida
modelo_clean = LinearRegression().fit(X_clean, y_clean)
w_inicio = modelo_clean.coef_.copy()
b_inicio = modelo_clean.intercept_


# 2. Función para evaluar precisión exacta dado un vector de pesos y regla de redondeo
def evaluar_pesos(w, X_data, y_data, regla="round"):
    pred = X_data @ w
    func = {"round": np.round, "floor": np.floor, "ceil": np.ceil}[regla]
    # Buscar el mejor intercepto en una malla fina
    bs = np.linspace(b_inicio - 1.5, b_inicio + 1.5, 301)
    accs = [(func(pred + b) == y_data).mean() for b in bs]
    idx = np.argmax(accs)
    return accs[idx], bs[idx]


# 3. Búsqueda local (Coordinate Ascent) partiendo de w_inicio redondeado a 0.005
paso = 0.005
w_actual = np.round(w_inicio / paso) * paso
mejor_acc, mejor_b = evaluar_pesos(w_actual, X_clean, y_clean, regla="round")
print(f"Punto de partida (redondeado a {paso}): {mejor_acc:.2%} (b={mejor_b:.2f})")

mejoro = True
while mejoro:
    mejoro = False
    for i in range(len(w_actual)):
        for delta in [-paso, paso]:
            w_prueba = w_actual.copy()
            w_prueba[i] = np.round(w_prueba[i] + delta, 4)
            acc, b = evaluar_pesos(w_prueba, X_clean, y_clean, regla="round")
            if acc > mejor_acc + 1e-6:
                mejor_acc = acc
                mejor_b = b
                w_actual = w_prueba
                mejoro = True

print("\n--- Pesos refinados por búsqueda local ---")
for col, peso in zip(X.columns, w_actual):
    print(f"{col:15s}: {peso:.4f}")
print(f"{'Intercepto':15s}: {mejor_b:.4f}")
print(f"Suma de pesos  : {w_actual.sum():.4f}")
print(f"Aciertos exactos (rating >= 50): {mejor_acc:.2%}")
df_limpio = df[df["rating"] >= 50].copy()
X_clean = df_limpio[X.columns].to_numpy(dtype=float)
y_clean = df_limpio["rating"].to_numpy(dtype=float)

# Reentrenar regresión lineal solo en datos limpios para tener un mejor punto de partida
modelo_clean = LinearRegression().fit(X_clean, y_clean)
w_inicio = modelo_clean.coef_.copy()
b_inicio = modelo_clean.intercept_


# 2. Función para evaluar precisión exacta dado un vector de pesos y regla de redondeo
def evaluar_pesos(w, X_data, y_data, regla="round"):
    pred = X_data @ w
    func = {"round": np.round, "floor": np.floor, "ceil": np.ceil}[regla]
    # Buscar el mejor intercepto en una malla fina
    bs = np.linspace(b_inicio - 1.5, b_inicio + 1.5, 301)
    accs = [(func(pred + b) == y_data).mean() for b in bs]
    idx = np.argmax(accs)
    return accs[idx], bs[idx]


# 3. Búsqueda local (Coordinate Ascent) partiendo de w_inicio redondeado a 0.005
paso = 0.005
w_actual = np.round(w_inicio / paso) * paso
mejor_acc, mejor_b = evaluar_pesos(w_actual, X_clean, y_clean, regla="round")
print(f"Punto de partida (redondeado a {paso}): {mejor_acc:.2%} (b={mejor_b:.2f})")

mejoro = True
while mejoro:
    mejoro = False
    for i in range(len(w_actual)):
        for delta in [-paso, paso]:
            w_prueba = w_actual.copy()
            w_prueba[i] = np.round(w_prueba[i] + delta, 4)
            acc, b = evaluar_pesos(w_prueba, X_clean, y_clean, regla="round")
            if acc > mejor_acc + 1e-6:
                mejor_acc = acc
                mejor_b = b
                w_actual = w_prueba
                mejoro = True

print("\n--- Pesos refinados por búsqueda local ---")
for col, peso in zip(X.columns, w_actual):
    print(f"{col:15s}: {peso:.4f}")
print(f"{'Intercepto':15s}: {mejor_b:.4f}")
print(f"Suma de pesos  : {w_actual.sum():.4f}")
print(f"Aciertos exactos (rating >= 50): {mejor_acc:.2%}")

