
# =====================================================
# EJEMPLO 2: Predicción del TAMAÑO APARENTE en PÍXELES
# a partir de la DISTANCIA a un OBJETO
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
print(" Alexander Salazar 0139")
# 1. IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS (30 mediciones)
np.random.seed(7)

distancias = np.arange(1, 31).reshape(-1, 1)

# El tamaño aparente disminuye cuando aumenta la distancia
pixeles = 300 / distancias.flatten() + np.random.normal(0, 2, 30)

datos = pd.DataFrame({
    'Distancia_m': distancias.flatten(),
    'Tamano_pixeles': pixeles
})

print("Primeras 5 mediciones registradas:")
print(datos.head())

# 3. SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Distancia_m']]
y = datos['Tamano_pixeles']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. PREDECIR
predicciones = modelo.predict(X_test)

# 6. EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\nMSE: {mse:.2f}")
print(f"R²: {r2:.3f}")
print(f"Formula: Pixeles = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Distancia")

# 7. PREDECIR DISTANCIAS FUTURAS (31 al 40)
distancias_futuras = np.arange(31, 41).reshape(-1, 1)
pixeles_futuros = modelo.predict(distancias_futuras)

print("\nPredicción del tamaño aparente para las próximas 10 distancias:")

for d, p in zip(distancias_futuras.flatten(), pixeles_futuros):
    print(f"   Distancia {d:2d} m → {p:.2f} píxeles")

# 8. VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos de entrenamiento
sns.scatterplot(
    x=X_train['Distancia_m'],
    y=y_train,
    color='dodgerblue',
    s=80,
    label='Entrenamiento'
)

# Datos de prueba
sns.scatterplot(
    x=X_test['Distancia_m'],
    y=y_test,
    color='crimson',
    s=100,
    marker='X',
    label='Prueba'
)

# Línea de tendencia histórica
x_linea = np.arange(1, 31).reshape(-1, 1)
y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea,
    y_linea,
    color='green',
    linewidth=2,
    label='Modelo (histórico)'
)

# Predicción futura
plt.plot(
    distancias_futuras,
    pixeles_futuros,
    color='purple',
    linewidth=2,
    linestyle='--',
    marker='o',
    label='Predicción futura'
)

plt.title('Predicción del Tamaño Aparente en Píxeles según la Distancia', fontsize=14, fontweight='bold')
plt.xlabel('Distancia al objeto (metros)')
plt.ylabel('Tamaño aparente (píxeles)')
plt.legend()
plt.tight_layout()
plt.show()
print(" Alexander Salazar 0139")