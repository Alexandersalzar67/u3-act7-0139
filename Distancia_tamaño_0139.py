
# =====================================================
# EJEMPLO 1: Predicción del TAMAÑO APARENTE en PÍXELES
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

# 2. CREAR LOS DATOS (simulamos 20 mediciones)

np.random.seed(42)

# Distancias a un objeto en metros
distancias = np.random.uniform(1, 10, 20)

# Tamaño aparente del objeto en píxeles
# Mientras más lejos esté el objeto, menor será su tamaño
pixeles = 300 / distancias + np.random.normal(0, 2, 20)

# Crear tabla de datos
datos = pd.DataFrame({
    'Distancia_m': distancias,
    'Tamano_pixeles': pixeles
})

print("Primeros 5 datos:")
print(datos.head())

# 3. SEPARAR EN ENTRENAMIENTO Y PRUEBA

X = datos[['Distancia_m']]
y = datos['Tamano_pixeles']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ENTRENAR EL MODELO

modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. HACER PREDICCIONES

predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO

mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\nError cuadrático medio (MSE): {mse:.2f}")
print(f"R² (qué tan bien ajusta): {r2:.3f}")

print(f"Formula aprendida: Pixeles = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Distancia")

# 7. PREDECIR UN CASO NUEVO

nueva_distancia = np.array([[5]])

pixeles_predichos = modelo.predict(nueva_distancia)

print(f"\nPara un objeto a 5 metros,")
print(f"el tamaño aparente predicho es: {pixeles_predichos[0]:.2f} píxeles")

# 8. VISUALIZAR RESULTADOS

plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento
sns.scatterplot(
    x=X_train['Distancia_m'],
    y=y_train,
    color='blue',
    s=80,
    label='Entrenamiento'
)

# Puntos de prueba
sns.scatterplot(
    x=X_test['Distancia_m'],
    y=y_test,
    color='red',
    s=80,
    label='Prueba',
    marker='X'
)

# Línea del modelo
x_linea = np.linspace(1, 10, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea,
    y_linea,
    color='green',
    linewidth=2,
    label='Línea del modelo'
)

# Punto de la nueva predicción
plt.scatter(
    5,
    pixeles_predichos,
    color='orange',
    s=150,
    marker='*',
    zorder=5,
    label='Nueva predicción'
)
print(" Alexander Salazar 0139")
plt.title('Predicción del Tamaño Aparente en Píxeles', fontsize=14, fontweight='bold')
plt.xlabel('Distancia al objeto (metros)')
plt.ylabel('Tamaño aparente (píxeles)')
plt.legend()
plt.tight_layout()
plt.show()
print(" Alexander Salazar 0139")