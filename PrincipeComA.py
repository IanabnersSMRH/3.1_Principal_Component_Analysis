import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris

# 1. Cargar dataset continuo multivariado (4 características)
iris = load_iris()
X_iris = iris.data
y_iris = iris.target
nombres_clases = iris.target_names
nombres_vars = iris.feature_names

# 2. Reducir de 4 dimensiones a 2 Componentes Principales
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_iris)

# 3. Calcular varianza explicada y acumulada
varianza_explicada = pca.explained_variance_ratio_
varianza_acumulada = np.sum(varianza_explicada)

print("=== ANÁLISIS DE COMPONENTES PRINCIPALES (PCA) ===")
print(f"Varianza explicada por Componente 1: {varianza_explicada[0]*100:.2f}%")
print(f"Varianza explicada por Componente 2: {varianza_explicada[1]*100:.2f}%")
print(f"Varianza Acumulada Total (2D):      {varianza_acumulada*100:.2f}%\n")

print("Variables originales:", nombres_vars)
print("Matriz de Componentes (Loadings / Vectores Propios):")
print(np.round(pca.components_, 4))

# 4. Generar y guardar gráfica de dispersión 2D
plt.figure(figsize=(8, 6))
colores = ["#1f77b4", "#ff7f0e", "#2ca02c"]

for i, clase in enumerate(nombres_clases):
    plt.scatter(
        X_pca[y_iris == i, 0],
        X_pca[y_iris == i, 1],
        label=clase,
        color=colores[i],
        alpha=0.8,
        edgecolors="k"
    )

plt.title("PCA del Dataset Iris (4D -> 2D)")
plt.xlabel(f"Componente Principal 1 ({varianza_explicada[0]*100:.2f}% varianza)")
plt.ylabel(f"Componente Principal 2 ({varianza_explicada[1]*100:.2f}% varianza)")
plt.legend(title="Especies")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig("pca_iris_2d.png", dpi=300)
print("\nGráfica guardada correctamente como 'pca_iris_2d.png'")