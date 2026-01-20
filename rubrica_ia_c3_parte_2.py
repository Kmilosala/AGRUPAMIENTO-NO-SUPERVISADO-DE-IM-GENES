# Rubrica IA - Curso 3 - Parte 2
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import random
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
import opendatasets as od
import pandas as pd


#Como en la perte 1, reutilizamos el dataset publico, igual, lo importamos y descargamos, usando nuestro nombre de usuario y la API Key de Kaggle
kaggle_url = "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia"
#Valimadamos y esta descargado o no el Dataset
if not os.path.exists("chest-xray-pneumonia"):
    od.download(kaggle_url)
    print("\nDataset descargado correctamente.")
else:
    print("Dataset ya existente, no se descarga.")

data_dir = "chest-xray-pneumonia/chest_xray"

# Aqui inicializamos las listas para almacenar las rutas completas de todas las imágenes, luego recorre las carpetas principales (train, test, val)y las subcarpetas de clase (NORMAL, PNEUMONIA), iterando sobre los archivos dentro de la carpeta de clase y filtrando los archivos segun su tipo, JPG, PNG, etc
rutas = []
for split in ["train", "test", "val"]:
    carpeta = os.path.join(data_dir, split)
    if not os.path.exists(carpeta):
        continue
    for clase in os.listdir(carpeta):
        clase_dir = os.path.join(carpeta, clase)
        if not os.path.isdir(clase_dir):
            continue
        for f in os.listdir(clase_dir):
            if f.lower().endswith((".jpg", ".png", ".jpeg")):
                rutas.append(os.path.join(clase_dir, f))

print(f"Total de imágenes encontradas: {len(rutas)}")

#Aqui se establece un límite de 800 imágenes para el clustering y selecciona una muestra aleatoria de ese tamaño para asegurar un procesamiento más rápido y equilibrado de los datos no supervisados
TOTAL = 800
if len(rutas) > TOTAL:
    rutas = random.sample(rutas, TOTAL)
else:
    TOTAL = len(rutas)

print(f"Imágenes utilizadas para clustering: {TOTAL}")


#Aqui lee la imagen en escala de grises, luego redimensiona la imagen al tamaño requerido por MobileNetV2 (224x224) y pasamos de escala de grises a RGB
def procesar_imagen(ruta, size=(224,224)):
    img = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, size)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return rgb, img

X_rgb = []
X_gray = []
files = []

for r in rutas:
    rgb, gray = procesar_imagen(r)
    X_rgb.append(rgb)
    X_gray.append(gray)
    files.append(r)

X_rgb = np.array(X_rgb, dtype="float32")
X_gray = np.array(X_gray)

# Preprocesamiento MobileNetV2
X_rgb_pp = preprocess_input(X_rgb)

print("Imágenes cargadas y preprocesadas.")

#Aqui cargamos MobileNetV2, una CNN preentrenada en ImageNet, sin la capa de clasificación final (include_top=False)

print("Cargando MobileNetV2...")
base = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
# Define un nuevo modelo que usa MobileNetV2 como un extractor de características (encoder)
modelo = Model(inputs=base.input, outputs=base.output)

print("Extrayendo embeddings...")
embeddings = modelo.predict(X_rgb_pp, batch_size=32, verbose=1)

print("Shape embeddings:", embeddings.shape)
#inicializamos y ajustamos el escalador para normalizar los embeddings
scaler = StandardScaler()
emb_norm = scaler.fit_transform(embeddings)

#Para el K-means K=2 busca separar Normal y Neumonía

K = 2
print(f"Ejecutando KMeans con K={K}...")

kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
clusters = kmeans.fit_predict(emb_norm)

#Usamos la metrica de  Silhouette Score (cercano a 1 es ideal; cercano a 0 indica solapamiento)
silhouette = silhouette_score(emb_norm, clusters)
print(" ")
print(f"Silhouette Score: {silhouette:.4f}")
print(" ")

#Distribución
unique, counts = np.unique(clusters, return_counts=True)
print("Distribución por cluster:", dict(zip(unique, counts)))


#Aqui  aplicamos el Análisis de Componentes Principales (PCA) para reducir los 1280 dimensiones a solo 2, esto ayuda a graficar la alta dimensionalidad en un plano 2D
pca = PCA(n_components=2)
emb_2d = pca.fit_transform(emb_norm)

plt.figure(figsize=(8, 6))
#Itera sobre cada cluster y grafica sus puntos correspondientes en el espacio 2D
for c in np.unique(clusters):
    pts = emb_2d[clusters == c]
    plt.scatter(pts[:, 0], pts[:, 1], label=f"Cluster {c}", alpha=0.7, s=15)
print(" ")
plt.title("Visualización PCA de Clusters")
plt.legend()
plt.show()
print("")

from scipy.spatial.distance import cdist
#Aqui se calcula la distancia euclidiana de cada embedding a los centroides de K-Means.
distancias = cdist(emb_norm, kmeans.cluster_centers_)

N = 6
plt.figure(figsize=(12, K * 2))
#UNa iteracion entra cada cluster
for c in range(K):
    idxs = np.argsort(distancias[:, c])[:N]
    for i, idx in enumerate(idxs):
        plt.subplot(K, N, c * N + i + 1)
        plt.imshow(X_gray[idx], cmap="gray")
        plt.title(f"C{c} #{idx}", fontsize=8)
        plt.axis("off")
print("")
plt.tight_layout()
plt.show()
print("")

#Aqui se crea un DataFrame de Pandas combinando la ruta del archivo y el cluster asignado.
df = pd.DataFrame({
    "archivo": files,
    "cluster": clusters
})

df.to_csv("/content/resultados_clusters.csv", index=False)
print("Archivo exportado: resultados_clusters.csv")