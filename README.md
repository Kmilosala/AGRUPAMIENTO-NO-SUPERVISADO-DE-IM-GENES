# Rubrica IA – Curso 3 – Parte 2

## Clustering no supervisado de radiografías de tórax

Este proyecto implementa un **enfoque de aprendizaje no supervisado** para agrupar radiografías de tórax utilizando **Deep Learning** y **Machine Learning**, sin usar etiquetas durante el proceso de entrenamiento.

Se emplea una **CNN preentrenada (MobileNetV2)** como extractor de características y el algoritmo **K-Means** para realizar el clustering, evaluando la calidad de los grupos con la métrica **Silhouette Score** y visualizando los resultados mediante **PCA**.

---

##  Objetivo

Aplicar técnicas de **clustering no supervisado** sobre imágenes médicas para identificar patrones latentes entre radiografías **normales** y con **neumonía**, cumpliendo con la rúbrica del Curso 3 de Inteligencia Artificial.

---

##  Metodología

1. **Descarga del dataset** desde Kaggle (Chest X-Ray Pneumonia).
2. **Preprocesamiento de imágenes**:

   * Conversión a escala de grises.
   * Redimensionamiento a 224×224.
   * Conversión a RGB.
3. **Extracción de embeddings** usando MobileNetV2 (ImageNet, sin capa de clasificación).
4. **Normalización** de embeddings con StandardScaler.
5. **Clustering con K-Means (K = 2)**.
6. **Evaluación** mediante Silhouette Score.
7. **Reducción de dimensionalidad** con PCA para visualización.
8. **Análisis visual** de imágenes más cercanas a cada centroide.

---

##  Métricas utilizadas

* **Silhouette Score**: mide la separación y cohesión entre clusters.
* **Distribución de clusters**: número de imágenes por grupo.
* **PCA (2D)**: visualización de embeddings de alta dimensionalidad.

---

##  Estructura del proyecto

```
proyecto-clustering/
│
├── rubrica_ia_c3_parte_2.py
├── requirements.txt
├── .gitignore
├── README.md
```

>  El dataset **no se incluye** en el repositorio por buenas prácticas.

---

##  Instalación

1. Clonar el repositorio:

```bash
git clone https://github.com/USUARIO/NOMBRE_REPO.git
cd NOMBRE_REPO
```

2. Instalar dependencias:

```bash
pip install -r requirements.txt
```

3. Configurar la API de Kaggle (`kaggle.json`) en el sistema.

---

##  Ejecución

```bash
python rubrica_ia_c3_parte_2.py
```

El script descargará automáticamente el dataset (si no existe), ejecutará el clustering y generará:

* Gráficas PCA
* Visualización de imágenes representativas
* Archivo `resultados_clusters.csv`

---

##  Tecnologías usadas

* Python 3
* TensorFlow / Keras
* MobileNetV2 (ImageNet)
* Scikit-learn
* OpenCV
* Pandas / NumPy / Matplotlib

---

##  Contexto académico

* **Curso:** Inteligencia Artificial
* **Actividad:** Rúbrica Parte 2
* **Tipo:** Aprendizaje no supervisado
* **Autor:** Camilo Salazar

---

##  Notas finales

Este proyecto demuestra el uso de **redes neuronales profundas como extractores de características** combinadas con técnicas clásicas de clustering, aplicadas a un problema real del dominio de la salud.

Cumple con los criterios de reproducibilidad, buenas prácticas de Git y enfoque académico solicitado en la rúbrica.
