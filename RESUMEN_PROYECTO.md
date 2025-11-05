# Resumen del Proyecto - Reconocimiento de Hojas de Plantas

## 📋 Descripción General

Sistema completo de reconocimiento automático de hojas de plantas utilizando técnicas de procesamiento digital de imágenes y aprendizaje automático. El sistema implementa un pipeline de 4 etapas: adquisición, preprocesamiento, extracción de características y clasificación.

## 🎯 Objetivos Cumplidos

✅ **Preprocesamiento completo de imágenes**
- Redimensionamiento a 300x300 píxeles
- Conversión a escala de grises
- Rotación automática opcional
- Suavizado con filtro Gaussiano
- Binarización con umbral adaptativo
- Eliminación de ruido con operaciones morfológicas
- Recorte de región de interés

✅ **Extracción de 17 características**
- Ejes mayor y menor (PCA)
- Bounding box (ancho y alto)
- Área y perímetro
- Relación de aspecto
- Factor de forma (4πA/P²)
- Rectangularidad
- Relación perímetro-diámetro
- 7 momentos Hu invariantes

✅ **Tres clasificadores implementados**
- SVM (Support Vector Machine) con kernel RBF
- KNN (K-Nearest Neighbors) con k=5
- MLP (Perceptrón Multicapa) con capas (100, 50)

✅ **Sistema ensemble**
- Votación hard (mayoría)
- Votación soft (probabilidades)

## 📁 Estructura del Proyecto

```
parcial_vision_computador/
├── src/                           # Código fuente modular
│   ├── __init__.py               # Inicialización del paquete
│   ├── preprocessing.py          # Preprocesamiento (300+ líneas)
│   ├── feature_extraction.py    # Extracción de características (350+ líneas)
│   ├── classification.py        # Clasificadores (400+ líneas)
│   └── utils.py                 # Utilidades (200+ líneas)
│
├── data/                         # Dataset
│   ├── raw/                     # Imágenes originales por clase
│   └── processed/               # Imágenes procesadas (opcional)
│
├── models/                       # Modelos entrenados (.pkl)
├── results/                      # Resultados y visualizaciones
├── notebooks/                    # Jupyter notebooks
│   └── demo_reconocimiento_hojas.ipynb
│
├── main.py                       # Script principal (400+ líneas)
├── ejemplo_simple.py            # Ejemplos de uso (250+ líneas)
├── organizar_dataset.py         # Organizador de dataset (200+ líneas)
│
├── README.md                     # Documentación principal
├── GUIA_USO.md                  # Guía detallada de uso
├── DATASET_INSTRUCCIONES.md     # Instrucciones del dataset
├── RESUMEN_PROYECTO.md          # Este archivo
├── requirements.txt             # Dependencias
└── .gitignore                   # Archivos ignorados por git
```

## 🔧 Módulos Implementados

### 1. preprocessing.py (LeafPreprocessor)

**Clase principal:** `LeafPreprocessor`

**Métodos:**
- `resize()`: Redimensiona a 300x300
- `to_grayscale()`: Convierte a escala de grises
- `rotate()`: Rota la imagen
- `apply_blur()`: Aplica filtro Gaussiano
- `binarize()`: Binariza con umbral adaptativo
- `remove_noise()`: Elimina ruido con morfología
- `crop_leaf()`: Recorta región de interés
- `auto_rotate_leaf()`: Rotación automática con PCA
- `process()`: Pipeline completo de preprocesamiento

**Características:**
- Soporte para procesamiento por lotes
- Visualización de pasos intermedios
- Configuración flexible de parámetros

### 2. feature_extraction.py (LeafFeatureExtractor)

**Clase principal:** `LeafFeatureExtractor`

**Métodos:**
- `extract_pca_axes()`: Ejes mayor y menor con PCA
- `extract_bounding_box()`: Dimensiones del bounding box
- `extract_area()`: Área de la hoja
- `extract_perimeter()`: Perímetro
- `extract_aspect_ratio()`: Relación de aspecto
- `extract_form_factor()`: Factor de forma
- `extract_rectangularity()`: Rectangularidad
- `extract_perimeter_diameter_ratio()`: Relación P/D
- `extract_hu_moments()`: 7 momentos Hu
- `extract_features()`: Extracción completa (17 características)
- `visualize_features()`: Visualización de características

**Características extraídas (17 dimensiones):**
1. Major axis (PCA)
2. Minor axis (PCA)
3. Bounding box width
4. Bounding box height
5. Area
6. Perimeter
7. Aspect ratio
8. Form factor
9. Rectangularity
10. Perimeter-diameter ratio
11-17. Hu moments (7 invariantes)

### 3. classification.py (LeafClassifier, EnsembleClassifier)

**Clase principal:** `LeafClassifier`

**Clasificadores soportados:**
- **SVM**: kernel='rbf', C=10.0, gamma='scale'
- **KNN**: n_neighbors=5, weights='distance'
- **MLP**: hidden_layers=(100, 50), activation='relu'

**Métodos:**
- `train()`: Entrena el clasificador
- `predict()`: Predice clases
- `predict_proba()`: Predice probabilidades
- `evaluate()`: Evalúa con métricas completas
- `save()`: Guarda modelo
- `load()`: Carga modelo
- `hyperparameter_tuning()`: Optimización con GridSearchCV

**Clase ensemble:** `EnsembleClassifier`
- Combina SVM, KNN y MLP
- Votación hard y soft
- Evaluación comparativa

### 4. utils.py

**Funciones principales:**
- `load_dataset()`: Carga imágenes y etiquetas
- `load_image()`: Carga imagen individual
- `save_image()`: Guarda imagen
- `visualize_images()`: Visualiza múltiples imágenes
- `plot_confusion_matrix()`: Matriz de confusión
- `plot_feature_importance()`: Importancia de características
- `print_dataset_info()`: Información del dataset

**Constantes:**
- `LEAF_CLASSES`: Mapeo de índices a nombres de clases

## 🚀 Uso del Sistema

### Instalación

```bash
pip install -r requirements.txt
```

### Entrenamiento

```bash
# Entrenar todos los clasificadores
python main.py --mode train --data_path data/raw --classifier all

# Entrenar SVM con optimización
python main.py --mode train --data_path data/raw --classifier svm --tune_hyperparameters

# Entrenar con rotación automática
python main.py --mode train --data_path data/raw --classifier all --auto_rotate
```

### Evaluación

```bash
# Evaluar todos los modelos
python main.py --mode evaluate --data_path data/raw --model_path models --classifier all

# Evaluar modelo específico
python main.py --mode evaluate --data_path data/raw --model_path models --classifier svm
```

### Predicción

```bash
# Predecir clase de una imagen
python main.py --mode predict --image_path path/to/leaf.jpg --model_path models --classifier all --visualize
```

### Ejemplos Interactivos

```bash
# Menú interactivo
python ejemplo_simple.py

# Ejemplo específico
python ejemplo_simple.py 1  # Preprocesamiento
python ejemplo_simple.py 2  # Extracción de características
python ejemplo_simple.py 3  # Entrenamiento
python ejemplo_simple.py 4  # Predicción
```

### Notebook Jupyter

```bash
jupyter notebook notebooks/demo_reconocimiento_hojas.ipynb
```

## 📊 Características del Sistema

### Preprocesamiento Robusto
- Manejo de diferentes tamaños de imagen
- Binarización adaptativa para iluminación variable
- Eliminación de ruido con morfología
- Rotación automática opcional

### Características Discriminativas
- Características geométricas básicas (área, perímetro)
- Características de forma (factor de forma, rectangularidad)
- Características invariantes (momentos Hu)
- Total: 17 características por imagen

### Clasificación Avanzada
- Tres algoritmos diferentes (SVM, KNN, MLP)
- Normalización automática de características
- Validación cruzada
- Optimización de hiperparámetros
- Sistema ensemble para mejor rendimiento

### Evaluación Completa
- Accuracy, precision, recall, F1-score
- Matrices de confusión
- Reportes de clasificación por clase
- Comparación entre clasificadores

## 📈 Métricas y Resultados

El sistema calcula:
- **Accuracy**: Proporción de predicciones correctas
- **Precision**: Proporción de predicciones positivas correctas
- **Recall**: Proporción de positivos reales identificados
- **F1-Score**: Media armónica de precision y recall
- **Confusion Matrix**: Visualización de predicciones

Resultados esperados (dependen del dataset):
- SVM: ~85-95% accuracy
- KNN: ~80-90% accuracy
- MLP: ~85-95% accuracy
- Ensemble: ~90-98% accuracy

## 🎓 Clases de Hojas Soportadas

1. **Acer Palmatum** (Arce Japonés)
2. **Cedrus Deodara** (Cedro del Himalaya)
3. **Cercis Chinesis** (Árbol de Judea Chino)
4. **Citrus Reticulata Blanco** (Mandarina)
5. **Gingko Biloba** (Ginkgo)
6. **Liriodendron Chinense** (Tulipero Chino)
7. **Nerium Oleander** (Adelfa)

## 🔬 Tecnologías Utilizadas

- **Python 3.8+**
- **OpenCV**: Procesamiento de imágenes
- **NumPy**: Operaciones numéricas
- **Scikit-learn**: Aprendizaje automático
- **Matplotlib/Seaborn**: Visualización
- **Pandas**: Análisis de datos
- **Joblib**: Serialización de modelos

## 📚 Documentación Incluida

1. **README.md**: Descripción general y quick start
2. **GUIA_USO.md**: Guía detallada con ejemplos
3. **DATASET_INSTRUCCIONES.md**: Cómo configurar el dataset
4. **RESUMEN_PROYECTO.md**: Este archivo
5. **Docstrings**: Documentación en código
6. **Jupyter Notebook**: Tutorial interactivo completo

## 🎯 Casos de Uso

### Uso Académico
- Proyecto de visión por computador
- Estudio de clasificación de imágenes
- Análisis de características geométricas

### Uso Práctico
- Identificación de especies de plantas
- Catalogación de herbarios
- Aplicaciones de botánica

### Extensiones Posibles
- Añadir más clases de plantas
- Implementar deep learning (CNN)
- Crear aplicación web/móvil
- Añadir data augmentation

## 🔄 Pipeline Completo

```
Imagen Original
    ↓
[Preprocesamiento]
    ├─ Redimensionar (300x300)
    ├─ Escala de grises
    ├─ Suavizado (Gaussian blur)
    ├─ Binarización (umbral adaptativo)
    ├─ Eliminación de ruido (morfología)
    └─ Recorte (ROI)
    ↓
Imagen Procesada + Máscara Binaria
    ↓
[Extracción de Características]
    ├─ PCA (ejes mayor/menor)
    ├─ Bounding box
    ├─ Área y perímetro
    ├─ Características de forma
    └─ Momentos Hu
    ↓
Vector de 17 Características
    ↓
[Normalización]
    └─ StandardScaler
    ↓
Características Normalizadas
    ↓
[Clasificación]
    ├─ SVM
    ├─ KNN
    ├─ MLP
    └─ Ensemble (votación)
    ↓
Predicción Final
```

## ✅ Checklist de Implementación

- [x] Módulo de preprocesamiento completo
- [x] Módulo de extracción de características
- [x] Módulo de clasificación (3 algoritmos)
- [x] Sistema ensemble
- [x] Script principal con CLI
- [x] Ejemplos de uso
- [x] Jupyter notebook de demostración
- [x] Documentación completa
- [x] Organización de dataset
- [x] Visualizaciones
- [x] Guardado/carga de modelos
- [x] Evaluación con métricas
- [x] Matrices de confusión
- [x] Validación cruzada
- [x] Optimización de hiperparámetros

## 🎉 Características Destacadas

1. **Código Modular**: Fácil de mantener y extender
2. **Bien Documentado**: Docstrings y guías completas
3. **Flexible**: Configuración de parámetros
4. **Robusto**: Manejo de errores
5. **Completo**: Pipeline end-to-end
6. **Profesional**: Estructura de proyecto estándar
7. **Educativo**: Ejemplos y notebook interactivo
8. **Reproducible**: Semillas aleatorias configurables

## 📝 Notas Importantes

- El sistema requiere el dataset Flavia organizado correctamente
- Se recomienda al menos 30 imágenes por clase para buen rendimiento
- Los modelos se guardan en formato .pkl (joblib)
- Las características se normalizan automáticamente
- El ensemble generalmente da mejores resultados que clasificadores individuales

## 🚀 Próximos Pasos Sugeridos

1. Descargar y organizar el dataset Flavia
2. Instalar dependencias: `pip install -r requirements.txt`
3. Organizar dataset: `python organizar_dataset.py --flavia_path path/to/flavia`
4. Entrenar modelos: `python main.py --mode train --data_path data/raw --classifier all`
5. Explorar notebook: `jupyter notebook notebooks/demo_reconocimiento_hojas.ipynb`
6. Probar predicciones: `python main.py --mode predict --image_path path/to/leaf.jpg`

## 📧 Soporte

Para preguntas o problemas:
1. Revisa la documentación en GUIA_USO.md
2. Consulta los ejemplos en ejemplo_simple.py
3. Explora el notebook interactivo
4. Revisa los docstrings en el código fuente

---

**Proyecto de Visión por Computador - Reconocimiento de Hojas de Plantas**
*Implementación completa y profesional del pipeline de reconocimiento*
