# 🚀 Quick Start - Reconocimiento de Hojas

## ⚡ Inicio Rápido (5 minutos)

### 1️⃣ Instalar Dependencias

```bash
pip install -r requirements.txt
```

### 3️⃣ Entrenar Modelo

```bash
python main.py --mode train
```

### 4️⃣ Predecir

```bash
python main.py --mode predict --image_path data/raw/Cercis_Chinesis/1123.jpg --model_path models --classifier all --visualize
```

---

## 📋 Comandos Principales

### Entrenamiento

```bash
# Entrenar todos los clasificadores
python main.py --mode train --data_path data/raw --classifier all

# Entrenar solo SVM
python main.py --mode train --data_path data/raw --classifier svm

# Entrenar con optimización de hiperparámetros
python main.py --mode train --data_path data/raw --classifier svm --tune_hyperparameters

# Entrenar con rotación automática
python main.py --mode train --data_path data/raw --classifier all --auto_rotate
```

### Evaluación

```bash
# Evaluar todos los modelos
python main.py --mode evaluate --data_path data/raw --model_path models --classifier all

# Evaluar solo SVM
python main.py --mode evaluate --data_path data/raw --model_path models --classifier svm
```

### Predicción

```bash
# Predecir con visualización
python main.py --mode predict --image_path data/raw/Cercis_Chinesis/1123.jpg --model_path models --classifier all --visualize

# Predecir sin visualización
python main.py --mode predict --image_path path/to/leaf.jpg --model_path models --classifier svm
```

---

## 🎓 Ejemplos Interactivos

### Menú Interactivo

```bash
python ejemplo_simple.py
```

Opciones:
1. Preprocesamiento de imagen
2. Extracción de características
3. Entrenamiento de clasificador
4. Predicción con modelo entrenado
5. Ejecutar todos los ejemplos