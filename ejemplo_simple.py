"""
Ejemplo simple de uso del sistema de reconocimiento de hojas.

Este script demuestra cómo usar el sistema de forma programática.
"""
import sys
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# Añadir src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import LeafPreprocessor
from src.feature_extraction import LeafFeatureExtractor
from src.classification import LeafClassifier
from src.utils import (load_dataset, print_dataset_info, plot_confusion_matrix,
                  LEAF_CLASSES, visualize_images)


def ejemplo_preprocesamiento():
    """
    Ejemplo de preprocesamiento de una imagen.
    """
    print("\n" + "="*70)
    print("EJEMPLO 1: PREPROCESAMIENTO DE IMAGEN")
    print("="*70)
    
    # Ruta a una imagen de ejemplo (ajusta según tu dataset)
    image_path = "data/raw/Acer_Palmatum/1003.jpg"
    
    if not os.path.exists(image_path):
        print(f"Advertencia: No se encontró la imagen {image_path}")
        print("Ajusta la ruta en el script para usar una imagen de tu dataset.")
        return
    
    # Cargar imagen
    print(f"\n1. Cargando imagen: {image_path}")
    image = cv2.imread(image_path)
    print(f"   Tamaño original: {image.shape}")
    
    # Crear preprocessor
    print("\n2. Creando preprocessor...")
    preprocessor = LeafPreprocessor(
        target_size=(300, 300),
        blur_kernel=(5, 5),
        use_adaptive_threshold=True
    )
    
    # Procesar imagen
    print("\n3. Procesando imagen...")
    processed_img, mask = preprocessor.process(image, auto_rotate=True)
    print(f"   Imagen procesada: {processed_img.shape}")
    print(f"   Máscara binaria: {mask.shape}")
    
    # Guardar resultados
    output_dir = "results/ejemplos"
    os.makedirs(output_dir, exist_ok=True)
    
    cv2.imwrite(f"{output_dir}/original.jpg", image)
    cv2.imwrite(f"{output_dir}/procesada.jpg", processed_img)
    cv2.imwrite(f"{output_dir}/mascara.jpg", mask)
    
    print(f"\n4. Resultados guardados en: {output_dir}/")
    print("   - original.jpg")
    print("   - procesada.jpg")
    print("   - mascara.jpg")


def ejemplo_extraccion_caracteristicas():
    """
    Ejemplo de extracción de características.
    """
    print("\n" + "="*70)
    print("EJEMPLO 2: EXTRACCIÓN DE CARACTERÍSTICAS")
    print("="*70)
    
    # Ruta a una imagen de ejemplo
    image_path = "data/raw/Acer_Palmatum/1003.jpg"
    
    if not os.path.exists(image_path):
        print(f"Advertencia: No se encontró la imagen {image_path}")
        return
    
    # Preprocesar
    print("\n1. Preprocesando imagen...")
    image = cv2.imread(image_path)
    preprocessor = LeafPreprocessor()
    processed_img, mask = preprocessor.process(image)
    
    # Extraer características
    print("\n2. Extrayendo características...")
    extractor = LeafFeatureExtractor()
    features = extractor.extract_features(mask)
    features_dict = extractor.extract_features_dict(mask)
    
    # Mostrar características
    print("\n3. Características extraídas:")
    print(f"   Total de características: {len(features)}")
    print("\n   Valores:")
    for name, value in features_dict.items():
        print(f"   - {name:30s}: {value:10.4f}")
    
    # Visualizar características
    print("\n4. Visualizando características geométricas...")
    vis_img = extractor.visualize_features(mask, processed_img)
    
    output_dir = "results/ejemplos"
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(f"{output_dir}/caracteristicas_visualizadas.jpg", vis_img)
    
    print(f"   Guardado en: {output_dir}/caracteristicas_visualizadas.jpg")


def ejemplo_entrenamiento_simple():
    """
    Ejemplo de entrenamiento de clasificador con dataset real.
    """
    print("\n" + "="*70)
    print("EJEMPLO 3: ENTRENAMIENTO DE CLASIFICADOR")
    print("="*70)
    
    # Cargar dataset real
    data_path = "data/raw"
    print("\n1. Cargando dataset real...")
    image_paths, labels = load_dataset(data_path)
    print_dataset_info(image_paths, labels)
    
    if len(image_paths) == 0:
        print("Error: No se encontraron imágenes en data/raw")
        return
    
    # Split
    X_train_paths, X_test_paths, y_train, y_test = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"   Train paths: {len(X_train_paths)} | Test paths: {len(X_test_paths)}")
    
    # Preprocesamiento (usar mismos parámetros efectivos que main por defecto)
    print("\n2. Preprocesando imágenes...")
    preprocessor = LeafPreprocessor(
        blur_kernel=(3, 3),
        use_adaptive_threshold=False,
        morph_kernel_size=5,
        morph_iterations=1,
    )
    
    train_masks = []
    for i, p in enumerate(X_train_paths):
        if (i + 1) % 50 == 0:
            print(f"   Procesadas {i + 1}/{len(X_train_paths)} train")
        img = cv2.imread(p)
        if img is None:
            continue
        _, m = preprocessor.process(img, auto_rotate=True)
        train_masks.append(m)
    
    test_masks = []
    for i, p in enumerate(X_test_paths):
        if (i + 1) % 50 == 0:
            print(f"   Procesadas {i + 1}/{len(X_test_paths)} test")
        img = cv2.imread(p)
        if img is None:
            continue
        _, m = preprocessor.process(img, auto_rotate=True)
        test_masks.append(m)
    print(f"   Total: {len(train_masks)} train, {len(test_masks)} test")
    
    # Extracción de características
    print("\n3. Extrayendo características...")
    extractor = LeafFeatureExtractor()
    X_train = extractor.extract_batch(train_masks)
    X_test = extractor.extract_batch(test_masks)
    y_train = np.array(y_train[:X_train.shape[0]])
    y_test = np.array(y_test[:X_test.shape[0]])
    print(f"   Shapes -> Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Entrenar SVM
    print("\n4. Entrenando clasificador SVM...")
    classifier = LeafClassifier('svm', random_state=42)
    class_names = [LEAF_CLASSES[i] for i in sorted(LEAF_CLASSES.keys())]
    train_results = classifier.train(X_train, y_train, class_names)
    print(f"   Train Accuracy: {train_results['train_accuracy']:.4f}")
    print(f"   CV Mean: {train_results['cv_mean']:.4f} (+/- {train_results['cv_std']:.4f})")
    
    # Evaluar
    print("\n5. Evaluando clasificador...")
    eval_results = classifier.evaluate(X_test, y_test)
    print(f"   Test Accuracy: {eval_results['accuracy']:.4f}")
    print(f"   Precision: {eval_results['precision']:.4f}")
    print(f"   Recall: {eval_results['recall']:.4f}")
    print(f"   F1-Score: {eval_results['f1_score']:.4f}")
    
    # Guardar modelo
    print("\n6. Guardando modelo...")
    model_dir = "models/ejemplos"
    os.makedirs(model_dir, exist_ok=True)
    model_path = f"{model_dir}/svm_ejemplo.pkl"
    classifier.save(model_path)
    print(f"   Modelo guardado en: {model_path}")


def ejemplo_prediccion():
    """
    Ejemplo de predicción con un modelo entrenado.
    """
    print("\n" + "="*70)
    print("EJEMPLO 4: PREDICCIÓN CON MODELO ENTRENADO")
    print("="*70)
    
    # Verificar si existe un modelo entrenado
    model_path = "models/svm_model.pkl"
    
    if not os.path.exists(model_path):
        print(f"\nAdvertencia: No se encontró el modelo {model_path}")
        print("Primero entrena un modelo con: python main.py --mode train")
        return
    
    # Ruta a una imagen de ejemplo
    image_path = "data/raw/Acer_Palmatum/1003.jpg"
    
    
    if not os.path.exists(image_path):
        print(f"Advertencia: No se encontró la imagen {image_path}")
        return
    
    # Cargar y preprocesar imagen
    print(f"\n1. Cargando y preprocesando imagen: {image_path}")
    image = cv2.imread(image_path)
    preprocessor = LeafPreprocessor()
    processed_img, mask = preprocessor.process(image)
    
    # Extraer características
    print("\n2. Extrayendo características...")
    extractor = LeafFeatureExtractor()
    features = extractor.extract_features(mask).reshape(1, -1)
    
    # Cargar modelo
    print("\n3. Cargando modelo...")
    classifier = LeafClassifier('svm')
    classifier.load(model_path)
    
    # Predecir
    print("\n4. Realizando predicción...")
    prediction = classifier.predict(features)[0]
    probabilities = classifier.predict_proba(features)[0]
    
    # Mostrar resultados
    print("\n" + "="*70)
    print("RESULTADO DE PREDICCIÓN")
    print("="*70)
    print(f"\nClase predicha: {LEAF_CLASSES[prediction]}")
    print(f"Índice de clase: {prediction}")
    print("\nProbabilidades por clase:")
    
    for i, prob in enumerate(probabilities):
        print(f"  {LEAF_CLASSES[i]:30s}: {prob:.4f}")


def menu_principal():
    """
    Menú principal para seleccionar ejemplos.
    """
    print("\n" + "="*70)
    print("EJEMPLOS DE USO - RECONOCIMIENTO DE HOJAS DE PLANTAS")
    print("="*70)
    print("\nSelecciona un ejemplo:")
    print("  1. Preprocesamiento de imagen")
    print("  2. Extracción de características")
    print("  3. Entrenamiento de clasificador (datos reales)")
    print("  4. Predicción con modelo entrenado")
    print("  5. Ejecutar todos los ejemplos")
    print("  0. Salir")
    
    while True:
        try:
            opcion = input("\nOpción: ").strip()
            
            if opcion == '1':
                ejemplo_preprocesamiento()
            elif opcion == '2':
                ejemplo_extraccion_caracteristicas()
            elif opcion == '3':
                ejemplo_entrenamiento_simple()
            elif opcion == '4':
                ejemplo_prediccion()
            elif opcion == '5':
                ejemplo_preprocesamiento()
                ejemplo_extraccion_caracteristicas()
                ejemplo_entrenamiento_simple()
                ejemplo_prediccion()
            elif opcion == '0':
                print("\n¡Hasta luego!")
                break
            else:
                print("Opción no válida. Intenta de nuevo.")
            
            input("\nPresiona Enter para continuar...")
            
        except KeyboardInterrupt:
            print("\n\n¡Hasta luego!")
            break
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == '__main__':
    # Si se ejecuta sin argumentos, mostrar menú
    if len(sys.argv) == 1:
        menu_principal()
    else:
        # Ejecutar ejemplo específico
        if sys.argv[1] == '1':
            ejemplo_preprocesamiento()
        elif sys.argv[1] == '2':
            ejemplo_extraccion_caracteristicas()
        elif sys.argv[1] == '3':
            ejemplo_entrenamiento_simple()
        elif sys.argv[1] == '4':
            ejemplo_prediccion()
        else:
            print("Uso: python ejemplo_simple.py [1|2|3|4]")
            print("  1: Preprocesamiento")
            print("  2: Extracción de características")
            print("  3: Entrenamiento")
            print("  4: Predicción")
