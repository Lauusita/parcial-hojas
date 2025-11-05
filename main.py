"""
Script principal para el reconocimiento de hojas de plantas.

Uso:
    python main.py --mode train --data_path data/raw
    python main.py --mode evaluate --data_path data/raw --model_path models/
    python main.py --mode predict --image_path path/to/image.jpg --model_path models/
"""
import os
import sys
import argparse
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Añadir src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import LeafPreprocessor
from src.feature_extraction import LeafFeatureExtractor
from src.classification import LeafClassifier, EnsembleClassifier
from src.utils import (load_dataset, print_dataset_info, plot_confusion_matrix,
                  LEAF_CLASSES, visualize_images)

def train_mode(args):
    """
    Modo de entrenamiento.
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*70)
    print("MODO ENTRENAMIENTO - Reconocimiento de Hojas de Plantas")
    print("="*70)
    
    # Cargar dataset
    print("\n[1/6] Cargando dataset...")
    image_paths, labels = load_dataset(args.data_path)
    print_dataset_info(image_paths, labels)
    
    if len(image_paths) == 0:
        print("Error: No se encontraron imágenes en el directorio especificado.")
        print(f"Asegúrese de que {args.data_path} contiene subdirectorios con imágenes.")
        return
    
    # Dividir en train/test
    X_train_paths, X_test_paths, y_train, y_test = train_test_split(
        image_paths, labels, test_size=args.test_size, 
        random_state=args.random_state, stratify=labels
    )
    
    print(f"Conjunto de entrenamiento: {len(X_train_paths)} imágenes")
    print(f"Conjunto de prueba: {len(X_test_paths)} imágenes")
    
    # Preprocesamiento
    print("\n[2/6] Preprocesando imágenes...")
    preprocessor = LeafPreprocessor(
        blur_kernel=tuple(args.blur_kernel),
        use_adaptive_threshold=args.use_adaptive_threshold,
        adaptive_block_size=args.adaptive_block_size,
        adaptive_C=args.adaptive_C,
        morph_kernel_size=args.morph_kernel_size,
        morph_iterations=args.morph_iterations,
        use_clahe=args.use_clahe,
        segmentation_mode=args.segmentation_mode,
        use_convex_hull=args.use_convex_hull,
        fill_holes=(not args.no_fill_holes),
    )
    
    train_masks = []
    for i, img_path in enumerate(X_train_paths):
        if (i + 1) % 50 == 0:
            print(f"  Procesadas {i + 1}/{len(X_train_paths)} imágenes de entrenamiento")
        
        try:
            image = cv2.imread(img_path)
            if image is None:
                print(f"  Advertencia: No se pudo cargar {img_path}")
                continue
            
            _, mask = preprocessor.process(image, auto_rotate=args.auto_rotate)
            train_masks.append(mask)
        except Exception as e:
            print(f"  Error procesando {img_path}: {e}")
    
    test_masks = []
    for i, img_path in enumerate(X_test_paths):
        if (i + 1) % 50 == 0:
            print(f"  Procesadas {i + 1}/{len(X_test_paths)} imágenes de prueba")
        
        try:
            image = cv2.imread(img_path)
            if image is None:
                print(f"  Advertencia: No se pudo cargar {img_path}")
                continue
            
            _, mask = preprocessor.process(image, auto_rotate=args.auto_rotate)
            test_masks.append(mask)
        except Exception as e:
            print(f"  Error procesando {img_path}: {e}")
    
    print(f"  Total procesadas: {len(train_masks)} entrenamiento, {len(test_masks)} prueba")
    
    # Extracción de características
    print("\n[3/6] Extrayendo características...")
    extractor = LeafFeatureExtractor()
    
    X_train = extractor.extract_batch(train_masks)
    X_test = extractor.extract_batch(test_masks)
    
    # Ajustar etiquetas al número real de muestras con features extraídas
    y_train = np.array(y_train[:X_train.shape[0]])
    y_test = np.array(y_test[:X_test.shape[0]])
    
    # Verificaciones
    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        print("Error: No se pudieron extraer características de las máscaras. Revisa el preprocesamiento/binarización.")
        return
    
    print(f"  Características extraídas: {X_train.shape[1]} dimensiones")
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Nombres de clases
    # Nombres de clases (dinámico según carpetas presentes)
    data_dir = Path(args.data_path)
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    pretty_map = {
        "Acer_Palmatum": "Acer Palmatum",
        "Cedrus_Deodara": "Cedrus Deodara",
        "Cercis_Chinesis": "Cercis Chinesis",
        "Citrus_Reticulata_Blanco": "Citrus Reticulata Blanco",
        "Gingko_Biloba": "Gingko Biloba",
        "Liriodendron_Chinense": "Liriodendron Chinense",
        "Nerium_Oleander": "Nerium Oleander",
    }
    class_names = [pretty_map.get(d.name, d.name.replace('_', ' ')) for d in class_dirs]
    
    # Entrenamiento
    print("\n[4/6] Entrenando clasificadores...")
    
    if args.classifier == 'all':
        # Entrenar ensemble
        ensemble = EnsembleClassifier(random_state=args.random_state)
        train_results = ensemble.train(X_train, y_train, class_names)
        
        # Guardar modelos
        print("\n[5/6] Guardando modelos...")
        ensemble.save(args.model_path)
        
        # Evaluación
        print("\n[6/6] Evaluando modelos...")
        eval_results = ensemble.evaluate(X_test, y_test)
        
        # Mostrar resultados
        print("\n" + "="*70)
        print("RESULTADOS DE EVALUACIÓN")
        print("="*70)
        
        for name in ['svm', 'knn', 'mlp', 'ensemble_hard', 'ensemble_soft']:
            if name in eval_results:
                acc = eval_results[name]['accuracy']
                print(f"\n{name.upper()}: Accuracy = {acc:.4f}")
                
                if name in ['svm', 'knn', 'mlp']:
                    report = eval_results[name]['classification_report']
                    print(f"  Precision: {report['weighted avg']['precision']:.4f}")
                    print(f"  Recall: {report['weighted avg']['recall']:.4f}")
                    print(f"  F1-Score: {report['weighted avg']['f1-score']:.4f}")
        
        # Guardar matrices de confusión
        results_dir = Path(args.results_path)
        results_dir.mkdir(exist_ok=True)
        
        for name in ['svm', 'knn', 'mlp']:
            cm = eval_results[name]['confusion_matrix']
            plot_confusion_matrix(
                cm, class_names, 
                title=f"Matriz de Confusión - {name.upper()}",
                save_path=str(results_dir / f"confusion_matrix_{name}.png")
            )
    
    else:
        # Entrenar un solo clasificador
        classifier = LeafClassifier(args.classifier, random_state=args.random_state)
        
        if args.tune_hyperparameters:
            print(f"  Optimizando hiperparámetros para {args.classifier.upper()}...")
            tune_results = classifier.hyperparameter_tuning(X_train, y_train)
            print(f"  Mejores parámetros: {tune_results['best_params']}")
            print(f"  Mejor score: {tune_results['best_score']:.4f}")
        else:
            train_results = classifier.train(X_train, y_train, class_names)
            print(f"  Train Accuracy: {train_results['train_accuracy']:.4f}")
            print(f"  CV Mean: {train_results['cv_mean']:.4f} (+/- {train_results['cv_std']:.4f})")
        
        # Guardar modelo
        print("\n[5/6] Guardando modelo...")
        os.makedirs(args.model_path, exist_ok=True)
        model_file = os.path.join(args.model_path, f"{args.classifier}_model.pkl")
        classifier.save(model_file)
        
        # Evaluación
        print("\n[6/6] Evaluando modelo...")
        eval_results = classifier.evaluate(X_test, y_test)
        
        # Mostrar resultados
        print("\n" + "="*70)
        print("RESULTADOS DE EVALUACIÓN")
        print("="*70)
        print(f"\nAccuracy: {eval_results['accuracy']:.4f}")
        print(f"Precision: {eval_results['precision']:.4f}")
        print(f"Recall: {eval_results['recall']:.4f}")
        print(f"F1-Score: {eval_results['f1_score']:.4f}")
        
        # Guardar matriz de confusión
        results_dir = Path(args.results_path)
        results_dir.mkdir(exist_ok=True)
        
        plot_confusion_matrix(
            eval_results['confusion_matrix'], class_names,
            title=f"Matriz de Confusión - {args.classifier.upper()}",
            save_path=str(results_dir / f"confusion_matrix_{args.classifier}.png")
        )
    
    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)


def evaluate_mode(args):
    """
    Modo de evaluación.
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*70)
    print("MODO EVALUACIÓN - Reconocimiento de Hojas de Plantas")
    print("="*70)
    
    # Cargar dataset
    print("\n[1/4] Cargando dataset...")
    image_paths, labels = load_dataset(args.data_path)
    print_dataset_info(image_paths, labels)
    
    # Preprocesamiento
    print("\n[2/4] Preprocesando imágenes...")
    preprocessor = LeafPreprocessor(
        blur_kernel=tuple(args.blur_kernel),
        use_adaptive_threshold=args.use_adaptive_threshold,
        adaptive_block_size=args.adaptive_block_size,
        adaptive_C=args.adaptive_C,
        morph_kernel_size=args.morph_kernel_size,
        morph_iterations=args.morph_iterations,
    )
    
    masks = []
    for i, img_path in enumerate(image_paths):
        if (i + 1) % 50 == 0:
            print(f"  Procesadas {i + 1}/{len(image_paths)} imágenes")
        
        try:
            image = cv2.imread(img_path)
            if image is None:
                continue
            
            _, mask = preprocessor.process(image, auto_rotate=args.auto_rotate)

            masks.append(mask)
        except Exception as e:
            print(f"  Error procesando {img_path}: {e}")
    
    # Extracción de características
    print("\n[3/4] Extrayendo características...")
    extractor = LeafFeatureExtractor()
    X = extractor.extract_batch(masks)
    y = np.array(labels[:len(masks)])
    
    # Cargar y evaluar modelos
    print("\n[4/4] Evaluando modelos...")
    
    class_names = [LEAF_CLASSES[i] for i in sorted(LEAF_CLASSES.keys())]
    
    if args.classifier == 'all':
        ensemble = EnsembleClassifier()
        ensemble.load(args.model_path)
        eval_results = ensemble.evaluate(X, y)
        
        print("\n" + "="*70)
        print("RESULTADOS DE EVALUACIÓN")
        print("="*70)
        
        for name in ['svm', 'knn', 'mlp', 'ensemble_hard', 'ensemble_soft']:
            if name in eval_results:
                acc = eval_results[name]['accuracy']
                print(f"\n{name.upper()}: Accuracy = {acc:.4f}")
    else:
        classifier = LeafClassifier(args.classifier)
        model_file = os.path.join(args.model_path, f"{args.classifier}_model.pkl")
        classifier.load(model_file)
        
        eval_results = classifier.evaluate(X, y)
        
        print("\n" + "="*70)
        print("RESULTADOS DE EVALUACIÓN")
        print("="*70)
        print(f"\nAccuracy: {eval_results['accuracy']:.4f}")
        print(f"Precision: {eval_results['precision']:.4f}")
        print(f"Recall: {eval_results['recall']:.4f}")
        print(f"F1-Score: {eval_results['f1_score']:.4f}")


def predict_mode(args):
    """
    Modo de predicción para una imagen individual.
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*70)
    print("MODO PREDICCIÓN - Reconocimiento de Hojas de Plantas")
    print("="*70)
    
    # Cargar imagen
    print(f"\n[1/4] Cargando imagen: {args.image_path}")
    image = cv2.imread(args.image_path)
    if image is None:
        print(f"Error: No se pudo cargar la imagen {args.image_path}")
        return
    
    # Preprocesamiento
    print("\n[2/4] Preprocesando imagen...")
    preprocessor = LeafPreprocessor(
        blur_kernel=tuple(args.blur_kernel),
        use_adaptive_threshold=args.use_adaptive_threshold,
        adaptive_block_size=args.adaptive_block_size,
        adaptive_C=args.adaptive_C,
        morph_kernel_size=args.morph_kernel_size,
        morph_iterations=args.morph_iterations,
        use_clahe=args.use_clahe,
        segmentation_mode=args.segmentation_mode,
        use_convex_hull=args.use_convex_hull,
        fill_holes=(not args.no_fill_holes),
    )
    processed_img, mask = preprocessor.process(image, auto_rotate=args.auto_rotate)
    # Guardar pasos intermedios si se solicita
    if getattr(args, 'dump_preprocess', None):
        out_dir = Path(args.dump_preprocess)
        out_dir.mkdir(parents=True, exist_ok=True)
        steps = preprocessor.process(image, auto_rotate=args.auto_rotate, return_steps=True)
        for k, img in steps.items():
            fname = out_dir / f"{k}.png"
            if img.ndim == 2:
                cv2.imwrite(str(fname), img)
            else:
                cv2.imwrite(str(fname), cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    # Extracción de características
    print("\n[3/4] Extrayendo características...")
    extractor = LeafFeatureExtractor()
    features = extractor.extract_features(mask).reshape(1, -1)
    
    # Cargar modelo y predecir
    print("\n[4/4] Realizando predicción...")
    
    if args.classifier == 'all':
        ensemble = EnsembleClassifier()
        ensemble.load(args.model_path)
        prediction = ensemble.predict(features, voting='soft')[0]
    else:
        classifier = LeafClassifier(args.classifier)
        model_file = os.path.join(args.model_path, f"{args.classifier}_model.pkl")
        classifier.load(model_file)
        prediction = classifier.predict(features)[0]
    
    # Mostrar resultado
    # Determinar nombres de clase desde el modelo si es posible
    predicted_class = None
    try:
        if args.classifier == 'all':
            # tomar class_names del primer clasificador cargado
            model_class_names = None
            for clf in ensemble.classifiers.values():
                if getattr(clf, 'class_names', None):
                    model_class_names = clf.class_names
                    break
            if model_class_names:
                predicted_class = model_class_names[prediction]
        else:
            if getattr(classifier, 'class_names', None):
                predicted_class = classifier.class_names[prediction]
    except Exception:
        predicted_class = None

    if predicted_class is None:
        # Fallback dinámico basado en carpetas
        data_dir = Path(args.data_path)
        class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
        pretty_map = {
            "Acer_Palmatum": "Acer Palmatum",
            "Cedrus_Deodara": "Cedrus Deodara",
            "Cercis_Chinesis": "Cercis Chinesis",
            "Citrus_Reticulata_Blanco": "Citrus Reticulata Blanco",
            "Gingko_Biloba": "Gingko Biloba",
            "Liriodendron_Chinense": "Liriodendron Chinense",
            "Nerium_Oleander": "Nerium Oleander",
        }
        class_names = [pretty_map.get(d.name, d.name.replace('_', ' ')) for d in class_dirs]
        if 0 <= prediction < len(class_names):
            predicted_class = class_names[prediction]
        else:
            # último recurso
            predicted_class = LEAF_CLASSES.get(prediction, str(prediction))
    
    print("\n" + "="*70)
    print("RESULTADO DE PREDICCIÓN")
    print("="*70)
    print(f"\nClase predicha: {predicted_class}")
    print(f"Índice de clase: {prediction}")
    
    # Visualizar
    if args.visualize:
        visualize_images(
            [image, processed_img, mask],
            titles=['Original', 'Procesada', 'Máscara'],
            cmap=None
        )


def main():
    """
    Función principal.
    """
    parser = argparse.ArgumentParser(
        description='Reconocimiento de Hojas de Plantas usando Visión por Computador'
    )
    
    parser.add_argument('--mode', type=str, required=True,
                       choices=['train', 'evaluate', 'predict'],
                       help='Modo de operación')
    
    parser.add_argument('--data_path', type=str, default='data/raw',
                       help='Ruta al directorio con las imágenes')
    
    parser.add_argument('--model_path', type=str, default='models',
                       help='Ruta para guardar/cargar modelos')
    
    parser.add_argument('--results_path', type=str, default='results',
                       help='Ruta para guardar resultados')
    
    parser.add_argument('--classifier', type=str, default='all',
                       choices=['svm', 'knn', 'mlp', 'all'],
                       help='Tipo de clasificador a usar')
    
    parser.add_argument('--image_path', type=str,
                       help='Ruta a la imagen para predicción (modo predict)')
    
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Proporción del dataset para prueba')
    
    parser.add_argument('--random_state', type=int, default=42,
                       help='Semilla para reproducibilidad')
    
    parser.add_argument('--auto_rotate', action='store_true',
                       help='Rotar automáticamente las hojas')
    
    parser.add_argument('--tune_hyperparameters', action='store_true',
                       help='Optimizar hiperparámetros (solo con un clasificador)')
    
    parser.add_argument('--visualize', action='store_true',
                       help='Visualizar resultados (modo predict)')

    # Preprocessing controls
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--use_adaptive_threshold', dest='use_adaptive_threshold', action='store_true',
                       help='Usar umbral adaptativo (por defecto)')
    group.add_argument('--no_adaptive_threshold', dest='use_adaptive_threshold', action='store_false',
                       help='Desactivar umbral adaptativo (usar Otsu)')
    # Recomendado por defecto: Otsu (no adaptativo)
    parser.set_defaults(use_adaptive_threshold=False)

    parser.add_argument('--adaptive_block_size', type=int, default=11,
                       help='Tamaño de bloque para umbral adaptativo (impar)')
    parser.add_argument('--adaptive_C', type=int, default=2,
                       help='Constante C para umbral adaptativo')
    parser.add_argument('--blur_kernel', type=int, nargs=2, default=[3, 3],
                       help='Kernel de blur (ancho alto)')
    parser.add_argument('--morph_kernel_size', type=int, default=5,
                       help='Tamaño de kernel morfológico (aprox. impar)')
    parser.add_argument('--morph_iterations', type=int, default=1,
                       help='Iteraciones de operaciones morfológicas')
    parser.add_argument('--segmentation_mode', type=str, default='gray', choices=['gray','color','auto'],
                       help='Modo de segmentación: gris, basado en color (ExG) o automático')
    parser.add_argument('--use_clahe', action='store_true',
                       help='Aplicar CLAHE sobre la imagen en gris antes de umbralizar')
    parser.add_argument('--use_convex_hull', action='store_true',
                       help='Usar el casco convexo del contorno para enmascarar la hoja')
    parser.add_argument('--no_fill_holes', action='store_true',
                       help='No rellenar agujeros internos en la máscara binaria')
    
    # Activar auto_rotate por defecto (se puede desactivar no pasando el flag)
    parser.set_defaults(auto_rotate=True)
    parser.add_argument('--dump_preprocess', type=str,
                       help='Ruta de carpeta para guardar pasos intermedios del preprocesado (modo predict)')
    args = parser.parse_args()
    
    # Ejecutar modo correspondiente
    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'evaluate':
        evaluate_mode(args)
    elif args.mode == 'predict':
        if not args.image_path:
            print("Error: --image_path es requerido en modo predict")
            return
        predict_mode(args)


if __name__ == '__main__':
    main()
