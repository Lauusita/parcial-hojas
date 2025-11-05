"""
Módulo de utilidades para el reconocimiento de hojas de plantas.
"""
import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
import seaborn as sns


# Clases de hojas
LEAF_CLASSES = {
    0: "Acer Palmatum",
    1: "Cedrus Deodara",
    2: "Cercis Chinesis",
    3: "Citrus Reticulata Blanco",
    4: "Gingko Biloba",
    5: "Liriodendron Chinense",
    6: "Nerium Oleander"
}


def load_image(image_path: str) -> np.ndarray:
    """
    Carga una imagen desde el disco.
    
    Args:
        image_path: Ruta a la imagen
        
    Returns:
        Imagen en formato numpy array (BGR)
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"No se pudo cargar la imagen: {image_path}")
    return image


def save_image(image: np.ndarray, output_path: str) -> None:
    """
    Guarda una imagen en el disco.
    
    Args:
        image: Imagen en formato numpy array
        output_path: Ruta donde guardar la imagen
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image)


def load_dataset(data_path: str, class_mapping: Dict[str, int] = None) -> Tuple[List[str], List[int]]:
    """
    Carga las rutas de las imágenes y sus etiquetas desde un directorio.
    
    Estructura esperada:
    data_path/
        clase1/
            imagen1.jpg
            imagen2.jpg
        clase2/
            imagen1.jpg
            
    Args:
        data_path: Ruta al directorio con las imágenes
        class_mapping: Diccionario opcional para mapear nombres de clase a índices
        
    Returns:
        Tupla con listas de rutas de imágenes y etiquetas
    """
    image_paths = []
    labels = []
    
    data_path = Path(data_path)
    
    # Si no se proporciona mapeo, crear uno automáticamente
    if class_mapping is None:
        class_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])
        class_mapping = {d.name: idx for idx, d in enumerate(class_dirs)}
    
    # Recorrer cada directorio de clase
    for class_name, class_idx in class_mapping.items():
        class_dir = data_path / class_name
        if not class_dir.exists():
            print(f"Advertencia: No se encontró el directorio {class_dir}")
            continue
            
        # Cargar todas las imágenes de la clase
        for img_path in class_dir.glob("*"):
            if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                image_paths.append(str(img_path))
                labels.append(class_idx)
    
    return image_paths, labels


def visualize_images(images: List[np.ndarray], titles: List[str] = None, 
                     figsize: Tuple[int, int] = (15, 5), cmap: str = None) -> None:
    """
    Visualiza múltiples imágenes en una fila.
    
    Args:
        images: Lista de imágenes a visualizar
        titles: Lista de títulos para cada imagen
        figsize: Tamaño de la figura
        cmap: Mapa de colores (None para BGR, 'gray' para escala de grises)
    """
    n_images = len(images)
    fig, axes = plt.subplots(1, n_images, figsize=figsize)
    
    if n_images == 1:
        axes = [axes]
    
    for idx, (ax, img) in enumerate(zip(axes, images)):
        if cmap is None and len(img.shape) == 3:
            # Convertir de BGR a RGB para matplotlib
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        ax.imshow(img, cmap=cmap)
        ax.axis('off')
        
        if titles and idx < len(titles):
            ax.set_title(titles[idx])
    
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], 
                         title: str = "Matriz de Confusión",
                         figsize: Tuple[int, int] = (10, 8),
                         save_path: str = None) -> None:
    """
    Visualiza una matriz de confusión.
    
    Args:
        cm: Matriz de confusión
        class_names: Nombres de las clases
        title: Título del gráfico
        figsize: Tamaño de la figura
        save_path: Ruta donde guardar la figura (opcional)
    """
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Número de muestras'})
    plt.title(title)
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_feature_importance(feature_names: List[str], importances: np.ndarray,
                           title: str = "Importancia de Características",
                           figsize: Tuple[int, int] = (10, 6),
                           save_path: str = None) -> None:
    """
    Visualiza la importancia de las características.
    
    Args:
        feature_names: Nombres de las características
        importances: Valores de importancia
        title: Título del gráfico
        figsize: Tamaño de la figura
        save_path: Ruta donde guardar la figura (opcional)
    """
    # Ordenar por importancia
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=figsize)
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), 
               [feature_names[i] for i in indices], 
               rotation=45, ha='right')
    plt.title(title)
    plt.xlabel('Característica')
    plt.ylabel('Importancia')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_class_mapping_from_flavia() -> Dict[str, int]:
    """
    Crea un mapeo de nombres de clase a índices para el dataset Flavia.
    
    Returns:
        Diccionario con mapeo de nombres a índices
    """
    return {
        "Acer_Palmatum": 0,
        "Cedrus_Deodara": 1,
        "Cercis_Chinesis": 2,
        "Citrus_Reticulata_Blanco": 3,
        "Gingko_Biloba": 4,
        "Liriodendron_Chinense": 5,
        "Nerium_Oleander": 6
    }


def print_dataset_info(image_paths: List[str], labels: List[int]) -> None:
    """
    Imprime información sobre el dataset.
    
    Args:
        image_paths: Lista de rutas de imágenes
        labels: Lista de etiquetas
    """
    print(f"\n{'='*60}")
    print(f"INFORMACIÓN DEL DATASET")
    print(f"{'='*60}")
    print(f"Total de imágenes: {len(image_paths)}")
    print(f"\nDistribución por clase:")
    
    unique_labels, counts = np.unique(labels, return_counts=True)
    for label, count in zip(unique_labels, counts):
        class_name = LEAF_CLASSES.get(label, f"Clase {label}")
        print(f"  {class_name}: {count} imágenes")
    
    print(f"{'='*60}\n")
