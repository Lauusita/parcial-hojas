"""
Módulo de reconocimiento de hojas de plantas.

Este paquete contiene los módulos necesarios para:
- Preprocesamiento de imágenes de hojas
- Extracción de características geométricas y momentos Hu
- Clasificación usando SVM, KNN y MLP
"""

from .preprocessing import LeafPreprocessor, preprocess_image
from .feature_extraction import LeafFeatureExtractor, extract_features_from_image
from .classification import LeafClassifier, EnsembleClassifier
from .utils import (
    load_image,
    save_image,
    load_dataset,
    visualize_images,
    plot_confusion_matrix,
    LEAF_CLASSES
)

__version__ = '1.0.0'
__author__ = 'Proyecto Visión por Computador'

__all__ = [
    'LeafPreprocessor',
    'preprocess_image',
    'LeafFeatureExtractor',
    'extract_features_from_image',
    'LeafClassifier',
    'EnsembleClassifier',
    'load_image',
    'save_image',
    'load_dataset',
    'visualize_images',
    'plot_confusion_matrix',
    'LEAF_CLASSES'
]
