"""
Módulo de clasificación de hojas.

Implementa tres clasificadores:
1. SVM (Support Vector Machine)
2. KNN (K-Nearest Neighbors)
3. MLP (Multi-Layer Perceptron - Red Neuronal)
"""
import numpy as np
import joblib
from typing import Dict, Tuple, List, Optional
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_recall_fscore_support)
import os


class LeafClassifier:
    """
    Clase base para clasificadores de hojas.
    """
    
    def __init__(self, classifier_type: str = 'svm', random_state: int = 42):
        """
        Inicializa el clasificador.
        
        Args:
            classifier_type: Tipo de clasificador ('svm', 'knn', 'mlp')
            random_state: Semilla para reproducibilidad
        """
        self.classifier_type = classifier_type.lower()
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.classifier = None
        self.is_trained = False
        self.class_names = None
        
        self._initialize_classifier()
    
    def _initialize_classifier(self):
        """
        Inicializa el clasificador según el tipo especificado.
        """
        if self.classifier_type == 'svm':
            self.classifier = SVC(
                kernel='rbf',
                C=10.0,
                gamma='scale',
                random_state=self.random_state,
                probability=True
            )
        elif self.classifier_type == 'knn':
            self.classifier = KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                metric='euclidean'
            )
        elif self.classifier_type == 'mlp':
            self.classifier = MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                alpha=0.0001,
                batch_size='auto',
                learning_rate='adaptive',
                learning_rate_init=0.001,
                max_iter=500,
                random_state=self.random_state,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10
            )
        else:
            raise ValueError(f"Tipo de clasificador no válido: {self.classifier_type}")
    
    def preprocess_features(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """
        Normaliza las características usando StandardScaler.
        
        Args:
            X: Matriz de características
            fit: Si ajustar el scaler (True para entrenamiento)
            
        Returns:
            Características normalizadas
        """
        if fit:
            return self.scaler.fit_transform(X)
        else:
            return self.scaler.transform(X)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             class_names: List[str] = None) -> Dict[str, float]:
        """
        Entrena el clasificador.
        
        Args:
            X_train: Características de entrenamiento
            y_train: Etiquetas de entrenamiento
            class_names: Nombres de las clases (opcional)
            
        Returns:
            Diccionario con métricas de entrenamiento
        """
        # Normalizar características
        X_train_scaled = self.preprocess_features(X_train, fit=True)
        
        # Entrenar
        self.classifier.fit(X_train_scaled, y_train)
        self.is_trained = True
        self.class_names = class_names
        
        # Calcular accuracy en entrenamiento
        train_pred = self.classifier.predict(X_train_scaled)
        train_accuracy = accuracy_score(y_train, train_pred)
        
        # Validación cruzada
        cv_scores = cross_val_score(self.classifier, X_train_scaled, y_train, 
                                    cv=5, scoring='accuracy')
        
        return {
            'train_accuracy': train_accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predice las clases para nuevas muestras.
        
        Args:
            X: Características de las muestras
            
        Returns:
            Predicciones
        """
        if not self.is_trained:
            raise ValueError("El clasificador no ha sido entrenado")
        
        X_scaled = self.preprocess_features(X, fit=False)
        return self.classifier.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predice las probabilidades de clase para nuevas muestras.
        
        Args:
            X: Características de las muestras
            
        Returns:
            Probabilidades de clase
        """
        if not self.is_trained:
            raise ValueError("El clasificador no ha sido entrenado")
        
        X_scaled = self.preprocess_features(X, fit=False)
        
        if hasattr(self.classifier, 'predict_proba'):
            return self.classifier.predict_proba(X_scaled)
        else:
            raise ValueError(f"El clasificador {self.classifier_type} no soporta predict_proba")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evalúa el clasificador en datos de prueba.
        
        Args:
            X_test: Características de prueba
            y_test: Etiquetas de prueba
            
        Returns:
            Diccionario con métricas de evaluación
        """
        if not self.is_trained:
            raise ValueError("El clasificador no ha sido entrenado")
        
        # Predecir
        y_pred = self.predict(X_test)
        
        # Calcular métricas
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, average='weighted', zero_division=0
        )
        
        # Matriz de confusión
        cm = confusion_matrix(y_test, y_pred)
        
        # Reporte de clasificación
        if self.class_names:
            report = classification_report(y_test, y_pred, 
                                          target_names=self.class_names,
                                          output_dict=True,
                                          zero_division=0)
        else:
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report,
            'predictions': y_pred
        }
    
    def save(self, filepath: str):
        """
        Guarda el modelo entrenado.
        
        Args:
            filepath: Ruta donde guardar el modelo
        """
        if not self.is_trained:
            raise ValueError("El clasificador no ha sido entrenado")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'classifier': self.classifier,
            'scaler': self.scaler,
            'classifier_type': self.classifier_type,
            'class_names': self.class_names
        }
        
        joblib.dump(model_data, filepath)
        print(f"Modelo guardado en: {filepath}")
    
    def load(self, filepath: str):
        """
        Carga un modelo entrenado.
        
        Args:
            filepath: Ruta del modelo guardado
        """
        model_data = joblib.load(filepath)
        
        self.classifier = model_data['classifier']
        self.scaler = model_data['scaler']
        self.classifier_type = model_data['classifier_type']
        self.class_names = model_data.get('class_names')
        self.is_trained = True
        
        print(f"Modelo cargado desde: {filepath}")
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray,
                             param_grid: Dict = None, cv: int = 5) -> Dict:
        """
        Realiza búsqueda de hiperparámetros usando GridSearchCV.
        
        Args:
            X_train: Características de entrenamiento
            y_train: Etiquetas de entrenamiento
            param_grid: Diccionario con parámetros a probar
            cv: Número de folds para validación cruzada
            
        Returns:
            Diccionario con mejores parámetros y resultados
        """
        # Normalizar características
        X_train_scaled = self.preprocess_features(X_train, fit=True)
        
        # Definir grids por defecto si no se proporciona
        if param_grid is None:
            if self.classifier_type == 'svm':
                param_grid = {
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                    'kernel': ['rbf', 'poly']
                }
            elif self.classifier_type == 'knn':
                param_grid = {
                    'n_neighbors': [3, 5, 7, 9, 11],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan', 'minkowski']
                }
            elif self.classifier_type == 'mlp':
                param_grid = {
                    'hidden_layer_sizes': [(50,), (100,), (100, 50), (150, 100, 50)],
                    'activation': ['relu', 'tanh'],
                    'alpha': [0.0001, 0.001, 0.01],
                    'learning_rate_init': [0.001, 0.01]
                }
        
        # Búsqueda de hiperparámetros
        grid_search = GridSearchCV(
            self.classifier, param_grid, cv=cv, 
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        
        # Actualizar clasificador con mejores parámetros
        self.classifier = grid_search.best_estimator_
        self.is_trained = True
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }


class EnsembleClassifier:
    """
    Clasificador ensemble que combina SVM, KNN y MLP.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Inicializa el ensemble de clasificadores.
        
        Args:
            random_state: Semilla para reproducibilidad
        """
        self.classifiers = {
            'svm': LeafClassifier('svm', random_state),
            'knn': LeafClassifier('knn', random_state),
            'mlp': LeafClassifier('mlp', random_state)
        }
        self.is_trained = False
        self.class_names = None
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             class_names: List[str] = None) -> Dict:
        """
        Entrena todos los clasificadores del ensemble.
        
        Args:
            X_train: Características de entrenamiento
            y_train: Etiquetas de entrenamiento
            class_names: Nombres de las clases
            
        Returns:
            Diccionario con métricas de cada clasificador
        """
        results = {}
        
        for name, clf in self.classifiers.items():
            print(f"\nEntrenando {name.upper()}...")
            metrics = clf.train(X_train, y_train, class_names)
            results[name] = metrics
            print(f"  Train Accuracy: {metrics['train_accuracy']:.4f}")
            print(f"  CV Mean: {metrics['cv_mean']:.4f} (+/- {metrics['cv_std']:.4f})")
        
        self.is_trained = True
        self.class_names = class_names
        
        return results
    
    def predict(self, X: np.ndarray, voting: str = 'hard') -> np.ndarray:
        """
        Predice usando votación de los clasificadores.
        
        Args:
            X: Características de las muestras
            voting: Tipo de votación ('hard' o 'soft')
            
        Returns:
            Predicciones
        """
        if not self.is_trained:
            raise ValueError("Los clasificadores no han sido entrenados")
        
        if voting == 'hard':
            # Votación por mayoría
            predictions = np.array([clf.predict(X) for clf in self.classifiers.values()])
            # Votación por fila
            final_pred = np.apply_along_axis(
                lambda x: np.bincount(x).argmax(), 
                axis=0, arr=predictions
            )
        elif voting == 'soft':
            # Votación por probabilidades
            probas = np.array([clf.predict_proba(X) for clf in self.classifiers.values()])
            avg_proba = np.mean(probas, axis=0)
            final_pred = np.argmax(avg_proba, axis=1)
        else:
            raise ValueError("voting debe ser 'hard' o 'soft'")
        
        return final_pred
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evalúa todos los clasificadores del ensemble.
        
        Args:
            X_test: Características de prueba
            y_test: Etiquetas de prueba
            
        Returns:
            Diccionario con métricas de cada clasificador y ensemble
        """
        results = {}
        
        # Evaluar cada clasificador individualmente
        for name, clf in self.classifiers.items():
            results[name] = clf.evaluate(X_test, y_test)
        
        # Evaluar ensemble con votación hard
        y_pred_hard = self.predict(X_test, voting='hard')
        results['ensemble_hard'] = {
            'accuracy': accuracy_score(y_test, y_pred_hard),
            'confusion_matrix': confusion_matrix(y_test, y_pred_hard),
            'predictions': y_pred_hard
        }
        
        # Evaluar ensemble con votación soft
        y_pred_soft = self.predict(X_test, voting='soft')
        results['ensemble_soft'] = {
            'accuracy': accuracy_score(y_test, y_pred_soft),
            'confusion_matrix': confusion_matrix(y_test, y_pred_soft),
            'predictions': y_pred_soft
        }
        
        return results
    
    def save(self, directory: str):
        """
        Guarda todos los clasificadores del ensemble.
        
        Args:
            directory: Directorio donde guardar los modelos
        """
        os.makedirs(directory, exist_ok=True)
        
        for name, clf in self.classifiers.items():
            filepath = os.path.join(directory, f"{name}_model.pkl")
            clf.save(filepath)
    
    def load(self, directory: str):
        """
        Carga todos los clasificadores del ensemble.
        
        Args:
            directory: Directorio con los modelos guardados
        """
        for name, clf in self.classifiers.items():
            filepath = os.path.join(directory, f"{name}_model.pkl")
            clf.load(filepath)
        
        self.is_trained = True
