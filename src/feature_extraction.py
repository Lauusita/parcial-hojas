"""
Módulo de extracción de características de hojas.

Características extraídas:
1. Eje mayor y eje menor (PCA)
2. Bounding box (ancho, alto)
3. Área de la hoja
4. Perímetro
5. Relación de aspecto
6. Factor de forma: 4πA/P²
7. Rectangularidad: (Ancho × Largo)/A
8. Relación perímetro-diámetro: P/Ancho
9. Momentos Hu (7 momentos invariantes)
"""
import cv2
import numpy as np
from typing import Tuple, Dict, List
from sklearn.decomposition import PCA


class LeafFeatureExtractor:
    """
    Clase para extraer características de hojas.
    """
    
    def __init__(self):
        """
        Inicializa el extractor de características.
        """
        self.feature_names = [
            'major_axis',           # 0
            'minor_axis',           # 1
            'bbox_width',           # 2
            'bbox_height',          # 3
            'area',                 # 4
            'perimeter',            # 5
            'aspect_ratio',         # 6
            'form_factor',          # 7
            'rectangularity',       # 8
            'perimeter_diameter_ratio',  # 9
            'solidity',             # 10
            'extent',               # 11
            'convexity',            # 12
            'elongation',           # 13
            'equivalent_diameter',  # 14
            'eccentricity',         # 15
            'hu_moment_1',          # 16
            'hu_moment_2',          # 17
            'hu_moment_3',          # 18
            'hu_moment_4',          # 19
            'hu_moment_5',          # 20
            'hu_moment_6',          # 21
            'hu_moment_7'           # 22
        ]
    
    def get_contour(self, image: np.ndarray) -> np.ndarray:
        """
        Obtiene el contorno más grande de la máscara binaria,
        donde las hojas verdes son blancas y el resto es negro.
        
        Args:
            image: Imagen en formato BGR (como la lee cv2.imread)
            
        Returns:
            Contorno más grande
        """
        # Asegurar que trabajamos con una máscara binaria de un canal
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Umbralizar por seguridad para obtener binario 0/255
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Encontrar contornos externos en la máscara (objeto en blanco)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Fallback: si no hay contornos, probar con la máscara invertida
        if not contours:
            inv_mask = cv2.bitwise_not(mask)
            contours, _ = cv2.findContours(inv_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                raise ValueError("No se encontraron contornos en la imagen")

        # Retornar el contorno más grande
        return max(contours, key=cv2.contourArea)

    
    def extract_pca_axes(self, contour: np.ndarray) -> Tuple[float, float]:
        """
        Extrae los ejes mayor y menor usando PCA.
        
        Args:
            contour: Contorno de la hoja
            
        Returns:
            Tupla con (eje mayor, eje menor)
        """
        # Convertir contorno a puntos 2D
        points = contour.reshape(-1, 2).astype(np.float64)
        
        # Aplicar PCA
        pca = PCA(n_components=2)
        pca.fit(points)
        
        # Los valores propios representan la varianza en cada dirección
        # La raíz cuadrada de la varianza es la desviación estándar
        eigenvalues = pca.explained_variance_
        
        # Calcular longitudes de los ejes (2 * desviación estándar)
        major_axis = 2 * np.sqrt(eigenvalues[0])
        minor_axis = 2 * np.sqrt(eigenvalues[1])
        
        return major_axis, minor_axis
    
    def extract_bounding_box(self, contour: np.ndarray) -> Tuple[float, float]:
        """
        Extrae el ancho y alto del bounding box.
        
        Args:
            contour: Contorno de la hoja
            
        Returns:
            Tupla con (ancho, alto)
        """
        x, y, w, h = cv2.boundingRect(contour)
        return float(w), float(h)
    
    def extract_area(self, contour: np.ndarray) -> float:
        """
        Calcula el área de la hoja.
        
        Args:
            contour: Contorno de la hoja
            
        Returns:
            Área en píxeles
        """
        return cv2.contourArea(contour)
    
    def extract_perimeter(self, contour: np.ndarray) -> float:
        """
        Calcula el perímetro de la hoja.
        
        Args:
            contour: Contorno de la hoja
            
        Returns:
            Perímetro en píxeles
        """
        return cv2.arcLength(contour, closed=True)
    
    def extract_aspect_ratio(self, bbox_width: float, bbox_height: float) -> float:
        """
        Calcula la relación de aspecto.
        
        Args:
            bbox_width: Ancho del bounding box
            bbox_height: Alto del bounding box
            
        Returns:
            Relación de aspecto (ancho/alto)
        """
        if bbox_height == 0:
            return 0.0
        return bbox_width / bbox_height
    
    def extract_form_factor(self, area: float, perimeter: float) -> float:
        """
        Calcula el factor de forma: 4πA/P²
        
        Describe la diferencia entre una hoja y un círculo.
        Un círculo perfecto tiene factor de forma = 1.
        
        Args:
            area: Área de la hoja
            perimeter: Perímetro de la hoja
            
        Returns:
            Factor de forma
        """
        if perimeter == 0:
            return 0.0
        return (4 * np.pi * area) / (perimeter ** 2)
    
    def extract_rectangularity(self, bbox_width: float, bbox_height: float, 
                               area: float) -> float:
        """
        Calcula la rectangularidad: (Ancho × Alto)/Área
        
        Describe la similitud entre una hoja y un rectángulo.
        Un rectángulo perfecto tiene rectangularidad = 1.
        
        Args:
            bbox_width: Ancho del bounding box
            bbox_height: Alto del bounding box
            area: Área de la hoja
            
        Returns:
            Rectangularidad
        """
        if area == 0:
            return 0.0
        return (bbox_width * bbox_height) / area

    def extract_solidity(self, contour: np.ndarray, area: float) -> float:
        """
        Area/Area del casco convexo.
        """
        hull = cv2.convexHull(contour)
        convex_area = cv2.contourArea(hull)
        if convex_area == 0:
            return 0.0
        return area / convex_area

    def extract_extent(self, bbox_width: float, bbox_height: float, area: float) -> float:
        """
        Area / Area del bounding box.
        """
        bbox_area = bbox_width * bbox_height
        if bbox_area == 0:
            return 0.0
        return area / bbox_area

    def extract_convexity(self, contour: np.ndarray, perimeter: float) -> float:
        """
        Perímetro del casco convexo / perímetro.
        """
        hull = cv2.convexHull(contour)
        convex_perim = cv2.arcLength(hull, closed=True)
        if perimeter == 0:
            return 0.0
        return convex_perim / perimeter

    def extract_elongation(self, major_axis: float, minor_axis: float) -> float:
        """
        Eje mayor / eje menor.
        """
        if minor_axis == 0:
            return 0.0
        return major_axis / minor_axis

    def extract_equivalent_diameter(self, area: float) -> float:
        """
        Diámetro equivalente (círculo con la misma área).
        """
        if area <= 0:
            return 0.0
        return float(np.sqrt(4.0 * np.pi * area / np.pi / 1.0))

    def extract_eccentricity(self, major_axis: float, minor_axis: float) -> float:
        """
        Eccentricidad aproximada desde ejes PCA: sqrt(1 - (b/a)^2).
        """
        if major_axis == 0:
            return 0.0
        ratio = minor_axis / major_axis
        ratio = np.clip(ratio, 0.0, 1.0)
        return float(np.sqrt(1.0 - ratio * ratio))
    
    def extract_perimeter_diameter_ratio(self, perimeter: float, 
                                        bbox_width: float) -> float:
        """
        Calcula la relación perímetro-diámetro: P/Ancho
        
        Args:
            perimeter: Perímetro de la hoja
            bbox_width: Ancho del bounding box
            
        Returns:
            Relación perímetro-diámetro
        """
        if bbox_width == 0:
            return 0.0
        return perimeter / bbox_width
    
    def extract_hu_moments(self, binary_mask: np.ndarray) -> np.ndarray:
        """
        Calcula los 7 momentos Hu invariantes.
        
        Los momentos Hu son invariantes a traslación, rotación y escala.
        
        Args:
            binary_mask: Máscara binaria de la hoja
            
        Returns:
            Array con 7 momentos Hu
        """
        # Calcular momentos directamente sobre la máscara (objeto en blanco)
        moments = cv2.moments(binary_mask)
        
        # Calcular momentos Hu
        hu_moments = cv2.HuMoments(moments)
        
        # Aplanar y aplicar log para normalizar
        hu_moments = hu_moments.flatten()
        
        # Aplicar transformación logarítmica para reducir el rango
        # Usar signo para preservar valores negativos
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
        
        return hu_moments
    
    def extract_features(self, binary_mask: np.ndarray) -> np.ndarray:
        """
        Extrae todas las características de una hoja.
        
        Args:
            binary_mask: Máscara binaria de la hoja
            
        Returns:
            Vector de características (17 dimensiones)
        """
        # Obtener contorno
        contour = self.get_contour(binary_mask)
        
        # 1-2. Ejes mayor y menor (PCA)
        major_axis, minor_axis = self.extract_pca_axes(contour)
        
        # 3-4. Bounding box
        bbox_width, bbox_height = self.extract_bounding_box(contour)
        
        # 5. Área
        area = self.extract_area(contour)
        
        # 6. Perímetro
        perimeter = self.extract_perimeter(contour)
        
        # 7. Relación de aspecto
        aspect_ratio = self.extract_aspect_ratio(bbox_width, bbox_height)
        
        # 8. Factor de forma
        form_factor = self.extract_form_factor(area, perimeter)
        
        # 9. Rectangularidad
        rectangularity = self.extract_rectangularity(bbox_width, bbox_height, area)
        
        # 10. Relación perímetro-diámetro
        perimeter_diameter_ratio = self.extract_perimeter_diameter_ratio(
            perimeter, bbox_width
        )
        
        # 11-16. Medidas adicionales de forma
        solidity = self.extract_solidity(contour, area)
        extent = self.extract_extent(bbox_width, bbox_height, area)
        convexity = self.extract_convexity(contour, perimeter)
        elongation = self.extract_elongation(major_axis, minor_axis)
        equivalent_diameter = float(np.sqrt(4.0 * area / np.pi))
        eccentricity = self.extract_eccentricity(major_axis, minor_axis)
        
        # 17-23. Momentos Hu
        hu_moments = self.extract_hu_moments(binary_mask)
        
        # Construir vector de características
        features = np.array([
            major_axis,
            minor_axis,
            bbox_width,
            bbox_height,
            area,
            perimeter,
            aspect_ratio,
            form_factor,
            rectangularity,
            perimeter_diameter_ratio,
            solidity,
            extent,
            convexity,
            elongation,
            equivalent_diameter,
            eccentricity,
            *hu_moments  # Desempaquetar los 7 momentos Hu
        ])
        
        return features
    
    def extract_features_dict(self, binary_mask: np.ndarray) -> Dict[str, float]:
        """
        Extrae características y las devuelve en un diccionario.
        
        Args:
            binary_mask: Máscara binaria de la hoja
            
        Returns:
            Diccionario con nombres y valores de características
        """
        features = self.extract_features(binary_mask)
        return dict(zip(self.feature_names, features))
    
    def extract_batch(self, binary_masks: List[np.ndarray]) -> np.ndarray:
        """
        Extrae características de un lote de máscaras.
        
        Args:
            binary_masks: Lista de máscaras binarias
            
        Returns:
            Matriz de características (n_samples, n_features)
        """
        features_list = []
        
        for mask in binary_masks:
            try:
                features = self.extract_features(mask)
                features_list.append(features)
            except Exception as e:
                print(f"Error extrayendo características: {e}")
                # Omitir esta muestra para no contaminar el dataset
                continue
        
        return np.array(features_list)
    
    def get_feature_names(self) -> List[str]:
        """
        Obtiene los nombres de las características.
        
        Returns:
            Lista de nombres de características
        """
        return self.feature_names.copy()
    
    def visualize_features(self, binary_mask: np.ndarray, 
                          image: np.ndarray = None) -> np.ndarray:
        """
        Visualiza las características geométricas sobre la imagen.
        
        Args:
            binary_mask: Máscara binaria de la hoja
            image: Imagen original (opcional)
            
        Returns:
            Imagen con visualización de características
        """
        # Si no se proporciona imagen, usar la máscara
        if image is None:
            image = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
        else:
            image = image.copy()
        
        # Obtener contorno
        contour = self.get_contour(binary_mask)
        
        # Dibujar contorno
        cv2.drawContours(image, [contour], -1, (0, 255, 0), 2)
        
        # Dibujar bounding box
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        
        # Calcular y dibujar ejes principales (PCA)
        points = contour.reshape(-1, 2).astype(np.float64)
        pca = PCA(n_components=2)
        pca.fit(points)
        
        # Centro de masa
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            
            # Dibujar centro
            cv2.circle(image, (cx, cy), 5, (0, 0, 255), -1)
            
            # Dibujar ejes principales
            eigenvalues = pca.explained_variance_
            eigenvectors = pca.components_
            
            for i in range(2):
                length = 2 * np.sqrt(eigenvalues[i])
                dx = int(length * eigenvectors[i, 0])
                dy = int(length * eigenvectors[i, 1])
                
                color = (255, 255, 0) if i == 0 else (255, 0, 255)
                cv2.line(image, (cx, cy), (cx + dx, cy + dy), color, 2)
                cv2.line(image, (cx, cy), (cx - dx, cy - dy), color, 2)
        
        return image


def extract_features_from_image(image_path: str, 
                                binary_mask: np.ndarray = None,
                                extractor: LeafFeatureExtractor = None) -> np.ndarray:
    """
    Función auxiliar para extraer características desde archivo.
    
    Args:
        image_path: Ruta a la imagen
        binary_mask: Máscara binaria (si ya está procesada)
        extractor: Instancia de LeafFeatureExtractor
        
    Returns:
        Vector de características
    """
    if extractor is None:
        extractor = LeafFeatureExtractor()
    
    if binary_mask is None:
        # Si no se proporciona máscara, cargar y procesar la imagen
        from preprocessing import preprocess_image
        _, binary_mask = preprocess_image(image_path)
    
    return extractor.extract_features(binary_mask)
