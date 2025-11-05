"""
Módulo de preprocesamiento de imágenes de hojas.

Este módulo implementa los siguientes pasos:
1. Redimensionamiento a 300x300 píxeles
2. Conversión a escala de grises
3. Rotación (opcional)
4. Suavizado/blur
5. Binarización por umbral
6. Recorte de la región de interés (hoja)
"""
import cv2
import numpy as np
from typing import Tuple, Optional


class LeafPreprocessor:
    """
    Clase para preprocesar imágenes de hojas.
    """
    
    def __init__(self, 
                 target_size: Optional[Tuple[int, int]] = (300, 300),
                 blur_kernel: Tuple[int, int] = (5, 5),
                 threshold_value: int = 127,
                 use_adaptive_threshold: bool = True,
                 adaptive_block_size: int = 11,
                 adaptive_C: int = 2,
                 morph_kernel_size: int = 5,
                 morph_iterations: int = 2,
                 resize_after_crop: bool = True,
                 use_clahe: bool = False,
                 segmentation_mode: str = 'gray',  # 'gray'|'color'|'auto'
                 use_convex_hull: bool = False,
                 fill_holes: bool = True):
        """
        Inicializa el preprocesador.
        
        Args:
            target_size: Tamaño objetivo para redimensionar (ancho, alto)
            blur_kernel: Tamaño del kernel para el filtro de suavizado
            threshold_value: Valor de umbral para binarización (si no es adaptativo)
            use_adaptive_threshold: Si usar umbral adaptativo
        """
        self.target_size = target_size
        self.blur_kernel = blur_kernel
        self.threshold_value = threshold_value
        self.use_adaptive_threshold = use_adaptive_threshold
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_C = adaptive_C
        self.morph_kernel_size = morph_kernel_size
        self.morph_iterations = morph_iterations
        self.resize_after_crop = resize_after_crop
        self.use_clahe = use_clahe
        self.segmentation_mode = segmentation_mode
        self.use_convex_hull = use_convex_hull
        self.fill_holes_flag = fill_holes
    
    def resize(self, image: np.ndarray) -> np.ndarray:
        """
        Redimensiona la imagen al tamaño objetivo manteniendo relación de aspecto
        y rellenando con bordes si es necesario. Si target_size es None, retorna igual.
        """
        if self.target_size is None:
            return image
        th, tw = self.target_size[1], self.target_size[0]
        h, w = image.shape[:2]
        if h == 0 or w == 0:
            return image
        scale = min(tw / float(w), th / float(h))
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        # pad to target size
        top = (th - new_h) // 2
        bottom = th - new_h - top
        left = (tw - new_w) // 2
        right = tw - new_w - left
        if len(image.shape) == 2:
            border_val = 0
        else:
            border_val = (255, 255, 255)
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                    borderType=cv2.BORDER_CONSTANT,
                                    value=border_val)
        return padded
    
    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Convierte la imagen a escala de grises.
        
        Args:
            image: Imagen de entrada (BGR)
            
        Returns:
            Imagen en escala de grises
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        if self.use_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        return gray

    def segment_color_exg(self, image: np.ndarray) -> np.ndarray:
        """
        Segmentación por índice ExG (Excess Green): ExG = 2G - R - B.
        Asume hoja más verde que fondo. Umbraliza con Otsu y devuelve máscara binaria.
        """
        if len(image.shape) == 3:
            b, g, r = cv2.split(image)
        else:
            # Si llega en gris, degradamos a comportamiento gris (retornar cero -> sin color)
            return np.zeros_like(image, dtype=np.uint8)
        exg = 2.0 * g.astype(np.float32) - r.astype(np.float32) - b.astype(np.float32)
        exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, binary = cv2.threshold(exg_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    
    def rotate(self, image: np.ndarray, angle: float, is_mask: bool = False) -> np.ndarray:
        """
        Rota la imagen por un ángulo dado.
        
        Args:
            image: Imagen de entrada
            angle: Ángulo de rotación en grados (positivo = antihorario)
            is_mask: Si la imagen es una máscara binaria
            
        Returns:
            Imagen rotada
        """
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        # Matriz de rotación
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Aplicar rotación
        if is_mask:
            interp = cv2.INTER_NEAREST
            border_val = 0
        else:
            interp = cv2.INTER_LINEAR
            border_val = (255, 255, 255)

        rotated = cv2.warpAffine(image, rotation_matrix, (width, height),
                                 flags=interp,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=border_val)
        
        return rotated
    
    def apply_blur(self, image: np.ndarray) -> np.ndarray:
        """
        Aplica un filtro de suavizado gaussiano.
        
        Args:
            image: Imagen de entrada
            
        Returns:
            Imagen suavizada
        """
        return cv2.GaussianBlur(image, self.blur_kernel, 0)
    
    def binarize(self, image: np.ndarray, original_bgr: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Binariza la imagen usando umbralización.
        
        Args:
            image: Imagen en escala de grises
            
        Returns:
            Imagen binarizada (0 o 255)
        """
        # Modo color
        if self.segmentation_mode == 'color' and original_bgr is not None:
            color_mask = self.segment_color_exg(original_bgr)
            return color_mask

        # Modo auto: probar gris y color y quedarse con el de mayor área de contorno
        if self.segmentation_mode == 'auto' and original_bgr is not None:
            gray_mask = None
            if self.use_adaptive_threshold:
                gray_mask = cv2.adaptiveThreshold(
                    image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV,
                    self.adaptive_block_size if self.adaptive_block_size % 2 == 1 else self.adaptive_block_size + 1,
                    self.adaptive_C
                )
            else:
                _, gray_mask = cv2.threshold(
                    image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                )
            color_mask = self.segment_color_exg(original_bgr)
            # Elegir por área del mayor contorno
            def max_area(mask: np.ndarray) -> float:
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                return cv2.contourArea(max(cnts, key=cv2.contourArea)) if cnts else 0.0
            return color_mask if max_area(color_mask) > max_area(gray_mask) else gray_mask

        # Modo gris (por defecto)
        if self.use_adaptive_threshold:
            # Umbral adaptativo (mejor para iluminación no uniforme)
            binary = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                self.adaptive_block_size if self.adaptive_block_size % 2 == 1 else self.adaptive_block_size + 1,
                self.adaptive_C
            )
        else:
            # Umbral fijo usando Otsu
            _, binary = cv2.threshold(
                image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
        
        return binary
    
    def remove_noise(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Elimina ruido de la imagen binaria usando operaciones morfológicas.
        
        Args:
            binary_image: Imagen binaria
            
        Returns:
            Imagen binaria sin ruido
        """
        # Operaciones morfológicas parametrizables
        k = max(1, int(self.morph_kernel_size))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel, iterations=max(0, int(self.morph_iterations)))
        
        # Operación de cierre (dilatación seguida de erosión)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=max(0, int(self.morph_iterations)))
        
        return closed

    def _fill_holes(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Rellena agujeros internos en la máscara binaria (flood fill + cierre).
        """
        if not self.fill_holes_flag:
            return binary_image
        h, w = binary_image.shape[:2]
        flood = binary_image.copy()
        mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(flood, mask, (0, 0), 255)
        flood_inv = cv2.bitwise_not(flood)
        filled = binary_image | flood_inv
        return filled
    
    def crop_leaf(self, image: np.ndarray, binary_mask: np.ndarray, 
                  padding: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Recorta la región que contiene la hoja.
        
        Args:
            image: Imagen original
            binary_mask: Máscara binaria de la hoja
            padding: Píxeles de margen alrededor de la hoja
            
        Returns:
            Tupla con (imagen recortada, máscara recortada)
        """
        # Encontrar contornos
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            # Si no se encuentran contornos, devolver la imagen original
            return image, binary_mask
        
        # Obtener el contorno más grande (asumimos que es la hoja)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Obtener el bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Añadir padding
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        # Recortar
        cropped_image = image[y:y+h, x:x+w]
        cropped_mask = binary_mask[y:y+h, x:x+w]
        
        return cropped_image, cropped_mask
    
    def auto_rotate_leaf(self, binary_mask: np.ndarray) -> float:
        """
        Calcula el ángulo de rotación óptimo para alinear la hoja.
        Usa el eje principal del PCA.
        
        Args:
            binary_mask: Máscara binaria de la hoja
            
        Returns:
            Ángulo de rotación en grados
        """
        # Encontrar contornos
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0.0
        
        # Obtener el contorno más grande
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Calcular el rectángulo mínimo rotado
        rect = cv2.minAreaRect(largest_contour)
        angle = rect[2]
        
        # Ajustar el ángulo
        if angle < -45:
            angle += 90
        
        return angle
    
    def process(self, image: np.ndarray, 
                auto_rotate: bool = False,
                rotation_angle: Optional[float] = None,
                return_steps: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Procesa una imagen completa siguiendo todos los pasos.
        
        Args:
            image: Imagen de entrada (BGR)
            auto_rotate: Si rotar automáticamente la hoja
            rotation_angle: Ángulo de rotación manual (si no es auto_rotate)
            return_steps: Si devolver imágenes intermedias
            
        Returns:
            Si return_steps=False: Tupla con (imagen procesada, máscara binaria)
            Si return_steps=True: Diccionario con todas las etapas intermedias
        """
        steps = {}
        
        # 1. Convertir a escala de grises (trabajar en resolución original)
        gray = self.to_grayscale(image)
        if return_steps:
            steps['1_grayscale'] = gray.copy()
        
        # 2. Aplicar blur
        blurred = self.apply_blur(gray)
        if return_steps:
            steps['2_blurred'] = blurred.copy()
        
        # 3. Binarizar (pasar original BGR si se usa modo color/auto)
        binary = self.binarize(blurred, original_bgr=image)
        if return_steps:
            steps['3_binary'] = binary.copy()
        
        # 4. Eliminar ruido y rellenar agujeros
        clean_binary = self.remove_noise(binary)
        clean_binary = self._fill_holes(clean_binary)
        if return_steps:
            steps['4_clean'] = clean_binary.copy()
        
        # 5. Rotación (opcional)
        if auto_rotate:
            angle = self.auto_rotate_leaf(clean_binary)
            rot_image = self.rotate(image, angle)
            rot_mask = self.rotate(clean_binary, angle, is_mask=True)
            if return_steps:
                steps['5_rotated'] = rot_image.copy()
                steps['5_rotated_binary'] = rot_mask.copy()
        elif rotation_angle is not None:
            rot_image = self.rotate(image, rotation_angle)
            rot_mask = self.rotate(clean_binary, rotation_angle, is_mask=True)
            if return_steps:
                steps['5_rotated'] = rot_image.copy()
                steps['5_rotated_binary'] = rot_mask.copy()
        else:
            rot_image = image
            rot_mask = clean_binary
        
        # 6. Recortar sobre la imagen rotada (opcionalmente convex hull)
        if self.use_convex_hull:
            cnts, _ = cv2.findContours(rot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
                hull_mask = np.zeros_like(rot_mask)
                cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)
                rot_mask = hull_mask
        cropped, cropped_mask = self.crop_leaf(rot_image, rot_mask)
        if return_steps:
            steps['6_cropped'] = cropped.copy()
            steps['6_cropped_mask'] = cropped_mask.copy()
        
        # 7. Redimensionar después de recortar (opcional)
        if self.resize_after_crop and self.target_size is not None:
            final_image = self.resize(cropped)
            # For mask, ensure nearest interpolation and black padding
            th, tw = self.target_size[1], self.target_size[0]
            mh, mw = cropped_mask.shape[:2]
            scale = min(tw / float(mw), th / float(mh))
            new_w, new_h = max(1, int(round(mw * scale))), max(1, int(round(mh * scale)))
            mask_resized = cv2.resize(cropped_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            top = (th - new_h) // 2
            bottom = th - new_h - top
            left = (tw - new_w) // 2
            right = tw - new_w - left
            final_mask = cv2.copyMakeBorder(mask_resized, top, bottom, left, right,
                                            borderType=cv2.BORDER_CONSTANT, value=0)
        else:
            final_image, final_mask = cropped, cropped_mask
        
        if return_steps:
            steps['final_image'] = final_image
            steps['final_mask'] = final_mask
            return steps
        
        return final_image, final_mask
    
    def process_batch(self, images: list, **kwargs) -> list:
        """
        Procesa un lote de imágenes.
        
        Args:
            images: Lista de imágenes
            **kwargs: Argumentos para el método process()
            
        Returns:
            Lista de tuplas (imagen procesada, máscara)
        """
        results = []
        for img in images:
            processed = self.process(img, **kwargs)
            results.append(processed)
        return results


def preprocess_image(image_path: str, 
                     preprocessor: Optional[LeafPreprocessor] = None,
                     **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """
    Función auxiliar para preprocesar una imagen desde archivo.
    
    Args:
        image_path: Ruta a la imagen
        preprocessor: Instancia de LeafPreprocessor (se crea una por defecto)
        **kwargs: Argumentos adicionales para el método process()
        
    Returns:
        Tupla con (imagen procesada, máscara binaria)
    """
    # Cargar imagen
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"No se pudo cargar la imagen: {image_path}")
    
    # Crear preprocessor si no se proporciona
    if preprocessor is None:
        preprocessor = LeafPreprocessor()
    
    # Procesar
    return preprocessor.process(image, **kwargs)
