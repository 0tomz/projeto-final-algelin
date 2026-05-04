"""
Transformações de Álgebra Linear para Edição de Imagens
Módulo: transformacoes.py

Modelagem: Uma imagem é representada como matriz(ces) de pixels
- Escala de cinza: matriz 2D (m x n)
- RGB: 3 matrizes 2D (m x n x 3)

Cada transformação é uma operação linear definida algebricamente.
"""

import numpy as np
import cv2
from scipy import ndimage
from sklearn.decomposition import TruncatedSVD


class TransformadorImagem:
    """Aplicador de transformações lineares em imagens"""
    
    def __init__(self, imagem_path):
        """
        Carrega imagem e a normaliza [0, 1]
        
        Args:
            imagem_path (str): caminho para a imagem
        """
        self.imagem_original = cv2.imread(imagem_path)
        if self.imagem_original is None:
            raise ValueError(f"Não foi possível carregar: {imagem_path}")
        
        # Converter BGR (OpenCV) para RGB
        self.imagem_original = cv2.cvtColor(self.imagem_original, cv2.COLOR_BGR2RGB)
        
        # Normalizar para [0, 1]
        self.imagem_original = self.imagem_original.astype(np.float32) / 255.0
        self.imagem_atual = self.imagem_original.copy()
        
        self.altura, self.largura, self.canais = self.imagem_original.shape
    
    # =====================================================================
    # 1. BRILHO E CONTRASTE: Transformação linear y = ax + b
    # =====================================================================
    
    def brilho_contraste(self, contraste=1.0, brilho=0.0):
        """
        Transformação linear por pixel: y = a*x + b
        
        Args:
            contraste (float): coeficiente 'a' (ganho). Padrão=1.0
                - < 1: reduz contraste
                - > 1: aumenta contraste
            brilho (float): coeficiente 'b' (deslocamento). Padrão=0.0
                - positivo: esclarece
                - negativo: escurece
        
        Formulação matemática:
            I_saída = contraste * I_entrada + brilho
        
        Returns:
            np.ndarray: imagem transformada (normalizada [0,1])
        """
        self.imagem_atual = contraste * self.imagem_atual + brilho
        self.imagem_atual = np.clip(self.imagem_atual, 0, 1)
        return self.imagem_atual.copy()
    
    # =====================================================================
    # 2. FILTROS: Convolução (operador linear local)
    # =====================================================================
    
    def aplicar_filtro(self, tipo_filtro='blur', tamanho_kernel=5):
        """
        Aplica filtro via convolução: I_saída = I_entrada * K
        
        Onde K é o kernel (matriz de convolução)
        
        Args:
            tipo_filtro (str): 'blur', 'nitidez' ou 'borda'
            tamanho_kernel (int): tamanho do kernel (deve ser ímpar)
        
        Returns:
            np.ndarray: imagem filtrada
        """
        if tamanho_kernel % 2 == 0:
            tamanho_kernel += 1
        
        if tipo_filtro == 'blur':
            # Kernel Gaussiano (média ponderada dos vizinhos)
            kernel = cv2.getGaussianKernel(tamanho_kernel, 0)
            kernel = kernel @ kernel.T  # Produto externo: 2D
            
        elif tipo_filtro == 'nitidez':
            # Kernel de nitidez (Unsharp Masking)
            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ], dtype=np.float32) / 1.0
            
        elif tipo_filtro == 'borda':
            # Sobel (detecta bordas via diferenças)
            kernel = np.array([
                [-1, -2, -1],
                [0, 0, 0],
                [1, 2, 1]
            ], dtype=np.float32)
        else:
            raise ValueError(f"Filtro desconhecido: {tipo_filtro}")
        
        # Aplicar convolução em cada canal RGB
        resultado = np.zeros_like(self.imagem_atual)
        for c in range(self.canais):
            resultado[:, :, c] = cv2.filter2D(
                self.imagem_atual[:, :, c], -1, kernel
            )
        
        self.imagem_atual = np.clip(resultado, 0, 1)
        return self.imagem_atual.copy()
    
    # =====================================================================
    # 3. TRANSFORMAÇÃO DE CORES: Multiplicação matricial
    # =====================================================================
    
    def transformacao_cores(self, matriz_transformacao):
        """
        Aplica transformação linear de cores: RGB_novo = A @ RGB_antigo
        
        Cada pixel [R, G, B]^T é multiplicado pela matriz A
        
        Args:
            matriz_transformacao (np.ndarray): matriz 3x3 de transformação
        
        Exemplos:
            - Escala de cinza: [[0.299, 0.587, 0.114]] (1x3)
            - Negativo: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
            - Aumento de vermelho: [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]]
        
        Returns:
            np.ndarray: imagem com cores transformadas
        """
        # Reshape: (altura*largura, 3)
        pixels = self.imagem_atual.reshape(-1, 3)
        
        # Aplicar transformação linear
        if matriz_transformacao.shape == (3, 4):
            # Coordenadas homogêneas: permite translação (y = A*x + b)
            A = matriz_transformacao[:, :3]
            b = matriz_transformacao[:, 3]
            pixels_transformados = (pixels @ A.T) + b
        else:
            # Matriz 3x3 padrão (apenas rotação/escala)
            pixels_transformados = pixels @ matriz_transformacao.T
        
        # Reshape de volta
        self.imagem_atual = pixels_transformados.reshape(
            self.altura, self.largura, -1
        )
        self.imagem_atual = np.clip(self.imagem_atual, 0, 1)
        return self.imagem_atual.copy()
    
    # =====================================================================
    # 4. COMPRESSÃO COM SVD (Decomposição em Valores Singulares)
    # =====================================================================
    
    def compressao_svd(self, taxa_compressao=0.1):
        """
        Comprime imagem mantendo componentes principais via SVD
        
        Fundamentação:
            Uma imagem I pode ser decomposta como: I = U @ Σ @ V^T
            - U, V: matrizes ortonormais
            - Σ: valores singulares (em ordem decrescente)
            
            Aproximação de rank-k: I_k = U_k @ Σ_k @ V_k^T
            
        Args:
            taxa_compressao (float): fração de valores singulares mantidos
                - 0 < taxa < 1
                - taxa=1.0 → imagem original
                - taxa=0.1 → ~90% de compressão
        
        Returns:
            tuple: (imagem_comprimida, taxa_real, economia_bytes)
        """
        resultado = np.zeros_like(self.imagem_atual)
        info_compressao = []
        
        for c in range(self.canais):
            canal = self.imagem_atual[:, :, c]
            
            # SVD: I = U @ Σ @ V^T
            U, s, Vt = np.linalg.svd(canal, full_matrices=False)
            
            # Número de componentes a manter
            rank_original = len(s)
            rank_novo = max(1, int(rank_original * taxa_compressao))
            
            # Manter apenas os k maiores valores singulares
            s_comprimido = s[:rank_novo]
            
            # Reconstruir: I_comprimida = U_k @ Σ_k @ V_k^T
            canal_comprimido = (U[:, :rank_novo] * s_comprimido) @ Vt[:rank_novo, :]
            resultado[:, :, c] = np.clip(canal_comprimido, 0, 1)
            
            info_compressao.append({
                'canal': ['R', 'G', 'B'][c],
                'rank_original': rank_original,
                'rank_comprimido': rank_novo,
                'energia_retida': (s_comprimido.sum() / s.sum()) * 100
            })
        
        self.imagem_atual = resultado
        return self.imagem_atual.copy(), info_compressao
    
    # =====================================================================
    # UTILITÁRIOS
    # =====================================================================
    
    def resetar(self):
        """Volta à imagem original"""
        self.imagem_atual = self.imagem_original.copy()
    
    def obter_imagem_atual(self):
        """Retorna imagem atual normalizada [0, 1]"""
        return np.clip(self.imagem_atual, 0, 1)
    
    def obter_imagem_uint8(self):
        """Retorna imagem atual em escala [0, 255] como uint8"""
        return (np.clip(self.imagem_atual, 0, 1) * 255).astype(np.uint8)
