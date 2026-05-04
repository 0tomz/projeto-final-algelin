"""
Funções auxiliares para visualização e análise
Módulo: utils.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import cv2


def visualizar_transformacoes(imagem_original, transformacoes_dict, 
                              titulo_base="Transformações de Imagem"):
    """
    Visualiza imagem original com as transformações aplicadas
    
    Args:
        imagem_original (np.ndarray): imagem em [0, 1] normalizado
        transformacoes_dict (dict): {nome_transformacao: imagem_resultado}
        titulo_base (str): título da figura
    """
    num_imagens = len(transformacoes_dict) + 1
    
    # Calcular grid: linhas x colunas
    ncols = min(3, num_imagens)
    nrows = (num_imagens + ncols - 1) // ncols
    
    fig = plt.figure(figsize=(15, 5*nrows))
    gs = gridspec.GridSpec(nrows, ncols, figure=fig)
    
    # Imagem original
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(np.clip(imagem_original, 0, 1))
    ax.set_title("Original", fontsize=12, fontweight='bold')
    ax.axis('off')
    
    # Transformações
    idx = 1
    for nome, imagem in transformacoes_dict.items():
        row = (idx) // ncols
        col = (idx) % ncols
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(np.clip(imagem, 0, 1))
        ax.set_title(nome, fontsize=12, fontweight='bold')
        ax.axis('off')
        idx += 1
    
    plt.suptitle(titulo_base, fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig


def calcular_metricas_transformacao(imagem_original, imagem_transformada):
    """
    Calcula métricas de mudança entre imagens
    
    Args:
        imagem_original (np.ndarray): imagem original [0, 1]
        imagem_transformada (np.ndarray): imagem após transformação [0, 1]
    
    Returns:
        dict: métricas calculadas
    """
    # MSE: Erro Quadrático Médio
    mse = np.mean((imagem_original - imagem_transformada) ** 2)
    
    # Norma Frobenius (norma matricial)
    dif = imagem_original - imagem_transformada
    norma_frobenius = float(np.linalg.norm(dif.ravel()))
    
    # Distância máxima (Chebyshev)
    dist_max = np.max(np.abs(dif))
    
    # Mudança média por canal (se RGB)
    if imagem_transformada.ndim == 3:
        mudanca_por_canal = np.mean(np.abs(dif), axis=(0, 1)).tolist()
        mudanca_media = float(np.mean(mudanca_por_canal))
    else:
        mudanca_media = np.mean(np.abs(dif))
        mudanca_por_canal = [mudanca_media]
    
    return {
        'MSE': mse,
        'RMSE': np.sqrt(mse),
        'Norma Frobenius': norma_frobenius,
        'Distância Máxima': dist_max,
        'Mudança Média': mudanca_media,
        'Mudança por Canal': mudanca_por_canal
    }


def comparar_lado_a_lado(imagem_original, imagem_transformada, 
                        titulo_original="Original", 
                        titulo_transformada="Transformada"):
    """
    Visualiza duas imagens lado a lado
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].imshow(np.clip(imagem_original, 0, 1))
    axes[0].set_title(titulo_original, fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(np.clip(imagem_transformada, 0, 1))
    axes[1].set_title(titulo_transformada, fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    plt.tight_layout()
    return fig


def visualizar_kernels():
    """Visualiza kernels de convolução usados"""
    kernels = {
        'Blur\n(Gaussiano)': np.array([
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1]
        ]) / 256.0,
        
        'Nitidez\n(Unsharp Mask)': np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ]),
        
        'Borda\n(Sobel)': np.array([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ])
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    for ax, (nome, kernel) in zip(axes, kernels.items()):
        im = ax.imshow(kernel, cmap='RdBu_r', aspect='auto')
        ax.set_title(nome, fontsize=11, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Adicionar valores no heatmap
        for i in range(kernel.shape[0]):
            for j in range(kernel.shape[1]):
                text = ax.text(j, i, f'{kernel[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=9)
        
        plt.colorbar(im, ax=ax)
    
    plt.suptitle("Kernels de Convolução", fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def criar_matriz_transformacao_exemplo(tipo='negativo'):
    """
    Cria matrizes de transformação de cores predefinidas
    
    Args:
        tipo (str): 'negativo', 'aumentar_vermelho', 'aumentar_azul', 'cinza'
    
    Returns:
        np.ndarray: matriz 3x3 de transformação
    """
    if tipo == 'negativo':
        # Inverte todas as cores usando matriz 3x4 (Coordenadas Homogêneas)
        # RGB_novo = -1 * RGB_antigo + 1 (O vetor translação é a 4ª coluna)
        return np.array([
            [-1.0,  0.0,  0.0,  1.0],
            [ 0.0, -1.0,  0.0,  1.0],
            [ 0.0,  0.0, -1.0,  1.0]
        ], dtype=np.float32)
    
    elif tipo == 'aumentar_vermelho':
        # Aumenta intensidade de vermelho
        return np.array([
            [1.5, 0, 0],
            [0, 1.0, 0],
            [0, 0, 1.0]
        ], dtype=np.float32)
    
    elif tipo == 'aumentar_azul':
        # Aumenta intensidade de azul
        return np.array([
            [1.0, 0, 0],
            [0, 1.0, 0],
            [0, 0, 1.5]
        ], dtype=np.float32)
    
    elif tipo == 'escala_cinza':
        # Converte para escala de cinza (manter 3 canais iguais)
        # ITU-R BT.601: Y = 0.299R + 0.587G + 0.114B
        peso = np.array([0.299, 0.587, 0.114])
        return np.tile(peso, (3, 1)).astype(np.float32)
    
    elif tipo == 'sepia':
        # Filtro Sepia (tom avermelhado)
        return np.array([
            [0.393, 0.769, 0.189],
            [0.349, 0.686, 0.168],
            [0.272, 0.534, 0.131]
        ], dtype=np.float32)
    
    else:
        raise ValueError(f"Tipo desconhecido: {tipo}")


def gerar_relatorio_transformacoes(nome_imagem, transformacoes_aplicadas):
    """
    Gera relatório textual das transformações
    
    Args:
        nome_imagem (str): nome do arquivo
        transformacoes_aplicadas (list): lista de tuplas (nome, parametros, metricas)
    """
    print("\n" + "="*70)
    print(f"RELATÓRIO DE TRANSFORMAÇÕES - {nome_imagem}")
    print("="*70)
    
    for i, (nome, params, metricas) in enumerate(transformacoes_aplicadas, 1):
        print(f"\n[{i}] {nome}")
        print("-" * 70)
        
        if params:
            print("Parâmetros:")
            for chave, valor in params.items():
                print(f"  • {chave}: {valor}")
        
        if metricas:
            print("\nMétricas de Impacto:")
            for chave, valor in metricas.items():
                if isinstance(valor, list):
                    print(f"  • {chave}: {[f'{v:.4f}' for v in valor]}")
                elif isinstance(valor, float):
                    print(f"  • {chave}: {valor:.6f}")
                else:
                    print(f"  • {chave}: {valor}")
    
    print("\n" + "="*70 + "\n")
