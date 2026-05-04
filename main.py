"""
Editor de Imagens com Transformações de Álgebra Linear
Arquivo: main.py

Script de demonstração e teste das transformações implementadas
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import cv2

from transformacoes import TransformadorImagem
from utils import (
    visualizar_transformacoes,
    calcular_metricas_transformacao,
    comparar_lado_a_lado,
    visualizar_kernels,
    criar_matriz_transformacao_exemplo,
    gerar_relatorio_transformacoes
)


def gerar_imagem_teste():
    """Gera uma imagem de teste simples se não houver imagem de entrada"""
    # Criar imagem RGB com padrões de teste
    altura, largura = 400, 600
    imagem = np.zeros((altura, largura, 3), dtype=np.uint8)
    
    # Região 1: Degradê de vermelho
    for i in range(altura // 2):
        imagem[i, :200, 0] = int(255 * (i / (altura // 2)))
    
    # Região 2: Verde constante
    imagem[:altura//2, 200:400, 1] = 200
    
    # Região 3: Azul constante
    imagem[:altura//2, 400:, 2] = 150
    
    # Região 4: Padrão de xadrez
    size = 40
    for i in range(altura // 2, altura, size):
        for j in range(0, largura, size):
            if ((i // size) + (j // size)) % 2 == 0:
                imagem[i:i+size, j:j+size] = [255, 255, 255]
    
    # Adicionar alguns círculos e linhas
    cv2.circle(imagem, (150, altura - 75), 60, (200, 100, 200), -1)
    cv2.rectangle(imagem, (350, altura - 120), (500, altura - 30), (100, 200, 255), 3)
    
    # Salvar
    caminho = Path("imagem_teste.png")
    cv2.imwrite(str(caminho), cv2.cvtColor(imagem, cv2.COLOR_RGB2BGR))
    print(f"✓ Imagem de teste criada: {caminho}")
    return str(caminho)


def exemplo_1_brilho_contraste():
    """
    EXEMPLO 1: Transformação Linear y = ax + b
    
    Demonstra como brilho e contraste são transformações lineares
    aplicadas uniformemente a todos os pixels.
    """
    print("\n" + "="*70)
    print("EXEMPLO 1: BRILHO E CONTRASTE (Transformação Linear y = ax + b)")
    print("="*70)
    
    # Carregar/gerar imagem
    try:
        imagem_path = "imagem_teste.png"
        img_path = Path(imagem_path)
        if not img_path.exists():
            imagem_path = gerar_imagem_teste()
    except:
        imagem_path = gerar_imagem_teste()
    
    editor = TransformadorImagem(imagem_path)
    
    # Aplicar transformações
    transformacoes = {}
    metricas_todas = []
    
    # Original
    original = editor.obter_imagem_atual()
    
    # Aumentar contraste
    editor.resetar()
    contraste_aumentado = editor.brilho_contraste(contraste=1.5, brilho=0)
    transformacoes["Contraste Aumentado\n(a=1.5, b=0)"] = contraste_aumentado
    metricas = calcular_metricas_transformacao(original, contraste_aumentado)
    metricas_todas.append(("Contraste Aumentado", {"contraste": 1.5, "brilho": 0}, metricas))
    
    # Reduzir contraste
    editor.resetar()
    contraste_reduzido = editor.brilho_contraste(contraste=0.5, brilho=0)
    transformacoes["Contraste Reduzido\n(a=0.5, b=0)"] = contraste_reduzido
    metricas = calcular_metricas_transformacao(original, contraste_reduzido)
    metricas_todas.append(("Contraste Reduzido", {"contraste": 0.5, "brilho": 0}, metricas))
    
    # Aumentar brilho
    editor.resetar()
    mais_brilho = editor.brilho_contraste(contraste=1.0, brilho=0.3)
    transformacoes["Mais Brilho\n(a=1.0, b=0.3)"] = mais_brilho
    metricas = calcular_metricas_transformacao(original, mais_brilho)
    metricas_todas.append(("Mais Brilho", {"contraste": 1.0, "brilho": 0.3}, metricas))
    
    # Menos brilho
    editor.resetar()
    menos_brilho = editor.brilho_contraste(contraste=1.0, brilho=-0.2)
    transformacoes["Menos Brilho\n(a=1.0, b=-0.2)"] = menos_brilho
    metricas = calcular_metricas_transformacao(original, menos_brilho)
    metricas_todas.append(("Menos Brilho", {"contraste": 1.0, "brilho": -0.2}, metricas))
    
    # Visualizar
    fig = visualizar_transformacoes(original, transformacoes, "Brilho e Contraste")
    fig.savefig("01_brilho_contraste.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    gerar_relatorio_transformacoes("Brilho e Contraste", metricas_todas)
    return "01_brilho_contraste.png"


def exemplo_2_filtros():
    """
    EXEMPLO 2: Filtros via Convolução
    
    Demonstra operadores lineares locais aplicados via kernels
    """
    print("\n" + "="*70)
    print("EXEMPLO 2: FILTROS VIA CONVOLUÇÃO (Operadores Lineares Locais)")
    print("="*70)
    
    imagem_path = "imagem_teste.png"
    editor = TransformadorImagem(imagem_path)
    
    original = editor.obter_imagem_atual()
    transformacoes = {}
    metricas_todas = []
    
    # Blur
    editor.resetar()
    blur = editor.aplicar_filtro('blur', tamanho_kernel=5)
    transformacoes["Blur\n(Kernel Gaussiano)"] = blur
    metricas = calcular_metricas_transformacao(original, blur)
    metricas_todas.append(("Blur", {"filtro": "blur", "kernel": 5}, metricas))
    
    # Nitidez
    editor.resetar()
    nitidez = editor.aplicar_filtro('nitidez', tamanho_kernel=3)
    transformacoes["Nitidez\n(Unsharp Mask)"] = nitidez
    metricas = calcular_metricas_transformacao(original, nitidez)
    metricas_todas.append(("Nitidez", {"filtro": "nitidez", "kernel": 3}, metricas))
    
    # Detecção de Bordas
    editor.resetar()
    borda = editor.aplicar_filtro('borda', tamanho_kernel=3)
    transformacoes["Bordas\n(Sobel)"] = borda
    metricas = calcular_metricas_transformacao(original, borda)
    metricas_todas.append(("Bordas", {"filtro": "borda", "kernel": 3}, metricas))
    
    # Visualizar
    fig = visualizar_transformacoes(original, transformacoes, "Filtros - Convolução Linear")
    fig.savefig("02_filtros.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Visualizar kernels
    fig_kernels = visualizar_kernels()
    fig_kernels.savefig("02_kernels.png", dpi=150, bbox_inches='tight')
    plt.close(fig_kernels)
    
    gerar_relatorio_transformacoes("Filtros", metricas_todas)
    return "02_filtros.png"


def exemplo_3_transformacao_cores():
    """
    EXEMPLO 3: Transformação de Cores
    
    Demonstra multiplicação matricial no espaço RGB
    """
    print("\n" + "="*70)
    print("EXEMPLO 3: TRANSFORMAÇÃO DE CORES (Multiplicação Matricial)")
    print("="*70)
    
    imagem_path = "imagem_teste.png"
    editor = TransformadorImagem(imagem_path)
    
    original = editor.obter_imagem_atual()
    transformacoes = {}
    metricas_todas = []
    
    # Negativo
    editor.resetar()
    mat_negativo = criar_matriz_transformacao_exemplo('negativo')
    negativo = editor.transformacao_cores(mat_negativo)
    transformacoes["Negativo\n(A @ RGB)"] = negativo
    metricas = calcular_metricas_transformacao(original, negativo)
    det_matriz = float(np.linalg.det(mat_negativo[:, :3])) if mat_negativo.shape == (3, 4) else float(np.linalg.det(mat_negativo))
    metricas_todas.append(("Negativo", 
                          {"tipo": "negativo", "det(A)": det_matriz}, 
                          metricas))
    
    # Aumentar Vermelho
    editor.resetar()
    mat_vermelho = criar_matriz_transformacao_exemplo('aumentar_vermelho')
    vermelho = editor.transformacao_cores(mat_vermelho)
    transformacoes["Vermelho Intenso"] = vermelho
    metricas = calcular_metricas_transformacao(original, vermelho)
    metricas_todas.append(("Vermelho Intenso", {"tipo": "aumentar_vermelho"}, metricas))
    
    # Aumentar Azul
    editor.resetar()
    mat_azul = criar_matriz_transformacao_exemplo('aumentar_azul')
    azul = editor.transformacao_cores(mat_azul)
    transformacoes["Azul Intenso"] = azul
    metricas = calcular_metricas_transformacao(original, azul)
    metricas_todas.append(("Azul Intenso", {"tipo": "aumentar_azul"}, metricas))
    
    # Sepia
    editor.resetar()
    mat_sepia = criar_matriz_transformacao_exemplo('sepia')
    sepia = editor.transformacao_cores(mat_sepia)
    transformacoes["Sepia\n(Efeito Vintage)"] = sepia
    metricas = calcular_metricas_transformacao(original, sepia)
    metricas_todas.append(("Sepia", {"tipo": "sepia"}, metricas))
    
    # Visualizar
    fig = visualizar_transformacoes(original, transformacoes, "Transformação de Cores - Mudança de Base RGB")
    fig.savefig("03_transformacao_cores.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    gerar_relatorio_transformacoes("Transformação de Cores", metricas_todas)
    return "03_transformacao_cores.png"


def exemplo_4_compressao_svd():
    """
    EXEMPLO 4: Compressão com SVD
    
    Demonstra aproximação por valores singulares (componentes principais)
    """
    print("\n" + "="*70)
    print("EXEMPLO 4: COMPRESSÃO COM SVD (Decomposição em Valores Singulares)")
    print("="*70)
    
    imagem_path = "imagem_teste.png"
    editor = TransformadorImagem(imagem_path)
    
    original = editor.obter_imagem_atual()
    transformacoes = {}
    metricas_todas = []
    
    taxas = [1.0, 0.5, 0.3, 0.1]
    
    for taxa in taxas:
        editor.resetar()
        comprimida, info = editor.compressao_svd(taxa_compressao=taxa)
        
        nome = f"SVD {int(taxa*100)}%\n(rank = ~{int(editor.altura*taxa)})"
        transformacoes[nome] = comprimida
        
        # Compilar informações
        energia_media = np.mean([c['energia_retida'] for c in info])
        params = {
            "taxa_compressao": taxa,
            "energia_média_retida": f"{energia_media:.2f}%"
        }
        
        metricas = calcular_metricas_transformacao(original, comprimida)
        metricas_todas.append((f"SVD {int(taxa*100)}%", params, metricas))
        
        print(f"\nTaxa de compressão: {taxa*100:.1f}%")
        print(f"Energia retida (média): {energia_media:.2f}%")
        print(f"RMSE: {metricas['RMSE']:.6f}")
    
    # Visualizar
    fig = visualizar_transformacoes(original, transformacoes, "Compressão SVD - Aproximação por Rank")
    fig.savefig("04_compressao_svd.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    gerar_relatorio_transformacoes("Compressão SVD", metricas_todas)
    return "04_compressao_svd.png"


def exemplo_5_composicao_transformacoes():
    """
    EXEMPLO 5: Composição de Transformações
    
    Combina múltiplas transformações para efeito mais elaborado
    """
    print("\n" + "="*70)
    print("EXEMPLO 5: COMPOSIÇÃO DE TRANSFORMAÇÕES LINEARES")
    print("="*70)
    print("Demonstra que transformações lineares podem ser compostas")
    
    imagem_path = "imagem_teste.png"
    editor = TransformadorImagem(imagem_path)
    
    original = editor.obter_imagem_atual()
    transformacoes = {}
    metricas_todas = []
    
    # Efeito 1: Vintage (Sepia + Contraste reduzido + Blur suave)
    editor.resetar()
    mat_sepia = criar_matriz_transformacao_exemplo('sepia')
    editor.transformacao_cores(mat_sepia)
    editor.brilho_contraste(contraste=0.8, brilho=0.05)
    editor.aplicar_filtro('blur', tamanho_kernel=3)
    vintage = editor.obter_imagem_atual()
    transformacoes["Vintage\n(Sepia + Contraste + Blur)"] = vintage
    metricas = calcular_metricas_transformacao(original, vintage)
    metricas_todas.append(("Vintage", {"composição": "sepia + contraste + blur"}, metricas))
    
    # Efeito 2: Realce dramático (Aumento de contraste + Nitidez)
    editor.resetar()
    editor.brilho_contraste(contraste=1.8, brilho=-0.1)
    editor.aplicar_filtro('nitidez', tamanho_kernel=3)
    dramatico = editor.obter_imagem_atual()
    transformacoes["Dramático\n(Contraste Alto + Nitidez)"] = dramatico
    metricas = calcular_metricas_transformacao(original, dramatico)
    metricas_todas.append(("Dramático", {"composição": "contraste alto + nitidez"}, metricas))
    
    # Efeito 3: Suave e escuro (Reduzir contraste + Reduzir brilho + Blur)
    editor.resetar()
    editor.brilho_contraste(contraste=0.6, brilho=-0.15)
    editor.aplicar_filtro('blur', tamanho_kernel=7)
    suave_escuro = editor.obter_imagem_atual()
    transformacoes["Suave & Escuro\n(Contraste Baixo + Blur Forte)"] = suave_escuro
    metricas = calcular_metricas_transformacao(original, suave_escuro)
    metricas_todas.append(("Suave & Escuro", {"composição": "contraste baixo + blur forte"}, metricas))
    
    # Visualizar
    fig = visualizar_transformacoes(original, transformacoes, "Composição de Transformações Lineares")
    fig.savefig("05_composicao.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    gerar_relatorio_transformacoes("Composição de Transformações", metricas_todas)
    return "05_composicao.png"


def main():
    """Executa todos os exemplos"""
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  EDITOR DE IMAGENS COM TRANSFORMAÇÕES DE ÁLGEBRA LINEAR".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    resultados = []
    
    try:
        print("\n[1/5] Executando Exemplo 1...")
        resultados.append(exemplo_1_brilho_contraste())
        
        print("\n[2/5] Executando Exemplo 2...")
        resultados.append(exemplo_2_filtros())
        
        print("\n[3/5] Executando Exemplo 3...")
        resultados.append(exemplo_3_transformacao_cores())
        
        print("\n[4/5] Executando Exemplo 4...")
        resultados.append(exemplo_4_compressao_svd())
        
        print("\n[5/5] Executando Exemplo 5...")
        resultados.append(exemplo_5_composicao_transformacoes())
        
        print("\n" + "="*70)
        print("✓ TODOS OS EXEMPLOS EXECUTADOS COM SUCESSO!")
        print("="*70)
        print("\nArquivos gerados:")
        for arquivo in resultados:
            print(f"  • {arquivo}")
        
    except Exception as e:
        print(f"\n✗ Erro durante execução: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
