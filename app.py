"""
Interface visual interativa para o Editor de Imagens
Arquivo: app.py
"""

import streamlit as st
import tempfile
import os
import numpy as np

from transformacoes import TransformadorImagem
from utils import criar_matriz_transformacao_exemplo

# Configuração da página do Streamlit
st.set_page_config(page_title="Editor de Imagem - Alg Lin", layout="wide", page_icon="🎨")

st.title("🎨 Editor de Imagens Baseado em Álgebra Linear")
st.markdown("Faça o upload de uma imagem e altere os parâmetros matemáticos em tempo real!")

# Barra lateral para upload e controles
st.sidebar.header("1. Carregar Imagem")
uploaded_file = st.sidebar.file_uploader("Escolha uma imagem (JPG, PNG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # O Streamlit lida com o arquivo na memória. 
    # Vamos salvá-lo temporariamente para a classe TransformadorImagem poder lê-lo.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    
    # Inicializar o editor com a imagem carregada
    editor = TransformadorImagem(tmp_path)
    
    st.sidebar.markdown("---")
    st.sidebar.header("2. Escolher Operação")
    operacao = st.sidebar.selectbox("Transformação Linear:", 
        ["Original", "Brilho e Contraste", "Filtros (Convolução)", "Transformação de Cores", "Compressão SVD"])
    
    info_extra = None # Para guardar informações da SVD se necessário
    
    # Lógica de aplicação baseada nos controles interativos da interface
    if operacao == "Brilho e Contraste":
        st.sidebar.subheader("Equação: y = ax + b")
        a = st.sidebar.slider("Contraste (a)", min_value=0.0, max_value=3.0, value=1.0, step=0.1)
        b = st.sidebar.slider("Brilho (b)", min_value=-1.0, max_value=1.0, value=0.0, step=0.05)
        editor.brilho_contraste(contraste=a, brilho=b)
        
    elif operacao == "Filtros (Convolução)":
        st.sidebar.subheader("Operador Linear Local")
        tipo = st.sidebar.selectbox("Tipo de Filtro", ["blur", "nitidez", "borda"])
        k = st.sidebar.slider("Tamanho da Matriz Kernel", min_value=3, max_value=15, value=3, step=2)
        editor.aplicar_filtro(tipo, tamanho_kernel=k)
        
    elif operacao == "Transformação de Cores":
        st.sidebar.subheader("Mudança de Base (Matriz 3x3)")
        tipo_cor = st.sidebar.selectbox("Efeito", ["sepia", "negativo", "aumentar_vermelho", "aumentar_azul", "escala_cinza"])
        matriz = criar_matriz_transformacao_exemplo(tipo_cor)
        editor.transformacao_cores(matriz)
        # Mostrar a matriz usada no painel lateral!
        st.sidebar.markdown("**Matriz Aplicada:**")
        matriz_str = "\\begin{bmatrix}\n"
        for linha in matriz:
            matriz_str += " & ".join([f"{val:.2f}" for val in linha]) + " \\\\\n"
        matriz_str += "\\end{bmatrix}"
        st.sidebar.latex(r"A = " + matriz_str)
        
    elif operacao == "Compressão SVD":
        st.sidebar.subheader("Aproximação de Posto (Rank-k)")
        taxa = st.sidebar.slider("Fração dos Maiores Valores Singulares retidos", min_value=0.01, max_value=1.0, value=0.1, step=0.01)
        _, info_extra = editor.compressao_svd(taxa_compressao=taxa)

    # Área Principal: Visualização das imagens lado a lado
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🖼️ Imagem Original")
        st.image(editor.imagem_original, use_container_width=True)
        
    with col2:
        st.subheader("✨ Imagem Transformada")
        st.image(editor.obter_imagem_atual(), use_container_width=True)
        
        # Exibe métricas de compressão da SVD debaixo da imagem
        if info_extra:
            st.markdown("### 📊 Relatório SVD")
            for c_info in info_extra:
                st.write(f"**Canal {c_info['canal']}**: Retidos {c_info['rank_comprimido']} de {c_info['rank_original']} valores singulares ({c_info['energia_retida']:.2f}% da variância/energia).")

    # Deletar imagem temporária após renderizar
    try:
        os.unlink(tmp_path)
    except Exception:
        pass

else:
    st.info("👈 Por favor, faça o upload de uma imagem no painel à esquerda para começarmos!")
    st.markdown("### O que este aplicativo faz?")
    st.markdown("- **Brilho/Contraste**: Transforma pixels usando a função afim $y = ax + b$.\n- **Filtros**: Realiza convoluções usando matrizes *kernel* sobre a vizinhança dos pixels.\n- **Transformação de Cores**: Multiplica vetores de pixels $RGB$ por uma Matriz de estilo $3\\times3$.\n- **SVD**: Fatora a matriz da imagem e remove vetores singulares menores.")