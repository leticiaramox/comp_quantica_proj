"""
IDEIA GERAL:
    Recebe uma matriz unitaria U (2^n x 2^n) e constroi, dentro de um QuantumCircuit
    do Qiskit, um circuito que a implementa usando so rotacoes Rz/Ry de 1 qubit e CNOTs.

    A receita e recursiva ("divide e conquista"):
      1. Decomposicao Cosseno-Seno (CSD) parte U em tres pedacos:
             U = [u1 (+) u2] . [rotacao Ry multiplexada] . [v1h (+) v2h]
         onde (a (+) b) e uma matriz em BLOCOS DIAGONAIS (a no bloco de cima, b no de baixo).
      2. Cada bloco diagonal (a (+) b) vira, por "desmultiplexacao":
             uma matriz W2 (meia dimensao), uma Rz multiplexada, uma D e uma W1 (meia dimensao).
      3. As matrizes de meia dimensao (W1, W2, D) tem n-1 qubits: voltamos ao passo 1 com
         elas (recursao), ate chegar em matrizes 2x2 (1 qubit), resolvidas por angulos de Euler.

    Ordem no TEMPO: o fator mais a direita age primeiro. Por isso o codigo faz:
        decompoe (v1h (+) v2h)  ->  Ry multiplexada  ->  decompoe (u1 (+) u2).

    Qubit-alvo = o ULTIMO da lista (qubits[-1]); ele escolhe entre o bloco de cima e o de
    baixo da matriz. Os outros qubits sao os "controles" (para qubits=[0,1,2] o alvo e o 2).

"""

import numpy as np
import scipy.linalg as la
from scipy.linalg import cossin                       # decomposicao Cosseno-Seno
from qiskit import QuantumCircuit
from qiskit.quantum_info import random_unitary        # gera unitarias aleatorias (para o teste no fim)
from qiskit.synthesis import OneQubitEulerDecomposer  # (importado mas NAO usado neste codigo)

# =====================================================================
# 1. FUNÇÕES AUXILIARES DE CÓDIGO DE GRAY E ROTAÇÕES MULTIPLEXADAS
# =====================================================================
def gerar_codigo_gray(n_bits):
    """Lista os 2^n_bits numeros do codigo de Gray como textos de bits.
    Em um codigo de Gray, dois numeros vizinhos da lista diferem em UM bit so.
    Exemplo (2 bits): ['00', '01', '11', '10']. Sem bits devolve [''] (um elemento vazio)."""
    if n_bits == 0:
        return ['']
    return [bin(i ^ (i >> 1))[2:].zfill(n_bits) for i in range(2**n_bits)]   # i ^ (i >> 1) = i-esimo Gray

def identificar_bit_alterado(gray1, gray2):
    """Retorna o índice do bit que mudou (da direita para a esquerda)."""
    # Compara os dois textos de tras para frente: indice 0 = bit mais a direita.
    for idx, (b1, b2) in enumerate(zip(reversed(gray1), reversed(gray2))):
        if b1 != b2:
            return idx
    return 0

def aplicar_multiplexed_r(qc, tipo_porta, angles, target_qubit, control_qubits):
    """
    Decompõe uma rotação multiplexada (Ry ou Rz) em uma sequência
    alternada de CNOTs e rotações de 1 qubit usando Código de Gray.

    "Multiplexada" = o angulo da rotacao no qubit-alvo DEPENDE do valor dos qubits de
    controle: angles[i] e o angulo usado quando os controles representam o numero i.
    tipo_porta: 'y' para Ry; qualquer outro valor (usa-se 'z') para Rz.
    """
    k = len(control_qubits)                       # numero de qubits de controle
    if k == 0:                                    # sem controles: e so uma rotacao comum
        if tipo_porta == 'y':
            qc.ry(angles[0], target_qubit)
        else:
            qc.rz(angles[0], target_qubit)
        return

    N = 2**k                                      # numero de valores possiveis dos controles
    gray_seq = gerar_codigo_gray(k)               # sequencia de Gray de k bits

    # Construção da Matriz de Transformação do Código de Gray (Walsh-Hadamard)
    # M[i, j] = +1 ou -1 conforme a paridade de bits em comum entre i e o j-esimo numero de Gray.
    M = np.zeros((N, N))
    for i in range(N):
        bits_i = [int(b) for b in bin(i)[2:].zfill(k)]            # bits de i
        for j in range(N):
            bits_g = [int(b) for b in gray_seq[j]]                # bits do j-esimo codigo de Gray
            prod = sum(bi * bg for bi, bg in zip(bits_i, bits_g)) # quantos bits "1" coincidem
            M[i, j] = (-1) ** prod                                # sinal = (-1)^(coincidencias)

    # Cálculo dos ângulos alfas das portas individuais
    # alphas[j] = angulo da j-esima rotacao fisica que vamos emitir
    alphas = (M.T @ angles) / N

    # Aplicação da sequência de portas CNOT e Rotações no circuito
    for j in range(N):
        if tipo_porta == 'y':                     # 1) uma rotacao com o angulo alphas[j]
            qc.ry(alphas[j], target_qubit)
        else:
            qc.rz(alphas[j], target_qubit)

        # Determina qual qubit de controle altera o bit no Código de Gray
        # 2) um CNOT cujo controle e o qubit que muda entre o Gray atual e o proximo
        #    (o ultimo volta ao primeiro: "% N").
        proximo_j = (j + 1) % N
        bit_mudar = identificar_bit_alterado(gray_seq[j], gray_seq[proximo_j])
        qc.cx(control_qubits[bit_mudar], target_qubit)

# =====================================================================
# 2. DESMULTIPLEXAÇÃO DE BLOCOS DIAGONAIS (u1 ⊕ u2)
# =====================================================================
def demultiplex_block_diagonal(qc, u1, u2, qubits):
    """
    Fatoriza (u1 ⊕ u2) em matrizes não controladas e uma rotação multiplexada Rz.

    (u1 (+) u2) = "aplique u1 se o qubit-alvo vale 0 e u2 se vale 1". Escrevendo
        M = u1 . u2^dagger = V . diag(lambda) . V^dagger         (autovalores lambda)
        D = diag(sqrt(lambda))                                    (so fases)
        W1 = V      W2 = V^dagger . u2
    resulta   u1 = W1 . D . D . W2   e   u2 = W1 . D^dagger . D . W2   (= W1 . W2).
    Entao o circuito (em ordem de tempo) e: W2 -> [D se alvo=0, D^dagger se alvo=1]
    -> D -> W1.  A parte "D ou D^dagger conforme o alvo" e uma Rz multiplexada nos
    controles; as demais sao matrizes SEM controle de n-1 qubits (recursao).
    """
    target = qubits[-1]                  # qubit que escolhe entre u1 e u2
    controls = qubits[:-1]               # os outros qubits (onde agem W1, W2, D)

    # Eigen-decomposição de M = u1 @ u2^\dagger
    M = u1 @ u2.conj().T
    vals, V = la.eig(M)                  # vals = autovalores (numeros de modulo 1), V = autovetores
    phases = np.angle(vals)              # fase de cada autovalor
    thetas = phases / 2.0                # metade da fase: sera a fase de D

    D = np.diag(np.exp(1j * thetas))     # D = raiz quadrada de diag(vals)
    W1 = V
    W2 = V.conj().T @ u2

    # 1. Aplica W2 nos qubits de controle (Recursivo)
    decompor_unitaria(qc, W2, controls)

    # 2. Aplica Multiplexed Rz no qubit alvo
    # Rz(-2.theta) = diag(e^{+i.theta}, e^{-i.theta}): fase D (alvo=0) ou D^dagger (alvo=1)
    angles_rz = -2.0 * thetas
    aplicar_multiplexed_r(qc, 'z', angles_rz, target, controls)

    # 3. Aplica D e W1 nos qubits de controle (Recursivo)
    decompor_unitaria(qc, D, controls)
    decompor_unitaria(qc, W1, controls)

# =====================================================================
# 3. COMPILADOR RECURSIVO CSD (DECOMPOSIÇÃO DE SHANNON)
# =====================================================================
def decompor_unitaria(qc, U, qubits):
    """
    Decompõe recursivamente uma matriz unitária U em portas fundamentais.
    Escreve as portas direto em `qc`, nos qubits indicados em `qubits`.
    """
    dim = U.shape[0]                     # dimensao da matriz: 2 (1 qubit), 4 (2 qubits), 8, ...

    # CASO BASE: 1 Qubit (Matriz 2x2) -> Decomposição Euler ZYZ (3 rotações)
    # CASO BASE: 1 Qubit (Matriz 2x2) decomposto do zero em Rz e Ry
    if dim == 2:
        # Normalização para SU(2) removendo fase global
        # (dividir por sqrt(det U) deixa determinante 1; essa fase global e perdida)
        fase = np.sqrt(la.det(U))
        U_norm = U / fase if fase != 0 else U

        # Cálculo dos ângulos de Euler ZYZ
        # Toda 2x2 em SU(2) se escreve como Rz(phi) . Ry(theta) . Rz(lam)
        theta = 2 * np.arccos(np.clip(np.abs(U_norm[0, 0]), 0, 1))   # |U00| = cos(theta/2)

        angle1 = np.angle(U_norm[1, 1])      # fase do elemento de baixo a direita
        angle2 = np.angle(U_norm[1, 0])      # fase do elemento de baixo a esquerda

        phi = angle1 + angle2
        lam = angle1 - angle2

        qc.rz(lam, qubits[0])                # (em ordem de tempo: Rz(lam), depois Ry, depois Rz(phi))
        qc.ry(theta, qubits[0])
        qc.rz(phi, qubits[0])
        return

    # DECOMPOSIÇÃO CSD PARA MATRIZES MAIORES (Ex: 8x8 para 3 qubits)
    meio = dim // 2                      # metade da dimensao (tamanho de cada bloco)
    # CSD: U = diag(u1, u2) . [[C, -S], [S, C]] . diag(v1h, v2h); thetas_csd = angulos (C = cos, S = sin)
    (u1, u2), thetas_csd, (v1h, v2h) = cossin(U, p=meio, q=meio, separate=True)

    target = qubits[-1]                  # qubit que separa o bloco de cima do de baixo
    controls = qubits[:-1]               # demais qubits

    # Passo 1: Decompor bloco V_CSD (Direita)
    # (o fator da direita age primeiro no tempo)
    demultiplex_block_diagonal(qc, v1h, v2h, qubits)

    # Passo 2: Rotação Multiplexada Ry central
    angles_ry = 2.0 * thetas_csd         # Ry(2.theta) tem cos(theta) e sin(theta) nas entradas
    aplicar_multiplexed_r(qc, 'y', angles_ry, target, controls)

    # Passo 3: Decompor bloco U_CSD (Esquerda)
    demultiplex_block_diagonal(qc, u1, u2, qubits)

# =====================================================================
# 4. EXECUÇÃO, EXIBIÇÃO DO CIRCUITO E CONTAGEM DE PORTAS
# =====================================================================

# Criar matriz unitária aleatória de 8x8 (3 qubits)
matriz_8x8 = random_unitary(8).data

# Inicializar circuito de 3 qubits
circuito_customizado = QuantumCircuit(3)

# Compilar a matriz 8x8 gerando o circuito do zero
decompor_unitaria(circuito_customizado, matriz_8x8, qubits=[0, 1, 2])

# A) Desenhar o circuito gerado
print("=== DESENHO DO CIRCUITO DECOMPOSTO DO ZERO ===")
print(circuito_customizado.draw(output='text'))

# B) Contar e analisar as portas do circuito
contagem = circuito_customizado.count_ops()         # dicionario {nome da porta: quantidade}
total_portas = sum(contagem.values())

print("\n=== ESTATÍSTICAS E CONTAGEM DE PORTAS ===")
for porta, qtd in contagem.items():
    print(f"Porta '{porta}': {qtd}")

print(f"Total de portas no circuito: {total_portas}")
print(f"Quantidade total de CNOTs (cx): {contagem.get('cx', 0)}")
print(f"Profundidade do circuito: {circuito_customizado.depth()}")
