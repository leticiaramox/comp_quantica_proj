"""
Decomposicao de uma unitaria (2^n x 2^n) em portas de "2 niveis" + Codigo de Gray
==================================================================================

IDEIA GERAL
    ETAPA 1 (matematica, so com numpy) -- decomposicao de GIVENS, inalterada
        Desmonta a matriz em pecinhas chamadas "portas de 2 niveis": matrizes que sao
        IGUAIS A IDENTIDADE em tudo, menos num bloquinho 2x2 que mexe so em dois
        estados da base (por exemplo |110> e |111>). Cada rotacao de Givens "zera" um
        numero abaixo da diagonal, coluna por coluna, ate a matriz virar diagonal (D):
            V_k ... V_2 . V_1 . U = D        ou seja        U = V_1† . V_2† ... V_k† . D

    ETAPA 2 (circuito quantico, com Qiskit)
        Transforma cada porta de 2 niveis em portas de circuito. O bloquinho 2x2 age em
        dois estados que podem diferir em varios qubits. Solucao com Codigo de Gray:
            a) "aproxima" os dois estados com portas Toffoli (X multicontroladas), ate
               eles diferirem em UM so qubit;
            b) aplica a porta 2x2 controlada pelos outros qubits;
            c) desfaz as Toffoli (uncomputation).

    Resumo do fluxo:  U --Etapa 1--> pecinhas 2x2 + diagonal D --Etapa 2--> circuito.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate, DiagonalGate
from scipy.stats import unitary_group     # gera matrizes unitarias aleatorias (para o exemplo no fim)

# 1. Algoritmo de Decomposição em 2 Níveis (Retorna submatrizes e seus índices)
def decompose_two_level_with_indices(U):
    """
    ETAPA 1. Recebe a unitaria U (N x N) e devolve DUAS coisas:
      - uma LISTA de dicionarios, um por porta de 2 niveis, no formato
            {'u_2x2': bloco 2x2, 'state1': i-1, 'state2': i}
        ("um bloco 2x2 que age nos estados de base i-1 e i; os demais ficam como estao");
      - a DIAGONAL final D (vetor de N fases), tal que  U = V_1† . V_2† ... V_k† . D.

    Como: percorre a matriz coluna por coluna e, em cada coluna, de baixo para cima,
    anula cada elemento abaixo da diagonal com uma rotacao de Givens que mistura
    so duas linhas vizinhas (i-1 e i). No fim a matriz vira diagonal.
    """
    N = U.shape[0]                              # tamanho da matriz (2^n)
    decompositions = []                         # aqui guardamos as pecinhas encontradas
    U_curr = U.copy().astype(complex)           # copia de trabalho: vai sendo "zerada" aos poucos

    for j in range(N - 1):                      # j = coluna que estamos limpando
        for i in range(N - 1, j, -1):           # i = linha atual, de baixo (N-1) ate logo abaixo da diagonal (j+1)
            a = U_curr[i - 1, j]                # elemento de cima do par (linhas i-1 e i, coluna j)
            b = U_curr[i, j]                    # elemento de baixo: este e o que queremos transformar em zero

            if np.abs(b) > 1e-10:               # se ja e (quase) zero, nao precisa de rotacao
                r = np.sqrt(np.abs(a)**2 + np.abs(b)**2)   # "comprimento" do par (a, b)
                c = a / r                       # coeficientes da rotacao: |c|^2 + |s|^2 = 1
                s = b / r

                # Submatriz 2x2 de rotação
                # Aplicada ao par (a, b) ela da (r, 0): joga tudo para cima e zera o de baixo.
                u_2x2 = np.array([[np.conj(c), np.conj(s)],
                                  [-s, c]])

                # Registra a submatriz e os índices i-1 e i onde ela atua
                # Guardamos a INVERSA (conjugada transposta), porque o que entra na
                # fatoracao final de U e a inversa da rotacao que usamos para zerar.
                decompositions.append({
                    'u_2x2': u_2x2.conj().T,
                    'state1': i - 1,
                    'state2': i
                })

                # Matriz de 2 níveis (N x N) para atualizar U_curr
                # Identidade com o bloco da rotacao colocado nas linhas/colunas i-1 e i.
                V_sub = np.eye(N, dtype=complex)
                V_sub[i-1, i-1] = np.conj(c)
                V_sub[i-1, i] = np.conj(s)
                V_sub[i, i-1] = -s
                V_sub[i, i] = c

                U_curr = V_sub @ U_curr         # aplica a rotacao: agora U_curr[i, j] = 0

    # Elementos da diagonal restante: U_curr ja e uma matriz diagonal de fases (D).
    return decompositions, np.diag(U_curr).copy()

# 2. Função de Construção da Etapa de Código de Gray
def get_gray_code_path(state1_int, state2_int, num_qubits=3):
    """
    Caminho de estados de base indo de state1 ate state2, mudando UM bit por vez
    (ideia do Codigo de Gray). Devolve uma lista de listas de bits.
    O 1o elemento e state1 e o ultimo e state2; elementos vizinhos diferem em 1 bit.

    -> Cada lista de bits e indexada POR QUBIT: bits[q] e o bit q do numero
    (bits[0] = bit menos significativo = qubit 0 no Qiskit). Exemplo, 3 qubits:
    estado 5 (binario 101) -> [1, 0, 1]; estado 6 (110) -> [0, 1, 1].
    """
    current = [(state1_int >> q) & 1 for q in range(num_qubits)]   # bits de state1, por qubit
    target = [(state2_int >> q) & 1 for q in range(num_qubits)]    # bits de state2, por qubit
    path = [list(current)]                          # o caminho comeca no estado de origem
    for k in range(num_qubits):                     # varre os qubits (0, 1, 2, ...)
        if current[k] != target[k]:                 # se este bit e diferente do destino...
            current[k] = target[k]                  # ...vira o bit (um por vez)
            path.append(list(current))              # e registra o novo estado no caminho
    return path

def apply_two_level_gate(qc, u_2x2, state1_int, state2_int):
    """
    ETAPA 2. Coloca em `qc` o circuito de UMA porta de 2 niveis: o bloco `u_2x2`
    agindo nos estados de base `state1_int` e `state2_int` (e identidade nos demais).

    Receita:  (a) permutacoes ate os dois estados diferirem em 1 qubit
              (b) porta 2x2 controlada pelos outros n-1 qubits
              (c) desfaz (a) na ordem inversa
    """
    n = qc.num_qubits                                    # CORRECAO 5: numero de qubits vem do circuito
    path = get_gray_code_path(state1_int, state2_int, n) # caminho de estados, 1 bit por vez

    # Permutação inicial
    # Para cada passo do caminho (menos o ultimo) troca de lugar dois estados vizinhos,
    # levando a "posicao" de state1 ate ficar colada em state2.
    # (Depois destas trocas, state1 esta em path[-2] e state2 continua em path[-1].)
    for k in range(len(path) - 2):
        s_from, s_to = path[k], path[k+1]                                   # estado atual e o proximo
        diff_idx = [i for i in range(n) if s_from[i] != s_to[i]][0]         # qubit que muda neste passo
        control_indices = [i for i in range(n) if i != diff_idx]            # os outros n-1 qubits serao controles

        for c in control_indices:
            if s_from[c] == 0: qc.x(c)           # X nos controles que devem valer 0 (a porta so liga em 1)
        qc.mcx(control_indices, diff_idx)        # X multicontrolada (Toffoli se n=3): inverte diff_idx so para este par de estados
        for c in control_indices:
            if s_from[c] == 0: qc.x(c)           # desfaz os X

    # Aplicação da porta U_til 2x2 controlada
    # Agora os dois estados restantes (path[-2] e path[-1]) diferem em um unico qubit.
    target_state, final_state = path[-2], path[-1]
    target_qubit = [i for i in range(n) if target_state[i] != final_state[i]][0]   # qubit onde a 2x2 age
    control_qubits = [i for i in range(n) if i != target_qubit]                    # os outros n-1 = controles

    # CORRECAO 3: a linha/coluna 0 da 2x2 corresponde a state1 (agora em path[-2]).
    # Se neste estado o qubit-alvo vale 1, "|0>" do qubit e na verdade state2: trocamos
    # os papeis invertendo linhas e colunas (isto e X . u . X).
    if target_state[target_qubit] == 1:
        u_2x2 = u_2x2[::-1, ::-1]

    u_gate = UnitaryGate(u_2x2, label=r"Ũ").control(n - 1)   # a 2x2 virando porta com n-1 controles

    for c in control_qubits:
        if target_state[c] == 0: qc.x(c)         # controles que devem valer 0 ganham X antes...
    qc.append(u_gate, control_qubits + [target_qubit])      # ...a porta (controles primeiro, alvo por ultimo)...
    for c in control_qubits:
        if target_state[c] == 0: qc.x(c)         # ...e X de novo depois

    # Uncomputation
    # Repete as mesmas permutacoes em ordem inversa, para devolver todos os outros
    # estados as suas posicoes originais (so o par de interesse fica modificado).
    for k in reversed(range(len(path) - 2)):
        s_from, s_to = path[k], path[k+1]
        diff_idx = [i for i in range(n) if s_from[i] != s_to[i]][0]
        control_indices = [i for i in range(n) if i != diff_idx]

        for c in control_indices:
            if s_from[c] == 0: qc.x(c)
        qc.mcx(control_indices, diff_idx)
        for c in control_indices:
            if s_from[c] == 0: qc.x(c)

# 3. Pipeline Principal de Integração
def build_full_unitary_circuit(U):
    """
    Junta tudo: decompõe a matriz U (2^n x 2^n) em portas de 2 niveis (Etapa 1) e
    transforma cada uma em portas de circuito (Etapa 2).
    Devolve (circuito, numero_de_portas_2_niveis).
    """
    n = int(np.log2(U.shape[0]))                # numero de qubits

    # Fatora a matriz nas etapas de 2 níveis (e pega a diagonal D que sobra)
    decompositions, diagonal = decompose_two_level_with_indices(U)

    qc = QuantumCircuit(n)                      # circuito de n qubits, comeca vazio

    # U = V1† . V2† ... Vk† . D  e o fator mais a DIREITA age primeiro no tempo:
    # primeiro a diagonal D...
    qc.append(DiagonalGate(diagonal), list(range(n)))
    qc.barrier()

    # depois as portas de 2 niveis DE TRAS PARA FRENTE (Vk† primeiro, V1† por ultimo)
    for step in reversed(decompositions):
        apply_two_level_gate(
            qc,
            u_2x2=step['u_2x2'],
            state1_int=step['state1'],
            state2_int=step['state2']
        )
        qc.barrier() # Separa as etapas visualmente no circuito

    return qc, len(decompositions)

if __name__ == "__main__":
    from qiskit.quantum_info import Operator

    # espera o número de quibits
    n = int(input())
    U_8x8 = unitary_group.rvs(2**n)
    circuit, num_gates = build_full_unitary_circuit(U_8x8)

    print(f"Total de etapas de 2 níveis aplicadas: {num_gates}")
    print(f"||circuito - U|| = {np.linalg.norm(Operator(circuit).data - U_8x8):.2e}")
    print(circuit.draw('text'))
