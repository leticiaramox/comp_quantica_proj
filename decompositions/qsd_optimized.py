"""
QSD (Quantum Shannon Decomposition) com otimizacao de CNOTs
===========================================================

O QUE ESTE PROGRAMA FAZ, EM UMA FRASE
    Recebe uma matriz unitaria U (2^n x 2^n) que representa um circuito quantico
    de n qubits e devolve uma LISTA DE PORTAS SIMPLES (rotacoes de 1 qubit e CNOTs)
    cujo produto e igual a U.

COMO O CIRCUITO E REPRESENTADO ("ops")
    Um circuito e uma lista de tuplas, na ordem em que as portas acontecem no tempo:
        ("CNOT", controle, alvo)      CNOT entre dois fios
        ("CZ",   fio_a,    fio_b)     porta Z controlada (simetrica)
        ("RX" / "RY" / "RZ", fio, angulo)   rotacao em torno do eixo X / Y / Z
        ("U",    fio, matriz_2x2)     porta qualquer de 1 qubit
        ("BLOCK", (fio0, fio1), matriz_4x4)  bloco de 2 qubits AINDA NAO sintetizado
    "Fio" e o numero do qubit: 0, 1, 2, ...  (o fio 0 e o bit mais significativo).

AS 3 ETAPAS
    1. qsd()              quebra U recursivamente ate sobrarem blocos de 2 qubits.
    2. finalize_blocks()  transforma cada bloco de 2 qubits em CNOTs + portas de 1 qubit
                          (usando 2 ou 3 CNOTs por bloco).
    3. lower_cz()         troca cada CZ por  H . CNOT . H  (so CNOT e 1-qubit no fim).

    No teste final (main) U e aleatoria com 3 qubits e o circuito resultante
    deve ter 20 CNOTs.

NOTA SOBRE A SINTAXE
    No arquivo original a linha do `assert res[j] < 1e-6,` terminava com uma virgula
    solta, o que da SyntaxError. Aqui a virgula foi removida; nada mais no codigo mudou.
"""

import numpy as np
from scipy.linalg import cossin, schur, eigh   # cossin = decomposicao Cosseno-Seno; schur = decomposicao de Schur; eigh = autovalores de matriz simetrica
from scipy.stats import unitary_group          # gera matrizes unitarias aleatorias (usado so no teste)


# ------------------------------------------------------------------ gates ---
# Portas basicas de 1 qubit, escritas como matrizes 2x2 de numeros complexos.

I2 = np.eye(2, dtype=complex)                            # identidade (nao faz nada)
PX = np.array([[0, 1], [1, 0]], dtype=complex)           # Pauli X (inverte o bit)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)        # Pauli Y
PZ = np.array([[1, 0], [0, -1]], dtype=complex)          # Pauli Z (inverte o sinal de |1>)
HAD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)   # Hadamard

# Rotacoes de angulo t em torno de cada eixo (X, Y, Z).
def Rx(t): c, s = np.cos(t / 2), np.sin(t / 2); return np.array([[c, -1j * s], [-1j * s, c]])
def Ry(t): c, s = np.cos(t / 2), np.sin(t / 2); return np.array([[c, -s], [s, c]], dtype=complex)
def Rz(t): return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])   # so muda a fase de |0> e |1>

# CNOT em forma de matriz 4x4. (Estas duas NAO sao usadas em nenhum outro lugar do
# codigo; op_matrix() monta as suas proprias matrizes. Ficam aqui so de referencia.)
CNOT01 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)   # controle = qubit 0
CNOT10 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)   # controle = qubit 1


# --------------------------------- multiplexed rotation (Thm 8, Gray code) ---
def mux_rotation(ops, axis, target, controls, angles, entangler="CNOT"):
    """
    Rotacao MULTIPLEXADA: aplica uma rotacao no fio `target` cujo angulo DEPENDE
    do valor (0, 1, 2, ...) dos qubits de controle.

        angles[j] = angulo usado quando os controles valem o numero j (em binario).

    Em vez de fazer uma porta controlada para cada j (caro), usa o truque do
    codigo de Gray: alterna 2^k rotacoes com 2^k portas entrelacadoras
    (CNOT ou CZ), mudando um controle de cada vez. `ops` e alterada no lugar.
    """
    k = len(controls)                         # numero de qubits de controle
    angles = np.asarray(angles, dtype=float)
    if k == 0:                                # sem controles: e so uma rotacao simples
        ops.append((axis, target, angles[0])); return

    gray = lambda i: i ^ (i >> 1)             # i-esimo numero do codigo de Gray (muda 1 bit por vez)

    # M e uma matriz de +1/-1 que converte "angulo desejado para cada valor dos
    # controles" em "angulo de cada rotacao fisica da sequencia de Gray".
    M = np.array([[(-1) ** bin(j & gray(i)).count("1") for j in range(2 ** k)] for i in range(2 ** k)])
    phi = M @ angles / 2 ** k                 # angulos das 2^k rotacoes que vamos emitir

    for i in range(2 ** k):
        ops.append((axis, target, phi[i]))    # 1) uma rotacao
        # 2) uma porta entrelacadora: o controle e aquele bit que muda entre o
        #    codigo de Gray atual e o proximo (o ultimo volta ao inicio: "% 2**k").
        bit = (gray(i) ^ gray((i + 1) % 2 ** k)).bit_length() - 1
        ops.append((entangler, controls[k - 1 - bit], target))


# ------------------------------------------------ demultiplexing (Thm 12) ---
def demux(ops, U0, U1, wires):
    """
    Implementa a porta "se wires[0] == 0 aplica U0, se == 1 aplica U1"
    nos demais fios (wires[1:]).  U0 e U1 sao unitarias do mesmo tamanho.

    Ideia: da pra escrever  U0 = V.D.W   e   U1 = V.D^dagger.W
    (D diagonal; W e V unitarias). Entao o circuito vira:
        W  ->  rotacao Rz multiplexada em wires[0]  ->  V
    onde W e V sao aplicadas SEMPRE (sem controle) e so a parte diagonal D
    depende de wires[0]. W e V sao decompostas recursivamente por qsd().
    """
    # Schur de U0.U1^dagger = V . T . V^dagger. T e diagonal (porque o produto e unitario).
    T, V = schur(U0 @ U1.conj().T, output="complex")
    D = np.exp(0.5j * np.angle(np.diag(T)))   # "raiz quadrada" de T: so fases
    W = np.diag(D) @ V.conj().T @ U1          # o que sobra para a direita (W)
    rest = wires[1:]                          # os fios que sobram depois de tirar wires[0]
    qsd(ops, W, rest)                                           # 1) aplica W
    mux_rotation(ops, "RZ", wires[0], rest, -2 * np.angle(D))   # 2) fase D (ou D^dagger) conforme wires[0]
    qsd(ops, V, rest)                                           # 3) aplica V


# ------------------------------------------------------------- QSD (Thm 13) --
def qsd(ops, U, wires):
    """
    Quantum Shannon Decomposition. Adiciona em `ops` o circuito de U sobre `wires`.

    Quebra U (n qubits) em 3 partes usando a decomposicao Cosseno-Seno (CS):
        U = diag(u1, u2) . [matriz de rotacoes Ry] . diag(v1h, v2h)
    Cada diag(a, b) e do tipo "controlado pelo primeiro qubit" -> demux().
    O miolo e uma rotacao Ry multiplexada -> mux_rotation().
    Em ordem de execucao no tempo: (v1h,v2h) primeiro, Ry no meio, (u1,u2) por ultimo.
    """
    n = len(wires)
    if n == 2:                                   # para em blocos 2-qubit (l = 2)
        ops.append(("BLOCK", tuple(wires), U)); return    # guarda o bloco; sera sintetizado depois
    h = 2 ** (n - 1)                             # metade da dimensao da matriz
    # Decomposicao CS: separa U em quatro blocos h x h; theta = angulos das rotacoes
    (u1, u2), theta, (v1h, v2h) = cossin(U, p=h, q=h, separate=True)

    demux(ops, v1h, v2h, wires)                                   # right factor (parte da direita, executa primeiro)
    mux_rotation(ops, "RY", wires[0], wires[1:], 2 * theta, entangler="CZ")   # central Ry via CZ
    # TRUQUE DE OTIMIZACAO: o ultimo CZ da rotacao acima e removido do circuito...
    assert ops.pop() == ("CZ", wires[1], wires[0])
    # ...e seu efeito (um Z no fio wires[1] quando wires[0] vale 1) e absorvido em u2,
    # para o resultado final continuar identico e economizar uma porta.
    u2 = u2 @ np.kron(PZ, np.eye(h // 2))
    demux(ops, u1, u2, wires)                                     # left factor (parte da esquerda, executa por ultimo)


# ================================================== sintetizando two-qubit =====
# Daqui para baixo: como transformar UM bloco 4x4 (2 qubits) em CNOTs + portas de 1 qubit.
# Ferramenta principal: a decomposicao KAK (tambem chamada de decomposicao de Cartan).
#     U = (porta local A) . [ exp(i(a.XX + b.YY + c.ZZ)) ] . (porta local B)
# "Local" = produto de duas portas de 1 qubit (uma em cada fio). So o miolo (a,b,c)
# precisa de CNOTs: 3 CNOTs no caso geral, 2 se uma das coordenadas for zero.

# "Base magica": nela, XX, YY e ZZ ficam diagonais, o que facilita a KAK.
MAGIC = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]]) / np.sqrt(2)
_XYZ = [np.kron(P, P) for P in (PX, PY, PZ)]            # as tres matrizes XX, YY, ZZ
# Sinais (+1/-1) de XX, YY, ZZ na base magica (uma coluna para cada)
_SIGNS = np.array([np.real(np.diag(MAGIC.conj().T @ PP @ MAGIC)) for PP in _XYZ]).T
# Sistema linear 4x4 usado para recuperar (g, a, b, c) a partir das 4 fases
_LIN = np.hstack([np.ones((4, 1)), _SIGNS])

def N_can(a, b, c):
    """Porta "canonica" exp(i(a.XX + b.YY + c.ZZ)), montada pela base magica.
    (Nao e chamada em outros pontos do codigo; serve para entender/checar a KAK.)"""
    return MAGIC @ np.diag(np.exp(1j * (_SIGNS @ np.array([a, b, c])))) @ MAGIC.conj().T

def kron_factor(K):
    """
    Recebe K = A (x) B (produto de Kronecker de duas matrizes 2x2) e devolve (A, B).
    Truque: rearranjando os elementos de K numa matriz 4x4 R, ela fica de posto 1
    quando K e mesmo um produto; os vetores singulares dao A e B.
    """
    R = K.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, s, vh = np.linalg.svd(R)
    assert s[1] < 1e-8 * max(1, s[0]), "not a local operator"    # confere que R tem posto 1
    return (u[:, 0] * np.sqrt(s[0])).reshape(2, 2), (vh[0] * np.sqrt(s[0])).reshape(2, 2)

def kak(U):
    """
    Decomposicao KAK de uma unitaria 4x4.
    Devolve A, B (portas locais, ainda como matrizes 4x4) e os numeros (g, a, b, c):
        g = fase global; (a, b, c) = coordenadas do miolo canonico.
    """
    U = U / np.linalg.det(U) ** 0.25          # normaliza para determinante 1 (tira a fase global)
    UB = MAGIC.conj().T @ U @ MAGIC           # escreve U na base magica
    S = UB.T @ UB                             # matriz simetrica cujo "espectro" guarda a,b,c
    # Diagonaliza S com uma matriz ORTOGONAL real O. Como S e complexa, combinamos
    # parte real + parte imaginaria (com um peso "irracional") para os autovalores
    # nao se repetirem e O servir para as duas partes ao mesmo tempo.
    _, O = eigh(S.real + np.sqrt(2) * np.pi * 0.1 * S.imag)
    if np.linalg.det(O) < 0: O[:, 0] *= -1    # exige det(O) = +1 (rotacao, nao reflexao)
    Lam = np.diag(O.T @ S @ O)                # autovalores de S (numeros de modulo 1)
    D = np.sqrt(Lam)                          # D = "raiz" de Lam: fases do miolo canonico
    O1 = UB @ O @ np.diag(1 / D)              # O1 deveria sair real e ortogonal
    if np.linalg.det(O1.real) < 0: D[0] *= -1; O1[:, 0] *= -1   # corrige o sinal se det(O1) < 0
    assert np.linalg.norm(O1.imag) < 1e-8     # confere que O1 e mesmo real
    O1 = O1.real
    A = MAGIC @ O1 @ MAGIC.conj().T           # volta para a base normal: A = parte local da esquerda
    B = MAGIC @ O.T @ MAGIC.conj().T          # B = parte local da direita
    g, a, b, c = np.linalg.solve(_LIN, np.angle(D))    # le g, a, b, c a partir das fases em D
    return A, B, (g, a, b, c)

# _R e uma porta de 1 qubit que "gira" os eixos: X -> Y -> Z -> X.
# Serve para mudar qual das coordenadas (a, b, c) fica em qual posicao.
_R = (I2 - 1j * (PX + PY + PZ)) / 2
if not np.allclose(_R @ PX @ _R.conj().T, PY):    # se saiu girando para o lado errado, inverte
    _R = _R.conj().T
assert np.allclose(_R @ PX @ _R.conj().T, PY) and np.allclose(_R @ PY @ _R.conj().T, PZ)   # confere X->Y e Y->Z

def _local_ops(K, w0, w1):
    """Transforma uma porta local K (= a (x) b) em duas portas de 1 qubit: a em w0, b em w1."""
    a, b = kron_factor(K)
    return [("U", w0, a), ("U", w1, b)]

def synth_3cnot(M, w0, w1):
    """
    Sintetiza QUALQUER bloco 4x4 M com exatamente 3 CNOTs (caso geral).
    Estrutura: portas locais B -> circuito fixo com 3 CNOTs (angulos p,q,r vindos de a,b,c) -> portas locais A.
    """
    A, B, (g, a, b, c) = kak(M)
    p, q, r = np.pi / 2 - 2 * c, 2 * a - np.pi / 2, np.pi / 2 - 2 * b    # angulos do miolo
    ops = _local_ops(B, w0, w1)                                          # primeiro, a parte local B
    ops += [("RZ", w0, -np.pi / 2), ("CNOT", w1, w0), ("RY", w1, r), ("CNOT", w0, w1),
            ("RZ", w0, p), ("RY", w1, q), ("CNOT", w1, w0), ("RZ", w1, np.pi / 2)]   # miolo: 3 CNOTs
    return ops + _local_ops(A, w0, w1)                                   # por fim, a parte local A

def synth_2cnot(V, w0, w1):
    """
    Sintetiza com apenas 2 CNOTs um bloco V que tenha UMA coordenada canonica
    multipla de pi/2 (quase "zero"). find_diag() prepara o bloco para isso.
    """
    A, B, (g, *coords) = kak(V)               # coords = [a, b, c]
    half = np.pi / 2
    m = [round(x / half) for x in coords]                    # de quantos "pi/2" e cada coordenada
    res = [abs(x - mi * half) for x, mi in zip(coords, m)]   # distancia ate o multiplo de pi/2 mais proximo
    j = int(np.argmin(res))                   # j = a coordenada que esta mais perto de ser "zero"
    assert res[j] < 1e-6
    P = [PX, PY, PZ][j]                       # Pauli correspondente a essa coordenada
    # Parte "multiplo de pi/2" da coordenada j: vira uma porta local (+ fase) e sai do miolo
    extra = (1j ** m[j]) * np.kron(np.linalg.matrix_power(P, m[j] % 2), np.linalg.matrix_power(P, m[j] % 2))
    coords[j] = 0.0                           # agora essa coordenada e exatamente zero
    k = {1: 0, 0: 1, 2: 2}[j]                 # quantas "rotacoes de eixo" para levar a coordenada zero para a posicao do meio (y)
    for _ in range(k):
        coords = [coords[2], coords[0], coords[1]]    # gira a lista de coordenadas
    Rk = np.linalg.matrix_power(_R, k)        # a mesma rotacao aplicada as portas locais
    RR = np.kron(Rk, Rk)
    A2 = A @ RR.conj().T                      # portas locais ajustadas pela rotacao de eixos
    B2 = RR @ extra @ B
    x, _, z = coords                          # a coordenada do meio e zero; sobram x e z
    ops = _local_ops(B2, w0, w1)
    ops += [("CNOT", w0, w1), ("RX", w0, -2 * x), ("RZ", w1, -2 * z), ("CNOT", w0, w1)]   # miolo: so 2 CNOTs
    return ops + _local_ops(A2, w0, w1)

YY4 = np.kron(PY, PY)                         # a matriz YY (Y (x) Y), usada em find_diag
def find_diag(M):
    """
    Acha uma matriz DIAGONAL d0 = diag(e^{is}, e^{-is}, 1, 1) tal que M . d0
    cai no caso de 2 CNOTs. (Formula do artigo; so calcula o angulo `s`.)
    Quem chamar deve multiplicar M por d0 e empurrar o inverso de d0 para o bloco anterior.
    """
    X = (M / np.linalg.det(M) ** 0.25).conj().T
    G = X @ YY4 @ X.T @ YY4
    a, b = G[0, 0] + G[3, 3], G[1, 1] + G[2, 2]
    s = np.arctan2(a.imag + b.imag, a.real - b.real)
    return np.array([np.exp(1j * s), np.exp(-1j * s), 1, 1])

def finalize_blocks(ops):
    """
    Troca cada ("BLOCK", ...) por portas reais.
    Percorre os blocos do ULTIMO para o PRIMEIRO. Em cada bloco (menos o primeiro):
        - acha uma diagonal d0 para economizar um CNOT (2 CNOTs em vez de 3);
        - o "resto" (inverso de d0) e empurrado para o bloco anterior (variavel carry).
    O primeiro bloco absorve o que sobrou e e sintetizado com 3 CNOTs.
    (Funciona porque todos os blocos agem nos mesmos 2 fios e uma diagonal
    atravessa as portas que ficam entre eles.)
    """
    idx = [i for i, op in enumerate(ops) if op[0] == "BLOCK"]    # posicoes dos blocos em ops
    circuits, carry = [None] * len(idx), None                    # circuits[t] = circuito do t-esimo bloco
    for t in range(len(idx) - 1, -1, -1):                        # do ultimo bloco ao primeiro
        (w0, w1), M = ops[idx[t]][1], ops[idx[t]][2]
        if carry is not None:
            M = np.diag(carry) @ M                  # recebe a diagonal empurrada pelo bloco seguinte
        if t > 0:
            d0 = find_diag(M)
            circuits[t] = synth_2cnot(M @ np.diag(d0), w0, w1)   # 2 CNOTs
            carry = np.conj(d0)               # o inverso de d0 vai para o bloco anterior
        else:
            circuits[t] = synth_3cnot(M, w0, w1)                 # primeiro bloco: 3 CNOTs
    # Monta a lista final: copia as portas normais e, no lugar de cada BLOCK, cola o circuito dele
    out, t = [], 0
    for op in ops:
        if op[0] == "BLOCK": out += circuits[t]; t += 1
        else: out.append(op)
    return out

def synthesize(U, optimize=True):
    """Funcao principal: U (matriz unitaria 2^n x 2^n) -> lista de portas (com CZ ainda).
    (O parametro `optimize` existe mas nao e usado: a otimizacao esta sempre ligada.)"""
    n = int(np.log2(U.shape[0]))              # numero de qubits
    ops = []
    qsd(ops, U, list(range(n)))               # 1) decomposicao recursiva ate blocos de 2 qubits
    return finalize_blocks(ops)               # 2) sintetiza os blocos de 2 qubits

def lower_cz(ops):
    """Troca cada CZ por  H . CNOT . H  (H no fio alvo), ficando so com CNOT + 1 qubit."""
    out = []
    for op in ops:
        if op[0] == "CZ": out += [("U", op[2], HAD), ("CNOT", op[1], op[2]), ("U", op[2], HAD)]
        else: out.append(op)
    return out


# ------------------------------------------------------ verificando a validade do circuito --
# Para conferir: remonta a matriz do circuito inteiro e compara com a U original.

def op_matrix(op, n):
    """Matriz 2^n x 2^n de UMA porta `op` num circuito de n qubits."""
    kind, a, b = op
    dim = 2 ** n
    if kind in ("CNOT", "CZ"):
        # Porta de 2 qubits (a = controle, b = alvo): monta coluna por coluna.
        M = np.zeros((dim, dim), dtype=complex)
        for x in range(dim):                                          # x = estado base de entrada
            bits = [(x >> (n - 1 - w)) & 1 for w in range(n)]         # bits de x (fio 0 = bit mais significativo)
            ph = 1                                                    # fator de sinal (so o CZ usa)
            if bits[a]:                                               # so age se o controle vale 1
                if kind == "CNOT": bits[b] ^= 1                       # CNOT: inverte o alvo
                elif bits[b]: ph = -1                                 # CZ: sinal -1 se o outro tambem vale 1
            M[sum(bit << (n - 1 - w) for w, bit in enumerate(bits)), x] = ph   # coluna x -> novo estado
        return M
    # Porta de 1 qubit: escolhe a matriz 2x2 certa...
    g = {"U": lambda: b, "RX": lambda: Rx(b), "RY": lambda: Ry(b), "RZ": lambda: Rz(b)}[kind]()
    mats = [I2] * n                           # ...e coloca identidade em todos os outros fios
    mats[a] = g
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)                 # produto de Kronecker = "portas lado a lado"
    return out

def circuit_unitary(ops, n):
    """Multiplica as matrizes de todas as portas, na ordem do tempo, e devolve a unitaria do circuito."""
    M = np.eye(2 ** n, dtype=complex)
    for op in ops:
        M = op_matrix(op, n) @ M              # cada porta nova entra "a esquerda"
    return M

def count_cnots(ops):      return sum(op[0] == "CNOT" for op in ops)             # so CNOTs
def count_2q(ops):         return sum(op[0] in ("CNOT", "CZ") for op in ops)     # CNOT + CZ

def dist_up_to_phase(A, B):
    """Distancia entre duas matrizes IGNORANDO a fase global (A e e^{i.fase}.A sao o mesmo circuito)."""
    ph = np.trace(B.conj().T @ A)             # estima a fase relativa entre A e B
    ph = ph / abs(ph)
    return np.linalg.norm(A / ph - B)         # 0 = iguais


# ----------------------------------------------------------------- desenho do circuito ---
def draw_matplotlib(ops, n, filename="qsd_optimized_circuit.png", gates_per_row=22, title=None):
    """
    Desenha o circuito num PNG. Cada porta ocupa uma coluna; o desenho e quebrado
    em varias linhas (`gates_per_row` portas por linha). Fios = linhas horizontais.
    """
    import matplotlib
    matplotlib.use("Agg")                     # modo "sem janela": so grava arquivo
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    rows = [ops[i:i + gates_per_row] for i in range(0, len(ops), gates_per_row)]   # fatias de portas, uma por linha do desenho
    fig, axes = plt.subplots(len(rows), 1, figsize=(gates_per_row * 0.55 + 1, (n * 0.75 + 0.6) * len(rows)))
    axes = np.atleast_1d(axes)
    colors = {"U": "#dbe4ff", "H": "#f3d9fa", "RX": "#ffd8d8", "RY": "#ffe3b3", "RZ": "#d3f0d8"}   # cor de cada tipo de porta
    for r, (ax, row) in enumerate(zip(axes, rows)):
        ax.set_xlim(-1.2, gates_per_row + 0.2); ax.set_ylim(-(n - 0.4), 0.6)
        ax.set_aspect("equal"); ax.axis("off")
        for w in range(n):
            ax.plot([-0.4, gates_per_row], [-w, -w], color="black", lw=1, zorder=0)    # desenha o fio w
            if r == 0: ax.text(-0.6, -w, f"q{w}", ha="right", va="center", fontsize=10)   # nome do fio (so na 1a linha)
        for x, (kind, a, b) in enumerate(row):          # x = coluna da porta
            if kind == "CNOT":
                ax.plot([x, x], [-a, -b], color="black", lw=1.2, zorder=1)             # linha ligando controle e alvo
                ax.add_patch(Circle((x, -a), 0.09, color="black", zorder=3))            # bolinha cheia = controle
                ax.add_patch(Circle((x, -b), 0.22, fc="white", ec="black", lw=1.2, zorder=2))   # circulo = alvo
                ax.plot([x - 0.22, x + 0.22], [-b, -b], color="black", lw=1.2, zorder=3)        # "+" dentro do alvo (horizontal)
                ax.plot([x, x], [-b - 0.22, -b + 0.22], color="black", lw=1.2, zorder=3)        # "+" dentro do alvo (vertical)
            elif kind == "CZ":
                ax.plot([x, x], [-a, -b], color="black", lw=1.2, zorder=1)             # linha ligando os dois fios
                for w in (a, b): ax.add_patch(Circle((x, -w), 0.09, color="black", zorder=3))   # bolinha nos dois
            else:
                # Porta de 1 qubit: um quadradinho colorido com o nome dentro
                lab = {"U": "U", "RX": "Rx", "RY": "Ry", "RZ": "Rz"}[kind]
                if kind == "U" and np.allclose(b, HAD): lab = "H"       # se a matriz for a Hadamard, escreve "H"
                ax.add_patch(Rectangle((x - 0.3, -a - 0.3), 0.6, 0.6, fc=colors[lab if lab == "H" else kind],
                                       ec="black", lw=1, zorder=2))
                ax.text(x, -a, lab, ha="center", va="center", fontsize=8, zorder=3)
    if title: fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return filename


# -------------------------------------------------------------------- main ---
# Teste de ponta a ponta: sintetiza uma unitaria aleatoria de 3 qubits, confere o
# resultado e desenha o circuito.
if __name__ == "__main__":
    n = 3
    U = unitary_group.rvs(2 ** n, random_state=7)    # unitaria aleatoria 8x8 (semente fixa = resultado repetivel)
    ops = synthesize(U)
    print(f"gates: {len(ops)}   CNOT+CZ: {count_2q(ops)}   error: {dist_up_to_phase(circuit_unitary(ops, n), U):.2e}")
    ops = lower_cz(ops)                              # todo CZ -> H . CNOT . H
    err = dist_up_to_phase(circuit_unitary(ops, n), U)     # erro final (deve ser ~1e-15)
    print(f"after CZ -> CNOT lowering: CNOTs = {count_cnots(ops)}  (paper: 20)   error = {err:.2e}")
    assert count_cnots(ops) == 20 and err < 1e-9     # o circuito tem de ter 20 CNOTs e estar correto
    print("figure:", draw_matplotlib(ops, n, "qsd_optimized_circuit.png",
                                     title=f"Optimized QSD, {n} qubits, {count_cnots(ops)} CNOTs"))
