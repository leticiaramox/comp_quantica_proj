"""
Etapa de teste com a biblioteca qclib para o CSD recursivo em Qiskit
(csd_qiskit_comentado.py). Mesmos passos dos outros benchmarks:
  1. estado aleatorio psi; 2. circuito LowRankInitialize do qclib; 3. unitaria U desse circuito;
  4. decompoe U com decompor_unitaria; 5. confere erro do operador e fidelidade do estado
  preparado a partir de |0...0>; 6. compara a quantidade de CNOTs.
O circuito sai direto em Qiskit (mesma ordem de bits do qclib): compara-se Operator(nosso) com U.
O CSD descarta a fase global do caso de 1 qubit, entao o erro valido e o "phase-free".
"""
import contextlib
import io

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qclib.state_preparation import LowRankInitialize

# csd_qiskit_comentado.py executa um exemplo (e imprime) ao ser importado; silenciamos so isso.
with contextlib.redirect_stdout(io.StringIO()):
    from qsd_not_op import decompor_unitaria


def cnots_esperados(n):
    """CNOTs deste algoritmo pela propria recursao: C(1) = 0 e
    C(n) = 6.C(n-1) + 3.2^(n-1)   (3 chamadas recursivas por demultiplexacao, 2 demultiplexacoes
    por nivel, mais as rotacoes multiplexadas: 2^(n-1) CNOTs cada, 3 por nivel).
    Da 6, 48, 312 para n = 2, 3, 4."""
    return 0 if n == 1 else 6 * cnots_esperados(n - 1) + 3 * 2 ** (n - 1)


def cnots_qclib(circuito):
    """CNOTs do circuito do qclib depois de expandir as portas compostas."""
    base = transpile(circuito, basis_gates=["u", "cx"], optimization_level=0)
    return base.count_ops().get("cx", 0)


def dist_up_to_phase(A, B):
    ph = np.trace(B.conj().T @ A)
    ph = ph / abs(ph)
    return np.linalg.norm(A / ph - B)


def benchmark_qclib(ns=(2, 3, 4), n_trials=5, seed=42):
    print("=" * 78)
    print("Benchmark (QSD recursivo em Qiskit): unitarias extraidas do qclib LowRankInitialize")
    print("=" * 78)
    rnd = np.random.RandomState(seed)
    falhas = 0
    for n in ns:
        print(f"\n--- n = {n} qubit(s) ---")
        for trial in range(n_trials):
            psi = rnd.rand(2 ** n) + 1j * rnd.rand(2 ** n)          # 1. estado aleatorio
            psi /= np.linalg.norm(psi)
            prep = LowRankInitialize(psi).definition                 # 2. circuito do qclib
            U = Operator(prep).data                                  # 3. unitaria dele
            qc = QuantumCircuit(n)                                   # 4. nossa decomposicao
            decompor_unitaria(qc, U, list(range(n)))
            M = Operator(qc).data
            e = np.linalg.norm(M - U)                                # 5a. erro exato (inclui a fase global)
            ef = dist_up_to_phase(M, U)                              #     e a menos de fase global
            fid = abs(np.vdot(psi, M[:, 0]))                         # 5b. prepara psi a partir de |0..0>?
            ours, theirs, expected = qc.count_ops().get("cx", 0), cnots_qclib(prep), cnots_esperados(n)
            ok = ef < 1e-5 and fid > 1 - 1e-8 and ours == expected
            falhas += not ok
            print(f"  trial {trial + 1}: ||C-U|| = {e:.1e}  (phase-free {ef:.1e})  fidelity = {fid:.6f}  "
                  f"CNOTs: ours={ours}  qclib={theirs}  expected={expected}  {'OK' if ok else 'FALHOU'}")
    print()
    print("Todos os testes passaram." if not falhas else f"{falhas} teste(s) falharam.")
    return falhas


if __name__ == "__main__":
    raise SystemExit(1 if benchmark_qclib() else 0)
