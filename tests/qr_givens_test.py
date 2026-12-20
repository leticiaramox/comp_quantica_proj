"""
Etapa de teste com a biblioteca qclib para a decomposicao de Givens + Codigo de Gray
(dois_niveis_corrigido.py). Mesmos passos do benchmark_qclib dos outros testes:
  1. estado aleatorio psi; 2. circuito LowRankInitialize do qclib; 3. unitaria U desse circuito;
  4. decompoe U com build_full_unitary_circuit; 5. confere erro do operador e fidelidade do
  estado preparado a partir de |0...0>; 6. compara a quantidade de CNOTs.
Aqui o circuito sai direto em Qiskit (mesma ordem de bits do qclib), entao compara-se
Operator(nosso) com U sem nenhuma reordenacao.
"""
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Operator
from qclib.state_preparation import LowRankInitialize

from qr_givens import build_full_unitary_circuit


def contar_cnots(circuito):
    """CNOTs depois de expandir todas as portas compostas (Toffoli, controladas, ...)."""
    base = transpile(circuito, basis_gates=["u", "cx"], optimization_level=0)
    return base.count_ops().get("cx", 0)


def dist_up_to_phase(A, B):
    ph = np.trace(B.conj().T @ A)
    ph = ph / abs(ph)
    return np.linalg.norm(A / ph - B)


def benchmark_qclib(ns=(2, 3, 4), n_trials=5, seed=42):
    print("=" * 78)
    print("Benchmark (Givens + Gray): unitarias extraidas do qclib LowRankInitialize")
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
            qc, etapas = build_full_unitary_circuit(U)               # 4. nossa decomposicao
            M = Operator(qc).data
            e = np.linalg.norm(M - U)                                # 5a. erro exato
            ef = dist_up_to_phase(M, U)                              #     e a menos de fase
            fid = abs(np.vdot(psi, M[:, 0]))                         # 5b. prepara psi a partir de |0..0>?
            ours, theirs = contar_cnots(qc), contar_cnots(prep)      # 6. CNOTs
            ok = e < 1e-8 and fid > 1 - 1e-8
            falhas += not ok
            print(f"  trial {trial + 1}: ||C-U|| = {e:.1e}  (phase-free {ef:.1e})  fidelity = {fid:.6f}  "
                  f"2-level gates={etapas}  CNOTs: ours={ours}  qclib={theirs}  {'OK' if ok else 'FALHOU'}")
    print()
    print("Todos os testes passaram." if not falhas else f"{falhas} teste(s) falharam.")
    return falhas


if __name__ == "__main__":
    raise SystemExit(1 if benchmark_qclib() else 0)
