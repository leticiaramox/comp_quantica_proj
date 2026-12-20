"""
Etapa de teste com a biblioteca qclib para o QSD (qsd_not_optimized.py).

Para cada caso de teste (mesma ideia do `benchmark_qclib` do arquivo anexado):
  1. sorteia um vetor de estado normalizado psi de tamanho 2^n;
  2. monta o circuito de preparacao de estado do qclib (LowRankInitialize);
  3. extrai a unitaria U que esse circuito implementa;
  4. decompoe U com o nosso QSD (synthesize + lower_cz);
  5. confere que o nosso circuito reproduz U (erro exato e erro a menos de fase global)
     e que, partindo de |0...0>, ele prepara o estado psi (fidelidade);
  6. compara a quantidade de CNOTs: nosso circuito x qclib x valor esperado do QSD.
"""
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Operator
from qclib.state_preparation import LowRankInitialize

from qsd_not_optimized import synthesize, lower_cz, circuit_unitary, count_cnots, dist_up_to_phase


def cnots_esperados(n):
    """CNOTs do QSD otimizado: 23/48 . 4^n - 3/2 . 2^n + 4/3  (n=2 -> 3, n=3 -> 20, n=4 -> 100)."""
    return round(23 * 4 ** n / 48 - 1.5 * 2 ** n + 4 / 3)


def cnots_qclib(circuito):
    """Conta os CNOTs do circuito do qclib depois de expandir as portas compostas
    (count_ops() sozinho enxerga a porta 'low_rank' como uma caixa unica)."""
    base = transpile(circuito, basis_gates=["u", "cx"], optimization_level=0)
    return base.count_ops().get("cx", 0)


def sintetizar_otimizado(U):
    """QSD otimizado (qsd_comentado.py): devolve o circuito ja sem CZ."""
    return lower_cz(synthesize(U))


def benchmark_qclib(ns=(2, 3, 4), n_trials=5, seed=42, sintetizar=sintetizar_otimizado,
                    esperado=cnots_esperados, nome="QSD otimizado"):
    """`sintetizar(U)` deve devolver a lista de portas de U; `esperado(n)` o numero de
    CNOTs previsto. Assim o mesmo teste serve para qualquer versao do QSD."""
    print("=" * 78)
    print(f"Benchmark ({nome}): unitarias extraidas do qclib LowRankInitialize")
    print("=" * 78)
    rnd = np.random.RandomState(seed)
    falhas = 0
    for n in ns:
        print(f"\n--- n = {n} qubit(s) ---")
        for trial in range(n_trials):
            # 1. estado aleatorio normalizado
            psi = rnd.rand(2 ** n) + 1j * rnd.rand(2 ** n)
            psi /= np.linalg.norm(psi)

            # 2. circuito de preparacao de estado do qclib
            prep = LowRankInitialize(psi).definition

            # 3. unitaria implementada por esse circuito (1a coluna = estado preparado)
            U = Operator(prep).data

            # 4. nossa decomposicao (QSD)
            ops = sintetizar(U)

            # 5a. erro do operador, exato e a menos de fase global
            M = circuit_unitary(ops, n)
            e = np.linalg.norm(M - U)
            ef = dist_up_to_phase(M, U)

            # 5b. fidelidade: nosso circuito aplicado a |0...0> deve dar psi
            fid = abs(np.vdot(psi, M[:, 0]))

            ours, theirs, expected = count_cnots(ops), cnots_qclib(prep), esperado(n)
            ok = ef < 1e-9 and fid > 1 - 1e-9 and ours == expected
            falhas += not ok
            print(f"  trial {trial + 1}: ||C-U|| = {e:.1e}  (phase-free {ef:.1e})  "
                  f"fidelity = {fid:.6f}  CNOTs: ours={ours}  qclib={theirs}  expected={expected}  "
                  f"{'OK' if ok else 'FALHOU'}")
    print()
    print("Todos os testes passaram." if not falhas else f"{falhas} teste(s) falharam.")
    return falhas


if __name__ == "__main__":
    raise SystemExit(1 if benchmark_qclib() else 0)
