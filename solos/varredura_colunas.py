import itertools
import math
import numpy as np
from solos.parse_c1 import parse_c1


def crr7p5(qc1ncs, c0=2.8):
    q = min(max(qc1ncs, 1.0), 211.0)
    return math.exp(q / 113.0 + (q / 1000.0) ** 2
                    - (q / 140.0) ** 3 + (q / 137.0) ** 4 - c0)


def delta_qc1n_fc(qc1n, fc):
    return (11.9 + qc1n / 14.6) * math.exp(1.63 - 9.7 / (fc + 2.0)
                                           - (15.7 / (fc + 2.0)) ** 2)


def delta_qc1n_ic(qc1n, ic):
    return (11.9 + qc1n / 14.6) * math.exp(1.63 - 9.7 / (ic + 0.01)
                                           + 15.1 / (ic + 0.01) ** 2)


def avaliar(linhas, q_variante, razao_variante, usar_14_15, cap_ic=True, c0=2.8):
    acertos = 0
    for l in linhas:
        mw, amax, rd = l["IP1"], l["IP2"], l["IP12"]
        ic = l["IP9"]
        if q_variante == "IP6":
            qcs = l["IP6"]
        elif q_variante == "IP6+dqFC":
            qcs = l["IP6"] + delta_qc1n_fc(l["IP6"], l["IP10"])
        elif q_variante == "IP6+dqIc":
            qcs = l["IP6"] + delta_qc1n_ic(l["IP6"], l["IP9"])
        elif q_variante == "IP11":
            qcs = l["IP11"]
        if razao_variante == "IP4":
            razao = l["IP4"]
        elif razao_variante == "IP11/(IP11/IP4)":
            razao = l["IP11"] / max(l["IP11"] / l["IP4"], 1e-9)
        csr = 0.65 * amax * razao * rd
        crr = crr7p5(qcs, c0)
        if usar_14_15:
            crr = crr * l["IP14"] * l["IP15"]
        else:
            crr = crr
        if cap_ic and ic > 2.6:
            crr = 4.0
        fs = crr / max(csr, 1e-9)
        prev = 1 if fs < 1.0 else 0
        if prev == l["OP"]:
            acertos += 1
    return acertos / len(linhas)


if __name__ == "__main__":
    linhas = parse_c1("dados/KJAS_GRD_SDEE_Supply.pdf")
    print(f"casos: {len(linhas)} (liquefez={sum(1 for l in linhas if l['OP']==1)})")
    print(f"baseline 'sempre liquefaz': {sum(1 for l in linhas if l['OP']==1)/len(linhas)*100:.1f}%")
    resultados = []
    for qv, rv, u14 in itertools.product(
            ["IP6", "IP6+dqFC", "IP6+dqIc", "IP11"],
            ["IP4", "IP11/(IP11/IP4)"],
            [True, False]):
        for c0 in (2.6, 2.8, 3.0):
            acc = avaliar(linhas, qv, rv, u14, c0=c0)
            resultados.append((acc, qv, rv, u14, c0))
    resultados.sort(reverse=True)
    for acc, qv, rv, u14, c0 in resultados[:12]:
        print(f"{acc*100:5.1f}%  q={qv:9s} razao={rv:18s} usa14/15={u14} c0={c0}")
