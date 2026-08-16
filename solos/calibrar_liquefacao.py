import math
import numpy as np
from solos.parse_c1 import parse_c1


def crr7p5(q, c0=2.8):
    q = min(max(q, 1.0), 211.0)
    return math.exp(q / 113.0 + (q / 1000.0) ** 2 - (q / 140.0) ** 3
                    + (q / 137.0) ** 4 - c0)


def prever(linha, c0, regra_razao="direto"):
    amax, rd, razao, op = linha["IP2"], linha["IP12"], linha["IP4"], linha["OP"]
    if regra_razao == "inverter_menor1":
        if razao < 1.0:
            razao = 1.0 / razao
    csr = 0.65 * amax * razao * rd
    crr = crr7p5(linha["IP11"], c0) * linha["IP15"] * linha["IP14"]
    if linha["IP9"] > 2.6:
        crr = 4.0
    fs = crr / max(csr, 1e-9)
    return 1 if fs < 1.0 else 0, fs, csr, crr


def avaliar(linhas, c0=2.8, regra_razao="direto"):
    acertos = 0
    for l in linhas:
        prev, *_ = prever(l, c0, regra_razao)
        acertos += (prev == l["OP"])
    return acertos / len(linhas)


if __name__ == "__main__":
    linhas = parse_c1("dados/KJAS_GRD_SDEE_Supply.pdf")
    print(f"casos: {len(linhas)} | baseline sempre-liquefaz: "
          f"{sum(1 for l in linhas if l['OP']==1)/len(linhas)*100:.1f}%")
    for regra in ("direto", "inverter_menor1"):
        melhores = []
        for c0 in np.arange(2.0, 4.6, 0.1):
            acc = avaliar(linhas, c0, regra)
            melhores.append((acc, c0))
        melhores.sort(reverse=True)
        print(f"regra '{regra}': melhor c0={melhores[0][1]:.1f} acc={melhores[0][0]*100:.1f}% | "
              f"c0=2.8 -> {avaliar(linhas,2.8,regra)*100:.1f}%")
    n_menor1 = sum(1 for l in linhas if l["IP4"] < 1.0)
    print(f"casos com IP4<1: {n_menor1}")
    errs = []
    for l in linhas:
        prev, fs, csr, crr = prever(l, 3.0, "inverter_menor1")
        if prev != l["OP"]:
            errs.append((l["Case"], round(fs, 2), round(csr, 3), round(crr, 3),
                         l["OP"], l["IP4"], l["IP9"]))
    print("erros restantes (caso, FS, CSR, CRR, OP, IP4, Ic):", len(errs))
    for e in errs[:30]:
        print(e)
