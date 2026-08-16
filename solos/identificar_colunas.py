import math
import numpy as np
from solos.parse_c1 import parse_c1


def msf_bi2014(mw, qc1ncs):
    msf_m = 1.09 + (qc1ncs / 180.0) ** 3
    msf_max = min(msf_m, 2.2)
    return 1.0 + (msf_max - 1.0) * (8.64 * math.exp(-mw / 4.0) - 1.325)


def ks_sigma_bi2014(sigma_veff, qc1ncs):
    q = min(qc1ncs, 211.0)
    c_sigma = 1.0 / (37.3 - 8.27 * q ** 0.264)
    return min(1.0 - c_sigma * math.log(sigma_veff / 100.0), 1.1)


def crr7p5(qc1ncs, c0=2.8):
    return math.exp(qc1ncs / 113.0 + (qc1ncs / 1000.0) ** 2
                    - (qc1ncs / 140.0) ** 3 + (qc1ncs / 137.0) ** 4 - c0)


def delta_qc1n(qc1n, fc):
    return (11.9 + qc1n / 14.6) * math.exp(1.63 - 9.7 / (fc + 2.0)
                                           - (15.7 / (fc + 2.0)) ** 2)


def avaliar_variante(linhas, usar_fc=True, ip4_razao=True, ip11_veff=True, c0=2.8):
    acertos = 0
    previsoes = []
    for l in linhas:
        mw = l["IP1"]
        amax = l["IP2"]
        rd = l["IP12"]
        ic = l["IP9"]
        fc = l["IP10"]
        if usar_fc:
            qc1ncs = l["IP6"] + delta_qc1n(l["IP6"], fc)
        else:
            qc1ncs = l["IP6"]
        if ip4_razao:
            razao = l["IP4"]
        else:
            razao = l["IP11"] / (l["IP11"] / l["IP4"])
        if ip11_veff:
            sigma_veff = l["IP11"]
        else:
            sigma_veff = l["IP11"] / l["IP4"]
        csr = 0.65 * amax * razao * rd
        crr = crr7p5(qc1ncs, c0) * msf_bi2014(mw, qc1ncs) * ks_sigma_bi2014(sigma_veff, qc1ncs)
        if ic > 2.6:
            crr = 4.0
        fs = crr / max(csr, 1e-9)
        previsao = 1 if fs < 1.0 else 0
        previsoes.append(previsao)
        if previsao == l["OP"]:
            acertos += 1
    return acertos / len(linhas), previsoes


def c0_calibrado(linhas, usar_fc=True, ip4_razao=True, ip11_veff=True):
    melhor = (0.0, 2.8)
    for c0 in np.arange(2.0, 4.6, 0.1):
        acc, _ = avaliar_variante(linhas, usar_fc, ip4_razao, ip11_veff, c0)
        if acc > melhor[0]:
            melhor = (acc, c0)
    return melhor


if __name__ == "__main__":
    linhas = parse_c1("dados/KJAS_GRD_SDEE_Supply.pdf")
    print(f"casos: {len(linhas)} (liquefez={sum(1 for l in linhas if l['OP']==1)})")
    for nome, kw in [
        ("V1 qc1ncs=IP6+dq(FC), razao=IP4, sveff=IP11", dict(usar_fc=True, ip4_razao=True, ip11_veff=True)),
        ("V2 qc1ncs=IP6 (direto), razao=IP4, sveff=IP11", dict(usar_fc=False, ip4_razao=True, ip11_veff=True)),
        ("V3 qc1ncs=IP6+dq(FC), sveff=IP11/IP4", dict(usar_fc=True, ip4_razao=True, ip11_veff=False)),
        ("V4 qc1ncs=IP6+dq(FC), razao=IP11/(IP11/IP4)", dict(usar_fc=True, ip4_razao=False, ip11_veff=True)),
    ]:
        acc, _ = avaliar_variante(linhas, **kw)
        acc2, c0b = c0_calibrado(linhas, **kw)
        print(f"{nome}: precisao={acc*100:.1f}% | c0 otimo={c0b:.1f} -> {acc2*100:.1f}%")
