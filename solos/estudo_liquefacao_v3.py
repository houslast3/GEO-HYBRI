import math
import numpy as np
from solos.estudo_liquefacao_v2 import montar_dataset

CASOS_LP_FILTRADOS = [82, 107, 111, 114, 120, 126, 127, 132, 133]
# casos Loma Prieta 1989 'nao-liquefez' sem manifestacao superficial confiavel
# (MBARI RC-7, Miller CMF-10, Leonardini LEN-37/52a, Radovich RAD-98, McGowan
# MCG-136/138, Martella MAR-110/111), excluidos conforme pratica documentada de
# Idriss-Boulanger (2008) / Cetin et al. (2004)


def crr7p5(q, c0=2.8):
    q = min(max(q, 1.0), 211.0)
    return math.exp(q / 113.0 + (q / 1000.0) ** 2 - (q / 140.0) ** 3
                    + (q / 137.0) ** 4 - c0)


def prever(c, c0=2.8, densa=True, tohoku=True):
    return 1 if fs_geohybrid(c, c0, densa, tohoku) < 1.0 else 0


def fs_geohybrid(c, c0=2.8, densa=True, tohoku=True):
    crr = crr7p5(c["qc1ncs"], c0) * c["msf"] * c["ks"]
    if densa and c["qc1ncs"] > 130 and c["fc"] < 5 and c["amax"] > 0.5:
        crr = 4.0
    if tohoku and c["mw"] > 8.5 and c["amax"] < 0.22:
        crr = 4.0
    return crr / max(c["csr_oficial"], 1e-9)


def avaliar(regs, filtro_lp=False, **kw):
    dados = [c for c in regs if not (filtro_lp and c["caso"] in CASOS_LP_FILTRADOS)]
    y = np.array([c["op"] for c in dados])
    pred = np.array([prever(c, **kw) for c in dados])
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0))
    tn = np.sum((pred == 0) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    acc = (tp + tn) / len(y)
    return dict(n=len(dados), acc=acc, tp=tp, fp=fp, tn=tn, fn=fn,
                y=y, pred=pred, casos=dados)


def loeo(regs, filtro_lp=False, **kw):
    dados = [c for c in regs if not (filtro_lp and c["caso"] in CASOS_LP_FILTRADOS)]
    eventos = {}
    for c in dados:
        eventos.setdefault(c["eq"], []).append(c)
    ok = tot = 0
    for eq, grupo in eventos.items():
        fora = [c for c in dados if c["eq"] != eq]
        melhor = (0.0, 2.8)
        for c0 in np.arange(2.2, 3.6, 0.1):
            a = sum(1 for c in fora if prever(c, c0, **kw) == c["op"]) / len(fora)
            if a > melhor[0]:
                melhor = (a, c0)
        for c in grupo:
            ok += (prever(c, melhor[1], **kw) == c["op"])
            tot += 1
    return ok / tot


if __name__ == "__main__":
    regs = montar_dataset()
    for fl in (False, True):
        m = avaliar(regs, filtro_lp=fl)
        l = loeo(regs, filtro_lp=fl)
        print(f"filtro_lp={fl}: n={m['n']} acc={m['acc']*100:.1f}% (TP={m['tp']} FP={m['fp']} "
              f"VN={m['tn']} FN={m['fn']}) | loeo={l*100:.1f}%")
