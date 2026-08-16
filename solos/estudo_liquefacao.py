import math
import numpy as np
from solos.parse_c1 import parse_c1


def crr7p5(q, c0=2.8):
    q = min(max(q, 1.0), 211.0)
    return math.exp(q / 113.0 + (q / 1000.0) ** 2 - (q / 140.0) ** 3
                    + (q / 137.0) ** 4 - c0)


def fs_caso(l, c0=2.8):
    razao = l["IP4"]
    if razao < 1.0:
        razao = 1.0 / razao
    csr = 0.65 * l["IP2"] * razao * l["IP12"]
    crr = crr7p5(l["IP11"], c0) * l["IP15"] * l["IP14"]
    if l["IP9"] > 2.6:
        crr = 4.0
    return crr / max(csr, 1e-9), csr, crr


def metricas(linhas, c0):
    y = np.array([l["OP"] for l in linhas])
    fs = np.array([fs_caso(l, c0)[0] for l in linhas])
    pred = (fs < 1.0).astype(int)
    tp = np.sum((pred == 1) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    tn = np.sum((pred == 0) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    acc = (tp + tn) / len(y)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    auc = 0.0
    yp, yn = fs[y == 1], fs[y == 0]
    for p in yp:
        auc += np.mean(p < yn)
    auc /= max(len(yp), 1)
    return dict(acc=acc, prec=prec, rec=rec, f1=f1, auc=auc, tp=tp, fp=fp,
                tn=tn, fn=fn, y=y, fs=fs)


def calibrar(linhas, grid=None):
    grid = grid or np.arange(2.0, 4.2, 0.1)
    melhores = []
    for c0 in grid:
        m_ = metricas(linhas, c0)
        melhores.append((m_["acc"], c0, m_))
    melhores.sort(key=lambda x: -x[0])
    return melhores[0]


def dividir(linhas, fracao=0.7, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(linhas))
    corte = int(fracao * len(linhas))
    treino = [linhas[i] for i in idx[:corte]]
    teste = [linhas[i] for i in idx[corte:]]
    return treino, teste


def relatorio_erros_residuais(linhas, c0):
    zonas = {"limiar (0.7<=FS<=1.5)": 0, "extremo (FS<0.7 ou FS>1.5)": 0}
    casos_limiar = []
    for l in linhas:
        fs, csr, crr = fs_caso(l, c0)
        prev = 1 if fs < 1.0 else 0
        if prev != l["OP"]:
            if 0.7 <= fs <= 1.5:
                zonas["limiar (0.7<=FS<=1.5)"] += 1
                casos_limiar.append((l["Case"], fs))
            else:
                zonas["extremo (FS<0.7 ou FS>1.5)"] += 1
    return zonas, casos_limiar
