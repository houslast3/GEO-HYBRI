import numpy as np
import pandas as pd
from solos import dados_reais as dr


def pares_cc_wl(df):
    d = df.dropna(subset=["Cc", "w0"]).copy()
    return d["Cc"].to_numpy(float), d["w0"].to_numpy(float)


def pares_cv_wl(df):
    d = df.dropna(subset=["cv_min", "w0"]).copy()
    d = d[d["cv_min"] > 0]
    return d["cv_min"].to_numpy(float), d["w0"].to_numpy(float)


def pares_cr_wl(df):
    d = df.dropna(subset=["CR", "w0"]).copy()
    return d["CR"].to_numpy(float), d["w0"].to_numpy(float)


def calibrar_inclinacao(x, y, fixar_origem=True):
    if fixar_origem:
        a = np.sum(x * y) / np.sum(x ** 2)
        return a, np.array([a])
    return None, np.polyfit(x, y, 1)


def erro_pct(y_pred, y_real):
    return np.abs(y_pred - y_real) / np.maximum(y_real, 1e-9) * 100.0


def estudo_cc(df):
    cc, wl = pares_cc_wl(df)
    rng = np.random.default_rng(7)
    treino_idx = rng.permutation(len(cc))[: int(0.7 * len(cc))]
    teste_idx = np.setdiff1d(np.arange(len(cc)), treino_idx)
    a, b = np.polyfit(wl[treino_idx], cc[treino_idx], 1)
    pred_cal = a * wl[teste_idx] + b
    e_cal = erro_pct(pred_cal, cc[teste_idx])
    pred_pub = 0.009 * (wl[teste_idx] - 10.0)
    e_pub = erro_pct(pred_pub, cc[teste_idx])
    a_full, b_full = np.polyfit(wl, cc, 1)
    r2_full = 1 - np.sum((cc - (a_full * wl + b_full)) ** 2) / np.sum(
        (cc - cc.mean()) ** 2)
    r2_test = 1 - np.sum((cc[teste_idx] - pred_cal) ** 2) / np.sum(
        (cc[teste_idx] - cc[teste_idx].mean()) ** 2)
    return dict(n=len(cc), a_pub=0.009, a_cal=a, b_cal=b, a_full=a_full,
                b_full=b_full, e_pub=e_pub.mean(), e_pub_max=e_pub.max(),
                e_cal=e_cal.mean(), e_cal_max=e_cal.max(), r2_full=r2_full,
                r2_test=r2_test, n_treino=len(treino_idx), n_teste=len(teste_idx))


def estudo_cv(df):
    cv, wl = pares_cv_wl(df)
    logcv = np.log10(cv)
    rng = np.random.default_rng(11)
    treino_idx = rng.permutation(len(cv))[: int(0.7 * len(cv))]
    teste_idx = np.setdiff1d(np.arange(len(cv)), treino_idx)
    p1, p2 = np.polyfit(wl[treino_idx], logcv[treino_idx], 1)
    pred = 10 ** (p1 * wl[teste_idx] + p2)
    fator = np.abs(np.log10(pred) - logcv[teste_idx])
    fator_medio = 10 ** fator.mean()
    return dict(n=len(cv), p1=p1, p2=p2, fator_medio=fator_medio,
                n_treino=len(treino_idx), n_teste=len(teste_idx))


def estudo_cr(df):
    cr, wl = pares_cr_wl(df)
    x = wl - 10.0
    a = np.sum(x * cr) / np.sum(x ** 2)
    pred = a * x
    e = erro_pct(pred, cr)
    return dict(n=len(cr), a=a, e_medio=e.mean(), e_max=e.max())
