import numpy as np
from solos import dados_reais as dr


def pares_phi_ip(df):
    d = df.dropna(subset=["phi", "IP"]).copy()
    return d["phi"].to_numpy(float), d["IP"].to_numpy(float)


def pares_c_cl(df):
    d = df.dropna(subset=["c", "Cl"]).copy()
    return d["c"].to_numpy(float), d["Cl"].to_numpy(float)


def split(x, y, seed=17, fracao=0.7):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    corte = int(fracao * len(x))
    return (x[idx[:corte]], y[idx[:corte]]), (x[idx[corte:]], y[idx[corte:]])


def erro_abs(y_pred, y_real):
    return np.abs(y_pred - y_real)


def estudo_phi_ip(df):
    phi, ip = pares_phi_ip(df)
    (ip_tr, phi_tr), (ip_te, phi_te) = split(ip, phi)
    a, b = np.polyfit(ip_tr, phi_tr, 1)
    pred = a * ip_te + b
    e = erro_abs(pred, phi_te)
    r2 = 1 - np.sum((phi_te - pred) ** 2) / np.sum((phi_te - phi_te.mean()) ** 2)
    phi_pub = 46.6 - 0.26 * ip_te
    e_pub = erro_abs(phi_pub, phi_te)
    return dict(n=len(phi), a=a, b=b, e_medio=e.mean(), e_pub_medio=e_pub.mean(),
                r2=r2, n_treino=len(ip_tr), n_teste=len(ip_te))


def estudo_c_cl(df):
    c, cl = pares_c_cl(df)
    (cl_tr, c_tr), (cl_te, c_te) = split(cl, c, seed=23)
    a, b = np.polyfit(cl_tr, c_tr, 1)
    pred = np.clip(a * cl_te + b, 0, None)
    e = erro_abs(pred, c_te)
    return dict(n=len(c), a=a, b=b, e_medio=e.mean(), n_treino=len(cl_tr),
                n_teste=len(cl_te))
