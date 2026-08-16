import numpy as np
from solos import dados_reais as dr


def estudo_phi_ip_d50(df, seed=17, fracao=0.7):
    d = df.dropna(subset=["phi", "IP", "d50"]).copy()
    phi = d["phi"].to_numpy(float)
    ip = d["IP"].to_numpy(float)
    l50 = np.log10(d["d50"].to_numpy(float))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(phi))
    corte = int(fracao * len(phi))
    tr, te = idx[:corte], idx[corte:]
    Xtr = np.column_stack([ip[tr], l50[tr], np.ones(len(tr))])
    Xte = np.column_stack([ip[te], l50[te], np.ones(len(te))])
    coef, *_ = np.linalg.lstsq(Xtr, phi[tr], rcond=None)
    pred = Xte @ coef
    e_d50 = np.abs(pred - phi[te]).mean()
    a, b = np.polyfit(ip[tr], phi[tr], 1)
    pred_ip = a * ip[te] + b
    e_ip = np.abs(pred_ip - phi[te]).mean()
    r2 = 1 - np.sum((phi[te] - pred) ** 2) / np.sum((phi[te] - phi[te].mean()) ** 2)
    return dict(n=len(phi), a=coef[0], b=coef[1], c=coef[2], e_d50=e_d50,
                e_ip=e_ip, r2=r2, n_treino=len(tr), n_teste=len(te))


def estudo_cc_site(df, seed=7, fracao=0.7, peso_site=0.3):
    d = df.dropna(subset=["Cc", "w0", "Location_ID"]).copy()
    cc = d["Cc"].to_numpy(float)
    w0 = d["w0"].to_numpy(float)
    sites = d["Location_ID"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(cc))
    corte = int(fracao * len(cc))
    tr, te = idx[:corte], idx[corte:]
    a, b = np.polyfit(w0[tr], cc[tr], 1)
    resid = {}
    for s in np.unique(sites[tr]):
        m = sites[tr] == s
        if m.sum() >= 3:
            resid[s] = np.mean(cc[tr][m] - (a * w0[tr][m] + b))
    base = a * w0[te] + b
    ajuste = np.array([peso_site * resid.get(s, 0.0) for s in sites[te]])
    pred = base + ajuste
    e_base = np.abs(base - cc[te]) / np.maximum(cc[te], 1e-9) * 100
    e_site = np.abs(pred - cc[te]) / np.maximum(cc[te], 1e-9) * 100
    return dict(n=len(cc), a=a, b=b, e_base=e_base.mean(), e_site=e_site.mean(),
                n_sites_treino=len(resid), peso_site=peso_site,
                n_treino=len(tr), n_teste=len(te))


if __name__ == "__main__":
    df_at = dr.carregar_austria()
    r = estudo_phi_ip_d50(df_at)
    print(f"E4: phi'=f(IP,d50): n={r['n']} MAE_d50={r['e_d50']:.2f} deg vs MAE_IP={r['e_ip']:.2f} deg | R2={r['r2']:.2f}")
    print(f"    coefs: IP={r['a']:.3f} log10(d50)={r['b']:.3f} c={r['c']:.1f}")
    df_fin = dr.carregar_finlandia_lab()
    r2 = estudo_cc_site(df_fin)
    print(f"E3: Cc com shrinkage por site: n={r2['n']} erro base={r2['e_base']:.1f}% -> "
          f"com site (peso {r2['peso_site']})={r2['e_site']:.1f}% | sites no treino={r2['n_sites_treino']}")
