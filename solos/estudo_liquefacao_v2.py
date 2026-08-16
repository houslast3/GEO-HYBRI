import math
import numpy as np
import pandas as pd
from solos.parse_c1 import parse_c1
from solos.parse_bi_oficial import parse_tabela31


def montar_dataset():
    ml = parse_c1("dados/KJAS_GRD_SDEE_Supply.pdf")
    of = parse_tabela31("dados/BI2014_CGM-14-01.pdf")
    chave = lambda c: (round(c["mag"], 2), round(c["amax"], 3), round(c["z"], 1),
                       round(c["qc1ncs"], 1), round(c["gwt"], 1))
    idx = {}
    for c in of:
        idx.setdefault(chave(c), []).append(c)
    registros = []
    for m in ml:
        k = (round(m["IP1"], 2), round(m["IP2"], 3), round(m["IP3"], 1),
             round(m["IP11"], 1), round(m["IP4"], 1))
        o = idx.get(k, [None])[0]
        if o is None:
            continue
        registros.append(dict(
            caso=int(m["Case"]), eq=o["eq_nome"], site=o["site"],
            mw=m["IP1"], amax=m["IP2"], z=m["IP3"], gwt=m["IP4"],
            svc=o["svc"], sve=o["sve"], ic=m["IP9"], fc=m["IP10"],
            qc1ncs=m["IP11"], rd=m["IP12"], ks=m["IP14"], msf=m["IP15"],
            csr_oficial=o["csr"], csr_m75=o["csr_m75"], k_perm=m["IP18"],
            T=m["IP17"], pi=o["pi"], op=int(m["OP"])))
    return registros


def crr7p5(q, c0=2.8):
    q = min(max(q, 1.0), 211.0)
    return math.exp(q / 113.0 + (q / 1000.0) ** 2 - (q / 140.0) ** 3
                    + (q / 137.0) ** 4 - c0)


def fs_geohybrid(c, c0=2.8, cap_denso=None, silt_plastic=False, drenagem=False):
    crr = crr7p5(c["qc1ncs"], c0) * c["msf"] * c["ks"]
    if cap_denso and c["qc1ncs"] > cap_denso:
        crr = 4.0
    if silt_plastic:
        if c["ic"] > 2.6 and c["pi"] is not None and c["pi"] > 7.0:
            crr = 4.0
    csr = c["csr_oficial"]
    if drenagem:
        t_diss = 9.81 * c["T"] ** 2 / (2e7 * max(c["k_perm"], 1e-12))
        if t_diss < 30.0:
            crr = crr * (1.0 + 0.5 * (30.0 / max(t_diss, 1.0) - 1.0))
    return crr / max(csr, 1e-9)


def metricas(regs, c0=2.8, cap_denso=None, silt_plastic=False, drenagem=False):
    y = np.array([c["op"] for c in regs])
    fs = np.array([fs_geohybrid(c, c0, cap_denso, silt_plastic, drenagem) for c in regs])
    pred = (fs < 1.0).astype(int)
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0))
    tn = np.sum((pred == 0) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    acc = (tp + tn) / len(y)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    auc = np.mean([np.mean(fs[y == 1][i] < fs[y == 0]) for i in range(len(fs[y == 1]))])
    return dict(acc=acc, prec=prec, rec=rec, f1=f1, auc=auc, tp=tp, fp=fp, tn=tn,
                fn=fn, fs=fs, pred=pred, y=y)


def leave_one_event(regs, c0=2.8, cap_denso=None, silt_plastic=False, drenagem=False):
    eventos = {}
    for c in regs:
        eventos.setdefault(c["eq"], []).append(c)
    acertos = 0
    total = 0
    for eq, grupo in eventos.items():
        fora = [c for c in regs if c["eq"] != eq]
        dentro = grupo
        c0_cal = melhor_c0(fora, cap_denso, silt_plastic, drenagem)
        for c in dentro:
            fs = fs_geohybrid(c, c0_cal, cap_denso, silt_plastic, drenagem)
            pred = 1 if fs < 1.0 else 0
            acertos += (pred == c["op"])
            total += 1
    return acertos / total


def melhor_c0(regs, cap_denso=None, silt_plastic=False, drenagem=False):
    melhor = (0.0, 2.8)
    for c0 in np.arange(2.2, 3.6, 0.1):
        m = metricas(regs, c0, cap_denso, silt_plastic, drenagem)
        if m["acc"] > melhor[0]:
            melhor = (m["acc"], c0)
    return melhor[1]


def salvar_dataset(regs, path="dados/casos_geohybrid.csv"):
    df = pd.DataFrame(regs)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    regs = montar_dataset()
    print("casos:", len(regs), "| Y=%d N=%d" % (sum(1 for c in regs if c["op"] == 1),
                                                sum(1 for c in regs if c["op"] == 0)))
    base = metricas(regs)
    print("BI-2014 oficial (c0=2.8): acc=%.1f%% AUC=%.0f%% F1=%.1f%% (VP=%d FP=%d VN=%d FN=%d)"
          % (base["acc"] * 100, base["auc"] * 100, base["f1"] * 100,
             base["tp"], base["fp"], base["tn"], base["fn"]))
    for cap in (None, 165):
        for silt in (False, True):
            m = metricas(regs, 2.8, cap, silt)
            print("cap=%s silt=%s: acc=%.1f%% F1=%.1f%%" % (cap, silt, m["acc"] * 100, m["f1"] * 100))
    loeo = leave_one_event(regs)
    print("leave-one-event-out (c0 calibrado por evento): acc=%.1f%%" % (loeo * 100))
    print("salvo em", salvar_dataset(regs))
