import csv
import numpy as np
from solos.parse_c1 import parse_c1
from solos.parse_bi_oficial import parse_tabela31


def carregar_casos():
    ml = parse_c1("dados/KJAS_GRD_SDEE_Supply.pdf")
    of = parse_tabela31("dados/BI2014_CGM-14-01.pdf")
    return ml, of


def join_ml_oficial(ml, of):
    chave = lambda c: (round(c["mag"], 2), round(c["amax"], 3), round(c["z"], 1),
                       round(c["qc1ncs"], 1), round(c["gwt"], 1))
    of_idx = {}
    for c in of:
        of_idx.setdefault(chave(c), []).append(c)
    n_join = 0
    for m in ml:
        k = (round(m["IP1"], 2), round(m["IP2"], 3), round(m["IP3"], 1),
             round(m["IP11"], 1), round(m["IP4"], 1))
        match = of_idx.get(k)
        m["oficial"] = match[0] if match else None
        if match:
            n_join += 1
    return n_join


if __name__ == "__main__":
    ml, of = carregar_casos()
    print("casos ML:", len(ml), "| casos oficiais parseados:", len(of))
    n = join_ml_oficial(ml, of)
    print("join 5-tupla:", n, "/", len(ml))
    sem = [m for m in ml if m["oficial"] is None]
    print("sem correspondencia:", len(sem))
    for m in sem[:15]:
        print("  ", int(m["Case"]), "M=", m["IP1"], "amax=", m["IP2"], "z=", m["IP3"],
              "gwt=", m["IP4"], "qc1ncs=", m["IP11"])
    # verificacao cruzada IP4=GWT e IP6=sve
    ok4 = sum(1 for m in ml if m["oficial"] and abs(m["IP4"] - m["oficial"]["gwt"]) < 0.05)
    ok6 = sum(1 for m in ml if m["oficial"] and abs(m["IP6"] - m["oficial"]["sve"]) < 0.5)
    ok11 = sum(1 for m in ml if m["oficial"] and abs(m["IP11"] - m["oficial"]["qc1ncs"]) < 0.05)
    print(f"IP4=GWT: {ok4}/{n} | IP6=sig_v_eff: {ok6}/{n} | IP11=qc1ncs: {ok11}/{n}")
