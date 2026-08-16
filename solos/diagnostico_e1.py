import numpy as np
from solos.parse_c1 import parse_c1
from solos import estudo_liquefacao as liq

linhas = parse_c1("dados/KJAS_GRD_SDEE_Supply.pdf")
err = []
ok = []
for l in linhas:
    fs, csr, crr = liq.fs_caso(l, 2.8)
    prev = 1 if fs < 1.0 else 0
    alvo = (prev == l["OP"])
    rec = dict(k=l["IP18"], fc=l["IP10"], ic=l["IP9"], T=l["IP17"], amax=l["IP2"],
               mw=l["IP1"], z=l["IP3"], q=l["IP11"], razao=l["IP4"], fs=fs)
    (ok if alvo else err).append(rec)

print("erros:", len(err), "| acertos:", len(ok))
print()
print("VARIAVEL        media(erros)  media(acertos)   dif relativa")
for v in ["k", "fc", "ic", "T", "amax", "mw", "z", "q"]:
    me = np.mean([r[v] for r in err])
    mo = np.mean([r[v] for r in ok])
    print(f"{v:14s} {me:12.4g}  {mo:12.4g}   {(me/mo-1)*100:+8.1f}%")
print()
print("log10(k): erros %.2f | acertos %.2f" % (
    np.mean([np.log10(r["k"]) for r in err]), np.mean([np.log10(r["k"]) for r in ok])))
print()
print("15 erros extremos (FS<0.7 ou >1.5):")
print("caso  obs  FS     qc1Ncs  FC   Ic   T    k        amax  Mw  z")
n = 0
for l in linhas:
    fs, csr, crr = liq.fs_caso(l, 2.8)
    prev = 1 if fs < 1.0 else 0
    if prev != l["OP"] and (fs < 0.7 or fs > 1.5):
        n += 1
        if n > 15:
            continue
        print(f'{int(l["Case"]):4d} {int(l["OP"])}  {fs:5.2f}  {l["IP11"]:6.1f} '
              f'{l["IP10"]:4.0f} {l["IP9"]:4.2f} {l["IP17"]:4.1f} {l["IP18"]:9.1e} '
              f'{l["IP2"]:5.2f} {l["IP1"]:4.1f} {l["IP3"]:4.1f}')
