from solos.estudo_liquefacao_v2 import montar_dataset, metricas

regs = montar_dataset()
m = metricas(regs)
print("ERROS (FP e FN) com nomes de sites:")
print("caso obs   FS    site | eq | qc1ncs  FC   Ic   PI     k       T  amax  Mw")
for c, fs, pred, y in zip(regs, m["fs"], m["pred"], m["y"]):
    if pred != y:
        pi = c["pi"] if c["pi"] is not None else -1
        print(f'{c["caso"]:4d} {y:3d} {fs:5.2f}  {c["site"][:36]:36s} | '
              f'{c["eq"][:20]:20s} | {c["qc1ncs"]:6.1f} {c["fc"]:4.0f} {c["ic"]:4.2f} '
              f'{pi:4.0f} {c["k_perm"]:8.1e} {c["T"]:4.1f} {c["amax"]:5.2f} {c["mw"]:4.1f}')
