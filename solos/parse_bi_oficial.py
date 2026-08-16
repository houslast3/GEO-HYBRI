import re
import fitz
import csv

NAO_NUMERICOS = {"Yes", "No", "Marginal", "--", "-", "‐‐", "NP", "Y", "N", "M"}


def parse_tabela31(path="dados/BI2014_CGM-14-01.pdf", paginas=(27, 36)):
    doc = fitz.open(path)
    texto = []
    for i in range(paginas[0], paginas[1]):
        texto.append(doc[i].get_text())
    linhas = [l.strip() for l in "\n".join(texto).split("\n") if l.strip()]

    cab_0 = doc[paginas[0]].get_text()
    cabecalho = set()
    para = False
    for l in cab_0.split("\n"):
        s = l.strip()
        if s.startswith("Table"):
            para = True
            continue
        if s.startswith("19") or s.startswith("20"):
            para = False
            continue
        if para and s:
            cabecalho.add(s)
    cabecalho = {c.replace("\xa0", " ") for c in cabecalho}

    casos = []
    atual = None
    estado = "fora"
    for s in linhas:
        if s in cabecalho and estado == "dados":
            continue
        m = re.match(r"^(\d{4})\s+(?:M=[\d.]+\s+)?(.*)$", s)
        if m:
            if atual and len(atual.get("toks", [])) >= 27:
                casos.append(atual)
            atual = {"eq": m.group(1), "eq_nome": m.group(2), "site": None, "toks": []}
            estado = "site"
            continue
        if estado == "site":
            toks = s.split()
            data_like = all(t in NAO_NUMERICOS or re.match(r"^[\d.\-‐–]+$", t) for t in toks)
            if not data_like:
                atual["site"] = (atual["site"] or "") + (" " if atual["site"] else "") + s
                continue
            estado = "dados"
            if len(toks) >= 27:
                atual["toks"].extend(toks)
                estado = "fora"
                continue
        if estado == "dados":
            toks = s.split()
            valido = all(t in NAO_NUMERICOS or re.match(r"^[\d.\-‐–]+$", t) for t in toks)
            if valido:
                atual["toks"].extend(toks)
                if len(atual["toks"]) >= 27:
                    estado = "fora"
            else:
                estado = "fora"
    if atual and len(atual.get("toks", [])) >= 27:
        casos.append(atual)

    registros = []
    for c in casos:
        d = c["toks"][:27]
        registros.append(dict(
            eq=c["eq"], eq_nome=c["eq_nome"], site=c["site"],
            mag=float(d[0]), amax=float(d[1]),
            liq={"Yes": "Y", "No": "N", "Marginal": "M"}.get(d[2], d[2]),
            intervalo=d[3], z=float(d[4]), gwt=float(d[5]),
            svc=float(d[6]), sve=float(d[7]), qcN=float(d[8]),
            fsN=float(d[9]), F=float(d[10]), n=float(d[11]), Q=float(d[12]),
            ic=float(d[13]),
            pi=(None if d[14] in ("--", "-", "‐‐", "NP") else float(d[14])),
            lab_fc=(None if d[15] in ("--", "-", "‐‐") else float(d[15])),
            icest_fc=(None if d[16] in ("--", "-", "‐‐") else float(d[16])),
            repr_fc=(None if d[17] in ("--", "-", "‐‐") else float(d[17])),
            cn=float(d[18]), qc1n=float(d[19]), dqc1n=float(d[20]),
            qc1ncs=float(d[21]), rd=float(d[22]), csr=float(d[23]),
            ks=float(d[24]), msf=float(d[25]), csr_m75=float(d[26])))
    return registros


def salvar(registros, path="dados/BI2014_casos_oficiais.csv"):
    cols = ["eq", "eq_nome", "site", "mag", "amax", "liq", "intervalo", "z", "gwt",
            "svc", "sve", "qcN", "fsN", "F", "n", "Q", "ic", "pi", "lab_fc",
            "icest_fc", "repr_fc", "cn", "qc1n", "dqc1n", "qc1ncs", "rd", "csr",
            "ks", "msf", "csr_m75"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in registros:
            w.writerow(r)
    return path


if __name__ == "__main__":
    casos = parse_tabela31()
    print("casos:", len(casos))
    print("Y=%d N=%d M=%d" % (sum(1 for c in casos if c["liq"] == "Y"),
                               sum(1 for c in casos if c["liq"] == "N"),
                               sum(1 for c in casos if c["liq"] == "M")))
    for c in casos[:3]:
        print(" ", c["site"], "| M=", c["mag"], "amax=", c["amax"], c["liq"],
              "z=", c["z"], "gwt=", c["gwt"], "svc=", c["svc"], "sve=", c["sve"],
              "qc1ncs=", c["qc1ncs"], "csr=", c["csr"], "ks=", c["ks"], "msf=", c["msf"])
    print("salvo em", salvar(casos))
