import re
import fitz

LABELS = ["Case", "IP1", "IP2", "IP3", "IP4", "IP6", "IP9", "IP10", "IP11",
          "IP12", "IP14", "IP15", "IP17", "IP18", "OP"]


def parse_c1(path, paginas=(1, 10)):
    doc = fitz.open(path)
    linhas = []
    for p in range(paginas[0], paginas[1] + 1):
        tokens = doc[p].get_text("text").split()
        ncol = 0
        for i, t in enumerate(tokens):
            if t == "OP":
                ncol = i + 1
                break
        corpo = tokens[ncol:]
        if len(corpo) % 15 != 0:
            continue
        ncasos = len(corpo) // 15
        for c in range(ncasos):
            vals = corpo[c * 15:(c + 1) * 15]
            linha = {lbl: float(vals[j]) for j, lbl in enumerate(LABELS)}
            linhas.append(linha)
    return linhas


if __name__ == "__main__":
    linhas = parse_c1("dados/KJAS_GRD_SDEE_Supply.pdf")
    print("casos:", len(linhas))
    for linha in linhas[:3]:
        print(linha)
    n_liq = sum(1 for l in linhas if l["OP"] == 1)
    print("liquefeitos:", n_liq, "| nao:", len(linhas) - n_liq)
