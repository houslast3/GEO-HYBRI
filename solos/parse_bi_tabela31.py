import fitz


def extrair_tabela31(path, paginas=(27, 58)):
    doc = fitz.open(path)
    pag = doc[paginas[0]]
    words = pag.get_text("words")
    alvos = ["Mag", "amax", "Liq", "Avg", "depth", "to", "GWT", "Ic", "PI", "Lab",
             "Repr.", "FC", "CN", "qc1N", "qc1N,cs", "rd", "CSR", "K", "MSF", "CSR",
             "M=7.5,", "=1", "References", "Earthquake", "Site", "Critical", "Tip",
             "Sleeve", "Friction", "n", "Q", "interval", "(m)", "(kPa)", "(qcN)aver",
             "(fsN)aver", "(F)aver", "(%)", "est.", "Δqc1N", "σvc", "σ'vc"]
    xs = {}
    for w in words:
        x0, y0, x1, y1, txt = w[0], w[1], w[2], w[3], w[4]
        if txt in alvos:
            xs.setdefault(txt, x0)
    print("ancoras x:", {k: round(v, 1) for k, v in sorted(xs.items(), key=lambda kv: kv[1])})
    return xs


if __name__ == "__main__":
    extrair_tabela31("dados/BI2014_CGM-14-01.pdf")
