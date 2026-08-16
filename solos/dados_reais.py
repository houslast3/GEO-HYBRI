import pandas as pd
import numpy as np
import os

BASE = os.path.join(os.path.dirname(__file__), "..", "dados")


def carregar_finlandia_lab():
    df = pd.read_excel(os.path.join(BASE, "finland_lab.xlsx"), sheet_name="dataset")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def carregar_austria():
    df = pd.read_csv(os.path.join(BASE, "austria", "Zenodo_DATA_Soranzo.csv"))
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def carregar_cpt_standard():
    dados = np.genfromtxt(os.path.join(BASE, "standard_1.csv"), delimiter=",", skip_header=3)
    valido = np.all(np.isfinite(dados), axis=1)
    dados = dados[valido]
    z = dados[:, 0]
    qc_mpa = dados[:, 1]
    fs_mpa = dados[:, 2]
    u2_mpa = dados[:, 3]
    return z, qc_mpa, fs_mpa, u2_mpa


def carregar_fos_cliq():
    return np.loadtxt(os.path.join(BASE, "standard_1_fos_cliq.csv"))


def carregar_cpt_ww10():
    df = pd.read_csv(os.path.join(BASE, "WW10.csv"))
    df.columns = [c.strip().lower() for c in df.columns]
    return df["z"].to_numpy(), df["tip"].to_numpy(), df["sleeve"].to_numpy()
