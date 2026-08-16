import math
import numpy as np

G = 9.80665
GAMMA_AGUA = 9.81
PA = 100.0
FATORES_MAN = 2.6


class ParametrosSolo:
    def __init__(self, phi_graus=30.0, c_kpa=0.0, gamma_knm3=18.0, gamma_sat_knm3=20.0,
                 w_umidade_pct=15.0, e_indice_vazios=0.6, gs=2.65, ll_pct=45.0):
        self.phi_graus = phi_graus
        self.c_kpa = c_kpa
        self.gamma_knm3 = gamma_knm3
        self.gamma_sat_knm3 = gamma_sat_knm3
        self.w_umidade_pct = w_umidade_pct
        self.e_indice_vazios = e_indice_vazios
        self.gs = gs
        self.ll_pct = ll_pct

    def phi_rad(self):
        return math.radians(self.phi_graus)


def nq_vesic(phi_graus):
    phi = math.radians(phi_graus)
    return math.exp(math.pi * math.tan(phi)) * math.tan(math.pi / 4 + phi / 2) ** 2


def nc_vesic(phi_graus):
    phi = math.radians(phi_graus)
    if phi < 1e-6:
        return 5.14
    return (nq_vesic(phi_graus) - 1) / math.tan(phi)


def ngama_vesic(phi_graus):
    phi = math.radians(phi_graus)
    return 2.0 * (nq_vesic(phi_graus) + 1.0) * math.tan(phi)


def fatores_forma_vessic(phi_graus, b_m, l_m):
    phi = math.radians(phi_graus)
    sc = 1.0 + (b_m / l_m) * (nq_vesic(phi_graus) / nc_vesic(phi_graus))
    sq = 1.0 + (b_m / l_m) * math.tan(phi)
    sg = 1.0 - 0.4 * (b_m / l_m)
    return sc, sq, sg


def capacidade_carga(phi_graus, c_kpa, gamma_knm3, b_m, l_m, df_m, d_kpa=0.0):
    nq = nq_vesic(phi_graus)
    nc = nc_vesic(phi_graus)
    ng = ngama_vesic(phi_graus)
    sc, sq, sg = fatores_forma_vessic(phi_graus, b_m, l_m)
    q = d_kpa + gamma_knm3 * df_m
    qu_neto = c_kpa * nc * sc + q * nq * sq + 0.5 * gamma_knm3 * b_m * ng * sg
    return qu_neto + q


def resistencia_mohr_coulomb(c_kpa, phi_graus, sigma_efetiva_kpa):
    return c_kpa + sigma_efetiva_kpa * math.tan(math.radians(phi_graus))


def cn_spt(sigma_v_kpa):
    return min(1.7, math.sqrt(PA / max(sigma_v_kpa, 1.0)))


def delta_n_finos(fc_pct):
    if fc_pct <= 5.0:
        return 0.0
    fc = min(fc_pct, 35.0)
    return math.exp(1.63 - 9.7 / fc + 15.1 / fc ** 2)


def crr_boulanger_idriss(n160cs):
    n = min(max(n160cs, 1.0), 37.0)
    return math.exp(n / 14.1 + (n / 126.0) ** 2 - (n / 23.6) ** 3 + (n / 25.4) ** 4 - 2.8)


def msf_youd(mw):
    return 10.0 ** (2.24 / mw ** 2.56)


def rd_seed_idriss(z_m):
    if z_m <= 9.15:
        return 1.0 - 0.00765 * z_m
    if z_m <= 23.0:
        return 1.174 - 0.0267 * z_m
    return 0.56


def ks_sigma(n160cs, sigma_v_kpa):
    c_sigma = 1.0 / (18.9 - 2.55 * math.sqrt(min(max(n160cs, 1.0), 37.0)))
    return max(0.3, min(1.2, 1.0 - c_sigma * math.log(max(sigma_v_kpa, PA) / PA)))


def csr_seed_idriss(amax_g, sigma_v_kpa, sigma_v_linha_kpa, rd):
    return 0.65 * amax_g * (sigma_v_kpa / max(sigma_v_linha_kpa, 1.0)) * rd


def fs_liquefacao(n60, fc_pct, sigma_v_kpa, sigma_v_linha_kpa, z_m, amax_g, mw, confianca=0.5):
    n160 = n60 * cn_spt(sigma_v_kpa)
    n160cs = n160 + delta_n_finos(fc_pct)
    crr = crr_boulanger_idriss(n160cs)
    crr = crr * msf_youd(mw) * ks_sigma(n160cs, sigma_v_linha_kpa)
    csr = csr_seed_idriss(amax_g, sigma_v_kpa, sigma_v_linha_kpa, rd_seed_idriss(z_m))
    return crr / max(csr, 1e-9), n160cs, crr, csr


def gradiente_critico_piping(gs, e_indice_vazios):
    return (gs - 1.0) / (1.0 + e_indice_vazios)


def fs_piping_bligh(gs, e_indice_vazios, comprimento_caminho_m, delta_h_m, c_bligh):
    ic = gradiente_critico_piping(gs, e_indice_vazios)
    l_requerido = c_bligh * delta_h_m
    fs_lane = comprimento_caminho_m / l_requerido
    iexit = delta_h_m / max(comprimento_caminho_m, 1e-9)
    fs_terzaghi = ic / max(iexit, 1e-9)
    return fs_lane, fs_terzaghi, ic, iexit


def fs_talude_infinito(phi_graus, c_kpa, gamma_knm3, z_m, beta_graus, u_kpa=0.0, suc_nao_saturada_kpa=0.0, phi_b_graus=0.0):
    beta = math.radians(beta_graus)
    phi = math.radians(phi_graus)
    tau_suc = 0.0
    if suc_nao_saturada_kpa > 0.0:
        tau_suc = suc_nao_saturada_kpa * math.tan(math.radians(phi_b_graus if phi_b_graus else phi_graus))
    sigma_n = gamma_knm3 * z_m * math.cos(beta) ** 2
    tau = gamma_knm3 * z_m * math.sin(beta) * math.cos(beta)
    numerador = c_kpa + tau_suc + (sigma_n - u_kpa) * math.tan(phi)
    return numerador / max(tau, 1e-9)


def correcao_umidade(phi_graus, c_kpa, w_atual_pct, w_referencia_pct, k_phi_gps=0.4, k_c=0.12):
    dw = w_atual_pct - w_referencia_pct
    phi_ajustado = phi_graus - k_phi_gps * dw
    c_ajustado = c_kpa * math.exp(-k_c * dw)
    return phi_ajustado, c_ajustado


def sucao_van_genuchten(sr, s_ae_kpa, lam=0.5):
    return s_ae_kpa * (max(sr, 1e-6) ** (-1.0 / lam))


def sr_de_umidade(w_pct, e_indice_vazios, gs):
    return (gs * w_pct / 100.0) / max(e_indice_vazios, 1e-6)


def phi_por_spt_wolff(n60):
    return 27.1 + 0.3 * n60 - 0.00054 * n60 ** 2


def dr_por_spt(n160):
    return 100.0 * math.sqrt(min(max(n160, 0.0), 60.0) / 60.0)


def e_por_cpt_qc_mpa(qc_mpa):
    return 4.0 * qc_mpa


def cc_terzaghi_peck(ll_pct):
    return 0.009 * (ll_pct - 10.0)


def cc_calibrado_finlandia(w0_pct):
    return 0.02464 * w0_pct - 0.5017


def cv_calibrado_finlandia(w0_pct):
    return 10.0 ** (-0.0108 * w0_pct + 0.447)


def phi_por_ip_calibrado(ip_pct):
    return -0.250 * ip_pct + 33.2


def phi_por_ip_d50_calibrado(ip_pct, d50_mm):
    return -0.194 * ip_pct + 5.330 * np.log10(np.maximum(d50_mm, 1e-6)) + 41.7


def cc_calibrado_finlandia_local(w0_pct, residuo_local_kpa=0.0, peso_local=0.3):
    return cc_calibrado_finlandia(w0_pct) + peso_local * residuo_local_kpa


def crr7p5_boulanger_idriss(qc1ncs, c0=2.8):
    q = min(max(qc1ncs, 1.0), 211.0)
    return math.exp(q / 113.0 + (q / 1000.0) ** 2 - (q / 140.0) ** 3
                    + (q / 137.0) ** 4 - c0)


def cap_liquefacao_densa(qc1ncs, fc_pct, amax_g):
    return qc1ncs > 130 and fc_pct < 5 and amax_g > 0.5


def cap_liquefacao_mw_extremo(mw, amax_g):
    return mw > 8.5 and amax_g < 0.22


def recalque_adensamento(cc, e0, h_m, sigma_0_kpa, delta_sigma_kpa, ocr=1.0, sigma_pc_kpa=None):
    sigma_0 = max(sigma_0_kpa, 0.1)
    sigma_f = sigma_0 + delta_sigma_kpa
    if sigma_pc_kpa and sigma_f > sigma_pc_kpa and sigma_0 < sigma_pc_kpa:
        return (cc / (1 + e0)) * h_m * (math.log10(sigma_pc_kpa / sigma_0)
                                        + (cc / max(cc, 1e-9)) * math.log10(sigma_f / sigma_pc_kpa))
    return (cc / (1 + e0)) * h_m * math.log10(sigma_f / sigma_0)


def cv_por_ll(ll_pct):
    return 10.0 ** (-0.017 * ll_pct - 3.8)


def u_adensamento_sivaram_swamee(tv):
    if tv <= 0.1:
        return 2.0 * math.sqrt(tv / math.pi)
    return 1.0 - (8.0 / math.pi ** 2) * math.exp(-math.pi ** 2 * tv / 4.0)


def recalque_ao_longo_do_tempo(s_inf_m, cv_m2s, h_drenagem_m, t_dias):
    tv = cv_m2s * t_dias * 86400.0 / h_drenagem_m ** 2
    return s_inf_m * u_adensamento_sivaram_swamee(tv), tv


def grau_umidade_por_ph(phi_graus):
    return math.sin(math.radians(phi_graus))


def beta_reliability(fs_medio, fs_variancia):
    sigma = math.sqrt(max(fs_variancia, 1e-12))
    return (fs_medio - 1.0) / sigma, sigma


def p_falha_por_beta(beta):
    from scipy.stats import norm
    return norm.cdf(-beta)


def fosm_fs_talude(phi_graus, c_kpa, gamma_knm3, z_m, beta_graus, cov_phi, cov_c, cov_gamma):
    fs0 = fs_talude_infinito(phi_graus, c_kpa, gamma_knm3, z_m, beta_graus)
    dp = 0.5
    dfs_dphi = (fs_talude_infinito(phi_graus + dp, c_kpa, gamma_knm3, z_m, beta_graus)
                - fs_talude_infinito(phi_graus - dp, c_kpa, gamma_knm3, z_m, beta_graus)) / (2 * dp)
    dc = 0.5
    dfs_dc = (fs_talude_infinito(phi_graus, c_kpa + dc, gamma_knm3, z_m, beta_graus)
              - fs_talude_infinito(phi_graus, c_kpa - dc, gamma_knm3, z_m, beta_graus)) / (2 * dc)
    dg = 0.2
    dfs_dg = (fs_talude_infinito(phi_graus, c_kpa, gamma_knm3 + dg, z_m, beta_graus)
              - fs_talude_infinito(phi_graus, c_kpa, gamma_knm3 - dg, z_m, beta_graus)) / (2 * dg)
    var = (dfs_dphi * cov_phi * phi_graus) ** 2 + (dfs_dc * cov_c * c_kpa) ** 2 + (dfs_dg * cov_gamma * gamma_knm3) ** 2
    return fs0, var


def erros_validacao(medidos, calculados):
    erros = [abs(c - m) / abs(m) * 100.0 for m, c in zip(medidos, calculados)]
    return np.mean(erros), np.max(erros)


def regressao_reversa_analitica_phi(fs_alvo, c_kpa, gamma_knm3, z_m, beta_graus, u_kpa=0.0):
    beta = math.radians(beta_graus)
    sigma_n = gamma_knm3 * z_m * math.cos(beta) ** 2
    tau = gamma_knm3 * z_m * math.sin(beta) * math.cos(beta)
    tan_phi = (fs_alvo * tau - c_kpa) / (sigma_n - u_kpa)
    return math.degrees(math.atan(tan_phi)), tan_phi


def gerar_dados_sinteticos(config, fn, n=200000, seed=42):
    rng = np.random.default_rng(seed)
    parametros = {}
    for p, c in config.items():
        t = c["tipo"]
        if t == "uniforme":
            parametros[p] = rng.uniform(c["min"], c["max"], n)
        elif t == "loguniforme":
            parametros[p] = np.exp(rng.uniform(np.log(c["min"]), np.log(c["max"]), n))
        elif t == "int":
            parametros[p] = rng.integers(c["min"], c["max"] + 1, n)
        elif t == "normal":
            parametros[p] = rng.normal(c["media"], c["std"], n)
    alvos = np.empty(n)
    for i in range(n):
        alvos[i] = fn(**{k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in parametros.items()})
    return parametros, alvos


def buscar_alvo(alvos, parametros, alvo, top=20):
    erro = np.abs(alvos - alvo) / abs(alvo)
    idx = np.argsort(erro)[:top]
    return idx, erro[idx], alvos[idx]


def relatorio_analise(alvos, parametros, alvo, top=20):
    idx, erros, vals = buscar_alvo(alvos, parametros, alvo, top=top)
    linhas = []
    for pos, i in enumerate(idx):
        cfg = {k: float(v[i]) for k, v in parametros.items()}
        linhas.append((cfg, float(vals[pos]), float(erros[pos])))
    return linhas


def correlacao_pearson(parametros, alvos, top_idx):
    nomes = list(parametros.keys())
    pares = []
    for p in nomes:
        r = np.corrcoef(parametros[p][top_idx], alvos[top_idx])[0, 1]
        pares.append((p, float(r)))
    return pares


def _rd_bi2014(z, mw):
    alpha = -1.012 - 1.126 * np.sin(z / 11.73 + 5.133)
    beta = 0.106 + 0.118 * np.sin(z / 11.28 + 5.142)
    return np.exp(alpha + beta * mw)


def _gamma_robertson(qt, fs):
    rf = np.clip(fs / np.clip(qt, 1e-10, None) * 100.0, 0.1, None)
    g = np.clip((0.27 * np.log10(rf) + 0.36 * np.log10(qt / 101.0) + 1.236) * 9.8,
                1.5 * 9.8, 4.0 * 9.8)
    return g


def _qc1n_iterativo(qc, qt, fs, sv, sve, pa=101.0):
    n = len(qc)
    qc1n = np.full(n, 1e6)
    m = np.ones(n)
    nval = np.ones(n)
    fc = np.ones(n)
    ic = np.ones(n)
    for it in range(200):
        cn = np.minimum((pa / np.maximum(sve, 1e-10)) ** m, 1.7)
        qc1n_novo = cn * qc / pa
        big_q = np.maximum((qt - sv) / pa * (pa / np.maximum(sve, 1e-10)) ** nval, 1.0)
        big_f = np.clip(fs / (qt - sv) * 100.0, 0.1, None)
        ic_novo = np.sqrt((3.47 - np.log10(big_q)) ** 2 + (1.22 + np.log10(big_f)) ** 2)
        fc_novo = np.clip(80.0 * ic_novo - 137.0, 0.0, 100.0)
        dq = (11.9 + qc1n_novo / 14.6) * np.exp(1.63 - 9.7 / (fc_novo + 2.0)
                                                - (15.7 / (fc_novo + 2.0)) ** 2)
        qc1ncs = qc1n_novo + dq
        m_novo = np.clip(1.338 - 0.249 * np.maximum(qc1ncs, 0.0) ** 0.264, 0.2638, 0.7818)
        for i in range(n):
            if ic_novo[i] < 2.6 and nval[i] == 1.0:
                nval[i] = 0.5
            elif ic_novo[i] > 2.6 and nval[i] == 0.5:
                nval[i] = 0.75
        convergiu = np.all(np.abs(qc1n_novo - qc1n) < 1e-5)
        qc1n, m, ic, fc = qc1n_novo, m_novo, ic_novo, fc_novo
        if convergiu:
            break
    qc1ncs = qc1n + (11.9 + qc1n / 14.6) * np.exp(1.63 - 9.7 / (fc + 2.0)
                                                   - (15.7 / (fc + 2.0)) ** 2)
    return qc1n, qc1ncs, ic, fc


def bi2014_cpt_fos(z, qc_kpa, fs_kpa, u2_kpa, pga=0.25, mw=7.5, gwl=0.0,
                   ar=0.8, pa=101.0, c0=2.8):
    qt = qc_kpa + (1.0 - ar) * u2_kpa
    gamma = _gamma_robertson(qt, fs_kpa)
    dz = np.diff(z, prepend=z[0])
    sv = np.cumsum(dz * gamma) + z[0] * 17.0
    u = np.where(z > gwl, (z - gwl) * 9.8, 0.0)
    sve = np.abs(sv - u)
    sve[0] = max(sve[0], 1e-10)
    rd = _rd_bi2014(z, mw)
    qc1n, qc1ncs, ic, fc = _qc1n_iterativo(qc_kpa, qt, fs_kpa, sv, sve, pa)
    msf_m = 1.09 + (qc1ncs / 180.0) ** 3
    msf_max = np.minimum(msf_m, 2.2)
    msf = 1.0 + (msf_max - 1.0) * (8.64 * np.exp(-mw / 4.0) - 1.325)
    qclip = np.minimum(qc1ncs, 211.0)
    c_sigma = 1.0 / (37.3 - 8.27 * qclip ** 0.264)
    k_sigma = np.minimum(1.0 - c_sigma * np.log(sve / pa), 1.1)
    crr7p5 = np.exp(qc1ncs / 113.0 + (qc1ncs / 1000.0) ** 2
                    - (qc1ncs / 140.0) ** 3 + (qc1ncs / 137.0) ** 4 - c0)
    crr7p5 = np.where(z < gwl, 4.0, crr7p5)
    crr7p5 = np.where(ic <= 2.6, crr7p5, 4.0)
    crr = crr7p5 * k_sigma * msf
    csr = 0.65 * (sv / sve) * rd * pga
    fos = np.where(crr / np.maximum(csr, 1e-9) > 2.0, 2.0, crr / np.maximum(csr, 1e-9))
    fos = np.where(ic <= 2.6, fos, 2.25)
    return fos, csr, crr, qc1n, qc1ncs, ic, fc, sv, sve
