import numpy as np
import solos.modelo as m


def sensibilidade_umidade_talude(phi0=32.0, c0=10.0, w_ref=18.0, gamma=19.0, z=4.0,
                                 beta=25.0, s_ae=40.0, e=0.7, gs=2.65, phi_b=20.0):
    linha = []
    for w in np.arange(14.0, 24.5, 0.5):
        phi_w, c_w = m.correcao_umidade(phi0, c0, w, w_ref)
        sr = m.sr_de_umidade(w, e, gs)
        suc = m.sucao_van_genuchten(sr, s_ae) * (1.0 if sr < 1.0 else 0.0)
        fs = m.fs_talude_infinito(phi_w, c_w, gamma, z, beta, u_kpa=0.0,
                                  suc_nao_saturada_kpa=suc, phi_b_graus=phi_b)
        linha.append((float(w), float(phi_w), float(c_w), float(suc), float(fs)))
    return linha


def analise_2pct(phi0=32.0, c0=10.0, w_ref=18.0, gamma=19.0, z=4.0, beta=25.0,
                 s_ae=40.0, e=0.7, gs=2.65, phi_b=20.0):
    w0 = w_ref
    w1 = w_ref + 2.0
    linhas = []
    for w, rotulo in ((w0, "Referencia (w0)"), (w1, "w0 + 2% umidade")):
        phi_w, c_w = m.correcao_umidade(phi0, c0, w, w_ref)
        sr = m.sr_de_umidade(w, e, gs)
        suc = m.sucao_van_genuchten(sr, s_ae) * (1.0 if sr < 1.0 else 0.0)
        fs = m.fs_talude_infinito(phi_w, c_w, gamma, z, beta, suc_nao_saturada_kpa=suc, phi_b_graus=phi_b)
        linhas.append((rotulo, float(w), float(phi_w), float(c_w), float(suc), float(fs)))
    return linhas


def confiabilidade_talude(phi=30.0, c=8.0, gamma=19.0, z=5.0, beta=26.0,
                          cov_phi=0.10, cov_c=0.30, cov_gamma=0.05):
    fs, var = m.fosm_fs_talude(phi, c, gamma, z, beta, cov_phi, cov_c, cov_gamma)
    b, sigma = m.beta_reliability(fs, var)
    return fs, sigma, b, m.p_falha_por_beta(b)


def busca_fs_talude_alvo(fs_alvo=1.5, n=300000):
    config = {
        "phi_graus": {"tipo": "uniforme", "min": 15.0, "max": 45.0},
        "c_kpa": {"tipo": "uniforme", "min": 0.0, "max": 40.0},
        "z_m": {"tipo": "uniforme", "min": 1.0, "max": 10.0},
        "beta_graus": {"tipo": "uniforme", "min": 10.0, "max": 40.0},
    }
    fn = lambda phi_graus, c_kpa, z_m, beta_graus: m.fs_talude_infinito(
        phi_graus, c_kpa, 19.0, z_m, beta_graus)
    params, alvos = m.gerar_dados_sinteticos(config, fn, n=n)
    return m.relatorio_analise(alvos, params, fs_alvo, top=15), params, alvos


def busca_n60_anti_liquefacao(amax_g=0.3, mw=7.5, z=5.0, fc=10.0, n=300000):
    sigma_v = 19.0 * z
    sigma_vl = sigma_v - 9.81 * z * 0.6
    config = {
        "n60": {"tipo": "int", "min": 5, "max": 40},
        "amax_g": {"tipo": "uniforme", "min": 0.1, "max": 0.6},
        "fc_pct": {"tipo": "uniforme", "min": 0.0, "max": 35.0},
    }
    fn = lambda n60, amax_g, fc_pct: m.fs_liquefacao(
        n60, fc_pct, sigma_v, sigma_vl, z, amax_g, mw)[0]
    params, alvos = m.gerar_dados_sinteticos(config, fn, n=n)
    return m.relatorio_analise(alvos, params, 1.5, top=15), params, alvos


def busca_piping_alvo(fs_alvo=1.5, n=300000):
    config = {
        "gs": {"tipo": "uniforme", "min": 2.55, "max": 2.75},
        "e_indice_vazios": {"tipo": "uniforme", "min": 0.4, "max": 1.2},
        "caminho_m": {"tipo": "loguniforme", "min": 1.0, "max": 60.0},
        "delta_h_m": {"tipo": "uniforme", "min": 1.0, "max": 15.0},
    }
    fn = lambda gs, e_indice_vazios, caminho_m, delta_h_m: m.fs_piping_bligh(
        gs, e_indice_vazios, caminho_m, delta_h_m, c_bligh=9.0)[1]
    params, alvos = m.gerar_dados_sinteticos(config, fn, n=n)
    return m.relatorio_analise(alvos, params, fs_alvo, top=15), params, alvos
