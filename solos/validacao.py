import math
import solos.modelo as m


def validacao_fatores_vesic():
    pontos = [(30.0, 18.40, 30.14, 22.40),
              (35.0, 33.30, 46.12, 48.03),
              (40.0, 64.20, 75.31, 109.41)]
    tabela = []
    for phi, nq_pub, nc_pub, ng_pub in pontos:
        nq = m.nq_vesic(phi)
        nc = m.nc_vesic(phi)
        ng = m.ngama_vesic(phi)
        tabela.append((phi, nq_pub, nq, abs(nq - nq_pub) / nq_pub * 100,
                       nc_pub, nc, abs(nc - nc_pub) / nc_pub * 100,
                       ng_pub, ng, abs(ng - ng_pub) / ng_pub * 100))
    return tabela


def validacao_curva_crr_boulanger_idriss():
    pontos = [(10.0, 0.12), (15.0, 0.16), (20.0, 0.21), (25.0, 0.30), (30.0, 0.48)]
    tabela = []
    for n160cs, crr_publicado in pontos:
        crr_calc = m.crr_boulanger_idriss(n160cs)
        tabela.append((n160cs, crr_publicado, crr_calc, abs(crr_calc - crr_publicado) / crr_publicado * 100))
    return tabela


def validacao_piping_ic():
    casos = [("Areia fofa (e=0.85)", 2.65, 0.85, 0.892),
             ("Areia densa (e=0.55)", 2.65, 0.55, 1.065),
             ("Silte (Gs=2.70, e=1.10)", 2.70, 1.10, 0.810)]
    tabela = []
    for nome, gs, e, ic_publicado in casos:
        ic = m.gradiente_critico_piping(gs, e)
        tabela.append((nome, ic_publicado, ic, abs(ic - ic_publicado) / ic_publicado * 100))
    return tabela


def validacao_talude_angulo_reposo():
    tabela = []
    for phi in (25.0, 30.0, 35.0, 40.0):
        fs = m.fs_talude_infinito(phi, 0.0, 18.0, 5.0, beta_graus=phi)
        tabela.append((phi, 1.0, fs, abs(fs - 1.0) / 1.0 * 100))
    return tabela


def validacao_utv_taylor():
    pontos = [(0.008, 0.10), (0.031, 0.20), (0.071, 0.30), (0.126, 0.40),
              (0.197, 0.50), (0.287, 0.60), (0.403, 0.70), (0.567, 0.80),
              (0.848, 0.90)]
    tabela = []
    for tv, u_publicado in pontos:
        u_calc = m.u_adensamento_sivaram_swamee(tv)
        tabela.append((tv, u_publicado, u_calc, abs(u_calc - u_publicado) / u_publicado * 100))
    return tabela


def validacao_phi_spt_wolff():
    pontos = [(10.0, 30.0), (30.0, 35.6), (50.0, 41.5)]
    tabela = []
    for n60, phi_publicado in pontos:
        phi = m.phi_por_spt_wolff(n60)
        tabela.append((n60, phi_publicado, phi, abs(phi - phi_publicado) / phi_publicado * 100))
    return tabela


def validacao_caso_niiigata():
    sigma_v = 60.0
    sigma_vl = 36.0
    fs, n160cs, crr, csr = m.fs_liquefacao(n60=11.0, fc_pct=3.0, sigma_v_kpa=sigma_v,
                                           sigma_v_linha_kpa=sigma_vl, z_m=6.0,
                                           amax_g=0.16, mw=7.5)
    return fs, n160cs, crr, csr


def validacao_recalque_edometro():
    ll = 41.0
    cc = m.cc_terzaghi_peck(ll)
    cc_publicado = 0.28
    e0, h, s0, ds = 0.9, 5.0, 120.0, 100.0
    s = m.recalque_adensamento(cc, e0, h, s0, ds)
    s_exato = (cc / (1 + e0)) * h * math.log10((s0 + ds) / s0)
    return (cc, cc_publicado, abs(cc - cc_publicado) / cc_publicado * 100,
            s, s_exato, abs(s - s_exato) / s_exato * 100)
