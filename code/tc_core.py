import numpy as np

HBAR = 1.054571817e-34
KB   = 1.380649e-23
AMU  = 1.66053906660e-27
ANG  = 1e-10

# Число граней многогранника Вороного (ячейки Вигнера — Зейтца)
VORONOI_F_DICT = {
    "ГЦК (111)":       12.0,
    "A15 (эфф. ГЦК)":  12.0,
    "ОЦК (110)":       14.0,
    "ОЦТ (001)":       14.0,
    "Гекс. (0001)":     8.0,
    "Тетр/Орт (001)":   6.0,
}

def get_reduced_mass(role, M_ion, n_i, M_frame):
    """Приведённая масса осциллятора (в а.е.м.)."""
    if role == "frame" or M_frame <= 0.0:
        return M_ion
    M_basis = n_i * M_ion
    return (M_basis * M_frame) / (M_basis + M_frame)

def get_lattice_geometry(lat_type, alat, blat, dlay):
    """Вычисляет матрицу Грама примитивной ячейки и геометрические параметры."""
    if lat_type in ("FCC", "A15"):
        a1 = np.array([0.5 * alat, 0.5 * alat, 0.0])
        a2 = np.array([0.5 * alat, 0.0, 0.5 * alat])
        a3 = np.array([0.0, 0.5 * alat, 0.5 * alat])
        Z = 12.0
        cell_name = "A15 (эфф. ГЦК)" if lat_type == "A15" else "ГЦК (111)"
    elif lat_type == "BCC":
        a1 = np.array([-0.5 * alat,  0.5 * alat,  0.5 * alat])
        a2 = np.array([ 0.5 * alat, -0.5 * alat,  0.5 * alat])
        a3 = np.array([ 0.5 * alat,  0.5 * alat, -0.5 * alat])
        Z, cell_name = 8.0, "ОЦК (110)"
    elif lat_type == "BCT":
        a1 = np.array([-0.5 * alat,  0.5 * blat,  0.5 * dlay])
        a2 = np.array([ 0.5 * alat, -0.5 * blat,  0.5 * dlay])
        a3 = np.array([ 0.5 * alat,  0.5 * blat, -0.5 * dlay])
        Z, cell_name = 4.0, "ОЦТ (001)"
    elif lat_type == "HEX":
        a1 = np.array([alat, 0.0, 0.0])
        a2 = np.array([0.5 * alat, 0.5 * np.sqrt(3.0) * alat, 0.0])
        a3 = np.array([0.0, 0.0, dlay])
        Z, cell_name = 8.0, "Гекс. (0001)"
    else:
        a1 = np.array([alat, 0.0, 0.0])
        a2 = np.array([0.0, blat, 0.0])
        a3 = np.array([0.0, 0.0, dlay])
        Z, cell_name = 4.0, "Тетр/Орт (001)"

    A = np.vstack([a1, a2, a3])
    G = A @ A.T
    det_G = np.linalg.det(G)
    G_inv = np.linalg.inv(G)
    phi_G = np.trace(G_inv) * (det_G ** (1.0 / 3.0))
    H_geom = (Z / 6.0) * phi_G

    if lat_type == "BCT":
        G_2d = np.array([[alat ** 2, 0.0], [0.0, blat ** 2]])
    else:
        G_2d = G[:2, :2]

    det_G2d = np.linalg.det(G_2d)
    a0 = det_G2d / (G_2d[0, 0] * G_2d[1, 1])
    S_2d = np.sqrt(det_G2d)
    L_2d = np.sqrt(S_2d)
    V_cell = np.sqrt(det_G)
    h_perp = V_cell / S_2d

    kappa_geom = min(1.0, np.sqrt(L_2d / h_perp))
    N_F = VORONOI_F_DICT[cell_name]
    f_topo = 1.0 - (2.0 / N_F)

    return {
        "cell_name": cell_name,
        "z_coord": int(Z),
        "N_F": int(N_F),
        "phi_G": phi_G,
        "H_geom": H_geom,
        "k_geom": H_geom,
        "a0": a0,
        "a_val": a0,
        "L_2d": L_2d,
        "h_perp": h_perp,
        "kappa_geom": kappa_geom,
        "gamma_perp": kappa_geom,
        "f_topo": f_topo,
    }

def calc_tc_mcm(ThD, lam, mu_sf=0.0, mu_star=0.13):
    """Оценка критической температуры по классической формуле Макмиллана (К)."""
    mu_tot = mu_star + mu_sf
    denom = lam - mu_tot * (1.0 + 0.62 * lam)
    if denom <= 0.0:
        return 0.0
    return (ThD / 1.45) * np.exp(-1.04 * (1.0 + lam) / denom)


def calc_tc_pure(lat_type, mu_eff, ThD, alat, blat, dlay, lam, mu_sf=0.0, mu_star=0.13):
    """Беспараметрический расчёт критической температуры Tc (К)."""
    geom = get_lattice_geometry(lat_type, alat, blat, dlay)
    lam_eff = max(0.0, lam - mu_star - mu_sf)

    if lam_eff <= 0.0:
        return {
            **geom,
            "lam_eff": 0.0,
            "delta": 0.0,
            "x_min_sq": 0.0,
            "eta_q": 0.0,
            "Tc": 0.0, "Tc_mcm": 0.0,
        }

    a0 = geom["a0"]
    H_geom = geom["H_geom"]
    delta = (a0 * lam_eff) / H_geom
    x_min_sq = delta / (2.0 * a0 * (a0 + delta))

    m_kg = mu_eff * AMU
    L_m = geom["L_2d"] * ANG
    eps_q = (HBAR ** 2) / (2.0 * m_kg * KB * ThD * (L_m ** 2))
    eta_q = max(0.0, 1.0 - eps_q)

    J_eff_K = (
        lam_eff
        * ThD
        * x_min_sq
        * eta_q
        * geom["kappa_geom"]
        * geom["f_topo"]
    )
    Tc = 0.5 * J_eff_K
    Tc_mcm = calc_tc_mcm(ThD, lam, mu_sf=mu_sf, mu_star=mu_star)

    return {
        **geom,
        "lam_eff": lam_eff,
        "delta": delta,
        "x_min_sq": x_min_sq,
        "eta_q": eta_q,
        "Tc": Tc, "Tc_mcm": Tc_mcm,
    }
