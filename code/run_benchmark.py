import numpy as np
from tc_core import get_reduced_mass, calc_tc_pure
from materials_db import materials_all

def run_benchmark():
    header = (
        f"{'Материал':<25} | {'Ячейка':<14} | {'Tc спр':<7} | {'Tc мод':<7} | {'Tc McM':<7} | "
        f"{'Отнош':<6} | {'H_geom':<6} | {'x_min2':<6} | {'kappa':<6} | {'f_topo':<6}"
    )
    print(header)
    print("-" * len(header))

    ratios = []
    mcm_ratios = []
    for row in materials_all:
        name, lat, role, M_ion, n_i, M_fr, Tc_ref, ThD, alat, blat, dlay, lam, mu_sf = row
        mu_eff = get_reduced_mass(role, M_ion, n_i, M_fr)
        res = calc_tc_pure(lat, mu_eff, ThD, alat, blat, dlay, lam, mu_sf)
        tc = res['Tc']
        tc_mcm = res['Tc_mcm']

        if Tc_ref > 0.0:
            rat = tc / Tc_ref
            rat_str = f"{rat:<6.2f}"
            ratios.append((name, Tc_ref, tc, rat))
            mcm_ratios.append((name, Tc_ref, tc_mcm, tc_mcm / Tc_ref))
        else:
            rat_str = "NORM  "

        print(
            f"{name:<25} | {res['cell_name']:<14} | {Tc_ref:<7.2f} | {tc:<7.2f} | {tc_mcm:<7.2f} | "
            f"{rat_str} | {res['H_geom']:<6.2f} | {res['x_min_sq']:<6.4f} | "
            f"{res['kappa_geom']:<6.3f} | {res['f_topo']:<6.3f}"
        )

    rats_arr = np.array([x[3] for x in ratios])
    in_20 = np.sum((rats_arr >= 0.8) & (rats_arr <= 1.2))
    in_30 = np.sum((rats_arr >= 0.7) & (rats_arr <= 1.3))
    print("-" * len(header))
    print(f"Всего сверхпроводников: {len(ratios)}")
    print(f"Медиана отношения Tc_mod / Tc_ref: {np.median(rats_arr):.3f}")
    print(f"В пределах ±20%: {in_20}/{len(ratios)} ({100*in_20/len(ratios):.1f}%)")
    print(f"В пределах ±30%: {in_30}/{len(ratios)} ({100*in_30/len(ratios):.1f}%)")

    strong_rats = np.array([x[3] for x in ratios if x[1] >= 1.0])
    strong_mcm = np.array([x[3] for x in mcm_ratios if x[1] >= 1.0])
    weak_rats = np.array([x[3] for x in ratios if x[1] < 1.0])
    print(f"\nПри Tc >= 1 К ({len(strong_rats)} шт.):")
    print(f"  Настоящая модель: медиана = {np.median(strong_rats):.3f}, в ±20%: {np.sum((strong_rats>=0.8)&(strong_rats<=1.2))}/{len(strong_rats)}, ср. ошибка = {100*np.mean(np.abs(strong_rats-1.0)):.1f}%")
    print(f"  Формула Макмиллана: медиана = {np.median(strong_mcm):.3f}, в ±20%: {np.sum((strong_mcm>=0.8)&(strong_mcm<=1.2))}/{len(strong_mcm)}, ср. ошибка = {100*np.mean(np.abs(strong_mcm-1.0)):.1f}%")
    print(f"При Tc < 1 К  ({len(weak_rats)} шт.): медиана = {np.median(weak_rats):.3f} (режим ультраслабой связи)")

if __name__ == "__main__":
    run_benchmark()
    input("\nНажмите Enter, чтобы закрыть окно...")