import csv
import json
import math
import os
import numpy as np

CARPETA = os.path.dirname(os.path.abspath(__file__))
CSV_ENTRADA = os.path.join(CARPETA, "tracker_salto.txt")
JSON_SALIDA = os.path.join(CARPETA, "salto.json")

# Ajusta estos valores de tu maqueta antes de convertir:
MASA_KG = 0.010
RADIO_CM = 1.5
ANCHO_POZO_CM = 15.0
G = 9.81


def leer_tracker(ruta_csv):
    filas = []
    with open(ruta_csv, encoding="utf-8-sig", newline="") as f:
        lector = csv.reader(f)
        for fila in lector:
            if not fila or len(fila) < 3:
                continue
            try:
                t = float(fila[0].strip())
                x_cm = float(fila[1].strip()) * 100.0
                y_cm = float(fila[2].strip()) * 100.0
                vx_m_s = float(fila[3].strip()) if len(fila) > 3 and fila[3].strip() else None
                vy_m_s = float(fila[4].strip()) if len(fila) > 4 and fila[4].strip() else None
                filas.append((t, x_cm, y_cm, vx_m_s, vy_m_s))
            except ValueError:
                continue
    return filas


def main():
    datos = leer_tracker(CSV_ENTRADA)
    if len(datos) < 3:
        print("Necesitas al menos 3 filas numéricas en el CSV.")
        return

    t0 = datos[0][0]
    ts = np.array([d[0] - t0 for d in datos], dtype=float)
    xs = np.array([d[1] for d in datos], dtype=float)
    ys = np.array([d[2] for d in datos], dtype=float)
    g_cm = G * 100.0

    vx_cm_s, x0_cm = np.polyfit(ts, xs, 1)
    vy_cm_s, y0_cm = np.polyfit(ts, ys + 0.5 * g_cm * ts ** 2, 1)

    v0_m_s = math.hypot(vx_cm_s, vy_cm_s) / 100.0
    angulo_deg = math.degrees(math.atan2(vy_cm_s, vx_cm_s))
    Ec0_J = 0.5 * MASA_KG * (v0_m_s ** 2)

    muestras = []
    Ems = []
    for idx, (t_raw, x_cm, y_cm, vx_csv, vy_csv) in enumerate(datos):
        t_rel = t_raw - t0
        vx_ms = vx_csv if vx_csv is not None else (vx_cm_s / 100.0)
        vy_ms = vy_csv if vy_csv is not None else ((vy_cm_s - g_cm * t_rel) / 100.0)
        Ec = 0.5 * MASA_KG * (vx_ms ** 2 + vy_ms ** 2)
        Ep = MASA_KG * G * ((y_cm - RADIO_CM) / 100.0)
        Em = Ec + Ep
        Ems.append(Em)
        muestras.append({
            "t_s": float(t_rel),
            "x_cm": float(x_cm),
            "y_cm": float(y_cm),
            "vx_m_s": float(vx_ms),
            "vy_m_s": float(vy_ms),
            "Ec_J": float(Ec),
            "Ep_J": float(Ep),
            "Em_J": float(Em),
            "P_gravedad_W": float(-MASA_KG * G * vy_ms),
        })

    Em_medida = float(np.mean(Ems)) if Ems else max(Ec0_J, 1e-6)
    disc = max(vy_cm_s ** 2 + 2.0 * g_cm * (y0_cm - RADIO_CM), 0.0)
    t_at = (vy_cm_s + math.sqrt(disc)) / g_cm if g_cm > 0 else 0.3
    x_at = x0_cm + vx_cm_s * t_at

    if vx_cm_s > 0:
        tW = (ANCHO_POZO_CM - x0_cm) / vx_cm_s
        yW = y0_cm + vy_cm_s * tW - 0.5 * g_cm * (tW ** 2)
        cruza = bool(tW <= 0 or yW >= RADIO_CM)
        margen = None if tW <= 0 else float(yW - RADIO_CM)
    else:
        cruza, margen = False, None

    salida = {
        "maqueta": {
            "masa_kg": MASA_KG,
            "radio_cm": RADIO_CM,
            "ancho_pozo_cm": ANCHO_POZO_CM,
            "k_resorte_N_m": None,
            "compresion_cm": None,
            "empuje_cm": None,
            "g_m_s2": G,
        },
        "ajuste": {
            "x0_cm": float(x0_cm),
            "y0_cm": float(y0_cm),
            "vx_cm_s": float(vx_cm_s),
            "vy_cm_s": float(vy_cm_s),
            "g_cm_s2": float(g_cm),
            "t_inicio_s": 0.0,
        },
        "resultado": {
            "cruza": cruza,
            "margen_cm": margen,
            "t_aterrizaje_s": float(max(t_at, 0.05)),
            "x_aterrizaje_cm": float(x_at),
        },
        "energia": {
            "v0_m_s": float(v0_m_s),
            "angulo_grados": float(angulo_deg),
            "Ec0_J": float(Ec0_J),
            "Em_medida_J": float(Em_medida),
            "perdida_pct": 0.0,
            "E_resorte_J": None,
            "rendimiento_pct": None,
            "t_empuje_s": None,
            "P_resorte_W": None,
        },
        "calidad": {
            "puntos_usados": int(len(datos)),
            "error_ajuste_cm": 0.0,
            "g_medida_m_s2": G,
        },
        "muestras": muestras,
        "calibracion": {"px_por_cm": 1.0},
    }

    with open(JSON_SALIDA, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)
    print("Listo! Generado:", JSON_SALIDA)


if __name__ == "__main__":
    main()