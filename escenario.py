# -*- coding: utf-8 -*-
"""
escenario.py  -  Escenario 2D: el personaje repite el salto medido en la maqueta

Uso:
    py escenario.py              -> lee salto.json (el que dejo captura.py)
    py escenario.py otro.json

Teclas: ESPACIO = repetir   S = camara lenta   P = guardar imagen   ESC = salir

Los comentarios con la etiqueta [MECANICA] indican donde se aplica cada
concepto del curso (energia mecanica, conservacion de la energia y potencia).
"""
import os
import sys
import json
import time
import winsound

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

CARPETA = os.path.dirname(os.path.abspath(__file__))
CARPETA_ASSETS = os.path.join(CARPETA, "assets")
ARCHIVO_BLOQUE = os.path.join(CARPETA_ASSETS, "bloque.png")
ARCHIVO_MARIO_BASE = os.path.join(CARPETA_ASSETS, "mario_base.png")
ARCHIVO_MARIO_SALTO = os.path.join(CARPETA_ASSETS, "mario_salto.png")
ARCHIVO_MARIO_DEAD = os.path.join(CARPETA_ASSETS, "mario_dead.png")
ARCHIVO_SONIDO_PERDER = os.path.join(CARPETA_ASSETS, "sonido_perder.wav")

W_PX, H_PX = 1100, 700
SUELO_Y = 480                 # fila de pixeles del piso
ESPERA = 1.2                  # segundos que el personaje espera antes de saltar
NOMBRE = "Escenario 2D - salto"


def cargar_sprite_rgba(ruta):
    if not os.path.exists(ruta):
        return None
    return Image.open(ruta).convert("RGBA")


def pegar_rgba_en_bgr(img_bgr, sprite_rgba, cx, pies, alto_px):
    if sprite_rgba is None or alto_px <= 1:
        return False
    w0, h0 = sprite_rgba.size
    escala = alto_px / max(h0, 1)
    w_nuevo = max(1, int(round(w0 * escala)))
    h_nuevo = max(1, int(round(h0 * escala)))
    redim = sprite_rgba.resize((w_nuevo, h_nuevo), Image.Resampling.NEAREST)

    x0 = int(round(cx - w_nuevo / 2))
    y0 = int(round(pies - h_nuevo))

    pil_fondo = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    pil_fondo.alpha_composite(redim, (x0, y0))
    img_bgr[:] = cv2.cvtColor(np.array(pil_fondo.convert("RGB")), cv2.COLOR_RGB2BGR)
    return True


def reproducir_sonido_perder():
    if os.path.exists(ARCHIVO_SONIDO_PERDER):
        try:
            winsound.PlaySound(
                ARCHIVO_SONIDO_PERDER,
                winsound.SND_FILENAME | winsound.SND_ASYNC,
            )
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Datos del salto medido
# ----------------------------------------------------------------------------
class Salto:
    def __init__(self, d):
        a, m, r, e = d["ajuste"], d["maqueta"], d["resultado"], d["energia"]
        self.d = d
        self.x0, self.y0 = a["x0_cm"], a["y0_cm"]
        self.vx, self.vy = a["vx_cm_s"], a["vy_cm_s"]
        self.g = a["g_cm_s2"]
        self.t_ini = a["t_inicio_s"]
        self.masa, self.r, self.W = m["masa_kg"], m["radio_cm"], m["ancho_pozo_cm"]
        self.G = m["g_m_s2"]
        self.cruza = r["cruza"]
        self.t_fin = r["t_aterrizaje_s"]
        self.alto = min(10.0, max(5.0, 0.4 * self.W))     # tamano del personaje (cm)
        self.medio_ancho = 0.2 * self.alto
        self.puntos = [(p["x_cm"], p["y_cm"]) for p in d["muestras"]]
        self.Em0 = max(e["Em_medida_J"], 1e-9)

    def pos(self, t):
        """[MECANICA] Tiro parabolico: x = x0 + vx t ;  y = y0 + vy t - 1/2 g t^2"""
        x = self.x0 + self.vx * t
        y = self.y0 + self.vy * t - 0.5 * self.g * t * t
        if not self.cruza and y < self.r:                 # choca con la pared del pozo y cae
            x = min(x, self.W - self.medio_ancho)
        return x, y

    def energias(self, t):
        """[MECANICA] Ec = 1/2 m v^2 ; Ep = m g h ; Em = Ec + Ep ; P = -m g vy"""
        vx = self.vx / 100.0
        vy = (self.vy - self.g * t) / 100.0
        y = self.y0 + self.vy * t - 0.5 * self.g * t * t
        Ec = 0.5 * self.masa * (vx * vx + vy * vy)
        Ep = self.masa * self.G * (y - self.r) / 100.0
        return Ec, Ep, Ec + Ep, -self.masa * self.G * vy


# ----------------------------------------------------------------------------
# Dibujo
# ----------------------------------------------------------------------------
_fuentes = {}


def fuente(tam):
    if tam not in _fuentes:
        import matplotlib
        ruta = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
        _fuentes[tam] = ImageFont.truetype(ruta, tam)
    return _fuentes[tam]


def aplicar_textos(img, textos):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dib = ImageDraw.Draw(pil)
    for x, y, s, tam, col, centrado in textos:
        f = fuente(tam)
        if centrado:
            x = x - dib.textlength(s, font=f) / 2
        dib.text((x, y), s, font=f, fill=col)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def P(x, y):
    return int(round(x)), int(round(y))


class Escena:
    """Convierte centimetros del experimento a pixeles y dibuja lo que no se mueve."""

    def __init__(self, S):
        self.S = S
        x_ini, _ = S.pos(S.t_ini)
        apex = max(S.y0 + (S.vy ** 2) / (2 * S.g) if S.vy > 0 else S.y0, 10.0)
        x_min = min(-25.0, x_ini - 10.0)
        x_max = max(S.W + 25.0, S.d["resultado"]["x_aterrizaje_cm"] + 10.0 if S.cruza else 0.0)
        esc_h = (W_PX - 60.0) / (x_max - x_min)
        esc_v = (SUELO_Y - 250.0) / apex
        self.esc = min(esc_h, esc_v)
        self.ox = (W_PX - self.esc * (x_max - x_min)) / 2 - x_min * self.esc

        self.sprite_base = cargar_sprite_rgba(ARCHIVO_MARIO_BASE)
        self.sprite_salto = cargar_sprite_rgba(ARCHIVO_MARIO_SALTO)
        self.sprite_dead = cargar_sprite_rgba(ARCHIVO_MARIO_DEAD)

        # Ajuste VISUAL: colocar el borde derecho visible de Mario justo
        # en el borde izquierdo del pozo (x = 0), sin alterar la fisica.
        if self.sprite_base is not None:
            w0, h0 = self.sprite_base.size
            bbox = self.sprite_base.getchannel("A").getbbox()
            if bbox:
                _, _, visible_right, _ = bbox
                borde_derecho_cm = (visible_right - w0 / 2) * (S.alto / h0)
                x_centro_objetivo = -borde_derecho_cm
            else:
                x_centro_objetivo = -0.25 * S.alto
        else:
            x_centro_objetivo = -0.25 * S.alto

        self.desfase_visual_x = x_centro_objetivo - x_ini

        self.bloque_img = cv2.imread(ARCHIVO_BLOQUE) if os.path.exists(ARCHIVO_BLOQUE) else None
        self.fondo = self._fondo()

    def px(self, x):
        return self.ox + x * self.esc

    def py(self, y):
        return SUELO_Y - y * self.esc

    def _rellenar_bloque(self, img, x_izq, x_der, y_top, y_bot):
        if x_der <= x_izq or y_bot <= y_top:
            return
        if self.bloque_img is None:
            cv2.rectangle(img, (x_izq, y_top), (x_der, y_bot), (40, 85, 140), -1)
            return
        tam = max(16, int(round(self.S.alto * self.esc * 0.75)))
        tile = cv2.resize(self.bloque_img, (tam, tam), interpolation=cv2.INTER_NEAREST)
        for yy in range(y_top, y_bot, tam):
            for xx in range(x_izq, x_der, tam):
                h_clip = min(tam, y_bot - yy)
                w_clip = min(tam, x_der - xx)
                img[yy:yy + h_clip, xx:xx + w_clip] = tile[0:h_clip, 0:w_clip]

    def _fondo(self):
        S = self.S
        img = np.zeros((H_PX, W_PX, 3), np.uint8)
        for i in range(H_PX):                                  # cielo
            k = i / H_PX
            img[i, :] = (int(255 - 30 * k), int(235 - 20 * k), int(205 - 25 * k))
        x0p, x1p = int(self.px(0)), int(self.px(S.W))
        cv2.rectangle(img, (x0p, SUELO_Y), (x1p, H_PX), (55, 45, 45), -1)  # pozo
        self._rellenar_bloque(img, 0, x0p, SUELO_Y, H_PX)
        self._rellenar_bloque(img, x1p, W_PX, SUELO_Y, H_PX)

        # regla del pozo (referencia usada para medir)
        yr = SUELO_Y + 60
        cv2.line(img, (x0p, yr), (x1p, yr), (255, 255, 255), 2, cv2.LINE_AA)
        for xx in (x0p, x1p):
            cv2.line(img, (xx, yr - 8), (xx, yr + 8), (255, 255, 255), 2, cv2.LINE_AA)

        # Se omiten los puntos de la trayectoria y las muestras del video.

        # paneles
        ov = img.copy()
        cv2.rectangle(ov, (15, 12), (600, 160), (30, 30, 30), -1)
        cv2.rectangle(ov, (W_PX - 360, 12), (W_PX - 15, 160), (30, 30, 30), -1)
        img = cv2.addWeighted(ov, 0.72, img, 0.28, 0)

        e = S.d["energia"]
        lineas = [(32, 18, "Datos medidos con el video del salto", 18)]
        lineas.append((32, 48, "Velocidad inicial  v₀ = %.2f m/s      Ángulo = %.0f°"
                       % (e["v0_m_s"], e["angulo_grados"]), 15))
        lineas.append((32, 72, "Energía mecánica medida  Em = %.4f J" % e["Em_medida_J"], 15))
        if e["E_resorte_J"]:
            lineas.append((32, 96, "Energía del resorte  ½·k·x² = %.4f J   (rendimiento %.0f %%)"
                           % (e["E_resorte_J"], e["rendimiento_pct"]), 15))
        if e["P_resorte_W"]:
            lineas.append((32, 120, "Potencia media del resorte  P = E / t ≈ %.2f W" % e["P_resorte_W"], 15))
        textos = [(x, y, s, t, (255, 255, 255), False) for x, y, s, t in lineas]
        textos.append((x0p + (x1p - x0p) / 2, yr + 12, "pozo = %.1f cm (regla de referencia)" % S.W,
                       15, (255, 255, 255), True))
        textos.append((W_PX / 2, H_PX - 26, "ESPACIO: repetir     S: cámara lenta     P: guardar imagen     ESC: salir",
                       14, (255, 255, 255), True))
        return aplicar_textos(img, textos)

    def personaje(self, img, cx, pies, estado):
        alto = self.S.alto * self.esc
        elegido = {
            "muerto": self.sprite_dead,
            "salto": self.sprite_salto,
            "base": self.sprite_base,
        }.get(estado, self.sprite_base)

        if pegar_rgba_en_bgr(img, elegido, cx, pies, alto):
            return

        # Respaldo con muñeco de palo si falta algún sprite
        col = (35, 35, 35)
        gr = max(2, int(alto * 0.055))
        cadera, hombro, cab = pies - alto * 0.42, pies - alto * 0.75, pies - alto * 0.88
        cv2.circle(img, P(cx, cab), int(alto * 0.12), col, gr, cv2.LINE_AA)
        cv2.line(img, P(cx, hombro), P(cx, cadera), col, gr, cv2.LINE_AA)
        if estado == "salto":
            piernas = [(cx - alto * 0.24, pies - alto * 0.02), (cx + alto * 0.26, pies - alto * 0.10)]
            brazos = [(cx - alto * 0.24, hombro - alto * 0.12), (cx + alto * 0.24, hombro - alto * 0.12)]
        else:
            piernas = [(cx - alto * 0.09, pies), (cx + alto * 0.09, pies)]
            brazos = [(cx - alto * 0.17, cadera - alto * 0.02), (cx + alto * 0.17, cadera - alto * 0.02)]
        for p in piernas:
            cv2.line(img, P(cx, cadera), P(*p), col, gr, cv2.LINE_AA)
        for p in brazos:
            cv2.line(img, P(cx, hombro), P(*p), col, gr, cv2.LINE_AA)

    def dibujar(self, t, fin, lento, cayendo=False):
        S = self.S
        img = self.fondo.copy()
        x, y = S.pos(t)
        if cayendo:
            estado = "muerto"
        elif (t > S.t_ini + 1e-6) and not (fin and S.cruza):
            estado = "salto"
        else:
            estado = "base"
        # Solo desplazamos el dibujo de Mario; x, y y las ecuaciones fisicas
        # permanecen intactos.
        x_visual = x + self.desfase_visual_x
        self.personaje(img, self.px(x_visual), self.py(y - S.r), estado)

        # [MECANICA] barras de energia en este instante: Em = Ec + Ep
        Ec, Ep, Em, Pg = S.energias(t)
        bx, bw = W_PX - 345, 215
        textos = [(bx, 18, "Energía en este instante", 16, (255, 255, 255), False)]
        for i, (nom, val, col) in enumerate((("Ec", Ec, (60, 60, 230)), ("Ep", Ep, (230, 120, 40)),
                                             ("Em", Em, (80, 200, 80)))):
            yy = 50 + i * 28
            cv2.rectangle(img, (bx + 30, yy), (bx + 30 + bw, yy + 18), (90, 90, 90), 1)
            L = int(np.clip(val / (S.Em0 * 1.1), 0, 1) * bw)
            cv2.rectangle(img, (bx + 30, yy), (bx + 30 + L, yy + 18), col, -1)
            textos.append((bx, yy, nom, 15, (255, 255, 255), False))
            textos.append((bx + 30 + bw + 8, yy, "%.4f J" % val, 13, (255, 255, 255), False))
        textos.append((bx, 138, "P de la gravedad = %+.3f W" % Pg, 14, (255, 255, 255), False))
        if lento:
            textos.append((W_PX / 2, H_PX - 52, "cámara lenta", 16, (255, 255, 120), True))
        if fin:
            ok = S.cruza
            msg = "¡LLEGÓ A LA PLATAFORMA!" if ok else "¡CAYÓ AL POZO!"
            cv2.rectangle(img, (W_PX // 2 - 260, 172), (W_PX // 2 + 260, 238),
                          (60, 150, 60) if ok else (50, 50, 190), -1)
            textos.append((W_PX / 2, 182, msg, 34, (255, 255, 255), True))
        return aplicar_textos(img, textos)


# ----------------------------------------------------------------------------
# Animacion
# ----------------------------------------------------------------------------
class Reloj:
    """Avanza el tiempo del salto: primero espera y luego repite el movimiento medido."""

    def __init__(self, S, esc):
        self.S, self.esc = S, esc
        self.reiniciar()

    def reiniciar(self):
        self.espera, self.t, self.fin = 0.0, self.S.t_ini, False
        self.sonido_disparado = False

    def esta_cayendo(self):
        if self.S.cruza or self.t < 0.0:
            return False
        x, y = self.S.pos(self.t)
        velocidad_vertical = self.S.vy - self.S.g * self.t
        dentro_del_pozo = 0.0 < x < self.S.W
        debajo_del_piso = y < (self.S.r - 1.0)
        descendiendo = velocidad_vertical < 0.0
        return dentro_del_pozo and debajo_del_piso and descendiendo

    def avanzar(self, dt, lento):
        if self.fin:
            return
        if self.espera < ESPERA:
            self.espera += dt
            return
        self.t += dt * (0.25 if lento else 1.0)
        if self.esta_cayendo() and not self.sonido_disparado:
            self.sonido_disparado = True
            reproducir_sonido_perder()
        if self.S.cruza and self.t >= self.S.t_fin:
            self.t, self.fin = self.S.t_fin, True
        elif not self.S.cruza:
            _, y = self.S.pos(self.t)
            if self.esc.py(y - self.S.r) > H_PX + 40:
                self.fin = True


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CARPETA, "salto.json")
    if not os.path.exists(ruta):
        print("No encuentro", ruta, "- primero ejecuta captura.py")
        return
    with open(ruta, encoding="utf-8") as f:
        S = Salto(json.load(f))
    esc = Escena(S)
    reloj = Reloj(S, esc)
    lento = False
    cv2.namedWindow(NOMBRE)
    previo = time.perf_counter()
    while True:
        ahora = time.perf_counter()
        dt, previo = min(ahora - previo, 0.05), ahora
        reloj.avanzar(dt, lento)
        img = esc.dibujar(reloj.t, reloj.fin, lento, cayendo=reloj.esta_cayendo())
        cv2.imshow(NOMBRE, img)
        k = cv2.waitKey(15) & 0xFF
        if k == 27 or cv2.getWindowProperty(NOMBRE, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == 32:
            reloj.reiniciar()
        elif k in (ord("s"), ord("S")):
            lento = not lento
        elif k in (ord("p"), ord("P")):
            cv2.imwrite(os.path.join(CARPETA, "captura_escenario.png"), img)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
