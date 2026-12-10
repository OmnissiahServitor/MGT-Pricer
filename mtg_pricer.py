#!/usr/bin/env python3
"""
mtg_pricer.py (v3) - Detector de cartas Magic (YOLO) + OCR + precios de MTGJSON (TCGplayer).

Modelo de 4 clases: Carta_MTG, Titulo_Carta, Codigo_Edicion, Simbolo_Rareza.

Flujo por carta:
  1. YOLO encuentra carta, titulo, codigo de edicion y simbolo de rareza.
  2. EasyOCR lee el titulo con varios pre-procesados; el texto se CORRIGE buscando el
     nombre mas parecido en la base local de MTGJSON (fuzzy matching).
  3. La rareza se estima por el color del simbolo (negro/plata/oro/naranja).
  4. Se filtran las impresiones de esa carta por codigo de edicion y rareza, y se
     muestra el precio retail de TCGplayer que reporta MTGJSON.

Modos:
  preparar  Descarga datos de MTGJSON y crea la base local (una vez, o para refrescar precios)
  entrenar  Entrena YOLO con parada automatica (patience)
  evaluar   mAP, precision y recall sobre val o test
  comparar  Tabla resumen de los experimentos en runs/detect
  imagen    Detecta cartas en una foto y consulta precios
  camara    Deteccion en vivo; P = consultar precios, Q = salir
"""
import argparse
import bz2
import csv
import json
import re
import shutil
import sqlite3
import statistics
import sys
import time
import unicodedata
import zlib
from collections import deque
from pathlib import Path

import requests

DB_LOCAL = "mtg_local.sqlite"
CARPETA_DATOS = "datos_mtgjson"
MTGJSON_BASE = "https://mtgjson.com/api/v5/"
SCRYFALL_URL = "https://api.scryfall.com/cards/named"
HEADERS_SCRY = {"User-Agent": "MTGPricerEscolar/1.0", "Accept": "application/json"}
HEADERS_MTGJSON = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MTGPricerEscolar/3.0"}

RAREZAS = {"common": "comun", "uncommon": "poco comun", "rare": "rara", "mythic": "mitica",
           "rare_mythic": "rara/mitica"}
RAREZA_CAL_RUTA = "rareza_color.json"
FEATS_RAREZA = ("sat", "hue", "v_osc", "rg")

# --- Umbrales de la rareza por color (OpenCV: H 0-180, S y V 0-255). Calibralos con --debug.
UMBRAL_SAT = 110      # simbolo coloreado (oro o naranja) si la saturacion supera esto
HUE_MITICA_MAX = 15   # tono < 15 (naranja/rojo) = mitica; entre 15 y 35 (dorado) = rara
UMBRAL_NEGRO = 75     # brillo de los pixeles mas oscuros: < 75 = negro = comun

ALLOW_TITULO = ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                " ',-\u00e1\u00e9\u00ed\u00f3\u00fa\u00fc\u00f1\u00c1\u00c9\u00cd\u00d3\u00da\u00dc\u00d1")
ALLOW_CODIGO = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Experimentos para comparar tecnicas contra el sobreentrenamiento.
# (Dropout no existe en deteccion de Ultralytics; se usan estas tecnicas.)
PRESETS = {
    "base": dict(hsv_h=0, hsv_s=0, hsv_v=0, fliplr=0, mosaic=0, scale=0,
                 translate=0, weight_decay=0.0, freeze=None),
    "aug": dict(hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=10, translate=0.1,
                scale=0.5, fliplr=0.0, mosaic=1.0, weight_decay=0.0005, freeze=None),
    "aug_freeze": dict(hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=10, translate=0.1,
                       scale=0.5, fliplr=0.0, mosaic=1.0, weight_decay=0.0005, freeze=10),
    # Aumentos suaves: solo color/brillo y pequeños desplazamientos. Sin mosaico ni escala fuerte,
    # que pueden dañar objetos pequenos (titulo, simbolo). Experimento para probar.
    "aug_suave": dict(hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=0, translate=0.05,
                      scale=0.2, fliplr=0.0, mosaic=0.0, weight_decay=0.0005, freeze=None),
    "aug_wd": dict(hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=10, translate=0.1,
                   scale=0.5, fliplr=0.0, mosaic=1.0, weight_decay=0.005, freeze=None),
}


# ----------------------------------------------------------------- utilidades
def sin_acentos(texto):
    return "".join(c for c in unicodedata.normalize("NFD", texto)
                   if unicodedata.category(c) != "Mn")


def norm(texto):
    """Normaliza para comparar nombres: sin acentos, minusculas, solo a-z y 0-9."""
    return re.sub(r"[^a-z0-9]", "", sin_acentos(texto).lower())


def limpiar_nombre(texto):
    texto = re.sub(r"[^A-Za-z'\-, ]", " ", sin_acentos(texto))
    return re.sub(r"\s+", " ", texto).strip()


def dispositivo():
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def rol(nombre_clase):
    """Traduce el nombre de clase del modelo a un rol."""
    n = sin_acentos(nombre_clase).lower()
    if "nombre" in n or "titulo" in n or "title" in n or "name" in n:
        return "titulo"
    if "foliado" in n or "folio" in n:
        return "folio"
    if "rareza" in n or "rarity" in n:
        return "rareza"
    if "codigo" in n or "code" in n:
        return "codigo"
    if n.strip() in ("arte", "art", "ilustracion"):
        return "arte"
    if "carta" in n or "card" in n:
        return "carta"
    return "otro"


def rareza_de_clase(nombre_clase):
    """'Rareza infrecuente' -> 'uncommon', etc. None si la clase no dice la rareza."""
    n = sin_acentos(nombre_clase).lower().replace("rareza", "").replace("rarity", "")
    if "infrecuente" in n or "uncommon" in n or "poco" in n:
        return "uncommon"
    if "comun" in n or "common" in n:
        return "common"
    if ("mitica" in n or "mythic" in n) and ("rara" in n or "rare" in n):
        return "rare_mythic"  # clase fusionada: el detector no las separa
    if "mitica" in n or "mythic" in n:
        return "mythic"
    if "rara" in n or "rare" in n:
        return "rare"
    return None


def centro_dentro(chica, grande):
    cx, cy = (chica[0] + chica[2]) / 2, (chica[1] + chica[3]) / 2
    return grande[0] <= cx <= grande[2] and grande[1] <= cy <= grande[3]


# Zonas tipicas dentro de la carta, relativas a su caja: (y_min, y_max, x_min, x_max).
ZONA_RAREZA = (0.50, 0.70, 0.70, 1.00)  # simbolo de edicion/rareza: extremo derecho de la linea de tipo
ZONA_FOLIO = (0.86, 1.00, 0.00, 0.60)   # numero de coleccion: abajo a la izquierda


def zona_de(caja, carta):
    """Rol segun la posicion dentro de la carta: 'rareza', 'folio' o None."""
    w, h = carta[2] - carta[0], carta[3] - carta[1]
    if w <= 0 or h <= 0:
        return None
    rx = ((caja[0] + caja[2]) / 2 - carta[0]) / w
    ry = ((caja[1] + caja[3]) / 2 - carta[1]) / h
    for nombre, (y0, y1, x0, x1) in (("rareza", ZONA_RAREZA), ("folio", ZONA_FOLIO)):
        if y0 <= ry <= y1 and x0 <= rx <= x1:
            return nombre
    return None


def peso(d):
    """Prioridad al elegir entre detecciones del mismo rol: confianza, y mas si la clase da la rareza."""
    return d["conf"] + (1 if d["rol"] == "rareza" and rareza_de_clase(d["nombre"]) else 0)


def carta_valida(g, conf_carta, min_partes, img_shape=None):
    """Filtra falsos positivos (rostros, puertas, fondos) por confianza, geometria y partes internas."""
    c = g["carta"]
    if c["conf"] < conf_carta:
        return False
    x1, y1, x2, y2 = c["box"]
    w, h = x2 - x1, y2 - y1
    if w < 35 or h < 45:
        return False
    ar = w / h
    if not (0.38 <= ar <= 2.5):
        return False
    if img_shape is not None:
        fh, fw = img_shape[:2]
        if w * h < 0.005 * fh * fw:
            return False
        if w >= 0.97 * fw and h >= 0.97 * fh:
            return False
    if min_partes > 0:
        partes = [k for k in ("titulo", "arte", "rareza", "folio", "codigo") if g[k] is not None]
        estructurales = [k for k in ("titulo", "rareza", "folio", "codigo") if g[k] is not None]
        if len(partes) < min_partes:
            return False
        if len(estructurales) < 1:
            # Sin Nombre/Rareza/Folio: solo aceptar si Arte + Carta son muy claros y proporcionados (ej. full-art)
            arte = g.get("arte")
            if min_partes > 1 or arte is None:
                return False
            aw = arte["box"][2] - arte["box"][0]
            if c["conf"] < max(conf_carta, 0.70) or arte["conf"] < 0.60:
                return False
            if aw < 0.55 * w or not (0.55 <= ar <= 0.88 or 1.14 <= ar <= 1.82):
                return False
    return True


def agrupar(dets, conf_carta=0.0, min_partes=0, img_shape=None, filtrar=False):
    """Une titulo/arte/folio/rareza con la carta que los contiene y filtra falsos positivos."""
    cartas = [d for d in dets if d["rol"] == "carta"]
    grupos = [{"carta": c, "titulo": None, "codigo": None, "rareza": None, "folio": None, "arte": None}
              for c in cartas]
    sueltos = [d for d in dets if d["rol"] in ("titulo", "codigo", "rareza", "folio", "arte")]
    for d in sueltos:
        cand = [g for g in grupos if centro_dentro(d["box"], g["carta"]["box"])]
        if not cand:
            continue
        g = min(cand, key=lambda g: (g["carta"]["box"][2] - g["carta"]["box"][0]) *
                                    (g["carta"]["box"][3] - g["carta"]["box"][1]))
        cb = g["carta"]["box"]
        cw, ch = max(cb[2] - cb[0], 1), max(cb[3] - cb[1], 1)
        dw, dh = d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]
        rx = ((d["box"][0] + d["box"][2]) / 2 - cb[0]) / cw
        ry = ((d["box"][1] + d["box"][3]) / 2 - cb[1]) / ch
        if d["rol"] in ("rareza", "folio"):
            z = zona_de(d["box"], cb)
            if z and z != d["rol"]:
                d = dict(d, rol=z)
            if filtrar:
                if d["rol"] == "rareza" and (dw > cw * 0.35 or dh > ch * 0.20):
                    continue
                if d["rol"] == "folio" and dh > ch * 0.20:
                    continue
        elif d["rol"] == "titulo" and g["carta"] is not d:
            if ry > 0.25:  # un "Nombre" lejos de la parte alta no es el titulo
                if zona_de(d["box"], cb) == "folio":
                    d = dict(d, rol="folio")
                else:
                    continue
            elif filtrar and (dh > ch * 0.16 or dw < dh * 0.8):
                continue
        elif d["rol"] == "arte" and filtrar:
            if not (0.10 <= ry <= 0.65) or (dw * dh) < 0.06 * (cw * ch):
                continue
        if g[d["rol"]] is None or peso(d) > peso(g[d["rol"]]):
            g[d["rol"]] = d
    if filtrar:
        grupos = [g for g in grupos if carta_valida(g, conf_carta, min_partes, img_shape)]
    if not cartas and (not filtrar or min_partes <= 1):  # titulos sin carta completa
        for d in sorted((d for d in sueltos if d["rol"] == "titulo"), key=lambda d: -d["conf"]):
            if filtrar:
                dw, dh = d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]
                if d["conf"] < max(conf_carta, 0.55) or (dw / max(dh, 1)) < 2.0:
                    continue
                if img_shape is not None and dw < img_shape[1] * 0.10:
                    continue
            if any(centro_dentro(d["box"], g["titulo"]["box"]) or centro_dentro(g["titulo"]["box"], d["box"])
                   for g in grupos):
                continue  # titulo duplicado
            grupos.append({"carta": d, "titulo": d, "codigo": None, "rareza": None, "folio": None, "arte": None})
    grupos.sort(key=lambda g: g["carta"]["box"][0])  # orden estable izquierda -> derecha
    return grupos


def recortar(frame, caja, margen=4):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = caja
    return frame[max(y1 - margen, 0):min(y2 + margen, h), max(x1 - margen, 0):min(x2 + margen, w)]


# ------------------------------------------------------- base local (MTGJSON)
def descargar(nombre, carpeta, forzar=False):
    """Descarga MTGJSON/<nombre> probando .bz2, .gz y sin comprimir. Devuelve la ruta."""
    destino = Path(carpeta) / nombre
    if destino.exists() and not forzar:
        print(f"Ya existe {destino}, se reutiliza (usa --forzar para bajarlo de nuevo).")
        return destino
    for ext in (".bz2", ".gz", ""):
        url = MTGJSON_BASE + nombre + ext
        print(f"Descargando {url}")
        r = requests.get(url, headers=HEADERS_MTGJSON, stream=True, timeout=60)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        dec = bz2.BZ2Decompressor() if ext == ".bz2" else \
            zlib.decompressobj(16 + zlib.MAX_WBITS) if ext == ".gz" else None
        bajado, marca = 0, 0
        with open(destino, "wb") as f:
            for trozo in r.iter_content(chunk_size=1 << 20):
                f.write(dec.decompress(trozo) if dec else trozo)
                bajado += len(trozo)
                if bajado - marca >= 50 << 20:
                    marca = bajado
                    print(f"  {bajado >> 20} MB descargados...")
        print(f"  Listo: {destino} ({destino.stat().st_size >> 20} MB)")
        return destino
    sys.exit(f"No se encontro {nombre} en MTGJSON (probado .bz2, .gz y plano).")


def ultimo_precio(puntos):
    """{'2026-12-04': 1.2, ...} -> precio de la fecha mas reciente."""
    if not puntos:
        return None, None
    fecha = max(puntos)
    return puntos[fecha], fecha


def construir_db(ruta_printings, ruta_precios, ruta_db, idiomas_db):
    src = sqlite3.connect(str(ruta_printings))
    cols = {r[1] for r in src.execute("PRAGMA table_info(cards)")}
    if not {"uuid", "name", "setCode", "rarity"} <= cols:
        sys.exit("La tabla 'cards' no tiene las columnas esperadas: " + ", ".join(sorted(cols)))
    sel = ["uuid", "name", "setCode", "rarity", "number" if "number" in cols else "'' AS number",
           "faceName" if "faceName" in cols else "NULL AS faceName"]
    donde = " WHERE availability LIKE '%paper%'" if "availability" in cols else ""
    filas = src.execute(f"SELECT {', '.join(sel)} FROM cards{donde}").fetchall()
    print(f"Impresiones en papel: {len(filas)}")

    Path(ruta_db).unlink(missing_ok=True)
    db = sqlite3.connect(str(ruta_db))
    db.executescript("""
        CREATE TABLE cartas(uuid TEXT PRIMARY KEY, nombre TEXT, set_code TEXT, rareza TEXT, numero TEXT);
        CREATE TABLE nombres(nombre_norm TEXT, nombre_en TEXT);
        CREATE TABLE precios(uuid TEXT PRIMARY KEY, normal REAL, foil REAL, etched REAL, fecha TEXT);
        CREATE TABLE meta(clave TEXT PRIMARY KEY, valor TEXT);
    """)
    db.executemany("INSERT OR IGNORE INTO cartas VALUES (?,?,?,?,?)",
                   [(u, n, s, r, num) for u, n, s, r, num, _ in filas])
    pares, uuid_nombre = set(), {}
    for u, n, _, _, _, face in filas:
        uuid_nombre[u] = n
        pares.add((norm(n), n))
        if face:
            pares.add((norm(face), n))
    tablas = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "cardForeignData" in tablas and idiomas_db:
        fcols = {r[1] for r in src.execute("PRAGMA table_info(cardForeignData)")}
        if {"uuid", "name", "language"} <= fcols:
            marca = ",".join("?" * len(idiomas_db))
            for u, n in src.execute(f"SELECT uuid, name FROM cardForeignData WHERE language IN ({marca})",
                                    idiomas_db):
                if u in uuid_nombre and n:
                    pares.add((norm(n), uuid_nombre[u]))
    db.executemany("INSERT INTO nombres VALUES (?,?)", [p for p in pares if p[0]])
    db.execute("CREATE INDEX idx_nombres ON nombres(nombre_norm)")
    db.execute("CREATE INDEX idx_cartas_nombre ON cartas(nombre)")
    src.close()

    print(f"Leyendo precios de {ruta_precios} (puede tardar y usar 1-2 GB de RAM)...")
    with open(ruta_precios, "rb") as f:
        obj = json.load(f)
    datos = obj.get("data", obj)
    n_precios = 0
    for uuid, formatos in datos.items():
        if uuid not in uuid_nombre:
            continue
        tcg = (formatos.get("paper") or {}).get("tcgplayer")
        if not tcg:
            continue
        retail = tcg.get("retail") or {}
        normal, fecha = ultimo_precio(retail.get("normal"))
        foil, f2 = ultimo_precio(retail.get("foil"))
        etched, f3 = ultimo_precio(retail.get("etched"))
        if normal is None and foil is None and etched is None:
            continue
        db.execute("INSERT OR REPLACE INTO precios VALUES (?,?,?,?,?)",
                   (uuid, normal, foil, etched, fecha or f2 or f3))
        n_precios += 1
    db.execute("INSERT INTO meta VALUES ('fecha_precios', ?)", (str((obj.get("meta") or {}).get("date", "")),))
    db.commit()
    db.close()
    print(f"Base local creada: {ruta_db}  ({len(pares)} nombres, {n_precios} impresiones con precio TCGplayer)")


class BaseLocal:
    def __init__(self, ruta):
        self.con = sqlite3.connect(ruta)
        self.claves = [r[0] for r in self.con.execute("SELECT DISTINCT nombre_norm FROM nombres")]
        fila = self.con.execute("SELECT valor FROM meta WHERE clave='fecha_precios'").fetchone()
        self.fecha = fila[0] if fila else ""

    def _nombre_de_clave(self, clave):
        filas = [r[0] for r in self.con.execute("SELECT nombre_en FROM nombres WHERE nombre_norm=?", (clave,))]
        if not filas:
            return None
        exactos = [n for n in filas if norm(n) == clave]
        return max(exactos or filas,
                   key=lambda n: self.con.execute("SELECT COUNT(*) FROM cartas WHERE nombre=?", (n,)).fetchone()[0])

    def buscar(self, texto, minimo=80, margen=5):
        """Nombre oficial (ingles) del texto leido por OCR -> (nombre, puntaje).
        Devuelve (None, puntaje) si el parecido es bajo o si dos cartas distintas quedan casi empatadas:
        NO se adivina."""
        q = norm(texto)
        if len(q) < 5:
            return None, 0
        try:
            from rapidfuzz import fuzz, process
            top = [(c, float(sc)) for c, sc, _ in process.extract(q, self.claves, scorer=fuzz.ratio, limit=4)]
        except ImportError:
            import difflib
            top = sorted(((c, difflib.SequenceMatcher(None, q, c).ratio() * 100) for c in self.claves),
                         key=lambda t: -t[1])[:4]
        if not top or top[0][1] < minimo:
            return None, (top[0][1] if top else 0)
        nombre = self._nombre_de_clave(top[0][0])
        if not nombre:
            return None, 0
        for clave, sc in top[1:]:
            if top[0][1] - sc < margen and self._nombre_de_clave(clave) != nombre:
                return None, top[0][1]  # ambiguo
        return nombre, top[0][1]

    def impresiones(self, nombre_en):
        filas = self.con.execute(
            "SELECT c.uuid, c.set_code, c.rareza, c.numero, p.normal, p.foil, p.etched, p.fecha "
            "FROM cartas c LEFT JOIN precios p ON p.uuid = c.uuid WHERE c.nombre = ?", (nombre_en,)).fetchall()
        return [dict(uuid=u, set=s, rareza=r, numero=n, normal=pn, foil=pf, etched=pe, fecha=fe)
                for u, s, r, n, pn, pf, pe, fe in filas]


def numero_norm(n):
    m = re.match(r"\s*0*(\d+)", n or "")
    return m.group(1) if m else None


def resumir(imps, codigo, rareza_fisica, numero=None):
    """Filtra impresiones por codigo de edicion y rareza fisica; resume el precio."""
    pool, criterios = imps, []
    if codigo:
        s = [i for i in pool if i["set"].upper() == codigo.upper()]
        if s:
            pool = s
            criterios.append(f"edicion {codigo.upper()}")
    if numero and numero_norm(numero):
        nn = [i for i in pool if numero_norm(i["numero"]) == numero_norm(numero)]
        if nn:
            pool = nn
            criterios.append(f"folio {numero_norm(numero)}")
    if rareza_fisica:
        permitidas = {"rare", "mythic"} if rareza_fisica == "rare_mythic" else {rareza_fisica}
        r = [i for i in pool if i["rareza"] in permitidas]
        if r:
            pool = r
            criterios.append("rareza")
    normales = sorted(i["normal"] for i in pool if i["normal"] is not None)
    foils = sorted(i["foil"] for i in pool if i["foil"] is not None)
    return dict(foil_min=foils[0] if foils else None, foil_max=foils[-1] if foils else None, n=len(pool), total=len(imps), criterios=criterios,
                sets=sorted({i["set"] for i in pool}), rarezas=sorted({i["rareza"] for i in pool}),
                min=normales[0] if normales else None, max=normales[-1] if normales else None,
                med=statistics.median(normales) if normales else None,
                foil=statistics.median(foils) if foils else None)


def fmt_precio(lo, hi, tc, etiqueta):
    if lo is None:
        return None
    if hi is None or abs(hi - lo) < 0.005:
        t = f"{etiqueta} USD {lo:.2f}"
        m = f" = MXN {lo * tc:.2f}" if tc else ""
    else:
        t = f"{etiqueta} USD {lo:.2f}-{hi:.2f}"
        m = f" = MXN {lo * tc:.0f}-{hi * tc:.0f}" if tc else ""
    return t + m


def lineas_resultado(nombre, score, res, rareza_fisica, tipo_cambio, es_foil=False, nota="", fuente=""):
    """Muestra precios reales de la base (un valor si la impresion es unica, un rango si no). Sin medianas."""
    rd = "/".join(RAREZAS.get(r, r) for r in res["rarezas"])
    rf = RAREZAS.get(rareza_fisica, "?") if rareza_fisica else "?"
    unica = len(res["sets"]) == 1
    ed = res["sets"][0] if unica else f"edicion sin identificar ({res['n']} posibles)"
    l2 = f"Rareza: {rf}{nota} (BD: {rd}) | {ed}"
    normal = fmt_precio(res["min"], res["max"], tipo_cambio, "TCGplayer")
    foil = fmt_precio(res["foil_min"], res["foil_max"], tipo_cambio, "foil")
    l3 = (foil or "TCGplayer foil: sin precio") if es_foil else (" | ".join(x for x in (normal, foil) if x)
                                                                  or "TCGplayer: sin precio")
    if not unica and (res["min"] is not None or res["foil_min"] is not None):
        l3 += " (segun edicion)"
    lineas = [f"{nombre} ({score:.0f}%)", l2, l3]
    if fuente:
        lineas.append(fuente)
    return lineas


# ----------------------------------------------------- Scryfall (respaldo)
_cache = {}


def similitud(x, y):
    try:
        from rapidfuzz import fuzz
        return float(fuzz.ratio(x, y))
    except ImportError:
        import difflib
        return difflib.SequenceMatcher(None, x, y).ratio() * 100


def consultar_scryfall(nombre, tipo_cambio=None, minimo=80):
    """Acepta la carta solo si el nombre que devuelve Scryfall se parece al leido. None = no reconocida."""
    q = norm(nombre)
    if len(q) < 5:
        return None
    if q in _cache:
        return _cache[q]
    try:
        time.sleep(0.12)  # Scryfall pide ~10 consultas/seg como maximo
        r = requests.get(SCRYFALL_URL, params={"fuzzy": limpiar_nombre(nombre)}, headers=HEADERS_SCRY, timeout=10)
        res = None
        if r.status_code != 404:
            r.raise_for_status()
            c = r.json()
            nm = c.get("name", "")
            sim = max(similitud(q, norm(nm)), similitud(q, norm(nm.split(" // ")[0])))
            if sim >= minimo:
                usd = c.get("prices", {}).get("usd")
                l2 = f"{c.get('set', '').upper()} | {RAREZAS.get(c.get('rarity'), c.get('rarity'))}"
                l3 = f"Scryfall USD {float(usd):.2f}" if usd else "sin precio USD"
                if usd and tipo_cambio:
                    l3 += f" = MXN {float(usd) * tipo_cambio:.2f}"
                res = [f"{nm} ({sim:.0f}%)", l2, l3]
    except requests.RequestException as e:
        return [f"Sin conexion a Scryfall ({type(e).__name__})", "(no se estima ningun precio)"]
    _cache[q] = res
    return res


# ----------------------------------------------------------- OCR y rareza
_readers = {}


def lector(idiomas):
    clave = tuple(idiomas)
    if clave not in _readers:
        import easyocr
        print("Cargando EasyOCR (la primera vez descarga modelos)...")
        _readers[clave] = easyocr.Reader(list(idiomas), gpu=dispositivo() != "cpu", verbose=False)
    return _readers[clave]


def variantes_titulo(img):
    """Varias versiones del recorte del titulo; el OCR se corre en todas."""
    import cv2
    img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nitida = cv2.addWeighted(gris, 1.8, cv2.GaussianBlur(gris, (0, 0), 3), -0.8, 0)
    return {"gris": gris, "clahe": clahe, "otsu": otsu, "otsu_inv": cv2.bitwise_not(otsu), "nitida": nitida}


def ocr_variantes(crop, a, etiqueta="titulo"):
    if crop is None or crop.size == 0:
        return []
    vs = variantes_titulo(crop)
    textos = []
    for nombre, v in vs.items():
        if a.debug:
            guardar_debug(f"{etiqueta}_{nombre}", v)
        t = " ".join(lector(a.idiomas).readtext(v, detail=0, paragraph=False, allowlist=ALLOW_TITULO))
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            textos.append(t)
    return textos


def leer_codigo(img, a):
    """Codigo de edicion: 3-4 caracteres alfanumericos en mayusculas (ej. MH3, M21)."""
    import cv2
    if img is None or img.size == 0:
        return None
    img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if a.debug:
        guardar_debug("codigo", gris)
    txt = " ".join(lector(a.idiomas).readtext(gris, detail=0, paragraph=False, allowlist=ALLOW_CODIGO))
    m = re.findall(r"[A-Z0-9]{3,4}", txt)
    return m[0] if m else None


def leer_folio(img, a):
    """Numero de coleccion (folio): 2-4 digitos, ej. 0084 -> 84."""
    import cv2
    if img is None or img.size == 0:
        return None
    img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if a.debug:
        guardar_debug("folio", gris)
    txt = " ".join(lector(a.idiomas).readtext(gris, detail=0, paragraph=False, allowlist="0123456789"))
    m = re.findall(r"\d{2,4}", txt)
    return m[0] if m else None


def rareza_features(img):
    """Caracteristicas de color del simbolo: saturacion, tono (rojo continuo), brillo oscuro y rojo/verde."""
    import cv2
    import numpy as np
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    img = img[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]
    if img.size == 0:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    bgr = img.reshape(-1, 3).astype(float)
    n = max(len(hsv) // 4, 1)
    idx = np.argsort(hsv[:, 1])[-n:]
    hue = hsv[idx, 0]
    return dict(sat=float(hsv[idx, 1].mean()),
                hue=float(np.median(np.where(hue > 90, hue - 180, hue))),  # el rojo cruza 0/180
                v_osc=float(hsv[np.argsort(hsv[:, 2])[:n], 2].mean()),
                rg=float(bgr[idx, 2].mean() / max(bgr[idx, 1].mean(), 1.0)))


_cal = {}


def cargar_calibracion():
    """Lee rareza_color.json (creado con 'calibrar-rareza'); None si no existe."""
    if "v" not in _cal:
        _cal["v"] = None
        for ruta in (Path(RAREZA_CAL_RUTA), Path(__file__).resolve().parent / RAREZA_CAL_RUTA):
            if ruta.exists():
                _cal["v"] = json.loads(ruta.read_text(encoding="utf-8"))
                break
    return _cal["v"]


def distancia_clase(f, cal, clase):
    import math
    c = cal["centroides"][clase]
    return math.sqrt(sum(((f[k] - c[k]) / max(cal["desv"][k], 1e-3)) ** 2 for k in FEATS_RAREZA))


def rareza_por_color(img):
    """Estima la rareza por el color del simbolo. Devuelve (rareza, (sat, tono, brillo_oscuro))."""
    f = rareza_features(img)
    if f is None:
        return None, None
    met = (round(f["sat"]), round(f["hue"]), round(f["v_osc"]))
    cal = cargar_calibracion()
    if cal and len(cal["centroides"]) >= 2:
        return min(cal["centroides"], key=lambda c: distancia_clase(f, cal, c)), met
    if f["sat"] >= UMBRAL_SAT:
        return ("mythic" if f["hue"] < HUE_MITICA_MAX else "rare"), met
    return ("common" if f["v_osc"] < UMBRAL_NEGRO else "uncommon"), met


def decidir_rara_mitica(img):
    """Separa rara de mitica por color. Devuelve (decision, margen 0-1, metricas); margen bajo = dudoso."""
    f = rareza_features(img)
    if f is None:
        return None, 0.0, None
    met = (round(f["sat"]), round(f["hue"]), round(f["v_osc"]), round(f["rg"], 2))
    cal = cargar_calibracion()
    if cal and "rare" in cal["centroides"] and "mythic" in cal["centroides"]:
        dr, dm = distancia_clase(f, cal, "rare"), distancia_clase(f, cal, "mythic")
        return ("rare" if dr < dm else "mythic"), abs(dr - dm) / max(dr + dm, 1e-9), met
    dec = "mythic" if f["hue"] < HUE_MITICA_MAX else "rare"  # sin calibrar: regla simple por tono
    return dec, min(abs(f["hue"] - HUE_MITICA_MAX) / 10.0, 1.0), met


_n_debug = [0]


def guardar_debug(nombre, img):
    import cv2
    Path("debug_ocr").mkdir(exist_ok=True)
    _n_debug[0] += 1
    cv2.imwrite(f"debug_ocr/{_n_debug[0]:04d}_{nombre}.png", img)


NO_RECONOCIDA = ["CARTA NO RECONOCIDA", "(no se estima ningun precio)"]


def resolver_grupo(frame, g, a, db):
    """OCR + coincidencia estricta + rareza + precio. Sin certeza -> CARTA NO RECONOCIDA (no se adivina)."""
    if g["titulo"]:
        x1, y1, x2, y2 = g["titulo"]["box"]
        crop = recortar(frame, (x1, y1, x1 + int((x2 - x1) * a.ancho_titulo), y2), 6)
    else:  # el modelo no vio el titulo: franja superior de la carta
        carta = recortar(frame, g["carta"]["box"], 0)
        h, w = carta.shape[:2]
        crop = carta[int(h * 0.02):int(h * 0.14), int(w * 0.04):int(w * 0.80)]
    textos = ocr_variantes(crop, a)

    codigo = None
    if g["codigo"] and not a.sin_set:
        codigo = leer_codigo(recortar(frame, g["codigo"]["box"], 3), a)
    folio = None
    if g["folio"] and not a.sin_folio:
        folio = leer_folio(recortar(frame, g["folio"]["box"], 3), a)
    if g["carta"] is g["titulo"]:
        print("  Aviso: no se detecto la carta completa. Alejala hasta que se vea ENTERA (con margen) o baja --conf.")

    # --- rareza: el detector localiza el simbolo; rara vs mitica se decide por color calibrado
    rareza_det = rareza_de_clase(g["rareza"]["nombre"]) if g["rareza"] else None
    rareza_fisica, nota, detalle = rareza_det, "", ""
    if g["rareza"]:
        simbolo = recortar(frame, g["rareza"]["box"], 0)
        if rareza_det in ("rare", "mythic", "rare_mythic") and getattr(a, "sin_color_rareza", False):
            rareza_fisica = "rare_mythic"  # no se separa rara de mitica: la BD lo resuelve si es inequivoco
        elif rareza_det in ("rare", "mythic", "rare_mythic"):
            dec, margen, met = decidir_rara_mitica(simbolo)
            if dec and margen >= getattr(a, "margen_rareza", 0.15):
                rareza_fisica, nota = dec, " (por color)"
            else:
                rareza_fisica = "rare_mythic"  # dudoso: se decide con la base de datos
            detalle = f"  (detector={rareza_det}, color={dec}, margen={margen:.2f}, {met})"
        elif rareza_det is None:
            rareza_fisica, met = rareza_por_color(simbolo)
            nota = " (por color)"
        if a.debug and simbolo.size:
            guardar_debug(f"rareza_{rareza_fisica}", simbolo)

    umbral, margen_n = getattr(a, "umbral_nombre", 80), getattr(a, "margen_nombre", 5)
    mejor, mejor_score = (None, 0), 0
    if db is None:  # respaldo: Scryfall, solo si el nombre devuelto se parece al leido
        lineas = None
        for t in textos:
            lineas = consultar_scryfall(t, a.tipo_cambio, umbral)
            if lineas:
                break
        lineas = lineas or list(NO_RECONOCIDA)
    else:
        for t in textos:
            nombre, score = db.buscar(t, umbral, margen_n)
            mejor_score = max(mejor_score, score)
            if nombre and score > mejor[1]:
                mejor = (nombre, score)
        imps = db.impresiones(mejor[0]) if mejor[0] else []
        if not imps:
            lineas = list(NO_RECONOCIDA)
        else:
            rb = {i["rareza"] for i in imps if i["rareza"] in ("rare", "mythic")}
            if rareza_fisica in ("rare", "mythic", "rare_mythic") and len(rb) == 1:
                rareza_fisica, nota = next(iter(rb)), " (confirmada por BD)"  # la BD manda si es inequivoca
            res = resumir(imps, codigo, rareza_fisica, folio)
            fuente = f"MTGJSON/TCGplayer {db.fecha}" if db.fecha else "MTGJSON/TCGplayer"
            lineas = lineas_resultado(mejor[0], mejor[1], res, rareza_fisica, a.tipo_cambio, a.foil, nota, fuente)
    print(f"  OCR={textos[:3]}  codigo={codigo}  folio={folio}  rareza={rareza_fisica}{nota}{detalle}")
    if lineas[0].startswith("CARTA NO RECONOCIDA"):
        print(f"  -> CARTA NO RECONOCIDA (mejor similitud {mejor_score:.0f} < umbral {umbral}, o ambigua)")
    else:
        print("  -> " + " || ".join(lineas))
    return lineas


# ---------------------------------------------------------------------- modos
def modo_preparar(a):
    Path(a.carpeta_datos).mkdir(exist_ok=True)
    printings = Path(a.printings) if a.printings else descargar("AllPrintings.sqlite", a.carpeta_datos, a.forzar)
    precios = Path(a.precios) if a.precios else descargar("AllPricesToday.json", a.carpeta_datos, a.forzar)
    construir_db(printings, precios, a.db, a.idiomas_db)
    if a.borrar_descargas:
        shutil.rmtree(a.carpeta_datos, ignore_errors=True)
        print("Descargas grandes borradas; se conserva solo la base local.")


def adivinar_rol(cx, cy, w, h):
    """Que parte de la carta es una caja (coordenadas relativas a la caja de la carta)."""
    if w > 0.85 and h > 0.85:
        return "CARTA"
    if 0.55 < w <= 1.05 and 0.25 < h < 0.65 and cy < 0.55:
        return "ARTE"
    if h < 0.13 and w > 0.3 and cy < 0.17:
        return "NOMBRE"
    if w < 0.22 and h < 0.13 and 0.45 < cy < 0.72 and cx > 0.7:
        return "SIMBOLO"
    if h < 0.13 and cy > 0.85 and cx < 0.65:
        return "FOLIO"
    return "OTRO"


def rol_esperado(nombre):
    r = rol(nombre)
    return {"arte": "ARTE", "carta": "CARTA", "titulo": "NOMBRE", "rareza": "SIMBOLO",
            "folio": "FOLIO", "codigo": "FOLIO"}.get(r)


EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def localizar_dataset(ruta):
    """Lee el data.yaml y devuelve (cfg, {id: nombre}, [(split, carpeta_imagenes, carpeta_etiquetas)])."""
    import yaml
    ruta = Path(ruta)
    cfg = yaml.safe_load(open(ruta, encoding="utf-8"))
    nombres = cfg["names"]
    nombres = dict(enumerate(nombres)) if isinstance(nombres, list) else {int(k): v for k, v in nombres.items()}
    base = ruta.parent
    if cfg.get("path"):
        base = (base / cfg["path"]).resolve()
    splits, vistos = [], set()
    for split in ("train", "val", "valid", "test"):
        for cand in ([base / cfg[split]] if split in cfg else []) + [base / split / "images"]:
            cand = Path(cand).resolve()
            if cand.exists() and cand.name == "images" and (cand.parent / "labels").exists():
                if cand not in vistos:
                    vistos.add(cand)
                    splits.append((cand.parent.name, cand, cand.parent / "labels"))
                break
    return cfg, nombres, splits


def leer_cajas(txt):
    return [(int(f[0]), *map(float, f[1:5])) for f in
            (l.split() for l in txt.read_text().splitlines()) if len(f) >= 5]


def modo_auditar(a):
    """Revisa si lo que dicen las etiquetas coincide con el nombre de cada clase."""
    from collections import Counter, defaultdict
    cfg, nombres, splits = localizar_dataset(a.data)
    por_clase, imagenes, bases = {i: [] for i in nombres}, 0, defaultdict(list)
    for nombre_split, _, et in splits:
        for txt in et.glob("*.txt"):
            bases[txt.stem.split(".rf.")[0]].append(nombre_split)
            cajas = leer_cajas(txt)
            if not cajas:
                continue
            imagenes += 1
            _, rx, ry, rw, rh = max(cajas, key=lambda c: c[3] * c[4])  # la caja mas grande = la carta
            for cid, cx, cy, w, h in cajas:
                por_clase.setdefault(cid, []).append(
                    ((cx - (rx - rw / 2)) / rw, (cy - (ry - rh / 2)) / rh, w / rw, h / rh))
    print(f"Imagenes con etiquetas: {imagenes}\n")
    print(f"{'id':<4}{'clase (data.yaml)':<22}{'n':>5}   lo que realmente marcan las cajas")
    problemas = []
    for cid in sorted(por_clase):
        nom, cajas = str(nombres.get(cid, f"clase{cid}")), por_clase[cid]
        if not cajas:
            print(f"{cid:<4}{nom:<22}{0:>5}   (sin ejemplos)")
            continue
        cuenta = Counter(adivinar_rol(*c) for c in cajas)
        dist = ", ".join(f"{r} {100 * n / len(cajas):.0f}%" for r, n in cuenta.most_common(3))
        esp = rol_esperado(nom)
        marca = ""
        if esp and cuenta.get(esp, 0) / len(cajas) < 0.8:
            marca = f"   <-- por el nombre deberia ser {esp}"
            problemas.append(nom)
        print(f"{cid:<4}{nom:<22}{len(cajas):>5}   {dist}{marca}")
    repetidas = [k for k, v in bases.items() if len(v) > 1]
    cruzadas = [k for k, v in bases.items() if len(set(v)) > 1]
    print(f"\nFotos con el mismo nombre base: {len(repetidas)} repetidas de {len(bases)}")
    print(f"Repartidas entre train/val/test (fuga de datos): {len(cruzadas)}")
    if a.pesos:
        from ultralytics import YOLO
        pn = YOLO(a.pesos).names
        print("\nNombres guardados en los pesos:", dict(pn))
        if dict(pn) != nombres:
            print("  AVISO: no coinciden con el data.yaml.")
    print()
    if problemas:
        print("Clases con problema:", ", ".join(problemas))
        print("- Casi 100% de otro rol: los NOMBRES estan cruzados (se arregla con --renombrar).")
        print("- Mezcla de roles (ej. 50% / 50%): se juntaron imagenes con DOS esquemas de clases.")
        print("  Ejecuta:  python mtg_pricer.py limpiar --data <tu data.yaml>")
    else:
        print("Las etiquetas coinciden con los nombres de clase.")


def detectar_esquema(cajas):
    """'nuevo' (0=Arte, 1=Carta, ...), 'negativo' (fondo vacio) o 'viejo' (0=carta entera)."""
    if not cajas:
        return "negativo"
    if any(c >= 4 for c, *_ in cajas):
        return "nuevo"  # solo el esquema nuevo tiene las clases de rareza 4-7
    a0 = max((w * h for c, _, _, w, h in cajas if c == 0), default=0)
    a1 = max((w * h for c, _, _, w, h in cajas if c == 1), default=0)
    if a0 and a1:
        return "viejo" if a0 > a1 else "nuevo"  # la carta entera es la caja mas grande
    if a0:
        return "viejo" if a0 > 0.4 else "dudoso"
    if a1:
        return "nuevo" if a1 > 0.3 else "dudoso"
    return "dudoso"


def modo_limpiar(a):
    """Copia a una carpeta nueva solo las imagenes con el esquema de clases correcto."""
    import yaml
    from collections import Counter
    cfg, nombres, splits = localizar_dataset(a.data)
    destino = Path(a.salida).resolve()
    cuenta = Counter()
    for nombre_split, imgs, et in splits:
        (destino / nombre_split / "images").mkdir(parents=True, exist_ok=True)
        (destino / nombre_split / "labels").mkdir(parents=True, exist_ok=True)
        por_stem = {p.stem: p for p in imgs.iterdir() if p.suffix.lower() in EXT_IMG}
        for txt in et.glob("*.txt"):
            esquema = detectar_esquema(leer_cajas(txt))
            cuenta[(nombre_split, esquema)] += 1
            if esquema in ("nuevo", "negativo") and txt.stem in por_stem:
                shutil.copy2(por_stem[txt.stem], destino / nombre_split / "images" / por_stem[txt.stem].name)
                shutil.copy2(txt, destino / nombre_split / "labels" / txt.name)
    salida = {"path": str(destino), "names": cfg["names"]}
    for nombre_split, _, _ in splits:
        salida["val" if nombre_split in ("valid", "val") else nombre_split] = f"{nombre_split}/images"
    yaml.safe_dump(salida, open(destino / "data.yaml", "w", encoding="utf-8"), allow_unicode=True)
    print(f"{'split':<8}{'nuevo (se queda)':>18}{'negativo (queda)':>18}{'viejo (se quita)':>18}{'dudoso (se quita)':>19}")
    for nombre_split, _, _ in splits:
        print(f"{nombre_split:<8}{cuenta[(nombre_split, 'nuevo')]:>18}{cuenta[(nombre_split, 'negativo')]:>18}"
              f"{cuenta[(nombre_split, 'viejo')]:>18}{cuenta[(nombre_split, 'dudoso')]:>19}")
    print(f"\nDataset limpio en: {destino}")
    print(f"Verifica con:  python mtg_pricer.py auditar --data {destino / 'data.yaml'}")


def modo_calibrar_rareza(a):
    """Aprende de TUS etiquetas como se ve el color de cada rareza (sobre todo rara vs mitica)."""
    import cv2
    import numpy as np
    cfg, nombres, splits = localizar_dataset(a.data)
    id_r = {cid: rareza_de_clase(str(n)) for cid, n in nombres.items()}
    id_r = {c: r for c, r in id_r.items() if r in ("common", "uncommon", "rare", "mythic")}
    if "mythic" not in id_r.values():
        sys.exit("Esta dataset no tiene la clase 'mitica' separada (quiza ya la fusionaste). "
                 "Calibra con la dataset ANTES de fusionar.")
    muestras = {r: [] for r in ("common", "uncommon", "rare", "mythic")}
    for _, imgs, et in splits:
        por_stem = {p.stem: p for p in imgs.iterdir() if p.suffix.lower() in EXT_IMG}
        for txt in et.glob("*.txt"):
            cajas = [c for c in leer_cajas(txt) if c[0] in id_r]
            if not cajas or txt.stem not in por_stem:
                continue
            img = cv2.imread(str(por_stem[txt.stem]))
            if img is None:
                continue
            H, W = img.shape[:2]
            for cid, cx, cy, w, h in cajas:
                x1, y1, x2, y2 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
                f = rareza_features(img[max(y1, 0):y2, max(x1, 0):x2])
                if f:
                    muestras[id_r[cid]].append(f)
    clases = [c for c in muestras if muestras[c]]
    print("Simbolos encontrados: " + " | ".join(f"{RAREZAS[c]} {len(muestras[c])}" for c in muestras))
    todos = np.array([[f[k] for k in FEATS_RAREZA] for c in clases for f in muestras[c]])
    desv = {k: float(max(todos[:, i].std(), 1e-3)) for i, k in enumerate(FEATS_RAREZA)}
    cal = {"features": list(FEATS_RAREZA), "desv": desv, "n": {c: len(muestras[c]) for c in clases}, "centroides": {}}
    for c in clases:
        m = np.array([[f[k] for k in FEATS_RAREZA] for f in muestras[c]]).mean(axis=0)
        cal["centroides"][c] = {k: float(m[i]) for i, k in enumerate(FEATS_RAREZA)}
    print("\nColor medio por rareza (sat, tono, brillo oscuro, rojo/verde):")
    for c in clases:
        print(f"  {RAREZAS[c]:<11}" + "  ".join(f"{k}={cal['centroides'][c][k]:7.2f}" for k in FEATS_RAREZA))

    def dist(f, cents):
        return {c: sum(((f[k] - cents[c][k]) / desv[k]) ** 2 for k in FEATS_RAREZA) for c in cents}

    def loo(cl):  # validacion dejando una muestra fuera
        aciertos = {c: 0 for c in cl}
        for c in cl:
            for i, f in enumerate(muestras[c]):
                cents = {}
                for d in cl:
                    resto = [g for j, g in enumerate(muestras[d]) if not (d == c and j == i)]
                    if resto:
                        cents[d] = {k: float(np.mean([g[k] for g in resto])) for k in FEATS_RAREZA}
                dd = dist(f, cents)
                aciertos[c] += (min(dd, key=dd.get) == c)
        return {c: aciertos[c] / len(muestras[c]) for c in cl}

    if "rare" in clases and "mythic" in clases:
        r = loo(["rare", "mythic"])
        bal = (r["rare"] + r["mythic"]) / 2
        cal["loo_rara_mitica"] = {"recall_rara": r["rare"], "recall_mitica": r["mythic"], "balanceada": bal}
        print(f"\nRara vs mitica (validacion dejando una fuera): rara {r['rare']:.0%} | mitica {r['mythic']:.0%} "
              f"| exactitud balanceada {bal:.0%}")
        if len(muestras["mythic"]) < 10:
            print(f"  AVISO: solo {len(muestras['mythic'])} miticas; el resultado es poco fiable. Agrega fotos de miticas distintas.")
        if bal < 0.75:
            print("  El color NO separa bien rara de mitica con estos datos: el programa dejara esos casos como 'rara/mitica'\n"
                  "  y los resolvera con la base de datos (mira el margen en --debug).")
        else:
            print("  El color separa razonablemente rara de mitica.")
    Path(a.salida).write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"\nCalibracion guardada en {a.salida}. El programa la usa solo si esta junto al script o en la carpeta actual.")


def modo_remapear(a):
    """Fusiona o quita clases en una copia de la dataset (ej. rara+mitica, o quitar Foliado)."""
    import yaml
    from collections import Counter
    cfg, nombres, splits = localizar_dataset(a.data)
    nom2id = {str(v): k for k, v in nombres.items()}

    def id_de(n):
        if n not in nom2id:
            sys.exit(f"No existe la clase '{n}'. Clases: {', '.join(map(str, nombres.values()))}")
        return nom2id[n]

    fusion = {}
    for par in a.fusionar:
        v, n = par.split("=", 1)
        fusion[id_de(v)] = id_de(n)
    quitar = {id_de(n) for n in a.quitar}
    if any(d in quitar or d in fusion for d in fusion.values()):
        sys.exit("No se puede fusionar hacia una clase que tambien se quita o se fusiona.")
    quedan = [i for i in sorted(nombres) if i not in fusion and i not in quitar]
    nuevo_id = {viejo: k for k, viejo in enumerate(quedan)}
    for v, n in fusion.items():
        nuevo_id[v] = nuevo_id[n]
    renom = dict(x.split("=", 1) for x in a.renombrar_clase)
    nuevos = [renom.get(str(nombres[i]), str(nombres[i])) for i in quedan]
    destino, cuenta = Path(a.salida).resolve(), Counter()
    for nombre_split, imgs, et in splits:
        (destino / nombre_split / "images").mkdir(parents=True, exist_ok=True)
        (destino / nombre_split / "labels").mkdir(parents=True, exist_ok=True)
        for p in imgs.iterdir():
            if p.suffix.lower() not in EXT_IMG:
                continue
            lineas = []
            txt = et / f"{p.stem}.txt"
            for f in (l.split() for l in (txt.read_text().splitlines() if txt.exists() else [])):
                if len(f) < 5 or int(f[0]) in quitar:
                    continue
                nid = nuevo_id[int(f[0])]
                cuenta[nid] += 1
                lineas.append(" ".join([str(nid)] + f[1:]))
            shutil.copy2(p, destino / nombre_split / "images" / p.name)
            (destino / nombre_split / "labels" / f"{p.stem}.txt").write_text("\n".join(lineas), encoding="utf-8")
    salida = {"path": str(destino), "names": nuevos}
    for nombre_split, _, _ in splits:
        salida["val" if nombre_split in ("valid", "val") else nombre_split] = f"{nombre_split}/images"
    yaml.safe_dump(salida, open(destino / "data.yaml", "w", encoding="utf-8"), allow_unicode=True)
    print("Clases nuevas:")
    for k, n in enumerate(nuevos):
        print(f"  {k}  {n:<28}{cuenta[k]:>5} cajas")
    print(f"\nDataset nueva en: {destino}\nVerifica con:  python mtg_pricer.py auditar --data {destino / 'data.yaml'}")


def modo_entrenar(a):
    from ultralytics import YOLO
    cfg = dict(PRESETS[a.preset])
    freeze = cfg.pop("freeze")
    kw = dict(data=a.data, epochs=a.epocas, patience=a.patience, imgsz=a.imgsz,
              batch=a.batch, workers=a.workers, device=dispositivo(), plots=True,
              seed=a.seed, name=f"exp_{a.preset}_s{a.seed}", save=True, **cfg)
    if freeze:
        kw["freeze"] = freeze
    print(f"Entrenando preset '{a.preset}' con {a.modelo} en device={kw['device']}")
    modelo = YOLO(a.modelo)
    modelo.train(**kw)
    print(f"\nListo. Mejores pesos en: {Path(modelo.trainer.save_dir) / 'weights' / 'best.pt'}")


def modo_evaluar(a):
    from ultralytics import YOLO
    r = YOLO(a.pesos).val(data=a.data, split=a.split, device=dispositivo(), plots=True)
    print(f"\nPrecision : {r.box.mp:.3f}\nRecall    : {r.box.mr:.3f}")
    print(f"mAP@0.5   : {r.box.map50:.3f}\nmAP@0.5:95: {r.box.map:.3f}")


def modo_comparar(a):
    carpetas = sorted(p for p in Path(a.carpeta).glob("exp_*") if (p / "results.csv").exists())
    if not carpetas:
        sys.exit(f"No hay experimentos con results.csv en {a.carpeta}")
    print(f"{'experimento':<16}{'epocas':>7}{'mejor':>7}{'mAP50':>8}{'mAP50-95':>10}"
          f"{'loss_tr':>9}{'loss_val':>10}{'brecha':>8}")
    for c in carpetas:
        with open(c / "results.csv", newline="") as f:
            filas = [{k.strip(): v.strip() for k, v in fila.items()} for fila in csv.DictReader(f)]
        mejor = max(filas, key=lambda r: float(r["metrics/mAP50-95(B)"]))
        tr, va = float(mejor["train/box_loss"]), float(mejor["val/box_loss"])
        print(f"{c.name:<16}{len(filas):>7}{mejor['epoch']:>7}{float(mejor['metrics/mAP50(B)']):>8.3f}"
              f"{float(mejor['metrics/mAP50-95(B)']):>10.3f}{tr:>9.3f}{va:>10.3f}{va - tr:>8.3f}")
    print("\nbrecha = loss de validacion - loss de entrenamiento (box_loss) en la mejor epoca.")
    print("Una brecha grande indica sobreentrenamiento.")


def cargar_db(a):
    if a.fuente != "scryfall" and Path(a.db).exists():
        db = BaseLocal(a.db)
        print(f"Precios: MTGJSON/TCGplayer (base local, fecha {db.fecha or 'desconocida'})")
        return db
    if a.fuente == "mtgjson":
        sys.exit(f"No existe {a.db}. Ejecuta primero:  python mtg_pricer.py preparar")
    print("Base local no encontrada: se usa Scryfall (ejecuta 'preparar' para usar MTGJSON).")
    return None


def iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0]))
    iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = ix * iy
    ua = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / ua if ua > 0 else 0.0


def firma_carta(frame, caja):
    """Miniatura en gris de la carta: sirve para saber si sigue siendo la misma carta."""
    import cv2
    rec = recortar(frame, caja, 0)
    if rec is None or rec.size == 0:
        return None
    return cv2.resize(cv2.cvtColor(rec, cv2.COLOR_BGR2GRAY), (24, 32), interpolation=cv2.INTER_AREA).astype("float32")


def misma_carta(f1, f2, minimo=0.5):
    import numpy as np
    if f1 is None or f2 is None:
        return False
    u, v = f1.ravel() - f1.mean(), f2.ravel() - f2.mean()
    d = float(np.linalg.norm(u) * np.linalg.norm(v))
    return d > 0 and float(u @ v) / d >= minimo


def info_previa(frame, caja, previos, minimo_iou=0.3):
    """Reutiliza un resultado anterior SOLO si en ese lugar sigue la misma carta (posicion y aspecto)."""
    firma = None
    for b, info, f_prev in previos or []:
        if iou(caja, b) >= minimo_iou:
            firma = firma if firma is not None else firma_carta(frame, caja)
            if misma_carta(firma, f_prev):
                return info
    return None


def procesar(frame, modelo, res, a, consultar, db, previos=None):
    mapa = getattr(a, "mapa", {})
    nombre_cls = lambda b: mapa.get(str(modelo.names[int(b.cls[0])]), str(modelo.names[int(b.cls[0])]))
    dets = [dict(nombre=nombre_cls(b), rol=rol(nombre_cls(b)),
                 conf=float(b.conf[0]), box=tuple(map(int, b.xyxy[0].tolist()))) for b in res.boxes]
    tiene_partes = any(rol(str(n)) in ("titulo", "rareza", "folio", "codigo", "arte")
                       for n in modelo.names.values())
    filtrar = not getattr(a, "sin_filtro", False)
    min_partes = (getattr(a, "min_partes", 1) if tiene_partes else 0) if filtrar else 0
    cc = getattr(a, "conf_carta", None)
    conf_carta = a.conf if (not filtrar or cc is None) else cc
    grupos = agrupar(dets, conf_carta=conf_carta, min_partes=min_partes,
                     img_shape=frame.shape, filtrar=filtrar)
    if consultar:
        if filtrar and not grupos:
            if dets:
                resumen_raw = ", ".join(f"{d['nombre']}({d['conf']:.2f})" for d in dets[:6])
                print(f"  Detecciones descartadas por filtro: {resumen_raw}")
            else:
                print("  YOLO no detecto objetos en ese cuadro. Acerca la carta, mejora la luz o baja --conf.")
        infos = [resolver_grupo(frame, g, a, db) for g in grupos]
    else:
        infos = [info_previa(frame, g["carta"]["box"], previos) for g in grupos]
    items = []
    for g, info in zip(grupos, infos):
        for clave in ("titulo", "codigo", "rareza", "folio", "arte"):
            d = g.get(clave)
            if d is not None and d is not g["carta"]:
                items.append((d["box"], f"{d['nombre']} {d['conf']:.2f}", None, (255, 160, 0)))
        no_rec = bool(info) and info[0].startswith("CARTA NO RECONOCIDA")
        items.append((g["carta"]["box"], f"{g['carta']['nombre']} {g['carta']['conf']:.2f}", info,
                      (0, 0, 255) if no_rec else (0, 200, 0)))
    memoria = [(g["carta"]["box"], info, firma_carta(frame, g["carta"]["box"])) for g, info in zip(grupos, infos)]
    return items, memoria


def dibujar(frame, items):
    import cv2
    ancho = frame.shape[1]

    def texto(linea, x, y, color):
        linea = sin_acentos(linea)[:70]
        (tw, th), _ = cv2.getTextSize(linea, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x = max(4, min(x, ancho - tw - 4))
        cv2.rectangle(frame, (x - 2, max(y - th - 3, 0)), (x + tw + 2, y + 4), (0, 0, 0), -1)
        cv2.putText(frame, linea, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    for (x1, y1, x2, y2), etiqueta, info, color in items:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        texto(etiqueta, x1, max(y1 - 8, 15), color)
        if info:
            y_base = max(min(y2 + 22, frame.shape[0] - 22 * len(info) - 4), 22)
            for k, linea in enumerate(info):
                texto(linea, x1, y_base + 22 * k, (0, 255, 255))
    return frame


def modo_imagen(a):
    import cv2
    from ultralytics import YOLO
    if not Path(a.foto).exists():
        sys.exit(f"No existe la imagen: {a.foto}  (usa la ruta de una foto real de una carta)")
    db = cargar_db(a)
    modelo = YOLO(a.pesos)
    frame = cv2.imread(a.foto)
    conf_pred = a.conf if a.sin_filtro else min(a.conf, 0.25)
    res = modelo.predict(frame, conf=conf_pred, device=dispositivo(), verbose=False)[0]
    print(f"Objetos detectados (raw): {len(res.boxes)}")
    items, _ = procesar(frame, modelo, res, a, True, db)
    cv2.imwrite(a.salida, dibujar(frame, items))
    print(f"Resultado guardado en {a.salida}")
    if not a.sin_ventana:
        cv2.imshow("Resultado (cualquier tecla para cerrar)", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def abrir_camara(a):
    import cv2
    cap = cv2.VideoCapture(a.camara_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("No se pudo abrir la camara. Prueba --camara-id 1 o cierra otras apps que la usen.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.alto)
    return cap


def modo_capturar(a):
    """Guarda fotos con TU camara (ESPACIO=carta, N=negativo sin cartas) para reentrenar."""
    import cv2
    cap = abrir_camara(a)
    Path(a.carpeta).mkdir(exist_ok=True)
    neg_imgs = Path(a.carpeta) / "negativos" / "images"
    neg_lbls = Path(a.carpeta) / "negativos" / "labels"
    neg_imgs.mkdir(parents=True, exist_ok=True)
    neg_lbls.mkdir(parents=True, exist_ok=True)
    n = len(list(Path(a.carpeta).glob("cam_*.jpg")))
    n_neg = len(list(neg_imgs.glob("neg_*.jpg")))
    print(f"Camara a {int(cap.get(3))}x{int(cap.get(4))}.  ESPACIO = carta   N = negativo (sin cartas)   Q = salir")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vista = frame.copy()
        cv2.putText(vista, f"cartas: {n} | negativos: {n_neg}  (ESPACIO=carta, N=fondo, Q=salir)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.imshow("Captura", vista)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == 32:
            n += 1
            cv2.imwrite(str(Path(a.carpeta) / f"cam_{n:04d}.jpg"), frame)
            print(f"  carta guardada {n}")
        elif tecla in (ord("n"), ord("N")):
            n_neg += 1
            cv2.imwrite(str(neg_imgs / f"neg_{n_neg:04d}.jpg"), frame)
            (neg_lbls / f"neg_{n_neg:04d}.txt").write_text("", encoding="utf-8")
            print(f"  negativo guardado {n_neg} (imagen + .txt vacio en {neg_imgs.parent})")
        elif tecla in (ord("q"), ord("Q")):
            break
    cap.release()
    cv2.destroyAllWindows()


def modo_camara(a):
    import cv2
    from ultralytics import YOLO
    db = cargar_db(a)
    modelo = YOLO(a.pesos)
    cap = abrir_camara(a)
    print(f"Camara lista a {int(cap.get(3))}x{int(cap.get(4))}.  P = consultar precios   Q = salir")
    print("Sostén la carta quieta, llenando buena parte de la imagen, y presiona P.")
    buffer, previos, t_prev = deque(maxlen=8), [], 0.0
    conf_pred = a.conf if a.sin_filtro else min(a.conf, 0.25)
    conf_c = a.conf if (a.sin_filtro or a.conf_carta is None) else a.conf_carta
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        nitidez = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        buffer.append((nitidez, frame.copy()))
        res = modelo.predict(frame, conf=conf_pred, device=dispositivo(), verbose=False)[0]
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("p"), ord("P")):
            mejor = max(buffer, key=lambda t: t[0])[1]  # el cuadro mas nitido de los ultimos 8
            print("Consultando precios (cuadro mas nitido)...")
            res_b = modelo.predict(mejor, conf=conf_pred, device=dispositivo(), verbose=False)[0]
            _, previos = procesar(mejor, modelo, res_b, a, True, db)
            t_prev = time.time()
            if not previos:
                print("  No se detecto ninguna carta valida (prueba --conf 0.35 o --sin-filtro para diagnosticar).")
        if previos and time.time() - t_prev > a.vigencia:
            previos = []  # el resultado caduca: no se muestra un precio viejo
        items, infos_frame = procesar(frame, modelo, res, a, False, db, previos)
        vista = dibujar(frame, items)
        filtro_txt = "sin filtro" if a.sin_filtro else f"carta>={conf_c} partes>={a.min_partes}"
        info = f"{Path(a.pesos).parent.parent.name} | {filtro_txt} | cartas: {len(infos_frame)} (raw: {len(res.boxes)})"
        cv2.putText(vista, info, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(vista, info, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("MTG Pricer  (P = precios, Q = salir)", vista)
        if tecla in (ord("q"), ord("Q")):
            break
    cap.release()
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Detector de cartas Magic con precios MTGJSON/TCGplayer")
    sub = p.add_subparsers(dest="modo", required=True)

    pr = sub.add_parser("preparar", help="descargar MTGJSON y crear la base local")
    pr.add_argument("--db", default=DB_LOCAL)
    pr.add_argument("--carpeta-datos", default=CARPETA_DATOS)
    pr.add_argument("--printings", help="ruta a un AllPrintings.sqlite ya descargado")
    pr.add_argument("--precios", help="ruta a un AllPricesToday.json ya descargado")
    pr.add_argument("--idiomas-db", nargs="*", default=["Spanish"],
                    help="idiomas extra de nombres de carta (ej. Spanish French); vacio = solo ingles")
    pr.add_argument("--forzar", action="store_true", help="volver a descargar aunque ya existan")
    pr.add_argument("--borrar-descargas", action="store_true", help="borrar los archivos grandes al terminar")

    e = sub.add_parser("entrenar", help="entrenar YOLO con parada automatica")
    e.add_argument("--data", required=True, help="ruta al data.yaml")
    e.add_argument("--preset", default="base", choices=list(PRESETS))
    e.add_argument("--modelo", default="yolo11s.pt")
    e.add_argument("--epocas", type=int, default=150, help="tope maximo de epocas")
    e.add_argument("--patience", type=int, default=25, help="epocas sin mejora para detener")
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--seed", type=int, default=0, help="semilla; cambiala para medir la variacion entre corridas")

    v = sub.add_parser("evaluar", help="metricas del modelo")
    v.add_argument("--data", required=True)
    v.add_argument("--pesos", required=True)
    v.add_argument("--split", default="val", choices=["val", "test"])

    c = sub.add_parser("comparar", help="tabla resumen de experimentos")
    c.add_argument("--carpeta", default="runs/detect")

    for nombre in ("imagen", "camara"):
        s = sub.add_parser(nombre)
        s.add_argument("--pesos", required=True, help="ruta a best.pt")
        s.add_argument("--conf", type=float, default=0.5)
        s.add_argument("--conf-carta", type=float, default=None,
                       help="confianza minima para la clase Carta (default: igual a --conf)")
        s.add_argument("--min-partes", type=int, default=1,
                       help="minimo de partes internas dentro de una Carta (0 desactiva)")
        s.add_argument("--sin-filtro", action="store_true",
                       help="desactiva el filtro de falsos positivos (muestra detecciones crudas)")
        s.add_argument("--tipo-cambio", type=float, default=None, help="USD->MXN opcional, ej. 18.5")
        s.add_argument("--sin-set", action="store_true", help="ignorar el codigo de edicion")
        s.add_argument("--sin-folio", action="store_true", help="no leer el numero de coleccion")
        s.add_argument("--renombrar", nargs="*", default=[], metavar="VIEJO=NUEVO",
                       help="corrige nombres de clase al detectar, ej: --renombrar Arte=Carta Carta=Arte")
        s.add_argument("--foil", action="store_true", help="mostrar el precio foil en vez del normal")
        s.add_argument("--fuente", default="auto", choices=["auto", "mtgjson", "scryfall"])
        s.add_argument("--db", default=DB_LOCAL)
        s.add_argument("--idiomas", nargs="+", default=["en"],
                       help="idiomas del OCR; para cartas en espanol: --idiomas en es")
        s.add_argument("--ancho-titulo", type=float, default=1.0,
                       help="fraccion del ancho de la caja del titulo a leer (0.85 recorta simbolos de mana)")
        s.add_argument("--debug", action="store_true", help="guarda los recortes en debug_ocr/")
        s.add_argument("--umbral-nombre", type=float, default=80,
                       help="similitud minima (0-100) del nombre leido con el oficial; menos = arriesga mas (def. 80)")
        s.add_argument("--margen-nombre", type=float, default=5,
                       help="ventaja minima sobre la 2a carta parecida; si no, se considera ambigua")
        s.add_argument("--sin-color-rareza", action="store_true",
                       help="no separar rara de mitica por color (usar con la clase fusionada 'rara o mitica')")
        s.add_argument("--margen-rareza", type=float, default=0.15,
                       help="seguridad minima (0-1) para decidir rara vs mitica por color")
        if nombre == "imagen":
            s.add_argument("--foto", required=True)
            s.add_argument("--salida", default="resultado.jpg")
            s.add_argument("--sin-ventana", action="store_true")
        else:
            s.add_argument("--camara-id", type=int, default=0)
            s.add_argument("--ancho", type=int, default=1280)
            s.add_argument("--alto", type=int, default=720)
            s.add_argument("--vigencia", type=float, default=8.0,
                           help="segundos que se muestra un precio antes de caducar")

    cr = sub.add_parser("calibrar-rareza", help="aprende el color de cada rareza con tus etiquetas")
    cr.add_argument("--data", required=True, help="ruta al data.yaml (con las 4 rarezas separadas)")
    cr.add_argument("--salida", default=RAREZA_CAL_RUTA)

    rm = sub.add_parser("remapear", help="fusionar o quitar clases en una copia de la dataset")
    rm.add_argument("--data", required=True)
    rm.add_argument("--salida", default="dataset_v2")
    rm.add_argument("--fusionar", nargs="*", default=[], metavar="VIEJO=NUEVO")
    rm.add_argument("--quitar", nargs="*", default=[])
    rm.add_argument("--renombrar-clase", nargs="*", default=[], metavar="VIEJO=NUEVO")

    au = sub.add_parser("auditar", help="comprobar que las etiquetas coinciden con los nombres de clase")
    au.add_argument("--data", required=True, help="ruta al data.yaml")
    au.add_argument("--pesos", help="opcional: best.pt para comparar los nombres de clase")

    li = sub.add_parser("limpiar", help="quedarse solo con las imagenes del esquema de clases correcto")
    li.add_argument("--data", required=True, help="ruta al data.yaml")
    li.add_argument("--salida", default="dataset_limpio")

    cp = sub.add_parser("capturar", help="tomar fotos con tu camara para reentrenar")
    cp.add_argument("--carpeta", default="capturas")
    cp.add_argument("--camara-id", type=int, default=0)
    cp.add_argument("--ancho", type=int, default=1280)
    cp.add_argument("--alto", type=int, default=720)

    a = p.parse_args()
    if hasattr(a, "renombrar"):
        a.mapa = dict(x.split("=", 1) for x in a.renombrar if "=" in x)
    {"preparar": modo_preparar, "entrenar": modo_entrenar, "evaluar": modo_evaluar,
     "comparar": modo_comparar, "imagen": modo_imagen, "camara": modo_camara,
     "capturar": modo_capturar, "auditar": modo_auditar, "limpiar": modo_limpiar,
     "calibrar-rareza": modo_calibrar_rareza, "remapear": modo_remapear}[a.modo](a)


if __name__ == "__main__":
    main()
