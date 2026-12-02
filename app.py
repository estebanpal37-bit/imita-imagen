import os, urllib.request
MODELO_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
if not os.path.exists("face_landmarker.task"):
    urllib.request.urlretrieve(MODELO_URL, "face_landmarker.task")


## Paso 2. Constantes (todos los números ajustables están aquí)
import time, json, random
from collections import deque
import numpy as np
import pandas as pd
import cv2
import gradio as gr
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODELO = "face_landmarker.task"
ANCHO_PROCESO = 256      # se achica la imagen a este ancho para que no se trabe
CALIB_FRAMES = 15        # cuadros usados para calibrar (cara neutra)
VENTANA = 3              # cuántos puntajes recientes se promedian
ACIERTO_PCT = 80         # parecido mínimo (%) para contar el acierto
FRAMES_SEGUIDOS = 3      # cuadros seguidos con ese parecido para contar el acierto
SEGUNDOS_RONDA = 15      # tiempo máximo por ronda
REPETICIONES = 1        # veces que sale cada emoción (1 = sin repetir)
PAUSA_SEGUNDOS = 3       # pausa antes de cada ronda (para ver el resultado y prepararse)
EMOCIONES = ["feliz", "sorpresa", "tristeza", "enojo"]
RONDAS = len(EMOCIONES) * REPETICIONES
TOP_GESTOS = 2           # de los gestos de cada emoción, se promedian los 2 más fuertes
ICONO = {"feliz": "😀", "sorpresa": "😮", "tristeza": "😢", "enojo": "😠"}

# DICCIONARIO 1: gestos de la cara que se miden para cada emoción
FORMULAS = {
    "feliz":    ["mouthSmileLeft", "mouthSmileRight"],
    "sorpresa": ["jawOpen", "eyeWideLeft", "eyeWideRight", "browInnerUp"],
    "tristeza": ["mouthFrownLeft", "mouthFrownRight", "mouthShrugLower", "browInnerUp", "mouthPressLeft", "mouthPressRight"],
    "enojo":    ["browDownLeft", "browDownRight", "noseSneerLeft", "noseSneerRight", "eyeSquintLeft", "eyeSquintRight", "mouthPressLeft", "mouthPressRight"],
}
# DICCIONARIO 2: fuerza del gesto necesaria para llegar al 100 % de parecido
UMBRALES = {"feliz": 0.30, "sorpresa": 0.35, "tristeza": 0.15, "enojo": 0.18}
# Niveles: mientras más alto, más sutil puede ser el gesto (umbral más bajo)
FACTOR_NIVEL = {1: 1.0, 2: 0.75, 3: 0.5}
# DICCIONARIO 3: cara de la meta (sonrisa, boca abierta, cejas, ojos)
PLANTILLA = {
    "feliz":    dict(s=0.9,  a=0.0, c=0.2, o=0.2),
    "sorpresa": dict(s=0.0,  a=0.8, c=0.9, o=1.0),
    "tristeza": dict(s=-0.8, a=0.0, c=0.5, o=0.2),
    "enojo":    dict(s=-0.4, a=0.0, c=-0.9, o=0.1),
}

## Paso 3. Detector de rostro de MediaPipe
opciones = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODELO),
    output_face_blendshapes=True,   # puntaje de 0 a 1 por cada gesto
    num_faces=1,
    running_mode=vision.RunningMode.IMAGE,
)
detector = vision.FaceLandmarker.create_from_options(opciones)

def limitar(x, a=-1.0, b=1.0):
    return max(a, min(b, x))

def leer_cara(frame):
    """Devuelve (puntajes por emoción, datos para dibujar la cara) o (None, None)."""
    alto, ancho = frame.shape[:2]
    if ancho > ANCHO_PROCESO:                       # imagen pequeña = más rápido
        frame = cv2.resize(frame, (ANCHO_PROCESO, int(alto * ANCHO_PROCESO / ancho)))
    imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
    res = detector.detect(imagen)
    if not res.face_blendshapes:
        return None, None
    g = {x.category_name: x.score for x in res.face_blendshapes[0]}
    puntajes = {e: float(np.mean(sorted([g[n] for n in nombres], reverse=True)[:TOP_GESTOS])) for e, nombres in FORMULAS.items()}
    sonrie = (g["mouthSmileLeft"] + g["mouthSmileRight"]) / 2
    frunce = (g["mouthFrownLeft"] + g["mouthFrownRight"]) / 2
    ceja_baja = (g["browDownLeft"] + g["browDownRight"]) / 2
    ojos = (g["eyeWideLeft"] + g["eyeWideRight"]) / 2
    cara = dict(s=limitar(sonrie * 1.2 - frunce * 2.0), a=limitar(g["jawOpen"], 0, 1),
                c=limitar(g["browInnerUp"] * 2 - ceja_baja * 2), o=limitar(ojos * 2, 0, 1))
    return puntajes, cara

## Paso 4. Dibujo de la pantalla (caritas, barra y estrellas)
def cara_svg(c):
    """Dibuja una carita simple según sonrisa (s), boca (a), cejas (c) y ojos (o)."""
    r = 6 + 5 * c["o"]
    ceja = 32 - 8 * c["c"]
    if c["a"] > 0.2:
        boca = f'<ellipse cx="60" cy="84" rx="13" ry="{4 + c["a"] * 18}" fill="#3a2a1a"/>'
    else:
        boca = (f'<path d="M 38 80 Q 60 {80 + 30 * c["s"]} 82 80" stroke="#3a2a1a" '
                f'stroke-width="5" fill="none" stroke-linecap="round"/>')
    return (f'<svg width="110" height="110" viewBox="0 0 120 120"><circle cx="60" cy="60" r="52" fill="#ffd166"/>'
            f'<circle cx="42" cy="52" r="{r}" fill="#3a2a1a"/><circle cx="78" cy="52" r="{r}" fill="#3a2a1a"/>'
            f'<line x1="32" y1="{ceja}" x2="52" y2="{ceja}" stroke="#3a2a1a" stroke-width="4" stroke-linecap="round"/>'
            f'<line x1="68" y1="{ceja}" x2="88" y2="{ceja}" stroke="#3a2a1a" stroke-width="4" stroke-linecap="round"/>'
            f'{boca}</svg>')

def estrellas(pct):
    n = 3 if pct >= 100 else 2 if pct >= 70 else 1 if pct >= 40 else 0
    return "★" * n + "☆" * (3 - n), n

def panel(titulo, meta=None, tu=None, pct=0, aviso=""):
    caja = "background:#1b2a47;border-radius:12px;padding:10px;text-align:center;flex:1"
    cuerpo = ""
    if meta is not None:
        cuerpo = (f'<div style="display:flex;gap:12px;margin-top:10px">'
                  f'<div style="{caja}"><div style="color:#8fa3c8;font-weight:bold">Meta</div>{cara_svg(meta)}</div>'
                  f'<div style="{caja}"><div style="color:#8fa3c8;font-weight:bold">Tú</div>{cara_svg(tu) if tu else ""}</div></div>'
                  f'<div style="display:flex;justify-content:space-between;margin-top:12px;color:#fff">'
                  f'<span>Parecido</span><b style="color:#ffb703;font-size:20px">{int(pct)} %</b></div>'
                  f'<div style="background:#16233d;border-radius:8px;height:14px"><div style="background:#2ec4b6;'
                  f'height:14px;border-radius:8px;width:{min(100, pct)}%"></div></div>'
                  f'<div style="text-align:center;font-size:34px;color:#ffb703;margin-top:6px">{estrellas(pct)[0]}</div>')
    return (f'<div style="background:#0a1226;border:2px solid #2f6fd6;border-radius:6px;padding:16px;'
            f'font-family:sans-serif;color:#fff"><div style="text-align:center;font-size:26px;font-weight:bold">{titulo}</div>'
            f'{cuerpo}<div style="text-align:center;margin-top:8px;color:#9fe3c8;font-size:18px">{aviso}</div></div>')

def panel_final(s):
    """Pantalla de resumen al terminar la partida."""
    ok = sum(r["acierto"] for r in s.resultados)
    est = sum(r["estrellas"] for r in s.resultados)
    pr = getattr(s, "pregunta", None)
    analisis = (f'Le costó más: <b>{ICONO[pr["mas_dificil"]]} {pr["mas_dificil"]}</b> · '
                f'Le salió mejor: <b>{ICONO[pr["mas_facil"]]} {pr["mas_facil"]}</b>') if pr else ""
    filas = "".join(
        f'<tr><td>{r["intento"]}</td><td>{ICONO[r["emocion"]]} {r["emocion"]}</td>'
        f'<td>{"✅" if r["acierto"] else "💪"}</td>'
        f'<td style="color:#ffb703">{"★" * r["estrellas"]}{"☆" * (3 - r["estrellas"])}</td></tr>'
        for r in s.resultados)
    return ('<div style="background:#0a1226;border:2px solid #2f6fd6;border-radius:6px;padding:16px;'
            'font-family:sans-serif;color:#fff;text-align:center">'
            '<div style="font-size:28px;font-weight:bold">¡Terminaste! 🎉</div>'
            f'<div style="font-size:22px;margin-top:8px">Aciertos: <b style="color:#2ec4b6">{ok} de {len(s.resultados)}</b></div>'
            f'<div style="font-size:26px;color:#ffb703">★ {est} de {3 * len(s.resultados)}</div>'
            '<table style="width:100%;margin-top:10px;color:#fff;border-collapse:collapse" cellpadding="5">'
            '<tr style="color:#8fa3c8"><th>Ronda</th><th>Emoción</th><th>Resultado</th><th>Estrellas</th></tr>'
            f'{filas}</table>'
            f'<div style="margin-top:10px;font-size:18px">{analisis}</div>'
            '<div style="margin-top:12px;color:#9fe3c8;font-size:18px">Pulsa «Jugar de nuevo» para repetir</div></div>')

## Paso 5. Estado de la partida (aquí van las estructuras de datos)
class Sesion:
    def __init__(self):
        self.fase = "espera"                  # espera -> calibrando -> jugando -> fin
        self.calibracion = []                 # LISTA: puntajes de la cara neutra
        self.base = {}                        # DICCIONARIO: cara neutra de cada emoción
        self.ventana = deque(maxlen=VENTANA)  # COLA (deque): últimos puntajes para promediar
        self.pila = []                        # PILA: emociones pendientes (se saca con pop)
        self.objetivo = None
        self.nivel = 1
        self.inicio = 0.0
        self.seguidos = 0
        self.maximo = 0.0                     # mayor parecido (%) de la ronda
        self.resultados = []                  # LISTA: una fila de métricas por intento
        self.aviso = ""
        self.aviso_hasta = 0.0
        self.json = None
        self.pregunta = None                  # respuesta a la pregunta útil del análisis
        self.cuadros = 0                      # cuántos cuadros ha recibido de la cámara

S = Sesion()   # la partida actual (una sola, así no se pierde entre cuadros)

def armar_pila():
    """Cada emoción sale la misma cantidad de veces, mezcladas y sin repetir seguidas."""
    while True:
        lista = EMOCIONES * REPETICIONES
        random.shuffle(lista)
        if all(lista[i] != lista[i + 1] for i in range(len(lista) - 1)):
            return lista

def iniciar():
    global S
    S = Sesion()
    S.fase = "calibrando"
    return panel("Calibrando", aviso="Pon cara neutra (sin gestos) y mira a la cámara"), None

def siguiente_ronda(s):
    if not s.pila:
        s.fase = "fin"
        return
    s.objetivo = s.pila.pop()
    s.nivel = 1 + (len(s.resultados) * 3) // RONDAS
    s.ventana.clear()
    s.seguidos = 0
    s.maximo = 0.0
    s.inicio = time.time() + PAUSA_SEGUNDOS   # la ronda empieza después de una pausa

def guardar_metricas(s):
    df = pd.DataFrame(s.resultados)                       # tabla de intentos
    # Pregunta útil: ¿qué emoción le costó más a la persona? (se compara el parecido promedio)
    por_emocion = df.groupby("emocion")["parecido_max"].mean().round(1)
    s.pregunta = {"pregunta": "¿Qué emoción le costó más?",
                  "mas_dificil": str(por_emocion.idxmin()), "mas_facil": str(por_emocion.idxmax()),
                  "parecido_promedio": {k: float(v) for k, v in por_emocion.items()}}
    s.json = {"intentos": json.loads(df.to_json(orient="records", force_ascii=False)), "analisis": s.pregunta}
    with open("metricas.json", "w", encoding="utf-8") as f:
        json.dump(s.json, f, ensure_ascii=False, indent=2)
    df.to_csv("metricas.csv", index=False)

# SEGUNDO CONTROL: botones para que un adulto o terapeuta marque la emoción o la salte (sin castigo)
def manual(tipo):
    s = S
    if s.fase != "jugando" or time.time() < s.inicio:
        return
    acierto = (tipo == "ok")
    s.resultados.append({"intento": len(s.resultados) + 1, "emocion": s.objetivo, "nivel": s.nivel,
                         "acierto": acierto, "segundos": round(time.time() - s.inicio, 2),
                         "parecido_max": round(s.maximo, 1), "estrellas": 3 if acierto else 1, "manual": True})
    s.aviso = "¡Muy bien! 🎉" if acierto else "¡Vamos con otra!"
    s.aviso_hasta = time.time() + 1.5
    siguiente_ronda(s)
    if s.fase == "fin":
        guardar_metricas(s)

## Paso 6. Lógica del juego (se ejecuta con cada cuadro de la cámara)
def _procesar(frame, s):
    if s is None or frame is None or s.fase == "espera":
        return panel("Imita la emoción", aviso="Pulsa «Empezar»"), s, (s.json if s else None)

    if s.fase == "fin":
        return panel_final(s), s, s.json

    puntajes, cara = leer_cara(frame)
    if puntajes is None:
        return panel("No veo tu cara", aviso="Acércate o mejora la luz"), s, s.json

    if s.fase == "calibrando":                       # guarda cómo es tu cara neutra
        s.calibracion.append(puntajes)
        if len(s.calibracion) >= CALIB_FRAMES:
            s.base = {e: float(np.mean([c[e] for c in s.calibracion])) for e in EMOCIONES}
            s.pila = armar_pila()
            s.fase = "jugando"
            siguiente_ronda(s)
        return panel("Calibrando", aviso=f"{len(s.calibracion)} / {CALIB_FRAMES}"), s, None

    # --- Juego ---
    espera = s.inicio - time.time()
    if espera > 0:   # pausa entre rondas: se ve la meta y una cuenta regresiva
        titulo = f'Imita: <span style="color:#ffb703">{s.objetivo.upper()}</span> {ICONO[s.objetivo]}'
        return panel(titulo, PLANTILLA[s.objetivo], cara, 0, f"{s.aviso} Prepárate... {int(espera) + 1}"), s, s.json
    umbral = UMBRALES[s.objetivo] * FACTOR_NIVEL[s.nivel]
    puntaje = max(0.0, puntajes[s.objetivo] - s.base[s.objetivo])   # se resta la cara neutra
    s.ventana.append(puntaje)
    pct = 100 * min(1.0, float(np.mean(s.ventana)) / umbral)
    s.maximo = max(s.maximo, pct)
    s.seguidos = s.seguidos + 1 if pct >= ACIERTO_PCT else 0
    segundos = time.time() - s.inicio

    if s.seguidos >= FRAMES_SEGUIDOS or segundos >= SEGUNDOS_RONDA:
        acierto = s.seguidos >= FRAMES_SEGUIDOS
        s.resultados.append({"intento": len(s.resultados) + 1, "emocion": s.objetivo, "nivel": s.nivel,
                             "acierto": bool(acierto), "segundos": round(segundos, 2),
                             "parecido_max": round(s.maximo, 1), "estrellas": max(1, estrellas(s.maximo)[1]),
                             "manual": False})
        s.aviso = "¡Muy bien! 🎉" if acierto else "¡Casi! Sigue intentando"
        s.aviso_hasta = time.time() + 1.5
        siguiente_ronda(s)
        pct = 0
        if s.fase == "fin":
            guardar_metricas(s)
            return panel_final(s), s, s.json

    aviso = s.aviso if time.time() < s.aviso_hasta else f"Ronda {len(s.resultados)+1} de {RONDAS} · Nivel {s.nivel}"
    if s.ventana:   # número para ver cuánto está leyendo la cámara (puntaje de tu gesto / lo que se necesita)
        aviso += f" · lectura {float(np.mean(s.ventana)):.2f} de {umbral:.2f}"
    titulo = f'Imita: <span style="color:#ffb703">{s.objetivo.upper()}</span> {ICONO[s.objetivo]}'
    return panel(titulo, PLANTILLA[s.objetivo], cara, pct, aviso), s, s.json

def procesar(frame):
    S.cuadros += 1
    html, _, datos = _procesar(frame, S)
    return html, datos, S.cuadros

with gr.Blocks(title="Imita la emoción") as demo:
    gr.Markdown("# Imita la emoción\n1) Pulsa **Empezar**  2) Cara neutra para calibrar  3) Imita cada emoción.\n"
                "No se guarda video ni fotos, solo números.")
    boton = gr.Button("Empezar / Jugar de nuevo", variant="primary")
    with gr.Row():
        cam = gr.Image(sources=["webcam"], streaming=True, label="Tu cámara", height=300, width=400)
        with gr.Column():
            pantalla = gr.HTML(panel("Imita la emoción", aviso="Pulsa «Empezar»"))
            with gr.Row():
                b_ok = gr.Button("✔ Lograda (la confirma un adulto)")
                b_saltar = gr.Button("⏭ Saltar emoción")
    cuadros = gr.Textbox(label="Cuadros recibidos (si este número no sube, la cámara no está transmitiendo)")
    metricas = gr.JSON(label="Métricas de la sesión")
    boton.click(iniciar, None, [pantalla, metricas])
    b_ok.click(lambda: manual("ok"))
    b_saltar.click(lambda: manual("saltar"))
    cam.stream(procesar, [cam], [pantalla, metricas, cuadros],
               stream_every=0.3, time_limit=900, concurrency_limit=1, show_progress="hidden")

import os
demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 10000)))
