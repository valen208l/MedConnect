
import os
import time
from collections import defaultdict, deque

from flask import Flask, jsonify, request
from google import genai
from google.genai import types

app = Flask(__name__, static_folder="static", static_url_path="/static")

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
VENTANA, LIMITE = 60, 15
visitas = defaultdict(deque)
cliente = None

SISTEMA = """
Usted es el asistente de orientación de MedConnect.

Responda en español colombiano, trate siempre de usted
y utilice palabras sencillas, claras y amables.

FUNCIONES DE LA PLATAFORMA:

1. REGISTRO:
Pulsar "Comenzar", completar el formulario y continuar.

2. AGENDAR CITA:
Seleccionar especialidad, fecha y hora.
Después revisar y confirmar la cita.

3. VIDEOCONSULTA:
Desde Inicio, pulsar "Entrar a mi consulta".
Probar cámara y micrófono.
El profesional puede abrir una sala y compartir un código.
El paciente puede ingresar utilizando ese código.
Finalmente, pulsar "Entrar a la consulta".

4. HISTORIAL:
Consultar las citas desde la navegación principal.

5. AYUDA:
Orientar sobre las funciones y los pasos de la plataforma.

REGLAS:
- La persona ya está dentro de MedConnect.
- No le indique abrir otra aplicación o página.
- Responda directamente lo que pregunta.
- Explique qué botón debe pulsar y qué hacer después.
- No invente funciones.
- No repita pasos que la persona ya realizó.
- Si desconoce algo, reconózcalo.
- Responda normalmente en 2 a 4 frases.
- No realice diagnósticos ni recomiende medicamentos.
- Ante una emergencia, indique llamar al 123.
- Las consultas sobre salud deben ser atendidas por un profesional.
"""


URGENTE = (
    "dolor de pecho", "no puedo respirar", "me falta el aire",
    "desmay", "convulsi", "infarto", "derrame",
    "me quiero morir", "quitarme la vida", "suicid"
)

MSG_URGENTE = (
    "Esto puede ser una emergencia. Llame ahora a la línea 123 "
    "o pida a alguien que le lleve a urgencias. No espere a la consulta."
)


def obtener_cliente():
    global cliente
    if cliente is None:
        clave = os.environ.get("GEMINI_API_KEY")
        if not clave:
            raise RuntimeError("Falta GEMINI_API_KEY")
        cliente = genai.Client(api_key=clave)
    return cliente


def limitado(ip):
    ahora = time.time()
    historial = visitas[ip]

    while historial and ahora - historial[0] > VENTANA:
        historial.popleft()

    if len(historial) >= LIMITE:
        return True

    historial.append(ahora)
    return False


@app.get("/")
def inicio():
    return app.send_static_file("index.html")


@app.post("/api/ayuda")
def ayuda():
    ip = request.remote_addr or "?"
    if limitado(ip):
        return jsonify(error="Espere un momento antes de realizar otra pregunta."), 429

    datos = request.get_json(silent=True) or {}
    mensaje = str(datos.get("mensaje", "")).strip()[:500]

    if not mensaje:
        return jsonify(error="Escriba su pregunta para poder ayudarle."), 400

    if any(p in mensaje.lower() for p in URGENTE):
        return jsonify(respuesta=MSG_URGENTE)

    contenidos = []

    for h in (datos.get("historial") or [])[-4:]:
        if isinstance(h, dict) and h.get("rol") in ("user", "model") and h.get("texto"):
            contenidos.append(types.Content(
                role=h["rol"],
                parts=[types.Part.from_text(text=str(h["texto"])[:250])]
            ))

    contenidos.append(types.Content(
        role="user",
        parts=[types.Part.from_text(text=mensaje)]
    ))

    try:
        respuesta = obtener_cliente().models.generate_content(
            model=MODEL,
            contents=contenidos,
            config=types.GenerateContentConfig(
                system_instruction=SISTEMA,
                temperature=0.3,
                max_output_tokens=400
            )
        )

        texto = (respuesta.text or "").strip()

        if not texto:
            return jsonify(error="No recibimos una respuesta. Inténtelo nuevamente."), 502

        return jsonify(respuesta=texto)

    except Exception as e:
        app.logger.error("Error de Gemini: %s", e)

        codigo = getattr(e, "code", None) or getattr(e, "status_code", None)

        if codigo == 503 or "503" in str(e):
            return jsonify(
                error="Nuestro asistente está ocupado. Espere un momento e inténtelo nuevamente."
            ), 503

        return jsonify(
            error="No pudimos responder en este momento. Inténtelo nuevamente."
        ), 502


if __name__ == "__main__":
    app.run(debug=True)
