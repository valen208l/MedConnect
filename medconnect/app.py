import os
import time
import re
import uuid
import sqlite3
from pathlib import Path
from collections import defaultdict, deque

from flask import Flask, jsonify, request, send_file
from werkzeug.utils import secure_filename
from google import genai
from google.genai import types

app = Flask(__name__, static_folder="static", static_url_path="/static")

# Los archivos se guardan en el directorio indicado por Render o, por defecto,
# en /tmp. En el plan gratuito de Render, /tmp no es almacenamiento permanente.
UPLOAD_DIR = Path(os.environ.get("MEDCONNECT_UPLOAD_DIR", "/tmp/medconnect_uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = UPLOAD_DIR / "documentos.sqlite3"
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024 + 128 * 1024

ALLOWED_EXTENSIONS = {"pdf", "jpg", "jpeg", "png"}
ALLOWED_MIME_TYPES = {"application/pdf", "image/jpeg", "image/png"}


def conectar_bd_documentos():
    conexion = sqlite3.connect(DB_PATH)
    conexion.row_factory = sqlite3.Row
    return conexion


def preparar_bd_documentos():
    with conectar_bd_documentos() as conexion:
        conexion.execute("""
            CREATE TABLE IF NOT EXISTS documentos (
                id TEXT PRIMARY KEY,
                usuario_id TEXT NOT NULL,
                nombre TEXT NOT NULL,
                nombre_guardado TEXT NOT NULL,
                tamano INTEGER NOT NULL,
                mime TEXT NOT NULL,
                creado REAL NOT NULL
            )
        """)
        conexion.execute("CREATE INDEX IF NOT EXISTS idx_documentos_usuario ON documentos(usuario_id)")


preparar_bd_documentos()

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


# --------------------------------------------------------------------
# ARCHIVOS MÉDICOS: carga, listado y descarga para el historial y la cita.
# No modifica ni interviene en el funcionamiento del asistente Gemini.
# --------------------------------------------------------------------

def validar_usuario_id(valor):
    return bool(valor and re.fullmatch(r"[A-Za-z0-9_-]{12,100}", valor))


def serializar_documento(fila):
    return {
        "id": fila["id"],
        "nombre": fila["nombre"],
        "tamano": fila["tamano"],
        "mime": fila["mime"],
        "creado": fila["creado"],
    }


@app.post("/api/documentos")
def subir_documento():
    archivo = request.files.get("archivo")
    usuario_id = (request.form.get("usuario_id") or "").strip()

    if not validar_usuario_id(usuario_id):
        return jsonify(error="No pudimos identificar su espacio de archivos. Recargue la página e inténtelo nuevamente."), 400
    if not archivo or not archivo.filename:
        return jsonify(error="Seleccione un archivo antes de continuar."), 400

    nombre_original = secure_filename(archivo.filename)
    extension = nombre_original.rsplit(".", 1)[-1].lower() if "." in nombre_original else ""
    mime = (archivo.mimetype or "").lower()
    if extension not in ALLOWED_EXTENSIONS or mime not in ALLOWED_MIME_TYPES:
        return jsonify(error="Formato no permitido. Puede subir archivos PDF, JPG o PNG."), 400

    contenido = archivo.read(5 * 1024 * 1024 + 1)
    if not contenido:
        return jsonify(error="El archivo está vacío. Seleccione otro archivo, por favor."), 400
    if len(contenido) > 5 * 1024 * 1024:
        return jsonify(error="El archivo supera el tamaño máximo de 5 MB."), 413

    documento_id = uuid.uuid4().hex
    nombre_guardado = f"{documento_id}.{extension}"
    ruta = UPLOAD_DIR / nombre_guardado
    try:
        ruta.write_bytes(contenido)
        with conectar_bd_documentos() as conexion:
            conexion.execute(
                "INSERT INTO documentos (id, usuario_id, nombre, nombre_guardado, tamano, mime, creado) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (documento_id, usuario_id, nombre_original, nombre_guardado, len(contenido), mime, time.time())
            )
    except Exception:
        try:
            ruta.unlink(missing_ok=True)
        except Exception:
            pass
        app.logger.exception("No fue posible guardar el documento")
        return jsonify(error="No pudimos guardar el archivo en este momento. Inténtelo nuevamente."), 500

    documento = {
        "id": documento_id,
        "nombre": nombre_original,
        "tamano": len(contenido),
        "mime": mime,
        "creado": time.time(),
    }
    return jsonify(documento=documento, mensaje="Archivo agregado correctamente."), 201


@app.get("/api/documentos")
def listar_documentos():
    usuario_id = (request.args.get("usuario_id") or "").strip()
    if not validar_usuario_id(usuario_id):
        return jsonify(error="No pudimos identificar su espacio de archivos."), 400
    with conectar_bd_documentos() as conexion:
        filas = conexion.execute(
            "SELECT id, nombre, tamano, mime, creado FROM documentos WHERE usuario_id = ? ORDER BY creado DESC",
            (usuario_id,)
        ).fetchall()
    return jsonify(documentos=[serializar_documento(fila) for fila in filas])


@app.get("/api/documentos/<documento_id>")
def descargar_documento(documento_id):
    usuario_id = (request.args.get("usuario_id") or "").strip()
    if not validar_usuario_id(usuario_id):
        return jsonify(error="No tiene permiso para consultar este archivo."), 403
    with conectar_bd_documentos() as conexion:
        fila = conexion.execute(
            "SELECT * FROM documentos WHERE id = ? AND usuario_id = ?",
            (documento_id, usuario_id)
        ).fetchone()
    if not fila:
        return jsonify(error="No encontramos el documento solicitado."), 404
    ruta = UPLOAD_DIR / fila["nombre_guardado"]
    if not ruta.is_file():
        return jsonify(error="El archivo ya no está disponible. Puede que el almacenamiento temporal se haya reiniciado."), 410
    return send_file(
        ruta,
        mimetype=fila["mime"],
        as_attachment=False,
        download_name=fila["nombre"],
        conditional=True,
        max_age=0
    )


@app.errorhandler(413)
def archivo_demasiado_grande(_error):
    return jsonify(error="El archivo supera el tamaño permitido. Seleccione uno de máximo 5 MB."), 413


if __name__ == "__main__":
    app.run(debug=True)

