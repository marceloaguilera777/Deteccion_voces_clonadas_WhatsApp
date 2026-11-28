"""
comun.py - Funciones compartidas por todos los scripts del proyecto 2.

Aqui vive todo lo que tiene que ser IDENTICO al entrenar y al usar el modelo:
  1. Como se lee un audio (cualquier formato de WhatsApp) -> 16 kHz mono.
  2. Como se corta en ventanas de 1 segundo y se botan los silencios.
  3. Como se convierte cada ventana en un espectrograma log-mel (la "foto"
     que mira la red neuronal). Esta hecho a mano con numpy, sin librosa.
"""
import os
import re
import subprocess
import tempfile

import numpy as np

# ----------------------------- parametros globales -----------------------------
SR = 16000            # frecuencia de muestreo (Hz)
VENTANA_S = 1.0       # cada ejemplo dura 1 segundo
SALTO_S = 0.5         # las ventanas se solapan 50 %
N_FFT = 512           # tamano de la FFT
LARGO_TRAMA = 400     # 25 ms por trama
SALTO_TRAMA = 160     # 10 ms entre tramas
N_MELS = 64           # bandas mel (alto de la "foto")
F_MIN, F_MAX = 50.0, 7600.0
N_TRAMAS = 1 + (int(SR * VENTANA_S) - LARGO_TRAMA) // SALTO_TRAMA   # 98 tramas
FORMA_ENTRADA = (N_TRAMAS, N_MELS, 1)

EXTENSIONES = (".wav", ".mp3", ".mpeg", ".mp4", ".m4a", ".aac", ".ogg", ".opus",
               ".flac", ".wma", ".webm", ".3gp", ".amr")

CLASES = ["real", "clonada"]     # etiqueta 0 = real, 1 = clonada


# ----------------------------- lectura de audio --------------------------------
def _ffmpeg():
    """Devuelve la ruta de ffmpeg (viene incluido en el paquete imageio-ffmpeg)."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"   # si ya lo tienes instalado en el sistema


def cargar_audio(ruta, simular_llamada=False, bitrate="16k"):
    """
    Lee CUALQUIER audio y lo devuelve como float32 mono a 16 kHz (entre -1 y 1).

    simular_llamada=True lo recomprime con el codec Opus en modo voz (el mismo
    que usa WhatsApp en las llamadas) para que la red tambien vea audio con esa
    calidad. Se aplica igual a voces reales y clonadas.
    """
    exe = _ffmpeg()
    silencio = dict(stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if simular_llamada:
        tmp = tempfile.NamedTemporaryFile(suffix=".ogg", delete=False)
        tmp.close()
        try:
            r = subprocess.run([exe, "-y", "-v", "error", "-i", ruta, "-ac", "1",
                                "-ar", "16000", "-c:a", "libopus", "-b:a", bitrate,
                                "-application", "voip", tmp.name], **silencio)
            if r.returncode != 0:
                raise RuntimeError("ffmpeg no pudo recomprimir " + ruta)
            return cargar_audio(tmp.name)
        finally:
            if os.path.exists(tmp.name):
                os.remove(tmp.name)
    r = subprocess.run([exe, "-v", "error", "-i", ruta, "-f", "f32le", "-ac", "1",
                        "-ar", str(SR), "-"], **silencio)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg no pudo leer " + ruta)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def listar_audios(carpeta):
    """Todos los audios dentro de una carpeta (incluye subcarpetas)."""
    rutas = []
    for raiz, _, archivos in os.walk(carpeta):
        for a in sorted(archivos):
            if a.lower().endswith(EXTENSIONES):
                rutas.append(os.path.join(raiz, a))
    return sorted(rutas)


_RUIDO_NOMBRE = {"xtts", "clon", "clone", "clonada", "clonado", "real", "reales",
                 "chat", "whatsapp", "audio", "ptt", "voz", "ref", "referencia",
                 "prueba", "wa", "f5"}


def hablante_de(ruta, raiz):
    """
    Adivina de QUIEN es la voz a partir del nombre del archivo.
      audios/reales/andreu.mpeg        -> andreu
      audios/clon_xtts/xtts_andreu_3.wav -> andreu
      audios/reales/Marco/nota1.opus   -> marco   (si hay subcarpeta, manda ella)
    Sirve para separar entrenamiento/validacion POR PERSONA (sin trampa).
    """
    rel = os.path.relpath(ruta, raiz)
    partes = rel.split(os.sep)
    if len(partes) > 1:
        return partes[0].strip().lower()
    nombre = os.path.splitext(partes[-1])[0].lower()
    for t in re.split(r"[^a-záéíóúñ]+", nombre):
        if t and t not in _RUIDO_NOMBRE:
            return t
    return nombre


# ----------------------------- ventanas ----------------------------------------
def cortar_ventanas(audio, umbral_rel=0.15, umbral_abs=0.003):
    """
    Corta el audio en ventanas de 1 s (salto 0.5 s) y descarta las que son
    silencio. Devuelve un arreglo (n_ventanas, 16000).
    """
    n = int(SR * VENTANA_S)
    salto = int(SR * SALTO_S)
    if len(audio) < n:
        return np.zeros((0, n), np.float32)
    inicios = range(0, len(audio) - n + 1, salto)
    v = np.stack([audio[i:i + n] for i in inicios]).astype(np.float32)
    rms = np.sqrt((v ** 2).mean(axis=1))
    limite = max(umbral_abs, umbral_rel * np.percentile(rms, 95))
    return v[rms > limite]


# ----------------------------- espectrograma log-mel ---------------------------
def _hz_a_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_a_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _banco_mel():
    """Matriz (N_FFT/2+1, N_MELS) de filtros triangulares en escala mel."""
    puntos = _mel_a_hz(np.linspace(_hz_a_mel(F_MIN), _hz_a_mel(F_MAX), N_MELS + 2))
    frec = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    banco = np.zeros((len(frec), N_MELS), np.float32)
    for m in range(N_MELS):
        izq, cen, der = puntos[m], puntos[m + 1], puntos[m + 2]
        sube = (frec - izq) / (cen - izq)
        baja = (der - frec) / (der - cen)
        banco[:, m] = np.maximum(0.0, np.minimum(sube, baja))
    return banco


_BANCO = _banco_mel()
_HANN = np.hanning(LARGO_TRAMA).astype(np.float32)
_IDX = (np.arange(LARGO_TRAMA)[None, :] +
        SALTO_TRAMA * np.arange(N_TRAMAS)[:, None])


def espectrogramas(ventanas):
    """
    (n, 16000) muestras -> (n, 98, 64, 1) espectrogramas log-mel normalizados.

    Pasos: partir en tramas de 25 ms -> ventana de Hann -> FFT -> potencia ->
    filtros mel -> logaritmo -> normalizar cada ventana (media 0, desvio 1)
    para que el volumen de la llamada no importe.
    """
    ventanas = np.asarray(ventanas, np.float32)
    if ventanas.ndim == 1:
        ventanas = ventanas[None, :]
    if len(ventanas) == 0:
        return np.zeros((0,) + FORMA_ENTRADA, np.float32)
    tramas = ventanas[:, _IDX] * _HANN                       # (n, 98, 400)
    potencia = np.abs(np.fft.rfft(tramas, N_FFT, axis=-1)) ** 2
    mel = np.log(potencia.astype(np.float32) @ _BANCO + 1e-6)  # (n, 98, 64)
    media = mel.mean(axis=(1, 2), keepdims=True)
    desvio = mel.std(axis=(1, 2), keepdims=True) + 1e-6
    return ((mel - media) / desvio)[..., None].astype(np.float32)
