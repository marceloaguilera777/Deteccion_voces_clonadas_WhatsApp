import numpy as np
import imageio_ffmpeg, subprocess

def cargar_audio(ruta):
    """Lee cualquier audio y lo devuelve como numeros a 16 kHz, mono."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    salida = subprocess.run([ffmpeg, "-v", "error", "-i", ruta, "-f", "f32le",
                             "-ac", "1", "-ar", "16000", "-"], stdout=subprocess.PIPE)
    return np.frombuffer(salida.stdout, dtype=np.float32)

def filtros_mel(n_mels=64, n_fft=512, sr=16000, fmin=50, fmax=7600):
    """64 triangulitos que juntan frecuencias como el oido."""
    a_mel = lambda f: 2595 * np.log10(1 + f / 700)
    a_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    bordes = a_hz(np.linspace(a_mel(fmin), a_mel(fmax), n_mels + 2))
    frec = np.linspace(0, sr / 2, n_fft // 2 + 1)
    banco = np.zeros((len(frec), n_mels))
    for m in range(n_mels):
        sube = (frec - bordes[m]) / (bordes[m + 1] - bordes[m])
        baja = (bordes[m + 2] - frec) / (bordes[m + 2] - bordes[m + 1])
        banco[:, m] = np.maximum(0, np.minimum(sube, baja))
    return banco

BANCO = filtros_mel()

def espectrograma_mel(un_segundo):
    """1 segundo de audio -> foto (98, 64) lista para la red."""
    columnas = []
    for i in range(0, len(un_segundo) - 400 + 1, 160):
        trama = un_segundo[i:i + 400] * np.hanning(400)
        columnas.append(np.abs(np.fft.rfft(trama, n=512)) ** 2)
    pot = np.array(columnas)
    mel = np.log(pot @ BANCO + 1e-6)
    return (mel - mel.mean()) / mel.std()