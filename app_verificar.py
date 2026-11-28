"""
PASO 4 - App "Verificar llamada": ¿la voz de la llamada de WhatsApp es REAL o CLONADA?

Como funciona:
  - Escucha lo que SUENA en tu PC (lo que sale por tus parlantes/audifonos), o sea
    la voz de la otra persona en la llamada de WhatsApp Desktop. Tu microfono no entra.
  - Cuando aprietas VERIFICAR escucha 5 segundos, los corta en ventanas de 1 s,
    saca los espectrogramas y se los pasa a la red neuronal entrenada desde cero.
  - Muestra REAL / CLONADA / DUDOSO con el porcentaje.

Uso:
    python app_verificar.py
    python app_verificar.py --simular audio.wav     (demo sin llamada: usa un archivo)
"""
import argparse
import collections
import datetime
import os
import sys
import threading
import time
import wave

import numpy as np

import comun

SR_CAPTURA = 48000        # se captura a 48 kHz y se baja a 16 kHz
SEGUNDOS_VERIFICAR = 5    # cuanto escucha en cada verificacion
SEGUNDOS_MEMORIA = 30     # cuanto audio se guarda en memoria
BLOQUE = 4800             # 0.1 s por bloque
UMBRAL_CLON, UMBRAL_REAL = 0.60, 0.40


# ------------------------- 48 kHz -> 16 kHz ------------------------------------
def _filtro_pasabajos(n=97, corte=7200.0):
    t = np.arange(n) - (n - 1) / 2
    h = np.sinc(2 * corte / SR_CAPTURA * t) * np.hamming(n)
    return (h / h.sum()).astype(np.float32)


_FIR = _filtro_pasabajos()


def bajar_a_16k(audio48):
    """Filtro pasabajos + quedarse con 1 de cada 3 muestras."""
    if len(audio48) < len(_FIR):
        return np.zeros(0, np.float32)
    return np.convolve(audio48, _FIR, mode="same")[::3].astype(np.float32)


# ------------------------- fuentes de audio ------------------------------------
class FuenteSistema:
    """Captura lo que suena en la PC (WASAPI loopback) o una entrada como CABLE Output."""

    def __init__(self, dispositivo):
        self.dispositivo = dispositivo

    def bloques(self, detener):
        import warnings
        import soundcard as sc
        warnings.simplefilter("ignore", sc.SoundcardRuntimeWarning)
        if sys.platform == "win32":          # COM hay que iniciarlo en cada hilo
            import ctypes
            ctypes.windll.ole32.CoInitializeEx(None, 0)
        with self.dispositivo.recorder(samplerate=SR_CAPTURA, blocksize=BLOQUE) as rec:
            while not detener.is_set():
                datos = rec.record(numframes=BLOQUE)
                yield datos.mean(axis=1).astype(np.float32)


class FuenteArchivo:
    """Modo demo: reproduce un archivo como si fuera la llamada (en bucle)."""

    def __init__(self, ruta):
        audio16 = comun.cargar_audio(ruta)
        self.audio = np.repeat(audio16, 3)   # sube a 48 kHz (suficiente para la demo)

    def bloques(self, detener):
        i, siguiente = 0, time.time()
        while not detener.is_set():
            if i + BLOQUE > len(self.audio):
                i = 0
            yield self.audio[i:i + BLOQUE]
            i += BLOQUE
            siguiente += BLOQUE / SR_CAPTURA          # mantiene el ritmo de tiempo real
            time.sleep(max(0.0, siguiente - time.time()))


def listar_dispositivos():
    """[(texto para mostrar, dispositivo)] con el loopback de los parlantes primero."""
    import soundcard as sc
    try:
        por_defecto = sc.default_speaker().name
    except Exception:
        por_defecto = ""
    lista = []
    for m in sc.all_microphones(include_loopback=True):
        loop = getattr(m, "isloopback", False)
        texto = ("[Lo que suena] " if loop else "[Entrada] ") + m.name
        prioridad = 0 if (loop and m.name == por_defecto) else (1 if loop else 2)
        lista.append((prioridad, texto, m))
    lista.sort(key=lambda x: (x[0], x[1]))
    return [(t, m) for _, t, m in lista]


# ------------------------- memoria de audio ------------------------------------
class Memoria:
    """Guarda los ultimos segundos de audio con la hora en que llego cada bloque."""

    def __init__(self):
        self.bloques = collections.deque()
        self.candado = threading.Lock()
        self.nivel = 0.0
        self.error = None

    def agregar(self, bloque):
        ahora = time.time()
        with self.candado:
            self.bloques.append((ahora, bloque))
            while self.bloques and ahora - self.bloques[0][0] > SEGUNDOS_MEMORIA:
                self.bloques.popleft()
        self.nivel = float(np.sqrt((bloque ** 2).mean())) if len(bloque) else 0.0

    def desde(self, t0):
        with self.candado:
            trozos = [b for t, b in self.bloques if t >= t0]
        return np.concatenate(trozos) if trozos else np.zeros(0, np.float32)


def hilo_captura(fuente, memoria, detener):
    try:
        for bloque in fuente.bloques(detener):
            memoria.agregar(bloque)
    except Exception as e:                      # se muestra en la ventana
        memoria.error = f"{type(e).__name__}: {e}"


# ------------------------- el cerebro ------------------------------------------
def analizar(modelo, audio48):
    """Devuelve (veredicto, prob_clonada, n_ventanas) para un trozo de audio a 48 kHz."""
    audio16 = bajar_a_16k(audio48)
    ventanas = comun.cortar_ventanas(audio16)
    if len(ventanas) < 2:
        return "SIN VOZ", None, len(ventanas)
    X = comun.espectrogramas(ventanas)
    prob = modelo(X, training=False).numpy()[:, 0]
    p = float(prob.mean())
    if p >= UMBRAL_CLON:
        return "CLONADA", p, len(ventanas)
    if p <= UMBRAL_REAL:
        return "REAL", p, len(ventanas)
    return "DUDOSO", p, len(ventanas)


def guardar_wav(ruta, audio16):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    pcm = (np.clip(audio16, -1, 1) * 32767).astype(np.int16)
    with wave.open(ruta, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(comun.SR)
        w.writeframes(pcm.tobytes())


# ------------------------- la ventana ------------------------------------------
COLORES = {"REAL": "#1f9d55", "CLONADA": "#d64545", "DUDOSO": "#d69e2e",
           "SIN VOZ": "#718096", "": "#2d3748"}


class App:
    def __init__(self, modelo, simular=None):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.modelo = modelo
        self.memoria = Memoria()
        self.detener = threading.Event()
        self.ocupado = False

        r = self.raiz = tk.Tk()
        r.title("¿Voz real o clonada? - Verificador de llamadas")
        r.configure(bg="#1a202c")
        r.geometry("560x640")
        fuente_t = ("Segoe UI", 11)

        tk.Label(r, text="Verificador de llamadas de WhatsApp", bg="#1a202c", fg="white",
                 font=("Segoe UI", 16, "bold")).pack(pady=(16, 4))
        tk.Label(r, text="Red neuronal convolucional entrenada desde cero", bg="#1a202c",
                 fg="#a0aec0", font=fuente_t).pack()

        marco = tk.Frame(r, bg="#1a202c"); marco.pack(fill="x", padx=20, pady=(14, 4))
        tk.Label(marco, text="Escuchar de:", bg="#1a202c", fg="#e2e8f0", font=fuente_t).pack(anchor="w")
        self.combo = ttk.Combobox(marco, state="readonly", font=fuente_t)
        self.combo.pack(fill="x")
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.iniciar_captura())

        self.barra = ttk.Progressbar(r, maximum=100); self.barra.pack(fill="x", padx=20, pady=6)

        self.boton = tk.Button(r, text="VERIFICAR", command=self.verificar, bg="#3182ce",
                               fg="white", activebackground="#2b6cb0", relief="flat",
                               font=("Segoe UI", 18, "bold"), height=2)
        self.boton.pack(fill="x", padx=20, pady=8)
        r.bind("<space>", lambda e: self.verificar())

        self.continuo = tk.BooleanVar(value=False)
        tk.Checkbutton(r, text="Modo continuo (verifica todo el rato)", variable=self.continuo,
                       bg="#1a202c", fg="#e2e8f0", selectcolor="#2d3748",
                       activebackground="#1a202c", activeforeground="white",
                       font=fuente_t, command=self.verificar).pack()

        self.panel = tk.Frame(r, bg=COLORES[""], height=150); self.panel.pack(fill="x", padx=20, pady=10)
        self.panel.pack_propagate(False)
        self.resultado = tk.Label(self.panel, text="—", bg=COLORES[""], fg="white",
                                  font=("Segoe UI", 34, "bold"))
        self.resultado.pack(expand=True)
        self.detalle = tk.Label(self.panel, text="Aprieta VERIFICAR (o la barra espaciadora)",
                                bg=COLORES[""], fg="white", font=fuente_t)
        self.detalle.pack(pady=(0, 10))

        self.historial = tk.Listbox(r, height=6, bg="#2d3748", fg="#e2e8f0", relief="flat",
                                    font=("Consolas", 10))
        self.historial.pack(fill="both", expand=True, padx=20, pady=4)

        pie = tk.Frame(r, bg="#1a202c"); pie.pack(fill="x", padx=20, pady=(4, 14))
        tk.Label(pie, text="Guardar los últimos 10 s como muestra:", bg="#1a202c",
                 fg="#a0aec0", font=("Segoe UI", 9)).pack(side="left")
        tk.Button(pie, text="REAL", command=lambda: self.guardar("reales"), relief="flat",
                  bg="#276749", fg="white").pack(side="left", padx=4)
        tk.Button(pie, text="CLONADA", command=lambda: self.guardar("clonadas"), relief="flat",
                  bg="#9b2c2c", fg="white").pack(side="left")

        if simular:
            self.dispositivos = [("[Demo] " + os.path.basename(simular), None)]
            self.fuente_demo = FuenteArchivo(simular)
        else:
            self.fuente_demo = None
            try:
                self.dispositivos = listar_dispositivos()
            except Exception as e:
                self.dispositivos = []
                self.memoria.error = f"No pude listar dispositivos de audio: {e}"
        self.combo["values"] = [t for t, _ in self.dispositivos]
        if self.dispositivos:
            self.combo.current(0)
            self.iniciar_captura()

        r.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.refrescar()

    # ---- captura ----
    def iniciar_captura(self):
        self.detener.set()
        self.detener = threading.Event()
        self.memoria.error = None
        if self.fuente_demo:
            fuente = self.fuente_demo
        else:
            fuente = FuenteSistema(self.dispositivos[self.combo.current()][1])
        threading.Thread(target=hilo_captura, args=(fuente, self.memoria, self.detener),
                         daemon=True).start()

    def refrescar(self):
        """Actualiza la barrita de volumen 10 veces por segundo."""
        nivel = self.memoria.nivel
        db = 20 * np.log10(nivel + 1e-6)
        if not self.ocupado:
            self.barra["value"] = float(np.clip((db + 60) / 60 * 100, 0, 100))
        if self.memoria.error:
            self.mostrar("", "Error de audio", self.memoria.error)
        self.memoria.nivel *= 0.8
        self.raiz.after(100, self.refrescar)

    # ---- verificar ----
    def verificar(self):
        if self.ocupado:
            return
        self.ocupado = True
        self.t0 = time.time()
        self.boton.config(state="disabled", text="Escuchando...")
        self.cuenta()

    def cuenta(self):
        pasado = time.time() - self.t0
        self.barra["value"] = min(100, pasado / SEGUNDOS_VERIFICAR * 100)
        if pasado < SEGUNDOS_VERIFICAR:
            self.raiz.after(50, self.cuenta)
            return
        audio = self.memoria.desde(self.t0)
        threading.Thread(target=self.trabajo, args=(audio,), daemon=True).start()

    def trabajo(self, audio):
        try:
            veredicto, p, n = analizar(self.modelo, audio)
        except Exception as e:
            veredicto, p, n = "", None, 0
            self.memoria.error = f"{type(e).__name__}: {e}"
        self.raiz.after(0, self.terminar, veredicto, p, n)

    def terminar(self, veredicto, p, n):
        if veredicto == "SIN VOZ":
            self.mostrar(veredicto, "SIN VOZ", "No escuché voz. ¿Está sonando la llamada por este dispositivo?")
        elif veredicto:
            confianza = p if veredicto == "CLONADA" else (1 - p if veredicto == "REAL" else max(p, 1 - p))
            self.mostrar(veredicto, veredicto,
                         f"Prob. de clonada: {p * 100:.0f} %   |   confianza {confianza * 100:.0f} %   |   {n} ventanas")
            hora = datetime.datetime.now().strftime("%H:%M:%S")
            self.historial.insert(0, f"{hora}  {veredicto:8s} p(clon)={p:.2f}  ventanas={n}")
        self.ocupado = False
        self.boton.config(state="normal", text="VERIFICAR")
        if self.continuo.get():
            self.raiz.after(300, self.verificar)

    def mostrar(self, clave, titulo, detalle):
        color = COLORES.get(clave, COLORES[""])
        for w in (self.panel, self.resultado, self.detalle):
            w.config(bg=color)
        self.resultado.config(text=titulo)
        self.detalle.config(text=detalle, wraplength=500)

    # ---- guardar muestras de llamada para re-entrenar ----
    def guardar(self, clase):
        audio = bajar_a_16k(self.memoria.desde(time.time() - 10))
        if len(audio) < comun.SR:
            self.mostrar("", "Nada que guardar", "Todavía no hay audio en memoria.")
            return
        nombre = datetime.datetime.now().strftime("llamada_%Y%m%d_%H%M%S.wav")
        ruta = os.path.join("capturas", clase, nombre)
        guardar_wav(ruta, audio)
        self.historial.insert(0, f"Guardado {ruta}")

    def cerrar(self):
        self.detener.set()
        self.raiz.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="modelo_voz.keras")
    ap.add_argument("--simular", help="archivo de audio para la demo sin llamada")
    a = ap.parse_args()
    if not os.path.exists(a.modelo):
        raise SystemExit(f"No encuentro {a.modelo}. Primero corre 1_preparar_datos.py y 2_entrenar.py")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from tensorflow import keras
    print("Cargando la red neuronal...")
    modelo = keras.models.load_model(a.modelo)
    modelo(np.zeros((1,) + comun.FORMA_ENTRADA, np.float32), training=False)   # calentar
    App(modelo, a.simular).raiz.mainloop()


if __name__ == "__main__":
    main()
