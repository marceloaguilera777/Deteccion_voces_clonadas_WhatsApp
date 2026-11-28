/*
 * cerebro.js - Fourier + red neuronal, escritos a mano en JavaScript.
 * Hace EXACTAMENTE lo mismo que comun.py y modelo_voz.keras, pero dentro del celular.
 */
(function (global) {
  "use strict";

  // ------------------------- FFT (Cooley-Tukey radix-2) -------------------------
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {          // reordenar bits
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {       // mariposas
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const a = i + k, b = a + len / 2;
          const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr; im[a] += ti;
          const ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
        }
      }
    }
  }

  // ------------------------- espectrograma log-mel -------------------------------
  function crearFourier(p) {
    const hzAMel = f => 2595 * Math.log10(1 + f / 700);
    const melAHz = m => 700 * (Math.pow(10, m / 2595) - 1);
    const nBins = p.n_fft / 2 + 1;
    const puntos = [];
    const m0 = hzAMel(p.f_min), m1 = hzAMel(p.f_max);
    for (let i = 0; i < p.n_mels + 2; i++) puntos.push(melAHz(m0 + (m1 - m0) * i / (p.n_mels + 1)));
    const banco = new Float32Array(nBins * p.n_mels);           // [bin][mel]
    for (let b = 0; b < nBins; b++) {
      const f = b * (p.sr / 2) / (nBins - 1);
      for (let m = 0; m < p.n_mels; m++) {
        const sube = (f - puntos[m]) / (puntos[m + 1] - puntos[m]);
        const baja = (puntos[m + 2] - f) / (puntos[m + 2] - puntos[m + 1]);
        banco[b * p.n_mels + m] = Math.max(0, Math.min(sube, baja));
      }
    }
    const hann = new Float32Array(p.largo_trama);
    for (let i = 0; i < p.largo_trama; i++) hann[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (p.largo_trama - 1));

    // 1 s de audio (16000 muestras) -> Float32Array [n_tramas][n_mels] normalizado
    return function espectrograma(ventana) {
      const T = p.n_tramas, M = p.n_mels, out = new Float32Array(T * M);
      const re = new Float64Array(p.n_fft), im = new Float64Array(p.n_fft);
      for (let t = 0; t < T; t++) {
        re.fill(0); im.fill(0);
        const ini = t * p.salto_trama;
        for (let i = 0; i < p.largo_trama; i++) re[i] = ventana[ini + i] * hann[i];
        fft(re, im);                                        // <- transformada de Fourier
        for (let m = 0; m < M; m++) {
          let s = 0;
          for (let b = 0; b < nBins; b++) {
            const w = banco[b * M + m];
            if (w) s += (re[b] * re[b] + im[b] * im[b]) * w;
          }
          out[t * M + m] = Math.log(s + 1e-6);
        }
      }
      let media = 0; for (const v of out) media += v; media /= out.length;
      let varz = 0; for (const v of out) varz += (v - media) * (v - media);
      const desvio = Math.sqrt(varz / out.length) + 1e-6;
      for (let i = 0; i < out.length; i++) out[i] = (out[i] - media) / desvio;
      return out;
    };
  }

  // ------------------------- capas de la CNN -------------------------------------
  // Tensores en formato [alto][ancho][canales] guardados en un Float32Array plano.
  function conv(x, H, W, C, capa) {
    const [kh, kw, cin, cout] = capa.forma, k = capa.kernel;
    const y = new Float32Array(H * W * cout);
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
      const o = (i * W + j) * cout;
      for (let di = 0; di < kh; di++) {
        const ii = i + di - 1; if (ii < 0 || ii >= H) continue;
        for (let dj = 0; dj < kw; dj++) {
          const jj = j + dj - 1; if (jj < 0 || jj >= W) continue;
          const xi = (ii * W + jj) * cin, ki = (di * kw + dj) * cin * cout;
          for (let c = 0; c < cin; c++) {
            const v = x[xi + c]; if (v === 0) continue;
            const kc = ki + c * cout;
            for (let d = 0; d < cout; d++) y[o + d] += v * k[kc + d];
          }
        }
      }
    }
    return [y, H, W, cout];
  }

  function groupnorm(x, H, W, C, capa) {
    const G = capa.grupos, cg = C / G, n = H * W * cg;
    for (let g = 0; g < G; g++) {
      let media = 0;
      for (let p = 0; p < H * W; p++) for (let c = g * cg; c < (g + 1) * cg; c++) media += x[p * C + c];
      media /= n;
      let varz = 0;
      for (let p = 0; p < H * W; p++) for (let c = g * cg; c < (g + 1) * cg; c++) { const d = x[p * C + c] - media; varz += d * d; }
      const inv = 1 / Math.sqrt(varz / n + capa.eps);
      for (let p = 0; p < H * W; p++) for (let c = g * cg; c < (g + 1) * cg; c++)
        x[p * C + c] = (x[p * C + c] - media) * inv * capa.gamma[c] + capa.beta[c];
    }
    return [x, H, W, C];
  }

  function maxpool(x, H, W, C) {
    const h = Math.floor(H / 2), w = Math.floor(W / 2), y = new Float32Array(h * w * C);
    for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) for (let c = 0; c < C; c++) {
      const a = x[((2 * i) * W + 2 * j) * C + c], b = x[((2 * i) * W + 2 * j + 1) * C + c];
      const d = x[((2 * i + 1) * W + 2 * j) * C + c], e = x[((2 * i + 1) * W + 2 * j + 1) * C + c];
      y[(i * w + j) * C + c] = Math.max(a, b, d, e);
    }
    return [y, h, w, C];
  }

  function crearRed(modelo) {
    return function predecir(espec) {           // espec: [98][64] -> prob de clonada
      let x = Float32Array.from(espec), H = modelo.n_tramas, W = modelo.n_mels, C = 1, v = null;
      for (const capa of modelo.capas) {
        if (capa.tipo === "conv") [x, H, W, C] = conv(x, H, W, C, capa);
        else if (capa.tipo === "groupnorm") [x, H, W, C] = groupnorm(x, H, W, C, capa);
        else if (capa.tipo === "relu") { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; }
        else if (capa.tipo === "maxpool") [x, H, W, C] = maxpool(x, H, W, C);
        else if (capa.tipo === "gap") {
          v = new Float32Array(C);
          for (let p = 0; p < H * W; p++) for (let c = 0; c < C; c++) v[c] += x[p * C + c] / (H * W);
        } else if (capa.tipo === "dense") {
          const [nin, nout] = capa.forma, y = new Float32Array(nout);
          for (let o = 0; o < nout; o++) {
            let s = capa.b[o];
            for (let i = 0; i < nin; i++) s += v[i] * capa.W[i * nout + o];
            y[o] = capa.activacion === "relu" ? Math.max(0, s) : 1 / (1 + Math.exp(-s));
          }
          v = y;
        }
      }
      return v[0];
    };
  }

  // ------------------------- ventanas de 1 s sin silencio ------------------------
  function cortarVentanas(audio, sr) {
    const n = sr, salto = sr / 2, ventanas = [], rms = [];
    for (let i = 0; i + n <= audio.length; i += salto) {
      const v = audio.subarray(i, i + n);
      let s = 0; for (let k = 0; k < n; k++) s += v[k] * v[k];
      ventanas.push(v); rms.push(Math.sqrt(s / n));
    }
    if (!ventanas.length) return [];
    const orden = [...rms].sort((a, b) => a - b);
    const pos = 0.95 * (orden.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
    const p95 = orden[lo] + (orden[hi] - orden[lo]) * (pos - lo);
    const limite = Math.max(0.003, 0.15 * p95);
    return ventanas.filter((_, i) => rms[i] > limite);
  }

  global.Cerebro = { crearFourier, crearRed, cortarVentanas };
})(typeof window !== "undefined" ? window : globalThis);
