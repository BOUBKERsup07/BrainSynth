/* Fantôme IRM procédural : coupe axiale de cerveau synthétique en contraste T1 ou T2.
   Purement illustratif — ce n'est PAS une IRM réelle ni une sortie de modèle. */
(function (global) {
  // Intensités relatives par tissu (0 = noir, 1 = blanc)
  const CONTRAST = {
    t1: { bg: 0, scalp: .72, skull: .07, csf: .12, gm: .46, wm: .8, vent: .1 },
    t2: { bg: 0, scalp: .5, skull: .05, csf: .96, gm: .64, wm: .36, vent: .97 },
  };

  function rng(seed) {
    let s = seed >>> 0 || 1;
    return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  }

  // Rayon modulé par une somme de sinusoïdes (gyri / sillons)
  function wavy(rand, n, amp) {
    const terms = Array.from({ length: n }, (_, i) => ({ k: 3 + Math.floor(rand() * (6 + i * 4)), a: amp * (.4 + rand()) / (i + 1), p: rand() * 6.283 }));
    return th => terms.reduce((s, t) => s + t.a * Math.sin(t.k * th + t.p), 0);
  }

  function labels(size, seed) {
    const rand = rng(seed);
    const lobes = wavy(rand, 3, .03);                          // forme globale
    // Gyri : repli haute fréquence ; la substance blanche suit les gyri (« doigts » de SB)
    const folds = Array.from({ length: 3 }, (_, i) => ({ k: 18 + Math.floor(rand() * 10) + i * 9, p: rand() * 6.283, a: .55 / (i + 1) }));
    const fold = th => folds.reduce((s, f) => s + f.a * Math.sin(f.k * th + f.p), 0);   // ≈ [-1, 1]
    // Sillons : fentes de LCR radiales, profondeur aléatoire
    const sulci = Array.from({ length: 44 }, (_, i) => ({ th: (i / 44) * 6.283 + (rand() - .5) * .1, depth: .07 + rand() * .11, w: .012 + rand() * .01 }));
    const out = new Uint8Array(size * size);
    const T = ['bg', 'scalp', 'skull', 'csf', 'gm', 'wm', 'vent'];
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const u = (x / size - .5) * 2, v = (y / size - .5) * 2;
      const ex = u / .76, ey = v / .93;                       // tête ovale (antéro-postérieure)
      const r = Math.hypot(ex, ey), th = Math.atan2(ey, ex);
      const cortex = .855 + lobes(th) * .4, fo = fold(th);
      let t = 'bg';
      if (r < 1) t = 'scalp';
      if (r < .94) t = 'skull';
      if (r < .885) t = 'csf';
      if (r < cortex) t = 'gm';
      if (r < cortex - .09 + fo * .045) t = 'wm';
      // sillons
      if (r < cortex && r > cortex - .2) {
        for (const s of sulci) {
          const d = Math.abs((((th - s.th) % 6.2832) + 9.4248) % 6.2832 - 3.1416);  // distance angulaire dans [0, π]
          if (d * r < s.w * (r - (cortex - s.depth)) / s.depth && r > cortex - s.depth) { t = 'csf'; break; }
        }
      }
      // scissure interhémisphérique (avant et arrière)
      if (Math.abs(u) < .008 + .012 * Math.abs(v) && Math.abs(v) > .22 && r < .885) t = 'csf';
      // ventricules latéraux en croissant + 3e ventricule
      for (const s of [-1, 1]) {
        const cx = s * (.085 + .06 * Math.max(0, -v - .05)), vy = (v + .05) / .34;
        const vx = (u - cx) / (.045 + .03 * Math.max(0, vy));
        if (vx * vx + vy * vy < 1 && !(Math.abs(u) < .018)) t = 'vent';
      }
      if (Math.abs(u) < .012 && v > .12 && v < .26) t = 'vent';
      // noyaux gris centraux
      for (const s of [-1, 1]) {
        const nx = (u - s * .2) / .07, ny = (v - .04) / .13;
        if (nx * nx + ny * ny < 1 && t === 'wm') t = 'gm';
      }
      out[y * size + x] = T.indexOf(t);
    }
    return { out, T };
  }

  const cache = new Map();
  function render(canvas, { contrast = 't1', mix = 0, seed = 7, noise = .035 } = {}) {
    const size = canvas.width;
    const key = size + ':' + seed;
    if (!cache.has(key)) cache.set(key, labels(size, seed));
    const { out, T } = cache.get(key);
    const ctx = canvas.getContext('2d'), img = ctx.createImageData(size, size);
    const a = CONTRAST[contrast === 't2' ? 't2' : 't1'], b = CONTRAST.t2;
    const m = contrast === 'mix' ? mix : 0, rand = rng(seed * 31 + 1);
    for (let i = 0; i < out.length; i++) {
      const t = T[out[i]];
      let val = a[t] * (1 - m) + b[t] * m;
      if (t !== 'bg') val += (rand() - .5) * noise;
      const g = Math.max(0, Math.min(255, val * 255));
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = g;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    // léger flou pour adoucir les frontières entre tissus
    ctx.filter = 'blur(' + (size / 400) + 'px)';
    ctx.drawImage(canvas, 0, 0);
    ctx.filter = 'none';
    return canvas;
  }

  // Carte d'erreur illustrative (palette inferno simplifiée)
  function renderError(canvas, { seed = 7 } = {}) {
    const size = canvas.width, key = size + ':' + seed;
    if (!cache.has(key)) cache.set(key, labels(size, seed));
    const { out } = cache.get(key), rand = rng(seed + 99);
    const ctx = canvas.getContext('2d'), img = ctx.createImageData(size, size);
    const stops = [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]];
    for (let i = 0; i < out.length; i++) {
      const x = i % size, y = (i / size) | 0;
      const edge = out[i] !== out[i - 1] || out[i] !== out[i - size] ? .55 : 0; // erreurs aux frontières
      let e = out[i] === 0 ? 0 : Math.min(1, edge + rand() * .18 + (out[i] === 6 ? .25 : 0));
      const p = e * (stops.length - 1), k = Math.min(stops.length - 2, p | 0), f = p - k;
      for (let c = 0; c < 3; c++) img.data[i * 4 + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * f;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    ctx.filter = 'blur(' + (size / 200) + 'px)';
    ctx.drawImage(canvas, 0, 0);
    ctx.filter = 'none';
    return canvas;
  }

  global.Phantom = { render, renderError };
})(window);
