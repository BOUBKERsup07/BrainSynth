(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const mk = (size, opts) => Phantom.render(Object.assign(document.createElement('canvas'), { width: size, height: size }), opts);
  const mkErr = (size, opts) => Phantom.renderError(Object.assign(document.createElement('canvas'), { width: size, height: size }), opts);
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* Menu plein écran */
  $$('.burger').forEach(b => b.onclick = () => document.body.classList.toggle('menu-open'));
  $$('.overlay a').forEach(a => a.onclick = () => document.body.classList.remove('menu-open'));

  /* Hero : balayage T1 → T2 */
  const heroCv = $('#heroCanvas'), hctx = heroCv.getContext('2d');
  const HS = heroCv.width, hT1 = mk(HS, { contrast: 't1', seed: 11 }), hT2 = mk(HS, { contrast: 't2', seed: 11 });
  const scanEl = $('#heroScan');
  function heroFrame(t) {
    const p = reduce ? .5 : (Math.sin(t / 2600) + 1) / 2;   // 0 → 1 → 0
    const x = Math.round(p * HS);
    hctx.drawImage(hT2, 0, 0);
    hctx.drawImage(hT1, x, 0, HS - x, HS, x, 0, HS - x, HS);
    scanEl.style.setProperty('--scan', p.toFixed(4));
    if (!reduce) requestAnimationFrame(heroFrame);
  }
  requestAnimationFrame(heroFrame);

  /* Carte des modèles (rotation) + état réel via l'API */
  const models = [
    { key: 'unet', label: 'U-Net', role: 'Baseline', text: 'Encodeur-décodeur à skip connections, perte L1 seule. Mesure ce que l\'adversarial apporte vraiment.' },
    { key: 'pix2pix', label: 'Pix2Pix', role: 'Modèle principal', text: 'GAN conditionnel apparié : générateur U-Net et discriminateur PatchGAN 70×70, perte L1 + adversariale.' },
    { key: 'cyclegan', label: 'CycleGAN', role: 'Comparaison avancée', text: 'Deux générateurs, deux discriminateurs, cohérence de cycle : apprend sans paires T1/T2.' },
  ];
  const statusLabel = { trained: ['ok', 'Entraîné'], random: ['warn', 'Poids aléatoires'], missing: ['off', 'Entraînement à venir'] };
  let mi = 0;
  const showModel = () => {
    const m = models[mi], [cls, txt] = statusLabel[m.status || 'missing'];
    $('#mcBody').innerHTML = `<b>${m.label}</b><p>${m.text}</p><span class="pill soft ${cls}">${m.role} · ${txt}</span>`;
    $$('#mcDots i').forEach((d, i) => d.classList.toggle('on', i === mi));
  };
  showModel();
  setInterval(() => {
    const el = $('#mcBody'); el.classList.add('swap');
    setTimeout(() => { mi = (mi + 1) % models.length; showModel(); el.classList.remove('swap'); }, 450);
  }, 5200);
  fetch('/api/status').then(r => r.json()).then(({ models: st }) => {
    st.forEach(s => { const m = models.find(x => x.key === s.key); if (m) m.status = s.status; });
    showModel();
  }).catch(() => {});

  /* Comparateur T1 / T2 */
  Phantom.render($('#cmpA'), { contrast: 't1', seed: 23 });
  Phantom.render($('#cmpB'), { contrast: 't2', seed: 23 });
  const cmp = $('#compare');
  const setX = v => { v = clamp(v, 0, 100); cmp.style.setProperty('--x', v + '%'); cmp.setAttribute('aria-valuenow', Math.round(v)); };
  const fromEvent = e => { const r = cmp.getBoundingClientRect(); setX((e.clientX - r.left) / r.width * 100); };
  cmp.addEventListener('pointerdown', e => { cmp.setPointerCapture(e.pointerId); fromEvent(e); });
  cmp.addEventListener('pointermove', e => { if (cmp.hasPointerCapture(e.pointerId)) fromEvent(e); });
  cmp.addEventListener('keydown', e => {
    const v = parseFloat(cmp.style.getPropertyValue('--x'));
    if (e.key === 'ArrowLeft') setX(v - 5); if (e.key === 'ArrowRight') setX(v + 5);
  });

  /* Cartes empilées : les modèles */
  const fig = (cv, label) => { const f = document.createElement('figure'); cv.classList.add('mri'); f.append(cv, label); return f; };
  const flow = (parts) => {
    const d = document.createElement('div'); d.className = 'flow';
    parts.forEach(p => d.append(typeof p === 'string' ? Object.assign(document.createElement('span'), { className: 'arrow', textContent: p }) : p));
    return d;
  };
  const box = (title, sub) => Object.assign(document.createElement('div'), { className: 'netbox', innerHTML: `${title}<small>${sub}</small>` });
  const cards = [
    { title: 'U-Net', status: 'Baseline', text: 'Un encodeur-décodeur avec skip connections, entraîné avec une perte L1 seule. Sans discriminateur : c\'est la référence qui permet de mesurer si l\'entraînement adversarial améliore réellement la synthèse.',
      tags: ['Perte L1', 'Skip connections', '256 × 256', 'Sans discriminateur'],
      vis: () => flow([fig(mk(192, { contrast: 't1', seed: 5 }), 'T1'), '→', box('U-Net', 'L1'), '→', fig(mk(192, { contrast: 't2', seed: 5, noise: .09 }), 'T2 générée')]) },
    { title: 'Pix2Pix', status: 'Modèle principal', text: 'Un GAN conditionnel apparié : le générateur U-Net produit la T2, un discriminateur PatchGAN juge des patchs 70×70 de la paire (T1, T2). La perte combine adversarial et L1 (λ = 100), avec une étude d\'ablation.',
      tags: ['Données appariées', 'PatchGAN 70×70', 'L1 + adversariale', 'Ablation λ'],
      vis: () => flow([fig(mk(192, { contrast: 't1', seed: 9 }), 'T1'), '→', box('G · U-Net', 'D · PatchGAN'), '→', fig(mk(192, { contrast: 't2', seed: 9 }), 'T2 générée')]) },
    { title: 'CycleGAN', status: 'Comparaison avancée', text: 'Deux générateurs et deux discriminateurs apprennent T1 → T2 et T2 → T1 sans paires, grâce à la cohérence de cycle. Évalué sur les mêmes paires de test : les données appariées apportent-elles un avantage mesurable ?',
      tags: ['Non apparié', 'Cycle-consistency', 'ResNet 9 blocs', 'Identity loss'],
      vis: () => flow([fig(mk(192, { contrast: 't1', seed: 14 }), 'T1'), '⇄', box('G<sub>T1→T2</sub><br>G<sub>T2→T1</sub>', 'cycle λ = 10'), '⇄', fig(mk(192, { contrast: 't2', seed: 14 }), 'T2')]) },
    { title: 'Évaluation', status: 'Sujets jamais vus', text: 'PSNR, SSIM et MAE dans le masque du cerveau, cartes d\'erreur, meilleurs et pires cas, coût d\'entraînement. Le FID reste complémentaire : il ne garantit pas la fidélité anatomique.',
      tags: ['PSNR', 'SSIM', 'MAE', 'Cartes d\'erreur', 'Analyse des échecs'],
      vis: () => flow([fig(mk(192, { contrast: 't2', seed: 3 }), 'T2 réelle'), '−', fig(mk(192, { contrast: 't2', seed: 3, noise: .1 }), 'T2 générée'), '=', fig(mkErr(192, { seed: 3 }), 'Erreur')]) },
  ];
  const stack = $('#stack');
  cards.forEach((c, i) => {
    const a = document.createElement('article');
    a.className = 'card scard';
    a.innerHTML = `<div class="scard-txt"><span class="scard-num"><span>(0${i + 1})</span><span class="pill soft">${c.status}</span></span>
      <div><h3>${c.title}</h3><p>${c.text}</p><ul>${c.tags.map(t => `<li>${t}</li>`).join('')}</ul></div></div><div class="scard-vis"></div>`;
    a.querySelector('.scard-vis').append(c.vis());
    stack.append(a);
  });

  /* Pipeline */
  const steps = [
    ['Dataset IXI', 'T1 et T2 de ~580 sujets sains, 3 sites.', 't1', 31],
    ['Prétraitement', 'Recalage T1 → T2, normalisation, coupes axiales 256².', 'mix', 32],
    ['Entraînement', 'U-Net → Pix2Pix → CycleGAN sur GPU Kaggle.', 't2', 33],
    ['Évaluation', 'PSNR, SSIM, MAE, cartes d\'erreur, échecs.', 'err', 34],
    ['Démonstration', 'Studio web, rapport et soutenance.', 't2', 35],
  ];
  $('#steps').append(...steps.map(([t, d, c, s], i) => {
    const el = document.createElement('div'); el.className = 'step appear';
    el.style.transitionDelay = (i * .08) + 's';
    el.append(c === 'err' ? mkErr(200, { seed: s }) : mk(200, { contrast: c, mix: .5, seed: s }));
    el.insertAdjacentHTML('beforeend', `<span class="step-n">0${i + 1}</span><div><b>${t}</b><span>${d}</span></div>`);
    return el;
  }));

  /* Métriques */
  const metrics = [
    ['PSNR', 'dB', 'Erreur de reconstruction pixel à pixel.', '↑ plus élevé = mieux', 'Principale'],
    ['SSIM', '0–1', 'Similarité de structure, contraste et luminance.', '↑ proche de 1 = mieux', 'Principale'],
    ['MAE', '0–1', 'Erreur absolue moyenne sur les intensités.', '↓ plus faible = mieux', 'Principale'],
    ['FID', '', 'Distance entre distributions d\'images.', '↓ à interpréter avec prudence', 'Complémentaire'],
  ];
  $('#metrics').innerHTML = metrics.map(([n, u, d, dir, role], i) => `
    <div class="card metric appear" style="transition-delay:${i * .08}s">
      <div class="metric-top"><big>${n}</big><span class="pill ${role === 'Principale' ? '' : 'soft'}">${role}</span></div>
      <div><p>${d}${u ? ` <span style="opacity:.7">(${u})</span>` : ''}</p><span class="dir">${dir}</span></div>
    </div>`).join('');

  /* Résultats réels (experiments/results/summary.json) */
  const fmt = (v, d = 3) => (typeof v === 'number' && isFinite(v) ? v.toFixed(d) : '—');
  fetch('/api/results').then(r => r.json()).then(res => {
    if (res.available === false || !Array.isArray(res.models) || !res.models.length) throw 0;
    $('#results').innerHTML = `<table><thead><tr><th>Modèle</th><th>PSNR (dB)</th><th>SSIM</th><th>MAE</th><th>Sujets test</th></tr></thead><tbody>${
      res.models.map(m => `<tr><td><b style="font-weight:500">${esc(m.label || m.model)}</b></td><td>${fmt(m.psnr, 2)}</td><td>${fmt(m.ssim)}</td><td>${fmt(m.mae)}</td><td>${esc(m.n_subjects ?? '—')}</td></tr>`).join('')
    }</tbody></table>`;
  }).catch(() => {
    $('#results').innerHTML = `<div class="empty"><p><b style="font-weight:500;color:var(--foreground)">Résultats en cours de production.</b> Le tableau comparatif apparaîtra ici automatiquement après l'évaluation des modèles sur le jeu de test (semaine 5). Aucun chiffre n'est affiché avant d'avoir été mesuré.</p><span class="pill soft off">En attente</span></div>`;
  });

  /* Vignettes éthique + CTA */
  $('#thumbs').append(...[41, 42, 43, 44].map((s, i) => (i === 3 ? mkErr(96, { seed: s }) : mk(96, { contrast: i % 2 ? 't2' : 't1', seed: s }))));
  const cta = $('#ctaVis');
  [['T1 · entrée', mk(256, { contrast: 't1', seed: 51 })], ['T2 · générée', mk(256, { contrast: 't2', seed: 51, noise: .07 })],
   ['T2 · réelle', mk(256, { contrast: 't2', seed: 51 })], ['Carte d\'erreur', mkErr(256, { seed: 51 })]]
    .forEach(([l, cv]) => cta.append(fig(cv, l)));

  /* FAQ */
  const faq = [
    ['Le modèle peut-il remplacer un examen IRM ?', 'Non. Une T2 générée est une estimation statistique : le modèle peut inventer ou effacer des détails, en particulier des lésions absentes des données d\'entraînement. C\'est un objet d\'étude, pas un outil de diagnostic.'],
    ['Pourquoi le dataset IXI ?', 'Il fournit environ 580 sujets sains avec T1, T2 et PD, en accès libre (CC BY-SA 3.0). Les T1 et T2 ne sont pas alignées à l\'origine : un recalage rigide T1 → T2 est donc effectué avant l\'extraction des coupes.'],
    ['Comment évitez-vous la fuite de données ?', 'Le découpage train / validation / test (70 / 15 / 15 %) est fait par sujet, avant l\'extraction des coupes 2D. Aucune coupe d\'un sujet de test n\'est vue pendant l\'entraînement.'],
    ['Pourquoi comparer avec un U-Net ?', 'Sans baseline, impossible de savoir si le discriminateur améliore réellement la synthèse ou se contente de rendre les images plus « nettes ». Le U-Net isole l\'effet de la perte adversariale.'],
    ['Pourquoi ne pas se fier au FID ?', 'Le FID compare des distributions de caractéristiques apprises sur des photos naturelles. Une image réaliste mais anatomiquement fausse peut obtenir un bon FID ; PSNR, SSIM et MAE sur paires restent les métriques principales.'],
    ['Quels formats accepte le studio ?', 'NIfTI (.nii, .nii.gz — une coupe axiale est extraite), tableaux NumPy (.npy) et images PNG / JPG. Ajoutez la T2 réelle alignée pour obtenir les métriques et la carte d\'erreur.'],
  ];
  const qa = ([q, a]) => `<div class="card qa"><button aria-expanded="false">${q}<span class="plus">+</span></button><div class="ans"><p>${a}</p></div></div>`;
  $('#faqA').innerHTML = faq.filter((_, i) => i % 2 === 0).map(qa).join('');
  $('#faqB').innerHTML = faq.filter((_, i) => i % 2 === 1).map(qa).join('');
  $$('.qa button').forEach(b => b.onclick = () => b.setAttribute('aria-expanded', b.parentElement.classList.toggle('open')));

  /* Découpe mot par mot */
  $$('.words').forEach(el => {
    const words = el.textContent.trim().split(/\s+/);
    el.innerHTML = words.map((w, i) => `<span class="w"><span style="transition-delay:${i * 0.05}s">${esc(w)}</span></span>`).join(' ');
  });

  /* Apparitions au scroll */
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: .2, rootMargin: '0px 0px -8% 0px' });
  // Le hero est visible dès l'arrivée : apparition en cascade sans attendre le scroll
  $$('.hero .appear, .hero .words').forEach((el, i) => setTimeout(() => el.classList.add('in'), 150 + i * 120));
  $$('.appear, .words').forEach(el => { if (!el.closest('.hero')) io.observe(el); });

  /* Cartes empilées + parallaxe du scanner */
  const scards = $$('.scard');
  function frame() {
    const H = innerHeight;
    scards.forEach((c, i) => {
      const next = scards[i + 1];
      if (!next) return;
      const t = clamp(1 - (next.getBoundingClientRect().top - H * .125) / (H * .75));
      c.style.transform = `scale(${1 - t * .06})`;
      c.style.filter = `brightness(${1 - t * .12})`;
    });
    scanEl.style.transform = `translateY(${scrollY * .18}px)`;
  }
  let tick = false;
  addEventListener('scroll', () => { if (!tick) { tick = true; requestAnimationFrame(() => { frame(); tick = false; }); } }, { passive: true });
  addEventListener('resize', frame); frame();
})();
