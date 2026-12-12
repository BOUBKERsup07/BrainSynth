(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const fmt = (v, d) => (typeof v === 'number' && isFinite(v) ? v.toFixed(d) : '—');

  const state = { model: 'pix2pix', t1: null, t2: null, models: [], history: [], busy: false };
  const LABELS = { unet: 'U-Net', pix2pix: 'Pix2Pix', cyclegan: 'CycleGAN', all: 'les trois modèles' };
  const STATUS = { trained: ['ok', 'Entraîné'], random: ['warn', 'Poids aléatoires'], missing: ['off', 'Non entraîné'] };

  const msgs = $('#msgs'), thread = $('#thread'), input = $('#input');

  /* ---------- utilitaires UI ---------- */
  const toast = (t) => { const el = $('#toast'); el.textContent = t; el.classList.add('on'); clearTimeout(toast.t); toast.t = setTimeout(() => el.classList.remove('on'), 2600); };
  const scrollDown = () => requestAnimationFrame(() => thread.scrollTop = thread.scrollHeight);

  function addMsg(who, html, { id } = {}) {
    const m = document.createElement('div');
    m.className = 'msg ' + who;
    if (id) m.id = id;
    m.innerHTML = `<div class="avatar">${who === 'bot' ? '<span class="logo-mark"></span>' : 'Vous'}</div><div class="bubble">${html}</div>`;
    msgs.append(m); scrollDown();
    return m;
  }
  const bot = (html, extra = '') => addMsg('bot', `<div class="text">${html}</div>${extra}`);
  const typing = () => addMsg('bot', '<div class="text typing"><i></i><i></i><i></i></div>');

  /* ---------- modèles ---------- */
  function renderModels() {
    $('#models').innerHTML = state.models.map(m => {
      const [cls, txt] = STATUS[m.status] || STATUS.missing;
      return `<div class="glass model"><div class="model-top"><b>${esc(m.label)}</b><span class="pill soft ${cls}">${txt}</span></div><p>${esc(m.description)}</p></div>`;
    }).join('');
  }
  async function loadStatus() {
    try {
      const r = await fetch('/api/status'); state.models = (await r.json()).models; renderModels();
    } catch { $('#models').innerHTML = '<p class="note">Serveur injoignable.</p>'; }
  }

  $$('#seg button').forEach(b => b.onclick = () => {
    state.model = b.dataset.m;
    $$('#seg button').forEach(x => x.setAttribute('aria-pressed', x === b));
  });

  /* ---------- pièces jointes ---------- */
  const isVolume = f => /\.(nii|nii\.gz|npy)$/i.test(f?.name || '');
  function renderAttached() {
    const items = [];
    if (state.t1) items.push(['t1', 'T1', state.t1]);
    if (state.t2) items.push(['t2', 'T2 réf.', state.t2]);
    $('#attached').innerHTML = items.map(([k, l, f]) => `<span class="att"><b style="font-weight:500">${l}</b><em>${esc(f.name)} · ${(f.size / 1024).toFixed(0)} Ko</em><button type="button" data-k="${k}" aria-label="Retirer">✕</button></span>`).join('');
    $$('#attached button').forEach(b => b.onclick = () => { state[b.dataset.k] = null; renderAttached(); });
    $('#refBtn').textContent = state.t2 ? '✓ T2 de référence' : '＋ T2 de référence';
  }
  const setFile = (k, f) => { if (f) { state[k] = f; renderAttached(); input.focus(); } };
  $('#attachBtn').onclick = () => $('#fileT1').click();
  $('#refBtn').onclick = () => $('#fileT2').click();
  $('#fileT1').onchange = e => { setFile('t1', e.target.files[0]); e.target.value = ''; };
  $('#fileT2').onchange = e => { setFile('t2', e.target.files[0]); e.target.value = ''; };

  const composer = $('#composer');
  ['dragenter', 'dragover'].forEach(ev => document.addEventListener(ev, e => { e.preventDefault(); composer.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(ev => document.addEventListener(ev, e => { e.preventDefault(); if (ev === 'drop' || !e.relatedTarget) composer.classList.remove('drag'); }));
  document.addEventListener('drop', e => {
    const files = [...e.dataTransfer.files];
    if (!files.length) return;
    // convention : un fichier contenant « t2 » dans son nom sert de référence
    files.forEach(f => (/t2/i.test(f.name) && !/t1/i.test(f.name) ? setFile('t2', f) : setFile('t1', f)));
  });

  /* ---------- fantôme de démonstration ---------- */
  const canvasFile = (cv, name) => new Promise(res => cv.toBlob(b => res(new File([b], name, { type: 'image/png' })), 'image/png'));
  $('#demoBtn').onclick = async () => {
    const mk = c => Phantom.render(Object.assign(document.createElement('canvas'), { width: 256, height: 256 }), { contrast: c, seed: 61 });
    const [t1, t2] = await Promise.all([canvasFile(mk('t1'), 'fantome_T1.png'), canvasFile(mk('t2'), 'fantome_T2.png')]);
    Object.assign(state, { t1, t2 });  // joints ensemble : jamais de T1 envoyée sans sa référence
    renderAttached();
    toast('Fantôme T1 + T2 joints — appuyez sur Envoyer');
  };

  /* ---------- réponses texte (aide intégrée, sans LLM) ---------- */
  const trained = () => state.models.filter(m => m.status === 'trained').map(m => m.label);
  const ANSWERS = [
    [/format|fichier|nifti|nii|png|npy|jpg|upload|déposer/i, () => `<p>Le studio accepte :</p><ul><li><b>NIfTI</b> (.nii, .nii.gz) : le volume est réorienté en RAS et une coupe axiale est extraite (la centrale par défaut, ou l'index « Coupe »).</li><li><b>NumPy</b> (.npy) : une coupe 2D, ou un volume (coupes, H, W).</li><li><b>PNG / JPG</b> : une coupe en niveaux de gris.</li></ul><p>Ajoutez la T2 réelle <b>alignée</b> sur la T1 pour obtenir les métriques et la carte d'erreur.</p>`],
    [/m[ée]trique|psnr|ssim|mae|fid|score|mesur/i, () => `<p>Les métriques sont calculées dans le masque du cerveau (le fond noir gonflerait les scores) :</p><ul><li><b>PSNR</b> (dB) : erreur de reconstruction — plus élevé = mieux.</li><li><b>SSIM</b> : similarité de structure — plus proche de 1 = mieux.</li><li><b>MAE</b> : erreur absolue moyenne sur [0, 1] — plus faible = mieux.</li></ul><p>Le FID n'est utilisé qu'en complément : il ne garantit pas la fidélité anatomique.</p>`],
    [/pix2pix|cycle|u-?net|mod[èe]le|diff[ée]rence|architecture|gan/i, () => `<ul><li><b>U-Net</b> : baseline, perte L1 seule, sans discriminateur.</li><li><b>Pix2Pix</b> : GAN conditionnel apparié — générateur U-Net + discriminateur PatchGAN 70×70, perte L1 + adversariale.</li><li><b>CycleGAN</b> : non apparié — deux générateurs ResNet, deux discriminateurs, cohérence de cycle.</li></ul><p>Choisissez « Comparer » pour lancer les trois sur la même coupe.</p>`],
    [/limite|diagnos|m[ée]decin|radiolog|fiable|clinique|danger/i, () => `<p>Une T2 générée est une <b>estimation statistique</b>, pas une acquisition. Le modèle peut inventer ou effacer des structures — en particulier des lésions qu'il n'a jamais vues (IXI ne contient que des sujets sains). Ces images ne doivent jamais servir au diagnostic.</p>`],
    [/align|recal|registr/i, () => `<p>Dans IXI, les T1 et T2 sont acquises séparément et ne sont pas alignées. Le prétraitement recale chaque T1 sur sa T2 (recalage rigide, information mutuelle, SimpleITK) avant d'extraire les coupes. Pour les métriques du studio, la T2 fournie doit être alignée sur la T1.</p>`],
    [/entra[iî]n|kaggle|colab|gpu|checkpoint|poids/i, () => {
      const t = trained();
      return `<p>${t.length ? `Modèles entraînés disponibles : <b>${t.join(', ')}</b>.` : 'Aucun modèle n\'est encore entraîné.'}</p><p>L'entraînement se fait sur GPU Kaggle. Une fois terminé, placez <code>unet.pt</code>, <code>pix2pix.pt</code> ou <code>cyclegan.pt</code> dans <code>checkpoints/</code> et redémarrez le serveur.</p>`;
    }],
    [/bonjour|salut|hello|coucou|aide|help|comment/i, () => `<p>Joignez une coupe T1 avec <b>＋</b> (ou glissez-la ici), choisissez un modèle en haut, puis envoyez. Vous pouvez aussi me demander : formats, métriques, modèles, alignement, limites.</p>`],
  ];
  const answer = q => (ANSWERS.find(([re]) => re.test(q))?.[1]() ?? `<p>Je suis l'assistant du studio : je traduis des coupes T1 en T2 et j'explique la démarche. Essayez « Quels formats ? », « Quelles métriques ? » ou joignez une coupe T1.</p>`);

  /* ---------- rendu d'un résultat ---------- */
  function renderResult(res, model) {
    const fig = (src, label, sub = '') => `<figure><img src="${src}" alt="${esc(label)}"><span><b>${esc(label)}</b>${sub ? ' · ' + sub : ''}</span></figure>`;
    const miss = (label, status) => `<figure><div class="missing">${status === 'missing' ? `Pas encore de checkpoint<br><code>${esc(label.toLowerCase().replace('-', ''))}.pt</code>` : 'Indisponible'}</div><span><b>${esc(label)}</b> · non entraîné</span></figure>`;
    const outs = res.outputs;
    let cells = fig(res.input, 'T1', 'entrée');
    outs.forEach(o => cells += o.image ? fig(o.image, o.label, `${o.ms} ms`) : miss(o.label, o.status));
    if (res.reference) cells += fig(res.reference, 'T2 réelle', 'référence');
    outs.forEach(o => { if (o.error) cells += fig(o.error, 'Erreur ' + o.label, '|réelle − générée|'); });

    const withM = outs.filter(o => o.metrics);
    let table = '';
    if (withM.length) {
      const best = (k, dir) => withM.reduce((a, b) => (dir * b.metrics[k] > dir * a.metrics[k] ? b : a)).model;
      const b = { psnr: best('psnr', 1), ssim: best('ssim', 1), mae: best('mae', -1) };
      table = `<table class="mtable"><thead><tr><th>Modèle</th><th>PSNR (dB) ↑</th><th>SSIM ↑</th><th>MAE ↓</th></tr></thead><tbody>${withM.map(o => `<tr><td>${esc(o.label)}</td>
        <td class="${withM.length > 1 && b.psnr === o.model ? 'best' : ''}">${fmt(o.metrics.psnr, 2)}</td>
        <td class="${withM.length > 1 && b.ssim === o.model ? 'best' : ''}">${fmt(o.metrics.ssim, 3)}</td>
        <td class="${withM.length > 1 && b.mae === o.model ? 'best' : ''}">${fmt(o.metrics.mae, 4)}</td></tr>`).join('')}</tbody></table>`;
    }
    const notes = [];
    const info = res.info || {};
    if (info.n_slices) notes.push(`Coupe axiale ${info.slice_index} / ${info.n_slices - 1}.`);
    if (outs.some(o => o.status === 'random')) notes.push('⚠ Poids aléatoires (mode test technique) : la sortie n\'a aucune valeur.');
    if (outs.some(o => o.status === 'missing')) notes.push('Les modèles non entraînés seront disponibles après l\'entraînement sur Kaggle.');
    if (withM.length) notes.push('Métriques calculées dans le masque du cerveau ; elles n\'ont de sens que si la T2 est alignée sur la T1.');
    if (/fantome/i.test(info.source || '')) notes.push('Entrée = fantôme synthétique : les modèles sont entraînés sur de vraies IRM, ce résultat sert seulement à tester la chaîne.');

    const produced = outs.filter(o => o.image).length;
    const intro = produced
      ? `<p>${produced > 1 ? `${produced} T2 générées` : `T2 générée avec <b>${esc(outs.find(o => o.image).label)}</b>`}${res.reference ? ', comparée(s) à la T2 réelle' : ''}.</p>`
      : `<p>Aucun modèle demandé (${esc(LABELS[model])}) n'est encore entraîné : voici l'entrée prétraitée telle que le modèle la recevra (256×256, normalisée).</p>`;
    return `<div class="text">${intro}</div><div class="card result"><div class="grid">${cells}</div>${table}${notes.length ? `<p class="note">${notes.join('<br>')}</p>` : ''}</div>`;
  }

  /* ---------- envoi ---------- */
  async function send() {
    if (state.busy) return;
    const text = input.value.trim();
    const { t1, t2 } = state;
    if (!t1 && !text) { $('#fileT1').click(); return; }
    if (!t1 && t2 && !text) { toast('Joignez aussi une coupe T1'); return; }

    const files = t1 ? [['T1', t1], t2 && ['T2 réf.', t2]].filter(Boolean) : [];
    addMsg('user', `${text ? `<div class="text">${esc(text)}</div>` : ''}${files.length ? `<div class="files">${files.map(([l, f]) => `<span class="file"><b style="font-weight:500">${l}</b> <small>${esc(f.name)}</small></span>`).join('')}</div>` : ''}`);
    input.value = ''; autosize();

    if (!t1) { const t = typing(); setTimeout(() => { t.remove(); bot(answer(text)); }, 450); return; }

    state.busy = true; $('#send').disabled = true;
    state.t1 = state.t2 = null; renderAttached();
    const t = typing();
    const fd = new FormData();
    fd.append('t1', t1); if (t2) fd.append('t2', t2);
    fd.append('model', state.model);
    const sl = $('#slice').value; if (sl !== '') fd.append('slice_index', sl);
    try {
      const r = await fetch('/api/predict', { method: 'POST', body: fd });
      const res = await r.json();
      t.remove();
      if (!r.ok) throw new Error(res.detail || r.statusText);
      const id = 'r' + Date.now();
      addMsg('bot', renderResult(res, state.model), { id });
      state.history.unshift({ id, label: `${LABELS[state.model]} · ${t1.name}` });
      renderHistory();
    } catch (e) {
      t.remove();
      bot(`<p>La traduction a échoué : ${esc(e.message)}</p><p>Vérifiez le format du fichier, ou demandez « Quels formats ? ».</p>`);
    } finally { state.busy = false; $('#send').disabled = false; }
  }
  composer.onsubmit = e => { e.preventDefault(); send(); };
  input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
  const autosize = () => { input.style.height = 'auto'; input.style.height = input.scrollHeight + 'px'; };
  input.addEventListener('input', autosize);

  /* ---------- historique & session ---------- */
  function renderHistory() {
    $('#hist').innerHTML = state.history.length
      ? state.history.map(h => `<button data-id="${h.id}" title="${esc(h.label)}">${esc(h.label)}</button>`).join('')
      : '<span class="none">Aucune traduction pour l\'instant.</span>';
    $$('#hist button').forEach(b => b.onclick = () => { document.getElementById(b.dataset.id)?.scrollIntoView({ behavior: 'smooth', block: 'start' }); document.body.classList.remove('side-open'); });
  }
  function welcome() {
    msgs.innerHTML = '';
    bot(`<p>Bonjour ! Je traduis des coupes d'IRM cérébrale <b>T1 → T2</b> avec U-Net, Pix2Pix ou CycleGAN.</p><p>Joignez une coupe T1 avec <b>＋</b>, ajoutez éventuellement la T2 réelle pour obtenir PSNR, SSIM, MAE et la carte d'erreur, puis envoyez.</p>`,
      `<div class="chips"><button class="chip" data-a="demo">Essayer avec le fantôme de démo</button><button class="chip" data-q="Quels formats sont acceptés ?">Quels formats ?</button><button class="chip" data-q="Quelle différence entre les modèles ?">Différence entre les modèles</button><button class="chip" data-q="Quelles sont les limites ?">Limites</button></div>`);
  }
  msgs.addEventListener('click', e => {
    const c = e.target.closest('.chip');
    if (c?.dataset.a === 'demo') { $('#demoBtn').click(); return; }
    if (c?.dataset.q) { input.value = c.dataset.q; send(); return; }
    const img = e.target.closest('.grid img');
    if (img) { $('#lightbox img').src = img.src; $('#lightbox').classList.add('on'); }
  });
  $('#lightbox').onclick = () => $('#lightbox').classList.remove('on');
  addEventListener('keydown', e => { if (e.key === 'Escape') $('#lightbox').classList.remove('on'); });
  $('#newChat').onclick = () => { state.history = []; renderHistory(); welcome(); document.body.classList.remove('side-open'); };
  $('#menuBtn').onclick = () => document.body.classList.toggle('side-open');

  welcome();
  loadStatus();
})();
