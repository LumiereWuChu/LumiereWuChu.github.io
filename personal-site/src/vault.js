(() => {
  const root = document.getElementById('vault-app');
  if (!root) return;

  const lang = document.documentElement.lang.startsWith('zh') ? 'zh' : 'en';
  const rawVaultBase = root.dataset.vaultBase || '../../vault/';
  const vaultBase = rawVaultBase.endsWith('/') ? rawVaultBase : rawVaultBase + '/';
  const STORAGE_KEY = 'lumiere-vault-session-pass';

  const copy = lang === 'zh' ? {
    unlocking: '正在派生密钥并本地解密…',
    empty: '请输入访问密钥。',
    badKey: '密钥不正确，或当前没有匹配该密钥的归档项目。',
    noWebCrypto: '当前浏览器环境不支持 Web Crypto（需通过 HTTPS 或 localhost 访问）。',
    loadErr: '无法加载加密归档文件，请稍后重试。',
    lock: '锁定并清除会话',
    tabOverview: '总览与主图',
    tabCn: '中文稿',
    tabEn: '英文稿',
    tabPoster: '展板预览',
    openPoster: '在新标签页打开展板（支持打印 PDF）',
    targetVenue: '目标发表 / 竞赛',
    figuresTitle: '实测核心图表（点击放大）',
    zoomHint: '点击查看高清原图',
    close: '关闭',
    show: '显示',
    hide: '隐藏',
    projectCount: n => `已解锁 ${n} 项未发表研究归档`,
    securityNote: '所有解密均在浏览器内存中通过 Web Crypto AES-256-GCM 完成，密钥绝不发送到服务器。'
  } : {
    unlocking: 'Deriving key and decrypting locally…',
    empty: 'Please enter a passphrase.',
    badKey: 'Incorrect passphrase, or no archive matched this key.',
    noWebCrypto: 'Web Crypto API is unavailable (requires HTTPS or localhost).',
    loadErr: 'Failed to load encrypted archive data.',
    lock: 'Lock & clear session',
    tabOverview: 'Overview & Figures',
    tabCn: 'Manuscript (ZH)',
    tabEn: 'Manuscript (EN)',
    tabPoster: 'Poster Preview',
    openPoster: 'Open poster in new tab (print / PDF)',
    targetVenue: 'Target Venue',
    figuresTitle: 'Measured Experimental Figures (Click to zoom)',
    zoomHint: 'Click to enlarge',
    close: 'Close',
    show: 'Show',
    hide: 'Hide',
    projectCount: n => `Unlocked ${n} unpublished archive(s)`,
    securityNote: 'Decryption runs 100% locally in browser memory via Web Crypto AES-256-GCM; passphrases never leave your device.'
  };

  const form = document.getElementById('vault-form');
  const input = document.getElementById('vault-passphrase');
  const toggleBtn = document.getElementById('vault-toggle-vis');
  const statusEl = document.getElementById('vault-status');
  const gateEl = document.getElementById('vault-gate');
  const stageEl = document.getElementById('vault-stage');

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return arr;
  }

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  function pick(v) {
    if (typeof v === 'string') return v;
    return v?.[lang] ?? v?.zh ?? v?.en ?? '';
  }

  async function decryptEnvelope(env, passphrase) {
    const enc = new TextEncoder();
    const keyMaterial = await crypto.subtle.importKey(
      'raw',
      enc.encode(passphrase),
      { name: 'PBKDF2' },
      false,
      ['deriveKey']
    );
    const aesKey = await crypto.subtle.deriveKey(
      {
        name: 'PBKDF2',
        salt: b64ToBytes(env.salt),
        iterations: env.iter,
        hash: 'SHA-256'
      },
      keyMaterial,
      { name: 'AES-GCM', length: 256 },
      false,
      ['decrypt']
    );
    const plainBuf = await crypto.subtle.decrypt(
      { name: 'AES-GCM', iv: b64ToBytes(env.iv) },
      aesKey,
      b64ToBytes(env.ct)
    );
    return JSON.parse(new TextDecoder().decode(plainBuf));
  }

  function bindPaperFigures(htmlStr, figures) {
    let out = String(htmlStr || '');
    for (const f of figures || []) {
      out = out.replaceAll(`__VAULT_FIG_${f.key}__`, f.dataUri);
    }
    return out;
  }

  let activeBlobUrl = null;
  function clearBlobUrl() {
    if (activeBlobUrl) {
      URL.revokeObjectURL(activeBlobUrl);
      activeBlobUrl = null;
    }
  }

  function renderProject(proj, allProjects, activeIdx) {
    clearBlobUrl();
    const figDialog = document.getElementById('vault-lightbox');
    const selectorHtml = allProjects.length > 1
      ? `<div class="vault-switcher">${allProjects.map((p, i) =>
          `<button type="button" class="vault-pill ${i === activeIdx ? 'active' : ''}" data-proj-idx="${i}">${esc(pick(p.title))}</button>`
        ).join('')}</div>`
      : '';

    const kpisHtml = (proj.kpis || []).map(k => `
      <div class="vault-kpi">
        <div class="vault-kpi-val">${esc(k.value)}</div>
        <div class="vault-kpi-label">${esc(pick(k.label))}</div>
        <div class="vault-kpi-detail">${esc(pick(k.detail))}</div>
      </div>
    `).join('');

    const figsHtml = (proj.figures || []).map((f, idx) => `
      <figure class="vault-fig">
        <button type="button" class="vault-fig-btn" data-fig-idx="${idx}" aria-label="${esc(pick(f.title))}">
          <img src="${f.dataUri}" alt="${esc(pick(f.title))}" loading="lazy" />
        </button>
        <figcaption>
          <strong>${esc(pick(f.title))}</strong>
          <p>${esc(pick(f.caption))}</p>
        </figcaption>
      </figure>
    `).join('');

    const cnHtml = bindPaperFigures(proj.paperCnHtml, proj.figures);
    const enHtml = bindPaperFigures(proj.paperEnHtml, proj.figures);

    stageEl.innerHTML = `
      <div class="vault-topbar">
        <span class="vault-badge-ok">${esc(copy.projectCount(allProjects.length))}</span>
        <button type="button" id="vault-lock-btn" class="button secondary">${esc(copy.lock)}</button>
      </div>
      ${selectorHtml}
      <header class="vault-proj-head">
        <div class="meta">
          <span>${esc(proj.tag || 'PRIVATE')}</span>
          <span>${esc(pick(proj.status))}</span>
          <time datetime="${esc(proj.date)}">${esc(proj.date)}</time>
        </div>
        <h2>${esc(pick(proj.title))}</h2>
        <p class="vault-subtitle">${esc(pick(proj.subtitle))}</p>
        ${proj.targetVenues ? `<p class="vault-venue"><strong>${esc(copy.targetVenue)}：</strong>${esc(pick(proj.targetVenues))}</p>` : ''}
      </header>
      <div class="vault-kpis">${kpisHtml}</div>
      <div class="vault-tabs" role="tablist">
        <button type="button" role="tab" aria-selected="true" data-tab="overview">${esc(copy.tabOverview)}</button>
        <button type="button" role="tab" aria-selected="false" data-tab="paper-cn">${esc(copy.tabCn)}</button>
        <button type="button" role="tab" aria-selected="false" data-tab="paper-en">${esc(copy.tabEn)}</button>
        <button type="button" role="tab" aria-selected="false" data-tab="poster">${esc(copy.tabPoster)}</button>
      </div>
      <section class="vault-panel" data-panel="overview">
        <div class="vault-summary-box"><p>${esc(pick(proj.summary))}</p></div>
        <h3 class="vault-section-title">${esc(copy.figuresTitle)}</h3>
        <div class="vault-figures">${figsHtml}</div>
      </section>
      <section class="vault-panel" data-panel="paper-cn" hidden>
        <article class="vault-paper prose">${cnHtml}</article>
      </section>
      <section class="vault-panel" data-panel="paper-en" hidden>
        <article class="vault-paper prose">${enHtml}</article>
      </section>
      <section class="vault-panel" data-panel="poster" hidden>
        <div class="vault-poster-bar">
          <button type="button" id="vault-open-poster" class="button">${esc(copy.openPoster)}</button>
        </div>
        <iframe id="vault-poster-frame" class="vault-poster-frame" title="Poster Preview" sandbox="allow-scripts allow-same-origin"></iframe>
      </section>
      <p class="vault-sec-note">${esc(copy.securityNote)}</p>
    `;

    // Wire lock button
    document.getElementById('vault-lock-btn')?.addEventListener('click', () => {
      clearBlobUrl();
      try { sessionStorage.removeItem(STORAGE_KEY); } catch (_) {}
      stageEl.innerHTML = '';
      stageEl.hidden = true;
      gateEl.hidden = false;
      if (input) input.value = '';
      if (statusEl) statusEl.textContent = '';
    });

    // Wire project switcher
    stageEl.querySelectorAll('[data-proj-idx]').forEach(btn => {
      btn.addEventListener('click', () => {
        const nextIdx = Number(btn.dataset.projIdx);
        renderProject(allProjects[nextIdx], allProjects, nextIdx);
      });
    });

    // Wire tabs (lazy-load poster iframe when clicked)
    let posterMounted = false;
    stageEl.querySelectorAll('[data-tab]').forEach(btn => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        stageEl.querySelectorAll('[data-tab]').forEach(b => b.setAttribute('aria-selected', String(b === btn)));
        stageEl.querySelectorAll('[data-panel]').forEach(p => { p.hidden = p.dataset.panel !== target; });
        if (target === 'poster' && !posterMounted && proj.posterHtml) {
          posterMounted = true;
          const frame = document.getElementById('vault-poster-frame');
          if (frame) frame.srcdoc = proj.posterHtml;
        }
      });
    });

    // Wire open poster in new tab via Blob URL
    document.getElementById('vault-open-poster')?.addEventListener('click', () => {
      if (!proj.posterHtml) return;
      if (!activeBlobUrl) {
        const blob = new Blob([proj.posterHtml], { type: 'text/html;charset=utf-8' });
        activeBlobUrl = URL.createObjectURL(blob);
      }
      window.open(activeBlobUrl, '_blank', 'noopener');
    });

    // Wire figure lightbox
    stageEl.querySelectorAll('[data-fig-idx]').forEach(btn => {
      btn.addEventListener('click', () => {
        const f = proj.figures[Number(btn.dataset.figIdx)];
        if (!f || !figDialog) return;
        const img = figDialog.querySelector('img');
        const cap = figDialog.querySelector('figcaption');
        if (img) { img.src = f.dataUri; img.alt = pick(f.title); }
        if (cap) cap.innerHTML = `<strong>${esc(pick(f.title))}</strong><p>${esc(pick(f.caption))}</p>`;
        if (typeof figDialog.showModal === 'function') figDialog.showModal();
      });
    });
  }

  async function tryUnlock(passphrase, silent = false) {
    const clean = (passphrase || '').trim();
    if (!clean) {
      if (!silent && statusEl) statusEl.textContent = copy.empty;
      return;
    }
    if (!window.crypto || !window.crypto.subtle) {
      if (statusEl) statusEl.textContent = copy.noWebCrypto;
      return;
    }
    if (statusEl) statusEl.textContent = copy.unlocking;
    try {
      const idxRes = await fetch(vaultBase + 'index.json', { cache: 'no-store' });
      if (!idxRes.ok) throw new Error('index fetch failed');
      const files = await idxRes.json();
      const unlocked = [];
      for (const fname of files) {
        if (!/^[a-zA-Z0-9._-]+\.enc\.json$/.test(fname)) continue;
        const res = await fetch(vaultBase + fname, { cache: 'no-store' });
        if (!res.ok) continue;
        const env = await res.json();
        try {
          const doc = await decryptEnvelope(env, clean);
          unlocked.push(doc);
        } catch (_) {
          // Passphrase didn't match this archive; continue checking others.
        }
      }
      if (!unlocked.length) {
        if (!silent && statusEl) statusEl.textContent = copy.badKey;
        try { sessionStorage.removeItem(STORAGE_KEY); } catch (_) {}
        return;
      }
      try { sessionStorage.setItem(STORAGE_KEY, clean); } catch (_) {}
      gateEl.hidden = true;
      stageEl.hidden = false;
      if (statusEl) statusEl.textContent = '';
      renderProject(unlocked[0], unlocked, 0);
    } catch (err) {
      if (!silent && statusEl) statusEl.textContent = copy.loadErr;
    }
  }

  if (toggleBtn && input) {
    toggleBtn.addEventListener('click', () => {
      const showing = input.type === 'text';
      input.type = showing ? 'password' : 'text';
      toggleBtn.textContent = showing ? copy.show : copy.hide;
    });
  }

  form?.addEventListener('submit', e => {
    e.preventDefault();
    tryUnlock(input?.value || '', false);
  });

  // Wire dialog close
  const figDialog = document.getElementById('vault-lightbox');
  figDialog?.querySelector('.dialog-close')?.addEventListener('click', () => figDialog.close());
  figDialog?.addEventListener('click', e => { if (e.target === figDialog) figDialog.close(); });

  // Auto-restore within same tab session if already unlocked
  try {
    const saved = sessionStorage.getItem(STORAGE_KEY);
    if (saved) tryUnlock(saved, true);
  } catch (_) {}
})();
