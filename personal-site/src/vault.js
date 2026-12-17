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
    tabAttachments: '报告与交互图',
    openPoster: '在新标签页打开展板（支持打印 PDF）',
    attPreview: '在线预览',
    attInteractive: '打开交互视图',
    attNotebook: '查看代码笔记',
    attNewTab: '新标签页打开',
    attDownload: '下载原文件',
    attLoading: '正在本地解密…',
    attClose: '关闭预览',
    attKind: { pdf: 'PDF 报告', html: '交互式网页', notebook: 'Jupyter 笔记' },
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
    tabAttachments: 'Reports & Labs',
    openPoster: 'Open poster in new tab (print / PDF)',
    attPreview: 'Preview',
    attInteractive: 'Open interactive view',
    attNotebook: 'View notebook',
    attNewTab: 'Open in new tab',
    attDownload: 'Download',
    attLoading: 'Decrypting locally…',
    attClose: 'Close preview',
    attKind: { pdf: 'PDF Report', html: 'Interactive Lab', notebook: 'Jupyter Notebook' },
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
  let activePassphrase = '';
  const attBlobUrls = new Map();
  const attRawBytes = new Map();
  function clearBlobUrl() {
    if (activeBlobUrl) {
      URL.revokeObjectURL(activeBlobUrl);
      activeBlobUrl = null;
    }
    for (const u of attBlobUrls.values()) {
      try { URL.revokeObjectURL(u); } catch (_) {}
    }
    attBlobUrls.clear();
    attRawBytes.clear();
  }

  async function gunzipBytes(bytes) {
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([bytes]).stream().pipeThrough(ds);
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  async function decryptBinaryBlob(buf, passphrase) {
    const u8 = new Uint8Array(buf);
    const dv = new DataView(buf);
    const magic = new TextDecoder('ascii').decode(u8.subarray(0, 8));
    if (magic !== 'LVAULT01') throw new Error('Invalid blob header');
    const flags = dv.getUint8(8);
    const iter = dv.getUint32(9, false);
    const salt = u8.subarray(13, 29);
    const iv = u8.subarray(29, 41);
    const ct = u8.subarray(41);
    const km = await crypto.subtle.importKey('raw', new TextEncoder().encode(passphrase), { name: 'PBKDF2' }, false, ['deriveKey']);
    const key = await crypto.subtle.deriveKey({ name: 'PBKDF2', salt, iterations: iter, hash: 'SHA-256' }, km, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
    const plain = new Uint8Array(await crypto.subtle.decrypt({ name: 'AES-GCM', iv }, key, ct));
    return (flags & 1) ? await gunzipBytes(plain) : plain;
  }

  function renderNotebookHtml(bytes) {
    const nb = JSON.parse(new TextDecoder('utf-8').decode(bytes));
    return (nb.cells || []).map(cell => {
      const src = Array.isArray(cell.source) ? cell.source.join('') : String(cell.source || '');
      if (cell.cell_type === 'markdown') return `<div class="vault-nb-md">${esc(src).replace(/\n/g, '<br>')}</div>`;
      const outs = (cell.outputs || []).map(o => {
        const txt = Array.isArray(o.text) ? o.text.join('') : '';
        return txt ? `<pre class="vault-nb-out"><code>${esc(txt)}</code></pre>` : '';
      }).join('');
      return `<pre class="vault-nb-code"><code>${esc(src)}</code></pre>${outs}`;
    }).join('');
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
    const hasPoster = Boolean(proj.posterHtml);
    const attachments = Array.isArray(proj.attachments) ? proj.attachments : [];
    const hasAttachments = attachments.length > 0;
    const fmtSize = b => b >= 1048576 ? `${(b / 1048576).toFixed(2)} MB` : `${(b / 1024).toFixed(1)} KB`;
    const attHtml = attachments.map(a => {
      const primary = a.kind === 'html' ? copy.attInteractive : (a.kind === 'notebook' ? copy.attNotebook : copy.attPreview);
      return `<article class="vault-att-card"><div class="meta"><span class="badge">${esc(copy.attKind[a.kind] || a.kind)}</span><span>${fmtSize(a.sizeBytes || 0)}</span></div><h4>${esc(pick(a.title))}</h4><p>${esc(pick(a.desc))}</p><div class="vault-att-actions"><button type="button" class="button" data-att-action="preview" data-att-id="${esc(a.id)}">${esc(primary)}</button>${a.kind !== 'notebook' ? `<button type="button" class="button secondary" data-att-action="tab" data-att-id="${esc(a.id)}">${esc(copy.attNewTab)}</button>` : ''}<button type="button" class="quiet-link vault-att-dl" data-att-action="download" data-att-id="${esc(a.id)}">${esc(copy.attDownload)}</button></div><p class="vault-att-status" role="status" aria-live="polite"></p></article>`;
    }).join('');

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
        ${hasAttachments ? `<button type="button" role="tab" aria-selected="false" data-tab="attachments">${esc(copy.tabAttachments)}</button>` : ''}
        <button type="button" role="tab" aria-selected="false" data-tab="paper-cn">${esc(copy.tabCn)}</button>
        <button type="button" role="tab" aria-selected="false" data-tab="paper-en">${esc(copy.tabEn)}</button>
        ${hasPoster ? `<button type="button" role="tab" aria-selected="false" data-tab="poster">${esc(copy.tabPoster)}</button>` : ''}
      </div>
      <section class="vault-panel" data-panel="overview">
        <div class="vault-summary-box"><p>${esc(pick(proj.summary))}</p></div>
        <h3 class="vault-section-title">${esc(copy.figuresTitle)}</h3>
        <div class="vault-figures">${figsHtml}</div>
      </section>
      ${hasAttachments ? `<section class="vault-panel" data-panel="attachments" hidden><div class="vault-att-grid">${attHtml}</div><div id="vault-att-viewer" class="vault-att-viewer" hidden><div class="vault-att-viewer-bar"><strong id="vault-att-viewer-title"></strong><div class="vault-att-viewer-btns"><a id="vault-att-viewer-tab" class="text-link" target="_blank" rel="noopener noreferrer" hidden>${esc(copy.attNewTab)}</a><button type="button" id="vault-att-viewer-close" class="button secondary">${esc(copy.attClose)}</button></div></div><div id="vault-att-viewer-stage"></div></div></section>` : ''}
      <section class="vault-panel" data-panel="paper-cn" hidden>
        <article class="vault-paper prose">${cnHtml}</article>
      </section>
      <section class="vault-panel" data-panel="paper-en" hidden>
        <article class="vault-paper prose">${enHtml}</article>
      </section>
      ${hasPoster ? `<section class="vault-panel" data-panel="poster" hidden>
        <div class="vault-poster-bar">
          <button type="button" id="vault-open-poster" class="button">${esc(copy.openPoster)}</button>
        </div>
        <iframe id="vault-poster-frame" class="vault-poster-frame" title="Poster Preview" sandbox="allow-scripts allow-same-origin"></iframe>
      </section>` : ''}
      <p class="vault-sec-note">${esc(copy.securityNote)}</p>
    `;

    // Wire lock button
    document.getElementById('vault-lock-btn')?.addEventListener('click', () => {
      clearBlobUrl();
      activePassphrase = '';
      try { sessionStorage.removeItem(STORAGE_KEY); } catch (_) {}
      stageEl.innerHTML = '';
      stageEl.hidden = true;
      gateEl.hidden = false;
      if (input) input.value = '';
      if (statusEl) statusEl.textContent = '';
    });

    // Wire on-demand encrypted attachments
    if (hasAttachments) {
      const attMap = new Map(attachments.map(a => [a.id, a]));
      const viewer = document.getElementById('vault-att-viewer');
      const vTitle = document.getElementById('vault-att-viewer-title');
      const vStage = document.getElementById('vault-att-viewer-stage');
      const vTab = document.getElementById('vault-att-viewer-tab');
      document.getElementById('vault-att-viewer-close')?.addEventListener('click', () => {
        if (viewer) viewer.hidden = true;
        if (vStage) vStage.innerHTML = '';
        if (vTab) { vTab.hidden = true; vTab.removeAttribute('href'); }
      });
      async function getAttBytes(a) {
        if (attRawBytes.has(a.id)) return attRawBytes.get(a.id);
        const r = await fetch(vaultBase + a.blob, { cache: 'no-store' });
        if (!r.ok) throw new Error('HTTP ' + r.status);
        const plain = await decryptBinaryBlob(await r.arrayBuffer(), activePassphrase);
        attRawBytes.set(a.id, plain);
        return plain;
      }
      async function getAttUrl(a) {
        if (attBlobUrls.has(a.id)) return attBlobUrls.get(a.id);
        const bytes = await getAttBytes(a);
        const url = URL.createObjectURL(new Blob([bytes], { type: a.mime || 'application/octet-stream' }));
        attBlobUrls.set(a.id, url);
        return url;
      }
      stageEl.querySelectorAll('[data-att-action]').forEach(btn => {
        btn.addEventListener('click', async () => {
          const a = attMap.get(btn.dataset.attId);
          if (!a) return;
          const cardStatus = btn.closest('.vault-att-card')?.querySelector('.vault-att-status');
          if (cardStatus) cardStatus.textContent = copy.attLoading;
          btn.disabled = true;
          try {
            const act = btn.dataset.attAction;
            if (act === 'download') {
              const url = await getAttUrl(a);
              const link = document.createElement('a');
              link.href = url; link.download = a.filename || a.id;
              document.body.appendChild(link); link.click(); link.remove();
            } else if (act === 'tab') {
              const url = await getAttUrl(a);
              window.open(url, '_blank', 'noopener');
            } else if (act === 'preview' && viewer && vStage && vTitle) {
              vTitle.textContent = pick(a.title);
              if (a.kind === 'notebook') {
                const bytes = await getAttBytes(a);
                if (vTab) vTab.hidden = true;
                vStage.innerHTML = `<div class="vault-nb-wrap">${renderNotebookHtml(bytes)}</div>`;
              } else {
                const url = await getAttUrl(a);
                if (vTab) { vTab.href = url; vTab.hidden = false; }
                vStage.innerHTML = `<iframe class="vault-att-frame" src="${url}" title="${esc(pick(a.title))}"></iframe>`;
              }
              viewer.hidden = false;
              viewer.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
            if (cardStatus) cardStatus.textContent = '';
          } catch (err) {
            if (cardStatus) cardStatus.textContent = `${copy.loadErr} (${err.message})`;
          } finally {
            btn.disabled = false;
          }
        });
      });
    }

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
      activePassphrase = clean;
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
