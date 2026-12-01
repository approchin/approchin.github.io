(() => {
  window.initSitePublishedView = (story, source) => {
    const body = source.style === 'catalog' ? story : source.style === 'markdown' && story.querySelector('.story');
    if (!body) return null;
    const initialSha = source.sha;
    const key = 'site-editor-published:' + location.pathname + ':' + source.path;
    const scrollKey = key + ':scroll';
    const shaPattern = /^[0-9a-f]{40}$/;
    const fields = () => [...story.querySelectorAll('[data-edit-field]')];
    const toggle = document.getElementById('note-edit-toggle');
    const sourceLink = document.getElementById('note-source-link');

    function cachedView() {
      try {
        const cached = JSON.parse(localStorage.getItem(key));
        if (cached && shaPattern.test(cached.sha) && Array.isArray(cached.bases) &&
            typeof cached.html === 'string' && Date.now() - cached.savedAt < 600000) return cached;
        if (cached) clearCache();
      } catch { /* The page can also run with storage disabled. */ }
      return null;
    }

    function clearCache() {
      try { localStorage.removeItem(key); }
      catch { /* Storage is optional. */ }
    }

    function restorePosition() {
      try {
        const position = JSON.parse(sessionStorage.getItem(scrollKey));
        if (position?.check === new URL(location.href).searchParams.get('published-view')) {
          sessionStorage.removeItem(scrollKey);
          requestAnimationFrame(() => window.scrollTo({top: position.top, left: position.left, behavior: 'instant'}));
        }
      } catch { /* Storage is optional. */ }
    }

    async function sync(cached, until) {
      const url = new URL(location.href);
      const check = String(Date.now());
      url.searchParams.set('published-view', check);
      try {
        const response = await fetch(url, {cache: 'no-store', credentials: 'omit', redirect: 'error', signal: AbortSignal.timeout(8000)});
        if (response.ok) {
          const page = document.createElement('template');
          page.innerHTML = await response.text();
          const metadata = page.content.querySelector('#note-editor-data');
          const live = metadata && JSON.parse(metadata.textContent);
          if (live?.path === source.path && shaPattern.test(live.sha) && !cached.bases.includes(live.sha)) {
            clearCache();
            try { sessionStorage.setItem(scrollKey, JSON.stringify({check, top: window.scrollY, left: window.scrollX})); }
            catch { /* Storage is optional. */ }
            window.location.replace(url.href);
            return;
          }
        }
      } catch { /* A later check can recover a temporarily unavailable page. */ }
      if (Date.now() < until) {
        window.setTimeout(() => sync(cached, until), 6000);
      } else {
        if (toggle) toggle.hidden = true;
        if (sourceLink) sourceLink.hidden = false;
      }
    }

    function showCached() {
      restorePosition();
      const cached = cachedView();
      if (!cached) return false;
      if (cached.sha === source.sha || !cached.bases.includes(source.sha)) {
        clearCache();
        return false;
      }
      const headerFields = fields();
      const heading = headerFields.find(field => field.dataset.editField === 'title');
      const initialHeading = heading?.innerText;
      body.innerHTML = cached.html;
      for (const field of headerFields) {
        const entry = cached.fields?.[field.dataset.editField];
        if (typeof entry?.html !== 'string') continue;
        field.innerHTML = entry.html;
        field.hidden = Boolean(entry.hidden);
      }
      const title = typeof cached.title === 'string' ? cached.title
        : heading && initialHeading !== heading.innerText ? heading.innerText.replace(/\s+/g, ' ').trim() : '';
      if (title) document.title = title;
      if (toggle) {
        toggle.textContent = '正在同步…';
        toggle.disabled = true;
        toggle.hidden = false;
      }
      if (sourceLink) sourceLink.hidden = true;
      sync(cached, Date.now() + 120000);
      return true;
    }

    function remember(previousSha) {
      if (source.sha === initialSha) {
        clearCache();
        return;
      }
      const old = cachedView();
      const ancestors = old?.sha === previousSha ? old.bases : [];
      const header = Object.fromEntries(fields().map(node => [
        node.dataset.editField, {html: node.innerHTML, hidden: node.hidden},
      ]));
      try {
        localStorage.setItem(key, JSON.stringify({
          sha: source.sha, bases: [...new Set([initialSha, previousSha, ...ancestors])],
          savedAt: Date.now(), html: body.innerHTML, fields: header, title: document.title,
        }));
      } catch { /* The current reading view is already updated. */ }
    }

    return {showCached, remember};
  };
})();
