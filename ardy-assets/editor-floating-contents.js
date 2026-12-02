(() => {
  const contents = document.querySelector('.floating-contents');
  if (!contents) return;
  const toggle = contents.querySelector('summary');
  const links = [...contents.querySelectorAll('a[href]')];

  function markCurrent() {
    for (const link of links) {
      const hash = link.getAttribute('href');
      if (hash.startsWith('#') && hash === location.hash) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  }

  function chapterTarget(link) {
    const url = new URL(link.href);
    if (url.origin !== location.origin || url.pathname !== location.pathname || !url.hash) return null;
    try { return document.getElementById(decodeURIComponent(url.hash.slice(1))); }
    catch { return null; }
  }

  contents.addEventListener('click', event => {
    const link = event.target.closest('a[href]');
    if (!link || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    contents.open = false;
    const target = chapterTarget(link);
    if (target) requestAnimationFrame(() => {
      if (!target.hasAttribute('tabindex')) target.tabIndex = -1;
      target.focus({preventScroll: true});
    });
  });
  document.addEventListener('pointerdown', event => {
    if (contents.open && !contents.contains(event.target)) contents.open = false;
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || !contents.open || document.querySelector('dialog[open]')) return;
    event.preventDefault();
    contents.open = false;
    toggle.focus({preventScroll: true});
  });
  window.addEventListener('hashchange', markCurrent);
  markCurrent();
})();
