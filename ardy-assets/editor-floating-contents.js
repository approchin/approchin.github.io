(() => {
  const contents = document.querySelector('.floating-contents');
  if (!contents) return;
  const tools = contents.closest('.note-page-tools') ?? contents;
  const toggle = contents.querySelector('summary');
  const panel = contents.querySelector('.floating-contents-panel');
  const links = [...contents.querySelectorAll('a[href]')];
  const positionKey = 'site-floating-contents-position';
  const edge = 10;
  const gap = 9;
  const clamp = (value, min, max) => Math.min(Math.max(value, min), max);
  let position;
  let drag;
  let suppressClick = false;

  try {
    const saved = JSON.parse(localStorage.getItem(positionKey));
    if (Number.isFinite(saved?.x) && Number.isFinite(saved?.y)) {
      position = {x: clamp(saved.x, 0, 1), y: clamp(saved.y, 0, 1)};
    }
  } catch { /* A movable directory also works with storage disabled. */ }

  function movementSpace() {
    const {width, height} = toggle.getBoundingClientRect();
    return {
      x: Math.max(0, document.documentElement.clientWidth - width - 2 * edge),
      y: Math.max(0, innerHeight - height - 2 * edge),
    };
  }

  function positionToggle() {
    if (!position) return;
    const room = movementSpace();
    tools.style.setProperty('--contents-left', Math.round(edge + position.x * room.x) + 'px');
    tools.style.setProperty('--contents-top', Math.round(edge + position.y * room.y) + 'px');
    tools.setAttribute('data-positioned', '');
    tools.toggleAttribute('data-contents-at-start', position.x < 0.5);
  }

  function positionPanel() {
    if (!contents.open) return;
    const bounds = toggle.getBoundingClientRect();
    const viewportWidth = document.documentElement.clientWidth;
    const above = bounds.top - edge - gap;
    const below = innerHeight - bounds.bottom - edge - gap;
    const openAbove = above >= below;
    panel.style.setProperty('--contents-panel-room', Math.max(0, openAbove ? above : below) + 'px');
    panel.setAttribute('data-positioned', '');
    const menu = panel.getBoundingClientRect();
    const preferredLeft = bounds.left + bounds.width / 2 < viewportWidth / 2
      ? bounds.left : bounds.right - menu.width;
    const left = clamp(preferredLeft, edge, Math.max(edge, viewportWidth - menu.width - edge));
    const top = openAbove ? bounds.top - menu.height - gap : bounds.bottom + gap;
    panel.style.setProperty('--contents-panel-x', left + 'px');
    panel.style.setProperty('--contents-panel-y', top + 'px');
  }

  toggle.title = '点击打开目录，拖动调整位置';
  toggle.addEventListener('pointerdown', event => {
    if (event.button !== 0 || drag) return;
    suppressClick = false;
    const {left, top} = toggle.getBoundingClientRect();
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY, left, top, moved: false};
    toggle.setPointerCapture(event.pointerId);
  });
  toggle.addEventListener('pointermove', event => {
    if (event.pointerId !== drag?.id) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved) {
      if (Math.hypot(dx, dy) < 5) return;
      drag.moved = true;
      contents.open = false;
      contents.setAttribute('data-dragging', '');
    }
    event.preventDefault();
    const room = movementSpace();
    position = {
      x: room.x ? clamp((drag.left + dx - edge) / room.x, 0, 1) : 0,
      y: room.y ? clamp((drag.top + dy - edge) / room.y, 0, 1) : 0,
    };
    positionToggle();
  });

  function endDrag(event) {
    if (event.pointerId !== drag?.id) return;
    const {moved, id} = drag;
    drag = undefined;
    contents.removeAttribute('data-dragging');
    if (toggle.hasPointerCapture(id)) toggle.releasePointerCapture(id);
    if (!moved) return;
    suppressClick = true;
    try { localStorage.setItem(positionKey, JSON.stringify(position)); }
    catch { /* The position stays in effect for this page. */ }
  }

  for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) toggle.addEventListener(event, endDrag);
  toggle.addEventListener('click', event => {
    event.preventDefault();
    if (suppressClick && event.detail !== 0) {
      suppressClick = false;
      return;
    }
    contents.open = !contents.open;
    positionPanel();
  });
  contents.addEventListener('toggle', positionPanel);
  window.addEventListener('resize', () => {
    positionToggle();
    positionPanel();
  });
  positionToggle();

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
