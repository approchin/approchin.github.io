(() => {
  window.initSiteCatalogEditor = ({story, bar, source, onChange}) => {
    const regions = [...story.querySelectorAll('[data-catalog-section]')];
    const rows = source.catalog;
    if (!regions.length || !Array.isArray(rows)) return null;
    const rowBySlug = new Map(rows.map(row => [row.slug, row]));
    const slugOf = item => item.querySelector('[data-project]')?.dataset.project;
    const cards = new Map(regions.flatMap(region => [...region.children].map(item => [slugOf(item), item])));
    if (cards.size !== rows.length || rows.some(row => !cards.has(row.slug))) return null;

    const undoButton = bar.querySelector('#note-catalog-undo');
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const animations = [];
    const past = [];
    const future = [];
    const order = () => regions.map(region => [...region.children].map(slugOf));
    const sameOrder = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    const countColumns = region => getComputedStyle(region).gridTemplateColumns.split(/\s+/).length;
    const inside = (point, box) => point.x >= box.left && point.x <= box.right &&
      point.y >= box.top && point.y <= box.bottom;
    let baseline = order();
    let editing = false;
    let drag;
    let frame;

    bar.classList.add('note-catalog-bar');
    function update() {
      if (undoButton) undoButton.hidden = !past.length;
      onChange();
    }

    function slide(region, change) {
      const old = reducedMotion.matches ? [] : [...region.children]
        .filter(item => item !== drag?.item)
        .map(item => [item, item.getBoundingClientRect()]);
      for (const animation of animations.splice(0)) animation.cancel();
      change();
      for (const [item, before] of old) {
        const after = item.getBoundingClientRect();
        const x = before.left - after.left;
        const y = before.top - after.top;
        if (Math.abs(x) + Math.abs(y) > .5) {
          animations.push(item.animate([{translate: x + 'px ' + y + 'px'}, {translate: '0 0'}],
            {duration: 165, easing: 'cubic-bezier(.22,.68,.32,1)'}));
        }
      }
    }

    function arrange(snapshot, animate) {
      for (const [index, region] of regions.entries()) {
        const previous = [...region.children].map(slugOf);
        const next = snapshot[index];
        if (sameOrder(previous, next)) continue;
        const change = () => region.append(...next.map(slug => cards.get(slug)));
        if (animate) slide(region, change);
        else change();
      }
    }

    function record(before) {
      if (!sameOrder(before, order())) {
        past.push(before);
        future.length = 0;
      }
      update();
    }

    function undo(redo = false) {
      if (drag) finish(false);
      const from = redo ? future : past;
      const to = redo ? past : future;
      const snapshot = from.pop();
      if (!snapshot) return;
      to.push(order());
      arrange(snapshot, true);
      update();
    }

    undoButton?.addEventListener('click', () => undo());

    function beginPreview() {
      const {item, bounds} = drag;
      const ghost = item.cloneNode(true);
      ghost.classList.add('note-catalog-ghost');
      ghost.querySelector('.note-catalog-grip')?.remove();
      ghost.removeAttribute('id');
      for (const node of ghost.querySelectorAll('[id]')) node.removeAttribute('id');
      ghost.setAttribute('aria-hidden', 'true');
      ghost.inert = true;
      ghost.style.width = bounds.width + 'px';
      document.body.append(ghost);
      item.classList.add('note-catalog-placeholder');
      drag.ghost = ghost;
    }

    function cardBounds(item, regionBounds) {
      const left = regionBounds.left + item.offsetLeft;
      const top = regionBounds.top + item.offsetTop;
      return {left, top, right: left + item.offsetWidth, bottom: top + item.offsetHeight};
    }

    function updateTarget() {
      const {item, region, point} = drag;
      const regionBounds = region.getBoundingClientRect();
      if (!inside(point, regionBounds) || inside(point, cardBounds(item, regionBounds))) return;
      let nearest;
      let distance = Infinity;
      for (const candidate of region.children) {
        if (candidate === item) continue;
        const bounds = cardBounds(candidate, regionBounds);
        const x = Math.max(bounds.left - point.x, point.x - bounds.right, 0);
        const y = Math.max(bounds.top - point.y, point.y - bounds.bottom, 0);
        const gap = x * x + y * y;
        if (gap < distance) {
          nearest = {candidate, bounds};
          distance = gap;
        }
      }
      if (!nearest) return;
      const {candidate, bounds} = nearest;
      const after = point.y > bounds.bottom || (point.y >= bounds.top && (countColumns(region) > 1
        ? point.x > (bounds.left + bounds.right) / 2 : point.y > (bounds.top + bounds.bottom) / 2));
      if ((after ? candidate.nextElementSibling : candidate.previousElementSibling) === item) return;
      slide(region, () => after ? candidate.after(item) : candidate.before(item));
    }

    function tick() {
      if (!drag?.ghost) return;
      const {point, initial, bounds, ghost} = drag;
      const top = Math.max(0, bar.getBoundingClientRect().bottom);
      if (point.y >= top && point.y < top + 55) window.scrollBy({top: -11, behavior: 'instant'});
      if (point.y < innerHeight && point.y > innerHeight - 55) window.scrollBy({top: 11, behavior: 'instant'});
      if (drag.previousPoint !== point || drag.previousScroll !== window.scrollY) {
        updateTarget();
        drag.previousPoint = point;
        drag.previousScroll = window.scrollY;
      }
      const x = bounds.left + point.x - initial.x;
      const y = bounds.top + point.y - initial.y;
      ghost.style.transform = 'translate3d(' + x + 'px,' + y + 'px,0)';
      frame = requestAnimationFrame(tick);
    }

    function finish(commit) {
      if (!drag) return;
      const {before, item, id, ghost} = drag;
      drag = undefined;
      cancelAnimationFrame(frame);
      ghost?.remove();
      item.classList.remove('note-catalog-placeholder');
      if (story.hasPointerCapture(id)) story.releasePointerCapture(id);
      if (commit) record(before);
      else {
        arrange(before, true);
        update();
      }
    }

    story.addEventListener('pointerdown', event => {
      if (!editing || drag || event.button !== 0) return;
      if (event.pointerType === 'touch' && !event.target.closest('.note-catalog-grip')) return;
      const item = event.target.closest('.catalog-grid > li');
      const region = item?.parentElement;
      if (!regions.includes(region) || region.children.length < 2) return;
      event.preventDefault();
      const point = {x: event.clientX, y: event.clientY};
      drag = {item, region, id: event.pointerId, initial: point, point, before: order(), bounds: item.getBoundingClientRect()};
      story.setPointerCapture(event.pointerId);
    });

    story.addEventListener('pointermove', event => {
      if (event.pointerId !== drag?.id) return;
      drag.point = {x: event.clientX, y: event.clientY};
      if (!drag.ghost && Math.hypot(drag.point.x - drag.initial.x, drag.point.y - drag.initial.y) >= 5) {
        beginPreview();
        tick();
      }
    });
    story.addEventListener('pointerup', event => {
      if (event.pointerId !== drag?.id) return;
      const point = {x: event.clientX, y: event.clientY};
      finish(Boolean(drag.ghost && inside(point, drag.region.getBoundingClientRect())));
    });
    const cancel = event => { if (event.pointerId === drag?.id) finish(false); };
    story.addEventListener('pointercancel', cancel);
    story.addEventListener('lostpointercapture', cancel);
    story.addEventListener('click', event => {
      if (editing && event.target.closest('.catalog-card')) event.preventDefault();
    });
    window.addEventListener('keydown', event => {
      if (editing && drag && event.key === 'Escape') {
        event.preventDefault();
        finish(false);
      }
    });

    function addGrip(item, region) {
      const grip = document.createElement('button');
      grip.className = 'note-catalog-grip';
      grip.type = 'button';
      grip.setAttribute('aria-label', '移动 ' + item.querySelector('.catalog-label strong').textContent);
      grip.title = '拖动排序，也可以按方向键移动';
      item.prepend(grip);
      grip.addEventListener('keydown', event => {
        const columns = countColumns(region);
        const step = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns}[event.key];
        if (!step) return;
        const target = region.children[[...region.children].indexOf(item) + step];
        if (!target) return;
        event.preventDefault();
        const before = order();
        slide(region, () => step > 0 ? target.after(item) : target.before(item));
        grip.focus({preventScroll: true});
        record(before);
      });
    }

    function setEditing(active) {
      if (editing === active) return;
      if (drag) finish(false);
      editing = active;
      story.classList.toggle('catalog-editing', active);
      for (const region of regions) {
        for (const item of region.children) {
          if (active && region.children.length > 1) addGrip(item, region);
          if (!active) item.querySelector('.note-catalog-grip')?.remove();
        }
      }
      update();
    }

    function draft() {
      const parts = [...source.parts];
      for (const [index, region] of regions.entries()) {
        const section = region.dataset.catalogSection;
        const encoded = rows.filter(row => row.section === section);
        const slugs = order()[index];
        for (const [i, slug] of slugs.entries()) parts[encoded[i].part] = source.parts[rowBySlug.get(slug).part];
      }
      return parts.join('');
    }

    function restore() {
      if (drag) finish(false);
      arrange(baseline, false);
      past.length = 0;
      future.length = 0;
      update();
    }

    function acceptPublished() {
      baseline = order();
      past.length = 0;
      future.length = 0;
      update();
    }

    return {setEditing, draft, restore, acceptPublished, undo, changed: () => !sameOrder(baseline, order())};
  };
})();
