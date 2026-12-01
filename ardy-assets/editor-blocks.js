(() => {
  window.initSiteEditorBlockGrips = ({story, bar, move}) => {
    const layer = document.createElement('div');
    layer.className = 'note-block-grips';
    layer.setAttribute('role', 'group');
    layer.setAttribute('aria-label', '正文块排序');
    layer.hidden = true;
    document.body.append(layer);

    const grips = new Map();
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const slides = [];
    let drag;
    let dragFrame;
    let positionFrame;

    const toolbarBottom = () => Math.max(0, bar.getBoundingClientRect().bottom);
    const siblings = node => [...node.parentElement.children].filter(other => grips.has(other));

    function positionGrips() {
      const top = toolbarBottom();
      const mobile = innerWidth <= 560;
      for (const [node, grip] of grips) {
        if (drag?.slot && grip === drag.grip) continue;
        const bounds = node.getBoundingClientRect();
        grip.hidden = !bounds.width || bounds.top < top - 1 || bounds.top + 2 >= innerHeight;
        if (!grip.hidden) {
          const x = Math.max(2, bounds.left - (mobile ? 39 : 34));
          grip.style.transform = 'translate3d(' + x + 'px,' + (bounds.top + 1) + 'px,0)';
        }
      }
    }

    function queuePosition() {
      if (!grips.size || drag?.slot || positionFrame) return;
      positionFrame = requestAnimationFrame(() => {
        positionFrame = undefined;
        positionGrips();
        if (slides.some(slide => slide.playState === 'running')) queuePosition();
      });
    }

    const observer = new ResizeObserver(queuePosition);
    observer.observe(story);
    observer.observe(bar);
    window.addEventListener('resize', queuePosition);
    window.addEventListener('scroll', queuePosition, {passive: true});
    window.addEventListener('keydown', event => {
      if (event.key === 'Escape' && drag) {
        event.preventDefault();
        finish();
      }
    });

    function slideNeighbors(parent, change) {
      const previous = reducedMotion.matches ? [] : [...parent.children]
        .filter(node => node.getClientRects().length && !node.classList.contains('note-block-slot'))
        .map(node => [node, node.getBoundingClientRect().top]);
      for (const slide of slides.splice(0)) slide.cancel();
      change();
      for (const [node, before] of previous) {
        if (!node.getClientRects().length) continue;
        const delta = before - node.getBoundingClientRect().top;
        if (Math.abs(delta) > 0.5) slides.push(node.animate(
          [{translate: '0 ' + delta + 'px'}, {translate: '0 0'}],
          {duration: 160, easing: 'cubic-bezier(.22,.68,.32,1)'},
        ));
      }
    }

    function beginPreview(gesture) {
      const {node, grip} = gesture;
      const bounds = node.getBoundingClientRect();
      const ghost = node.cloneNode(true);
      ghost.className = 'note-block-ghost';
      ghost.removeAttribute('id');
      ghost.removeAttribute('data-edit-part');
      ghost.removeAttribute('data-note-grip');
      ghost.removeAttribute('contenteditable');
      ghost.setAttribute('aria-hidden', 'true');
      ghost.inert = true;
      for (const child of ghost.querySelectorAll('[id]')) child.removeAttribute('id');
      const typography = getComputedStyle(node);
      for (const property of ['fontFamily', 'fontSize', 'fontWeight', 'lineHeight', 'letterSpacing', 'textAlign', 'color']) {
        ghost.style[property] = typography[property];
      }
      ghost.style.width = bounds.width + 'px';

      const slot = node.cloneNode(false);
      slot.removeAttribute('id');
      slot.removeAttribute('data-edit-part');
      slot.removeAttribute('contenteditable');
      slot.setAttribute('aria-hidden', 'true');
      slot.classList.add('note-block-slot');
      slot.style.height = bounds.height + 'px';
      node.before(slot);
      node.classList.add('note-block-drag-origin');
      grip.classList.add('is-dragging');
      layer.append(ghost);
      Object.assign(gesture, {bounds, slot, ghost});
    }

    function insideColumn({node, point}) {
      const column = node.parentElement.getBoundingClientRect();
      return point.y >= toolbarBottom() && point.y < innerHeight &&
        point.x >= column.left - 48 && point.x <= column.right + 36;
    }

    function previewPosition(gesture) {
      const {node, slot, point} = gesture;
      if (!insideColumn(gesture)) return;
      const bounds = slot.getBoundingClientRect();
      if (point.y >= bounds.top && point.y <= bounds.bottom) return;
      let target;
      let after;
      let distance = Infinity;
      const top = toolbarBottom();
      for (const candidate of siblings(node)) {
        if (candidate === node) continue;
        const rect = candidate.getBoundingClientRect();
        if (rect.bottom <= top || rect.top >= innerHeight) continue;
        const gap = Math.max(0, rect.top - point.y, point.y - rect.bottom);
        if (gap >= distance) continue;
        target = candidate;
        after = point.y > (rect.top + rect.bottom) / 2;
        distance = gap;
      }
      if (!target || (after ? target.nextElementSibling : target.previousElementSibling) === slot) return;
      slideNeighbors(node.parentElement, () => after ? target.after(slot) : target.before(slot));
      gesture.destination = {target, after};
    }

    function dragTick() {
      const gesture = drag;
      if (!gesture?.slot) return;
      const {point, start, bounds, ghost} = gesture;
      const top = toolbarBottom();
      const edge = 62;
      if (point.y >= top && point.y < top + edge) window.scrollBy({top: -12, behavior: 'instant'});
      if (point.y < innerHeight && point.y > innerHeight - edge) window.scrollBy({top: 12, behavior: 'instant'});
      if (gesture.lastPoint !== point || gesture.scrollTop !== window.scrollY) {
        previewPosition(gesture);
        gesture.lastPoint = point;
        gesture.scrollTop = window.scrollY;
      }
      const x = Math.max(4, Math.min(innerWidth - bounds.width - 4, bounds.left + point.x - start.x));
      const y = bounds.top + point.y - start.y;
      ghost.style.transform = 'translate3d(' + x + 'px,' + y + 'px,0)';
      positionGrips();
      dragFrame = requestAnimationFrame(dragTick);
    }

    function finish(commit = false) {
      const gesture = drag;
      if (!gesture) return;
      const {node, grip, id, slot, ghost, destination} = gesture;
      drag = undefined;
      cancelAnimationFrame(dragFrame);
      if (slot) {
        slideNeighbors(node.parentElement, () => {
          slot.remove();
          ghost.remove();
          node.classList.remove('note-block-drag-origin');
          if (commit && destination) move(node, destination.target, destination.after);
        });
      }
      grip.classList.remove('is-dragging');
      if (grip.hasPointerCapture(id)) grip.releasePointerCapture(id);
      queuePosition();
    }

    function addGrip(node) {
      const grip = document.createElement('button');
      grip.type = 'button';
      grip.className = 'note-inline-grip';
      grip.dataset.gripFor = node.dataset.editPart ?? '';
      const label = node.tagName === 'P' ? '拖动段落' : node.matches('ol, ul') ? '拖动列表' : '拖动标题';
      grip.setAttribute('aria-label', label);
      grip.title = label + '，也可用上下方向键移动';
      grip.hidden = true;
      node.dataset.noteGrip = '';
      layer.append(grip);
      grips.set(node, grip);
      grip.addEventListener('pointerdown', event => {
        if (event.button !== 0 || drag) return;
        event.preventDefault();
        const start = {x: event.clientX, y: event.clientY};
        drag = {node, grip, id: event.pointerId, start, point: start};
        grip.setPointerCapture(event.pointerId);
      });
      grip.addEventListener('pointermove', event => {
        if (event.pointerId !== drag?.id) return;
        drag.point = {x: event.clientX, y: event.clientY};
        if (!drag.slot && Math.hypot(drag.point.x - drag.start.x, drag.point.y - drag.start.y) >= 5) {
          beginPreview(drag);
          dragTick();
        }
      });
      grip.addEventListener('pointerup', event => {
        if (event.pointerId !== drag?.id) return;
        drag.point = {x: event.clientX, y: event.clientY};
        if (drag.slot) previewPosition(drag);
        finish(insideColumn(drag));
      });
      const cancel = event => { if (event.pointerId === drag?.id) finish(); };
      grip.addEventListener('pointercancel', cancel);
      grip.addEventListener('lostpointercapture', cancel);
      grip.addEventListener('keydown', event => {
        if (!['ArrowUp', 'ArrowDown'].includes(event.key)) return;
        const down = event.key === 'ArrowDown';
        const neighbors = siblings(node);
        const target = neighbors[neighbors.indexOf(node) + (down ? 1 : -1)];
        if (!target) return;
        event.preventDefault();
        slideNeighbors(node.parentElement, () => move(node, target, down));
        node.scrollIntoView({block: 'nearest'});
        queuePosition();
      });
    }

    function update(nodes) {
      const active = new Set(nodes);
      if (drag && !active.has(drag.node)) finish();
      for (const [node, grip] of grips) {
        if (active.has(node)) continue;
        grip.remove();
        delete node.dataset.noteGrip;
        grips.delete(node);
      }
      const counts = new Map();
      for (const node of nodes) counts.set(node.parentElement, (counts.get(node.parentElement) ?? 0) + 1);
      for (const node of nodes) {
        if (!grips.has(node)) addGrip(node);
        grips.get(node).disabled = counts.get(node.parentElement) < 2;
      }
      layer.hidden = !grips.size;
      queuePosition();
    }

    return {
      update,
      cancel: () => finish(),
      focus: node => grips.get(node)?.focus({preventScroll: true}),
    };
  };
})();
