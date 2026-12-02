(() => {
  window.initSiteEditorBlockGrips = ({story, bar, move, onSelectionChange}) => {
    const layer = document.createElement('div');
    layer.className = 'note-block-grips';
    layer.setAttribute('role', 'group');
    layer.setAttribute('aria-label', '正文块排序');
    layer.hidden = true;
    document.body.append(layer);

    const grips = new Map();
    const selected = new Set();
    const selectionButton = bar.querySelector('#note-multi-select');
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const slides = [];
    let drag;
    let dragFrame;
    let positionFrame;
    let selectionAnchor;
    let selectionMode = false;

    const toolbarBottom = () => Math.max(0, bar.getBoundingClientRect().bottom);
    const siblings = node => [...node.parentElement.children].filter(other => grips.has(other));
    const selectedWith = node => selected.has(node) ? siblings(node).filter(other => selected.has(other)) : [node];

    function showSelection() {
      for (const [node, grip] of grips) {
        const active = selected.has(node);
        node.toggleAttribute('data-note-block-selected', active);
        grip.setAttribute('aria-pressed', String(active));
      }
      if (selectionButton) {
        selectionButton.setAttribute('aria-pressed', String(selectionMode));
        selectionButton.textContent = selected.size ? '已选 ' + selected.size + ' 块' : '多选块';
      }
    }

    function clearSelection() {
      const hadSelection = selected.size > 0;
      selected.clear();
      selectionAnchor = undefined;
      showSelection();
      if (hadSelection) onSelectionChange?.();
    }

    function toggleSelected(node, range = false) {
      const neighbors = siblings(node);
      const start = neighbors.indexOf(selectionAnchor);
      if (range && start >= 0) {
        const end = neighbors.indexOf(node);
        selected.clear();
        for (const block of neighbors.slice(Math.min(start, end), Math.max(start, end) + 1)) selected.add(block);
      } else {
        if ([...selected].some(other => other.parentElement !== node.parentElement)) selected.clear();
        if (selected.has(node)) selected.delete(node);
        else selected.add(node);
        selectionAnchor = node;
      }
      showSelection();
      onSelectionChange?.();
    }

    selectionButton?.addEventListener('click', () => {
      selectionMode = !selectionMode;
      if (selectionMode) showSelection();
      else clearSelection();
    });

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
      if (event.key !== 'Escape' || document.querySelector('dialog[open]')) return;
      if (drag) {
        event.preventDefault();
        finish();
      } else if (selected.size || selectionMode) {
        event.preventDefault();
        selectionMode = false;
        clearSelection();
      }
    });
    story.addEventListener('pointerdown', () => {
      if (!drag && !selectionMode && selected.size) clearSelection();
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

    function copyForPreview(node) {
      const copy = node.cloneNode(true);
      for (const name of ['id', 'data-edit-part', 'data-note-grip', 'data-note-block-selected', 'contenteditable']) {
        copy.removeAttribute(name);
      }
      for (const child of copy.querySelectorAll('[id]')) child.removeAttribute('id');
      const typography = getComputedStyle(node);
      for (const property of ['fontFamily', 'fontSize', 'fontWeight', 'lineHeight', 'letterSpacing', 'textAlign', 'color']) {
        copy.style[property] = typography[property];
      }
      return copy;
    }

    function beginPreview(gesture) {
      const {node, grip, blocks} = gesture;
      const bounds = node.getBoundingClientRect();
      const group = blocks.length > 1;
      const ghost = group ? document.createElement('div') : copyForPreview(node);
      ghost.className = group ? 'note-block-ghost note-block-ghost-group' : 'note-block-ghost';
      if (group) {
        for (const block of blocks.slice(0, 3)) {
          const copy = copyForPreview(block);
          copy.className = 'note-block-ghost-item';
          ghost.append(copy);
        }
      }
      ghost.setAttribute('aria-hidden', 'true');
      ghost.inert = true;
      ghost.style.width = bounds.width + 'px';

      const slot = group ? document.createElement('div') : node.cloneNode(false);
      slot.removeAttribute('id');
      slot.removeAttribute('data-edit-part');
      slot.removeAttribute('data-note-block-selected');
      slot.removeAttribute('contenteditable');
      slot.setAttribute('aria-hidden', 'true');
      slot.classList.add('note-block-slot');
      slot.dataset.noteGrip = '';
      const height = blocks.reduce((sum, block) => sum + block.getBoundingClientRect().height, 0);
      slot.style.height = height + (blocks.length - 1) * 8 + 'px';
      blocks[0].before(slot);
      for (const block of blocks) block.classList.add('note-block-drag-origin');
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
      const {node, slot, point, blocks} = gesture;
      if (!insideColumn(gesture)) return;
      const bounds = slot.getBoundingClientRect();
      if (point.y >= bounds.top && point.y <= bounds.bottom) return;
      let target;
      let after;
      let distance = Infinity;
      const top = toolbarBottom();
      for (const candidate of siblings(node)) {
        if (blocks.includes(candidate)) continue;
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
      const {node, grip, id, slot, ghost, destination, blocks} = gesture;
      drag = undefined;
      cancelAnimationFrame(dragFrame);
      if (slot) {
        slideNeighbors(node.parentElement, () => {
          slot.remove();
          ghost.remove();
          for (const block of blocks) block.classList.remove('note-block-drag-origin');
          if (commit && destination) move(blocks.length === 1 ? node : blocks, destination.target, destination.after);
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
      const label = node.tagName === 'P' ? '拖动段落' : node.matches('ol, ul') ? '拖动列表'
        : node.matches('.arithmatex') ? '拖动公式' : node.tagName === 'PRE' ? '拖动代码块' : '拖动标题';
      grip.setAttribute('aria-label', label);
      grip.title = label + '。Shift 选连续块，Cmd 或 Ctrl 逐个选';
      grip.hidden = true;
      node.dataset.noteGrip = '';
      layer.append(grip);
      grips.set(node, grip);
      grip.addEventListener('pointerdown', event => {
        if (event.button !== 0 || drag) return;
        event.preventDefault();
        if (event.shiftKey || event.metaKey || event.ctrlKey || (selectionMode && !selected.has(node))) {
          toggleSelected(node, event.shiftKey);
          return;
        }
        if (!selected.has(node)) clearSelection();
        const start = {x: event.clientX, y: event.clientY};
        drag = {node, grip, id: event.pointerId, start, point: start, blocks: selectedWith(node)};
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
        const deselect = selectionMode && !drag.slot;
        drag.point = {x: event.clientX, y: event.clientY};
        if (drag.slot) previewPosition(drag);
        finish(insideColumn(drag));
        if (deselect) toggleSelected(node);
      });
      const cancel = event => { if (event.pointerId === drag?.id) finish(); };
      grip.addEventListener('pointercancel', cancel);
      grip.addEventListener('lostpointercapture', cancel);
      grip.addEventListener('keydown', event => {
        if (event.key === ' ' || event.key === 'Enter') {
          event.preventDefault();
          toggleSelected(node, event.shiftKey);
          return;
        }
        if (!['ArrowUp', 'ArrowDown'].includes(event.key)) return;
        const down = event.key === 'ArrowDown';
        const neighbors = siblings(node);
        const blocks = selectedWith(node);
        const edge = down ? blocks.at(-1) : blocks[0];
        const target = neighbors[neighbors.indexOf(edge) + (down ? 1 : -1)];
        if (!target) return;
        event.preventDefault();
        slideNeighbors(node.parentElement, () => move(blocks.length === 1 ? node : blocks, target, down));
        node.scrollIntoView({block: 'nearest'});
        queuePosition();
      });
    }

    function update(nodes) {
      const active = new Set(nodes);
      if (drag && !drag.blocks.every(node => active.has(node))) finish();
      for (const [node, grip] of grips) {
        if (active.has(node)) continue;
        grip.remove();
        delete node.dataset.noteGrip;
        delete node.dataset.noteBlockSelected;
        selected.delete(node);
        grips.delete(node);
      }
      const counts = new Map();
      for (const node of nodes) counts.set(node.parentElement, (counts.get(node.parentElement) ?? 0) + 1);
      for (const node of nodes) {
        if (!grips.has(node)) addGrip(node);
        grips.get(node).disabled = counts.get(node.parentElement) < 2;
      }
      layer.hidden = !grips.size;
      if (!active.has(selectionAnchor)) selectionAnchor = undefined;
      const canSelect = [...counts.values()].some(count => count > 1);
      if (!canSelect) selectionMode = false;
      if (selectionButton) selectionButton.disabled = !canSelect;
      showSelection();
      queuePosition();
    }

    return {
      update,
      selection: () => {
        const first = selected.values().next().value;
        return first ? selectedWith(first) : [];
      },
      cancel: () => finish(),
      focus: node => grips.get(node)?.focus({preventScroll: true}),
    };
  };
})();
