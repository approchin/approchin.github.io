(() => {
  window.initSiteEditorBlockDrag = ({handle, bar, current, move}) => {
    const paragraphs = node => [...node.parentElement.querySelectorAll(':scope > p[contenteditable="true"]:not([hidden])')];
    let drag;
    let guide;
    let frame;

    function indicate(destination) {
      if (guide?.node === destination?.node && guide?.after === destination?.after) return;
      if (guide) delete guide.node.dataset.noteBlockDrop;
      guide = destination;
      if (guide) guide.node.dataset.noteBlockDrop = guide.after ? 'after' : 'before';
    }

    function destination(node, {x, y}) {
      const top = Math.max(0, bar.getBoundingClientRect().bottom);
      const column = node.parentElement.getBoundingClientRect();
      if (y < top || y >= innerHeight || x < column.left || x > column.right) return null;
      let closest;
      let distance = Infinity;
      for (const candidate of paragraphs(node)) {
        const bounds = candidate.getBoundingClientRect();
        if (bounds.bottom <= top || bounds.top >= innerHeight) continue;
        const gap = Math.max(0, bounds.top - y, y - bounds.bottom);
        if (gap >= distance) continue;
        closest = {node: candidate, after: y > (bounds.top + bounds.bottom) / 2};
        distance = gap;
      }
      return closest?.node !== node ? closest : null;
    }

    function animate() {
      if (!drag?.started) return;
      const top = Math.max(0, bar.getBoundingClientRect().bottom);
      const {y} = drag.point;
      const edge = 56;
      if (y >= top && y < top + edge) window.scrollBy({top: -12, behavior: 'instant'});
      if (y <= innerHeight && y > innerHeight - edge) window.scrollBy({top: 12, behavior: 'instant'});
      indicate(destination(drag.node, drag.point));
      frame = requestAnimationFrame(animate);
    }

    function cancel() {
      if (!drag) return;
      const {id} = drag;
      drag = undefined;
      cancelAnimationFrame(frame);
      indicate(null);
      handle.classList.remove('is-dragging');
      if (handle.hasPointerCapture(id)) handle.releasePointerCapture(id);
    }

    handle.addEventListener('pointerdown', event => {
      const node = current();
      if (!node || event.button !== 0 || drag) return;
      event.preventDefault();
      const start = {x: event.clientX, y: event.clientY};
      drag = {node, id: event.pointerId, start, point: start, started: false};
      handle.setPointerCapture(event.pointerId);
    });
    handle.addEventListener('pointermove', event => {
      if (event.pointerId !== drag?.id) return;
      drag.point = {x: event.clientX, y: event.clientY};
      if (!drag.started && Math.hypot(event.clientX - drag.start.x, event.clientY - drag.start.y) >= 5) {
        drag.started = true;
        handle.classList.add('is-dragging');
        animate();
      }
    });
    handle.addEventListener('pointerup', event => {
      if (event.pointerId !== drag?.id) return;
      const {node, started} = drag;
      const target = started && destination(node, {x: event.clientX, y: event.clientY});
      cancel();
      if (target) move(node, target.node, target.after);
    });
    handle.addEventListener('pointercancel', cancel);
    handle.addEventListener('lostpointercapture', cancel);
    handle.addEventListener('keydown', event => {
      if (!['ArrowUp', 'ArrowDown'].includes(event.key)) return;
      const node = current();
      if (!node) return;
      event.preventDefault();
      const siblings = paragraphs(node);
      const down = event.key === 'ArrowDown';
      const target = siblings[siblings.indexOf(node) + (down ? 1 : -1)];
      if (target && move(node, target, down)) node.scrollIntoView({block: 'nearest'});
    });
    return {cancel};
  };
})();
