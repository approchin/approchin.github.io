(() => {
  // Kept separate from the page editor so the same controls work on every article.
  window.initSiteEditorFormatting = ({story, bar, isEditing, onChange, runCommand}) => {
    const buttons = [...bar.querySelectorAll('[data-format-command], [data-format-color]')];
    const protectedSelector = '[data-note-tex], .arithmatex, .katex, [contenteditable="false"]';
    let saved = null;

    function elementFor(node) {
      return node?.nodeType === Node.ELEMENT_NODE ? node : node?.parentElement;
    }

    function editableFor(node) {
      const element = elementFor(node);
      if (!element || element.closest(protectedSelector)) return null;
      const editable = element.closest('[contenteditable="true"]');
      return editable && story.contains(editable) ? editable : null;
    }

    function validRange(range, allowWholeAtoms = false) {
      const host = editableFor(range.startContainer);
      if (!host || host !== editableFor(range.endContainer)) return null;
      // Formatting a selection that crosses a rendered formula could alter its
      // generated markup. Leave the formula and its underlying TeX untouched.
      if (!allowWholeAtoms && [...host.querySelectorAll(protectedSelector)].some(node => range.intersectsNode(node))) return null;
      return {host, range: range.cloneRange()};
    }

    function colorValue(value) {
      const probe = document.createElement('span');
      probe.style.color = value;
      return probe.style.color.toLowerCase();
    }

    function queryState(command) {
      try { return document.queryCommandState(command); }
      catch { return false; }
    }

    function queryColor() {
      try { return colorValue(document.queryCommandValue('foreColor')); }
      catch { return ''; }
    }

    function formatColor(button, host) {
      const value = button.dataset.formatColor;
      return value === 'default' ? getComputedStyle(host).color : value;
    }

    function update() {
      if (!isEditing()) saved = null;
      if (saved && (!saved.host.isConnected || !validRange(saved.range, true))) saved = null;
      const available = Boolean(saved && validRange(saved.range));
      const color = available ? queryColor() : '';
      for (const button of buttons) {
        button.disabled = !available;
        if (!button.hasAttribute('aria-pressed')) continue;
        const active = available && (button.dataset.formatColor
          ? color === colorValue(formatColor(button, saved.host))
          : queryState(button.dataset.formatCommand));
        button.setAttribute('aria-pressed', String(Boolean(active)));
      }
    }

    function capture() {
      if (!isEditing()) { update(); return; }
      const selection = window.getSelection();
      if (selection?.rangeCount) {
        const range = selection.getRangeAt(0);
        const current = validRange(range, true);
        if (current) saved = current;
        else if (story.contains(range.startContainer) || story.contains(range.endContainer)) saved = null;
      }
      update();
    }

    function apply(button) {
      if (!isEditing() || !saved || !saved.host.isConnected) { update(); return; }
      const current = validRange(saved.range);
      if (!current) { saved = null; update(); return; }
      const selection = window.getSelection();
      if (!selection) return;
      current.host.focus({preventScroll: true});
      selection.removeAllRanges();
      selection.addRange(current.range);
      const command = button.dataset.formatColor ? 'foreColor' : button.dataset.formatCommand;
      const value = formatColor(button, current.host) || null;
      let applied = false;
      const execute = () => document.execCommand(command, false, value);
      try { applied = runCommand ? runCommand(execute, current.host) : execute(); }
      catch { /* The browser may not support a particular formatting command. */ }
      capture();
      if (applied && typeof onChange === 'function') onChange();
    }

    for (const button of buttons) {
      // Retain the selected text when a pointer or touch activates a control.
      button.addEventListener('pointerdown', event => event.preventDefault());
      button.addEventListener('click', () => apply(button));
    }
    document.addEventListener('selectionchange', capture);
    story.addEventListener('input', capture);
    story.addEventListener('focusin', capture);
    update();
    return {
      update,
      selection: () => saved && validRange(saved.range),
      blockSelection: () => saved && validRange(saved.range, true),
    };
  };
})();
