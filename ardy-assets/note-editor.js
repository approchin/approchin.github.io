(() => {
  const byId = id => document.getElementById(id);
  const story = document.querySelector('main');
  const metadata = byId('note-editor-data');
  if (!story || !metadata) return;

  const source = JSON.parse(metadata.textContent);
  const catalogPage = source.style === 'catalog' && source.path === 'projects.json';
  const content = window.siteEditorContent;
  if (!content && !catalogPage) return;
  const renderMath = (node, tex, display, throwOnError) => window.katex.render(tex, node, {
    displayMode: display, throwOnError, trust: false,
  });
  function initializeMath(root) {
    for (const math of root.querySelectorAll('.arithmatex')) {
      const info = content.mathInfo(math);
      if (!info) continue;
      math.dataset.noteTex = info.tex;
      if (info.display) math.dataset.noteDisplay = 'true';
      math.contentEditable = 'false';
      if (window.katex && !math.querySelector('.katex')) renderMath(math, info.tex, info.display, false);
    }
  }
  const fields = [...story.querySelectorAll('[data-edit-field]')];
  const titleField = fields.find(field => field.dataset.editField === 'title');
  function syncTabTitle(meta) {
    if (!titleField || typeof meta?.title !== 'string') return;
    const title = titleField.innerText.replace(/\s+/g, ' ').trim();
    if (title) document.title = title;
  }
  syncTabTitle(source.meta);
  const publishedView = window.initSitePublishedView?.(story, source);
  if (publishedView?.showCached()) return;
  if (!catalogPage) initializeMath(story);
  const file = source.path ?? 'ardy-notes.md';
  const records = [...story.querySelectorAll('[data-edit-part]')];
  const articlePathAllowed = /^(?:[a-z][a-z\d-]*\.md|(?:streamtalk|g1-contact-study|agentic-robot|lingbot-wsp|wsp)\/index\.html)$/.test(file);
  if (!/^[0-9a-f]{40}$/.test(source.sha) ||
      (!catalogPage && ((!records.length && !fields.length) || !articlePathAllowed))) return;
  const toggle = byId('note-edit-toggle');
  const shortcut = byId('note-edit-shortcut');
  const bar = byId('note-edit-bar');
  const notice = byId('note-edit-notice');
  const catalog = catalogPage ? window.initSiteCatalogEditor?.({story, bar, source, onChange: updateButtons}) : null;
  if (catalogPage && !catalog) return;
  const addParagraph = byId('note-edit-insert');
  const addHeading = byId('note-edit-heading');
  const headingDialog = byId('note-heading-dialog');
  const listButtons = [...bar.querySelectorAll('[data-note-list]')];
  const addTable = byId('note-edit-table');
  const tableDialog = byId('note-table-dialog');
  const tableMarkdown = byId('note-table-markdown');
  const tablePreview = byId('note-table-preview');
  const tableSubmit = byId('note-table-submit');
  const tableError = byId('note-table-error');
  const deleteBlock = byId('note-edit-delete');
  const undoDelete = byId('note-edit-restore');
  const splitBlock = byId('note-split-block');
  const undoMove = byId('note-undo-move');
  const addFormula = byId('note-edit-formula');
  const mathDialog = byId('note-math-dialog');
  const mathInput = byId('note-math-input');
  const mathLayout = byId('note-math-layout');
  const mathPreview = byId('note-math-preview');
  const mathSubmit = byId('note-math-submit');
  const mathError = byId('note-math-error');
  const mathDelete = byId('note-math-delete');
  const tableTools = byId('note-edit-table-tools');
  const tableButtons = [...tableTools.querySelectorAll('[data-table-action]')];
  const publish = byId('note-edit-publish');
  const dialog = byId('note-publish-dialog');
  const tokenField = byId('note-token');
  const submit = byId('note-token-submit');
  const returnToEdit = byId('note-token-cancel');
  const message = byId('note-publish-message');
  const articlePath = '/repos/approchin/approchin.github.io/contents/' + file.split('/').map(encodeURIComponent).join('/');
  const nodeEntries = new WeakMap();
  const formulaAction = 'data-note-formula-action';
  const formulaActionAttributes = Object.entries({
    role: 'button', tabindex: '0', title: '编辑 LaTeX 公式', 'aria-label': '编辑公式',
  });
  const deletedBatches = [];
  const blockMoves = [];
  const undoHistory = [];
  const redoHistory = [];
  let nativeEdit;
  let compositionEdit;
  let lastTyping;
  let applyingEdit = false;
  let focused;
  let focusedHost;
  let focusedCell;
  let headingTarget;
  let tableTarget;
  let formulaTarget;
  let editing = false;
  let submitting = false;
  let accessToken = '';
  let dialogMode = 'unlock';
  let editViewport;
  let publishViewport;
  let refreshSession;
  const refreshWindow = 120000;
  const waitingForPage = 'GitHub 源稿已更新。新版网页发布后会自动打开。';
  let savedMeta = {...source.meta};
  let savedHeader = source.metaPart == null ? '' : source.parts[source.metaPart];

  function setFormulaAction(math, enabled) {
    const previous = math.getAttribute(formulaAction);
    if (enabled && previous === null) {
      math.setAttribute(formulaAction, JSON.stringify(formulaActionAttributes.map(([name]) => math.getAttribute(name))));
      for (const [name, value] of formulaActionAttributes) math.setAttribute(name, value);
    } else if (!enabled && previous !== null) {
      const original = JSON.parse(previous);
      for (const [index, [name]] of formulaActionAttributes.entries()) {
        if (original[index] == null) math.removeAttribute(name);
        else math.setAttribute(name, original[index]);
      }
      math.removeAttribute(formulaAction);
    }
  }

  function snapshot(item) {
    if (item.code) return item.text;
    if (item.formula) return item.node.dataset.noteTex ?? '';
    let html = item.node.innerHTML;
    if (html.includes(' ' + formulaAction + '=')) {
      const copy = item.node.cloneNode(true);
      for (const math of copy.querySelectorAll('[' + formulaAction + ']')) setFormulaAction(math, false);
      html = copy.innerHTML;
    }
    html = html.replace(/<br data-note-caret-pad="">/g, '');
    return item.table || item.list ? html.replace(/ contenteditable="true"/g, '') : html;
  }

  function entry(group, node, text, saved, htmlFormat) {
    const item = {
      group, node, text, saved, htmlFormat, table: node.tagName === 'TABLE',
      list: node.matches('ol, ul'), formula: node.matches('div.arithmatex'), code: node.tagName === 'PRE',
    };
    item.snapshot = snapshot(item);
    nodeEntries.set(node, item);
    return item;
  }

  const groups = records.map(node => {
    const index = Number(node.dataset.editPart);
    const anchor = document.createComment('Editor source position');
    node.before(anchor);
    const group = {index, anchor, entries: []};
    group.entries.push(entry(group, node, source.parts[index], true, source.htmlParts?.[index]));
    group.savedEntries = [...group.entries];
    return group;
  });
  const headerEntries = fields
    .filter(node => ['title', 'subtitle'].includes(node.dataset.editField))
    .map(node => entry(null, node, node.innerHTML, true));
  const entries = () => [...headerEntries, ...groups.flatMap(group => group.entries)];
  const isChanged = item => item.deleted ? Boolean(item.text)
    : ((item.table || item.formula) && !item.saved) || snapshot(item) !== item.snapshot;
  function layoutChanged(group) {
    const saved = group.entries.filter(item => item.saved);
    return saved.length !== group.savedEntries.length || saved.some((item, index) => item !== group.savedEntries[index]);
  }
  const changed = () => catalog ? catalog.changed() : entries().some(isChanged) || groups.some(layoutChanged);
  const blockNode = item => item.wrapper ?? item.node;
  const activeHost = target => target instanceof Element && target.closest('[contenteditable="true"]');
  function activeEntry(target) {
    for (let node = activeHost(target); node && node !== story; node = node.parentElement) {
      const item = nodeEntries.get(node);
      if (item) return item;
    }
    return null;
  }
  function formulaEntry(math) {
    const item = nodeEntries.get(math) ?? activeEntry(math);
    return item?.group && !item.deleted ? item : null;
  }
  function remember(target) {
    const formula = target instanceof Element && target.closest('.arithmatex[data-note-tex]');
    const item = formula ? formulaEntry(formula) : activeEntry(target) ?? nodeEntries.get(target);
    if (!item) return;
    focused = item;
    focusedHost = item.formula ? item.node : activeHost(target);
    focusedCell = item.table ? target.closest('th, td') : null;
  }
  const acceptsBlock = item => item?.group && !item.table && item.node.tagName !== 'FIGCAPTION';
  const isParagraph = item => item?.group && item.node.tagName === 'P' && !item.deleted;
  const isSectionHeading = item => item?.group && /^H[2-6]$/.test(item.node.tagName) && !item.deleted;
  const isMovableBlock = item => isParagraph(item) || isSectionHeading(item) ||
    (item?.group && (item.list || item.formula || item.code) && !item.deleted);
  const isDeletableBlock = item => (isMovableBlock(item) && !item.code) || (item?.group && item.table && !item.deleted);
  const blockLabel = item => item.table ? '表格' : item.list ? '列表' : item.formula ? '公式'
    : item.code ? '代码块' : item.node.tagName === 'P' ? '段落' : '标题';
  const currentParagraph = () => editing && isParagraph(focused) ? focused.node : null;

  function hasNonFormulaContent(node) {
    return [...node.childNodes].some(child => {
      if (child.nodeType === Node.TEXT_NODE) return Boolean(child.textContent.trim());
      return child instanceof Element && !child.matches('.arithmatex') &&
        (child.matches('img, svg, audio, video') || hasNonFormulaContent(child));
    });
  }

  function isFormulaBlock(item) {
    if (!item?.group || item.deleted) return false;
    return item.formula || (isParagraph(item) &&
      Boolean(item.node.querySelector('.arithmatex[data-note-tex]')) && !hasNonFormulaContent(item.node));
  }
  function insertTarget() {
    const anchors = groups.flatMap(group => group.entries).filter(acceptsBlock);
    return focused ?? anchors.find(item => !item.deleted) ?? anchors[0];
  }
  function contextualInsertTarget() {
    const anchors = entries().filter(acceptsBlock);
    const top = Math.min(innerHeight, Math.max(0, bar.getBoundingClientRect().bottom));
    const middle = (top + innerHeight) / 2;
    let closest;
    let distance = Infinity;
    for (const item of anchors) {
      if (item.deleted || !item.node.isConnected) continue;
      const rect = item.node.getBoundingClientRect();
      if (!rect.height) continue;
      if (item === focused && rect.bottom > top && rect.top < innerHeight) return item;
      const gap = Math.max(rect.top - middle, middle - rect.bottom, 0);
      if (gap < distance) {
        closest = item;
        distance = gap;
      }
    }
    return closest ?? anchors.find(item => !item.deleted) ?? anchors[0];
  }
  let formatting;
  formatting = window.initSiteEditorFormatting?.({
    story, bar, isEditing: () => editing, onChange: updateButtons,
    runCommand: (execute, host) => withEditorHistory(execute, activeEntry(host)),
  });
  const initBlockGrips = window.initSiteEditorBlockGrips ?? window.initSiteEditorParagraphGrips;
  const blockDrag = initBlockGrips?.({
    story, bar, onSelectionChange: updateDeleteButton,
    move: (...args) => withEditorHistory(() => moveBlock(...args)),
  });
  const legacyDragHandle = byId('note-drag-block');
  if (blockDrag && legacyDragHandle) legacyDragHandle.hidden = true;
  function deletionTargets() {
    const nodes = blockDrag?.selection?.() ?? [];
    if (nodes.length) {
      const items = nodes.map(node => nodeEntries.get(node));
      return {items: items.every(isMovableBlock) ? items : [], count: nodes.length};
    }
    return {items: isDeletableBlock(focused) ? [focused] : [], count: 0};
  }

  function updateDeleteButton() {
    const {items, count} = deletionTargets();
    const label = items.length === 1 ? blockLabel(items[0]) : '段落';
    const selectionLabel = count ? '删除所选 ' + count + ' 块' : '';
    deleteBlock.disabled = !editing || !items.length;
    deleteBlock.textContent = selectionLabel || '删除' + label;
    deleteBlock.title = selectionLabel || '删除当前' + label;
  }

  function updateButtons() {
    publish.disabled = submitting || !changed();
    if (catalog) return;
    addParagraph.disabled = addTable.disabled = !acceptsBlock(insertTarget());
    addHeading.disabled = !editing || !entries().some(acceptsBlock);
    for (const button of listButtons) button.disabled = addHeading.disabled;
    const formulaBlock = isFormulaBlock(focused);
    addFormula.disabled = !editing || !focused?.group || (!formulaBlock && !focusedHost?.isContentEditable);
    addFormula.title = formulaBlock ? '在当前公式下方插入独立公式' : '在正文中插入公式';
    const paragraph = currentParagraph();
    if (splitBlock) splitBlock.disabled = !paragraph;
    blockDrag?.update(editing ? entries().filter(isMovableBlock).map(item => item.node) : []);
    updateDeleteButton();
    undoDelete.hidden = !deletedBatches.length;
    if (undoMove) undoMove.hidden = !blockMoves.length;
    for (const math of story.querySelectorAll('.arithmatex[data-note-tex]')) {
      setFormulaAction(math, Boolean(editing && formulaEntry(math)));
    }
    tableTools.hidden = !(editing && focused?.table);
    for (const control of tableButtons) {
      control.disabled = tableTools.hidden || !content.canChangeTable(focused.node, focusedCell, control.dataset.tableAction);
    }
    formatting?.update();
  }

  function show(node, text) {
    node.textContent = text;
    node.hidden = !text;
  }

  function childPath(root, target) {
    if (!target || !root.contains(target)) return null;
    const path = [];
    for (let node = target; node !== root; node = node.parentNode) {
      path.unshift([...node.parentNode.childNodes].indexOf(node));
    }
    return path;
  }

  function childAt(root, path) {
    return path?.reduce((node, index) => node?.childNodes[index], root);
  }

  function selectionState(preferred) {
    const selection = window.getSelection();
    let range = selection?.rangeCount ? selection.getRangeAt(0) : null;
    const start = range?.startContainer;
    let host = activeHost(start?.nodeType === Node.ELEMENT_NODE ? start : start?.parentElement);
    if (!host) {
      const previous = formatting?.blockSelection?.();
      host = previous?.host ?? focusedHost;
      range = previous?.range ?? null;
    }
    const present = activeEntry(host);
    const item = preferred ?? present ?? focused;
    if (!item) return null;
    return {
      item, host: childPath(item.node, present === item ? host : item.node),
      start: childPath(item.node, range?.startContainer), startOffset: range?.startOffset ?? 0,
      end: childPath(item.node, range?.endContainer), endOffset: range?.endOffset ?? 0,
    };
  }

  function captureEdit(item = null, preferred) {
    return {
      layout: item ? null : groups.map(group => [...group.entries]),
      values: (item ? [item] : entries()).map(entry => ({entry, value: snapshot(entry), deleted: Boolean(entry.deleted)})),
      deleted: item ? null : [...deletedBatches], moved: item ? null : [...blockMoves],
      selection: selectionState(preferred), scrollX: window.scrollX, scrollY: window.scrollY,
      notice: notice.hidden ? '' : notice.textContent,
    };
  }

  const sameItems = (first, second) => first.length === second.length && first.every((item, index) => item === second[index]);
  const sameValue = ({entry, value, deleted}) => Boolean(entry.deleted) === deleted && snapshot(entry) === value;
  function caretKey(caret) {
    return caret && JSON.stringify([caret.host, caret.start, caret.startOffset, caret.end, caret.endOffset]);
  }

  function rememberEdit(state, inputType) {
    const reordered = state.layout?.some((order, index) => !sameItems(order, groups[index].entries));
    if (!reordered && state.values.every(sameValue)) return;
    const item = state.values[0]?.entry;
    const now = performance.now();
    const groupTyping = ['insertText', 'deleteContentBackward', 'deleteContentForward'].includes(inputType);
    const joinsLast = groupTyping && lastTyping?.item === item && lastTyping.inputType === inputType &&
      now - lastTyping.time < 750 && lastTyping.after === caretKey(state.selection);
    if (!joinsLast) undoHistory.push(state);
    if (undoHistory.length > 80) undoHistory.shift();
    redoHistory.length = 0;
    lastTyping = groupTyping ? {item, inputType, time: now, after: caretKey(selectionState())} : undefined;
  }

  function withEditorHistory(operation, item = null, preferred) {
    if (!editing || applyingEdit) return operation();
    const state = captureEdit(item, preferred);
    applyingEdit = true;
    let result;
    try { result = operation(); }
    finally { applyingEdit = false; }
    rememberEdit(state);
    return result;
  }

  function restoreEdit(state) {
    if (state.layout) {
      const included = new Set(state.layout.flat());
      for (const item of entries()) if (item.group && !included.has(item)) blockNode(item).remove();
      for (const [index, order] of state.layout.entries()) {
        const group = groups[index];
        if (!sameItems(group.entries, order)) group.anchor.after(...order.map(blockNode));
        group.entries = [...order];
        for (const item of order) item.group = group;
      }
      deletedBatches.splice(0, deletedBatches.length, ...state.deleted);
      blockMoves.splice(0, blockMoves.length, ...state.moved);
    }
    for (const record of state.values) {
      const {entry: item, value, deleted} = record;
      if (snapshot(item) !== value) {
        if (item.formula) writeFormula(item.node, {...content.mathInfo(item.node), tex: value}, false);
        else item.node.innerHTML = value;
      }
      item.deleted = deleted;
      setBlockHidden(item, deleted);
      setEditable(item, !deleted);
    }
    focused = undefined;
    focusedHost = undefined;
    focusedCell = null;
    const saved = state.selection;
    if (saved?.item.node.isConnected && !saved.item.deleted) {
      const host = childAt(saved.item.node, saved.host) ?? saved.item.node;
      host.focus?.({preventScroll: true});
      if (host.isContentEditable || saved.item.formula) remember(host);
      const start = childAt(saved.item.node, saved.start);
      const end = childAt(saved.item.node, saved.end);
      if (start && end) {
        const range = document.createRange();
        const length = node => node.nodeType === Node.TEXT_NODE ? node.length : node.childNodes.length;
        range.setStart(start, Math.min(saved.startOffset, length(start)));
        range.setEnd(end, Math.min(saved.endOffset, length(end)));
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
      }
    }
    show(notice, state.notice);
    window.scrollTo({left: state.scrollX, top: state.scrollY, behavior: 'instant'});
    updateButtons();
  }

  function undoEdit(redo = false) {
    if (catalog) {
      catalog.undo(redo);
      return;
    }
    const sourceHistory = redo ? redoHistory : undoHistory;
    const destination = redo ? undoHistory : redoHistory;
    const state = sourceHistory.pop();
    if (!state) return;
    blockDrag?.cancel();
    lastTyping = undefined;
    nativeEdit = undefined;
    destination.push(captureEdit(state.layout ? null : state.values[0].entry));
    restoreEdit(state);
  }

  function clearEditHistory() {
    undoHistory.length = 0;
    redoHistory.length = 0;
    nativeEdit = compositionEdit = lastTyping = undefined;
  }

  window.addEventListener('keydown', event => {
    if (!editing || event.defaultPrevented || event.isComposing || event.altKey ||
        !(event.metaKey || event.ctrlKey) || document.querySelector('dialog[open]')) return;
    const key = event.key.toLowerCase();
    if (key !== 'z' && !(key === 'y' && event.ctrlKey)) return;
    event.preventDefault();
    undoEdit(event.shiftKey || key === 'y');
  });

  function setEditing(active) {
    if (!active) blockDrag?.cancel();
    editing = active;
    bar.hidden = !active;
    document.body.classList.toggle('note-editing', active);
    toggle.setAttribute('aria-expanded', String(active));
    toggle.textContent = catalog ? (active ? '结束调整' : '调整卡片') : (active ? '结束编辑' : '编辑页面');
    if (catalog) {
      catalog.setEditing(active);
      updateButtons();
      return;
    }
    for (const item of entries()) {
      if (!item.table) item.node.hidden = item.deleted || (!active && !item.text.trim());
      setEditable(item, active && !item.deleted);
    }
    updateButtons();
  }

  function setEditable(item, active) {
    if (item.formula || item.code) return;
    const targets = item.table ? item.node.querySelectorAll('th, td, caption')
      : item.list ? item.node.querySelectorAll('li') : [item.node];
    for (const node of targets) {
      if (active) node.contentEditable = 'true';
      else node.removeAttribute('contenteditable');
      if (active) repairTrailingLine(node);
      else node.querySelectorAll('br[data-note-caret-pad]').forEach(pad => pad.remove());
    }
  }

  function readingPosition() {
    const anchor = contextualInsertTarget()?.node;
    return {anchor, top: anchor?.getBoundingClientRect().top, x: window.scrollX, y: window.scrollY};
  }

  function restoreReadingPosition(position) {
    if (!position) return;
    const {anchor, top, x, y} = position;
    const readingY = anchor?.isConnected && !anchor.hidden && top !== undefined
      ? window.scrollY + anchor.getBoundingClientRect().top - top : y;
    window.scrollTo({top: readingY, left: x, behavior: 'instant'});
  }

  function leave() {
    if (changed() && !window.confirm('放弃这次未发布的修改？')) return;
    const position = !catalog && window.scrollY > 0 ? readingPosition() : undefined;
    catalog?.restore();
    for (const item of deletedBatches.splice(0).flat()) {
      item.deleted = false;
      setBlockHidden(item, false);
    }
    for (const group of groups) {
      for (const item of group.entries) {
        if (!item.saved) blockNode(item).remove();
      }
      for (const item of group.savedEntries) {
        if (snapshot(item) !== item.snapshot) {
          if (item.formula) writeFormula(item.node, {...content.mathInfo(item.node), tex: item.snapshot}, false);
          else item.node.innerHTML = item.snapshot;
        }
      }
    }
    for (const group of groups) {
      if (layoutChanged(group)) group.anchor.after(...group.savedEntries.map(blockNode));
      group.entries = [...group.savedEntries];
      for (const item of group.entries) item.group = group;
    }
    blockMoves.length = 0;
    for (const item of headerEntries) if (snapshot(item) !== item.snapshot) item.node.innerHTML = item.snapshot;
    focused = undefined;
    focusedHost = undefined;
    focusedCell = null;
    accessToken = '';
    clearEditHistory();
    setEditing(false);
    show(notice, '');
    restoreReadingPosition(position);
    (shortcut && !shortcut.hidden ? shortcut : toggle).focus({preventScroll: true});
  }

  function insert(after, tag = 'p', preparedNode) {
    if (!acceptsBlock(after)) return;
    const element = preparedNode ?? (tag === 'table' ? content.createTable() : document.createElement(tag));
    if (tag === 'table') initializeMath(element);
    if (!preparedNode && tag !== 'table') element.className = tag === 'p' ? 'note-new-paragraph' : 'note-new-heading';
    const htmlFormat = source.style === 'html' && !element.matches('ul, ol, div.arithmatex')
      ? [`<${tag}>`, `</${tag}>`] : undefined;
    const item = entry(after.group, element, '', false, htmlFormat);
    if (item.table) {
      const wrapper = document.createElement('div');
      wrapper.className = 'table-scroll';
      wrapper.append(element);
      item.wrapper = wrapper;
    }
    after.node.after(item.wrapper ?? element);
    after.group.entries.splice(after.group.entries.indexOf(after) + 1, 0, item);
    setEditable(item, true);
    focused = item;
    focusedCell = item.table ? element.querySelector('th, td') : null;
    focusedHost = focusedCell ?? (item.list ? element.querySelector('li') : element);
    updateButtons();
    focusedHost.focus();
    return item;
  }

  function setBlockHidden(item, hidden) {
    const parent = item.table && item.node.parentElement;
    const tableContainer = parent && parent.matches('.table-scroll, .table-frame, .study-table, .scroll-table') && parent.children.length === 1
      && ![...parent.childNodes].some(node => node.nodeType === Node.TEXT_NODE && node.textContent.trim());
    const visibleBlock = tableContainer ? parent : blockNode(item);
    visibleBlock.hidden = hidden;
  }

  const deletedBatchLabel = items => items.length === 1 ? blockLabel(items[0]) : ' ' + items.length + ' 块';

  function removeBlocks(items) {
    if (!editing || !items.length) return;
    for (const item of items) {
      item.deleted = true;
      setBlockHidden(item, true);
      setEditable(item, false);
    }
    deletedBatches.push(items);
    focused = undefined;
    focusedHost = undefined;
    focusedCell = null;
    updateButtons();
    undoDelete.focus({preventScroll: true});
    show(notice, '已删除' + deletedBatchLabel(items) + '，可在发布前撤销。');
  }

  function restoreDeletedBatch() {
    if (!editing || !deletedBatches.length) return;
    const items = deletedBatches.pop();
    for (const item of items) {
      item.deleted = false;
      setBlockHidden(item, false);
      setEditable(item, true);
    }
    show(notice, '已恢复' + deletedBatchLabel(items) + '。');
    updateButtons();
    const [first] = items;
    if (first.code) blockDrag?.focus(first.node);
    else {
      const cell = first.table ? first.node.querySelector('caption, th, td') : first.list && first.node.querySelector('li');
      (cell || first.node).focus();
    }
  }

  function unlinkBlock(item) {
    const origin = item.group.entries;
    origin.splice(origin.indexOf(item), 1);
  }

  function positionBlocks(items, group, index) {
    const offset = Math.min(index, group.entries.length);
    const previous = group.entries[offset - 1];
    (previous ? blockNode(previous) : group.anchor).after(...items.map(blockNode));
    group.entries.splice(offset, 0, ...items);
    for (const item of items) item.group = group;
  }

  function moveBlock(nodes, target, after) {
    const reference = nodeEntries.get(target);
    if (!editing || !isMovableBlock(reference)) return false;
    const selected = new Set(Array.isArray(nodes) ? nodes : [nodes]);
    const blocks = [...target.parentElement.children].filter(node => selected.has(node));
    const items = blocks.map(node => nodeEntries.get(node));
    if (!items.length || items.length !== selected.size || selected.has(target) || !items.every(isMovableBlock)) return false;
    const contiguous = blocks.every((node, index) => !index || node.previousElementSibling === blocks[index - 1]);
    if (contiguous && (after ? target.nextElementSibling === blocks[0] : target.previousElementSibling === blocks.at(-1))) {
      return false;
    }
    const positions = items.map(item => {
      const group = item.group;
      const index = group.entries.indexOf(item);
      return {item, group, index, previous: group.entries[index - 1], next: group.entries[index + 1]};
    });
    const destination = reference.group;
    const boundary = destination.entries.indexOf(reference) + Number(after);
    const offset = boundary - destination.entries.slice(0, boundary).filter(item => selected.has(item.node)).length;
    for (const item of items) unlinkBlock(item);
    positionBlocks(items, destination, offset);
    blockMoves.push(positions);
    remember(blocks[0]);
    const label = items.length === 1 ? blockLabel(items[0]) : ' ' + items.length + ' 个块';
    show(notice, '已移动' + label + '。发布前可以撤销移动。');
    updateButtons();
    return true;
  }

  function restoreBlockPosition() {
    const positions = blockMoves.pop();
    if (!editing || !positions) return;
    for (const {item} of positions) unlinkBlock(item);
    for (const {item, group, index, previous, next} of positions) {
      const before = group.entries.indexOf(next);
      const after = group.entries.indexOf(previous);
      positionBlocks([item], group, before >= 0 ? before : after >= 0 ? after + 1 : index);
    }
    show(notice, '已撤销移动。');
    updateButtons();
    if (undoMove.hidden) blockDrag?.focus(positions[0].item.node);
  }

  function copyParagraphFragment(range, paragraph) {
    let fragment = range.cloneContents();
    let ancestor = range.commonAncestorContainer;
    if (ancestor.nodeType !== Node.ELEMENT_NODE) ancestor = ancestor.parentElement;
    while (ancestor !== paragraph) {
      const wrapper = ancestor.cloneNode(false);
      wrapper.append(fragment);
      fragment = document.createDocumentFragment();
      fragment.append(wrapper);
      ancestor = ancestor.parentElement;
    }
    return fragment;
  }

  function placeCaret(host) {
    host.focus();
    const range = document.createRange();
    range.selectNodeContents(host);
    range.collapse(true);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
  }

  function replaceEntry(item, node, htmlFormat) {
    const group = item.group;
    const replacement = entry(group, node, '', false, htmlFormat);
    item.node.replaceWith(node);
    group.entries[group.entries.indexOf(item)] = replacement;
    setEditable(replacement, true);
    return replacement;
  }

  function listWithItem(tag, start = 1) {
    const list = document.createElement(tag);
    if (tag === 'ol' && start !== 1) list.start = start;
    list.append(document.createElement('li'));
    list.firstElementChild.append(document.createElement('br'));
    return list;
  }

  function convertToList(item, tag, start = 1, from) {
    const range = document.createRange();
    range.selectNodeContents(item.node);
    if (from) range.setStart(from.startContainer, from.startOffset);
    const list = listWithItem(tag, start);
    if (!range.collapsed) {
      const fragment = copyParagraphFragment(range, item.node);
      if (fragment.lastChild) list.firstElementChild.replaceChildren(fragment);
    }
    replaceEntry(item, list);
    placeCaret(list.firstElementChild);
    updateButtons();
  }

  function listShortcut(item) {
    const selection = window.getSelection();
    if (!isParagraph(item) || !selection?.isCollapsed || !selection.rangeCount) return null;
    const caret = selection.getRangeAt(0);
    if (!item.node.contains(caret.startContainer)) return null;
    const before = caret.cloneRange();
    before.setStart(item.node, 0);
    const marker = before.toString();
    if (/^[-*+·•]$/.test(marker)) return {tag: 'ul', start: 1, caret};
    const number = /^(\d{1,9})[.)]$/.exec(marker);
    return number ? {tag: 'ol', start: Number(number[1]), caret} : null;
  }

  function continueList(item, line) {
    const selection = window.getSelection();
    if (!selection?.rangeCount || line.tagName !== 'LI') return;
    const range = selection.getRangeAt(0);
    if (!line.contains(range.startContainer) || !line.contains(range.endContainer)) return;
    if (line.parentElement === item.node && !line.nextElementSibling && !line.textContent.trim() &&
        !line.querySelector('img, .arithmatex, ul, ol')) {
      if (line.previousElementSibling) {
        line.remove();
        placeCaret(insert(item).node);
      } else {
        const paragraph = document.createElement('p');
        paragraph.className = 'note-new-paragraph';
        replaceEntry(item, paragraph, source.style === 'html' ? ['<p>', '</p>'] : undefined);
        placeCaret(paragraph);
      }
      updateButtons();
      return;
    }
    const before = range.cloneRange();
    before.setStart(line, 0);
    before.setEnd(range.startContainer, range.startOffset);
    const after = range.cloneRange();
    after.setStart(range.endContainer, range.endOffset);
    after.setEnd(line, line.childNodes.length);
    const left = copyParagraphFragment(before, line);
    const right = copyParagraphFragment(after, line);
    const next = document.createElement('li');
    line.replaceChildren(left.lastChild ? left : document.createElement('br'));
    next.append(right.lastChild ? right : document.createElement('br'));
    line.after(next);
    setEditable(item, true);
    placeCaret(next);
    updateButtons();
  }

  function isolateParagraphBlock() {
    const paragraph = currentParagraph();
    if (!paragraph) return;
    const selection = formatting?.blockSelection?.();
    if (selection?.host !== paragraph) {
      show(notice, '选中要拆出的文字，或把光标放在分段处。');
      return;
    }
    const {range} = selection;
    const head = range.cloneRange();
    head.setStart(paragraph, 0);
    head.setEnd(range.startContainer, range.startOffset);
    const tail = range.cloneRange();
    tail.setStart(range.endContainer, range.endOffset);
    tail.setEnd(paragraph, paragraph.childNodes.length);
    const before = copyParagraphFragment(head, paragraph);
    const after = copyParagraphFragment(tail, paragraph);
    const selected = range.collapsed ? after : copyParagraphFragment(range, paragraph);
    const parts = (range.collapsed ? [before, after] : [before, selected, after])
      .filter(fragment => fragment.textContent.trim());
    if (parts.length < 2 || !parts.includes(selected)) {
      show(notice, '这一段已经是独立块。要拆出其中一部分，可以先选中文字。');
      return;
    }
    const ids = new Set();
    let item = focused;
    let isolated;
    for (const [index, fragment] of parts.entries()) {
      for (const child of fragment.querySelectorAll('[id]')) {
        if (ids.has(child.id)) child.removeAttribute('id');
        else ids.add(child.id);
      }
      if (index > 0) item = insert(item);
      item.node.replaceChildren(fragment);
      if (fragment === selected) isolated = item;
    }
    isolated.node.focus({preventScroll: true});
    remember(isolated.node);
    const cursor = document.createRange();
    cursor.selectNodeContents(isolated.node);
    cursor.collapse(true);
    const caret = window.getSelection();
    caret.removeAllRanges();
    caret.addRange(cursor);
    show(notice, '已拆成独立段落块。');
    updateButtons();
  }

  function mathInputText() {
    const value = mathInput.value.trim();
    for (const [left, right] of [['$$', '$$'], ['\\[', '\\]'], ['\\(', '\\)'], ['$', '$']]) {
      if (value.length >= left.length + right.length && value.startsWith(left) && value.endsWith(right)) {
        return value.slice(left.length, -right.length).trim();
      }
    }
    return value;
  }

  function previewMath() {
    const tex = mathInputText();
    mathPreview.hidden = true;
    mathSubmit.disabled = true;
    show(mathError, '');
    if (!tex) return null;
    if (!window.katex) {
      show(mathError, '公式渲染器加载失败，请刷新页面。');
      return null;
    }
    const display = mathLayout.value === 'block';
    try {
      renderMath(mathPreview, tex, display, true);
    } catch (error) {
      show(mathError, error.message.replace(/^KaTeX parse error:\s*/, '公式语法错误：'));
      return null;
    }
    mathPreview.hidden = false;
    mathSubmit.disabled = false;
    return {tex, display};
  }

  function writeFormula(formula, info, throwOnError = true) {
    renderMath(formula, info.tex, info.display, throwOnError);
    formula.dataset.noteTex = info.tex;
    if (info.display) formula.dataset.noteDisplay = 'true';
    else delete formula.dataset.noteDisplay;
    formula.contentEditable = 'false';
  }

  function showFormulaDialog(target) {
    formulaTarget = target;
    const info = target.formula && content.mathInfo(target.formula);
    const independent = !info && isFormulaBlock(target.item);
    byId('note-math-title').textContent = info ? '编辑公式' : '插入公式';
    mathSubmit.textContent = info ? '应用更改' : '插入';
    if (mathDelete) mathDelete.hidden = !info;
    byId('note-math-block').disabled = !info && !independent && !isParagraph(target.item);
    mathLayout.value = info?.display || independent ? 'block' : 'inline';
    mathLayout.disabled = Boolean(info || independent);
    mathInput.value = info?.tex ?? '';
    previewMath();
    mathDialog.showModal();
    mathInput.focus();
  }

  function editFormula(formula) {
    if (!editing || !formula || mathDialog.open) return false;
    const item = formulaEntry(formula);
    if (!item || !content.mathInfo(formula)) return false;
    remember(formula);
    updateButtons();
    showFormulaDialog({item, formula});
    return true;
  }

  function openFormulaDialog() {
    if (addFormula.disabled) return;
    if (isFormulaBlock(focused)) {
      showFormulaDialog({item: focused});
      return;
    }
    const selection = formatting?.selection();
    const range = selection?.host === focusedHost ? selection.range : document.createRange();
    if (selection?.host !== focusedHost) {
      range.selectNodeContents(focusedHost);
      range.collapse(false);
    }
    showFormulaDialog({item: focused, host: focusedHost, range});
  }

  byId('note-math-form').addEventListener('submit', event => {
    event.preventDefault();
    if (!editing || !formulaTarget) return;
    const info = previewMath();
    if (!info) return;
    const {item, host, range, formula: existing} = formulaTarget;
    if (existing) {
      if (formulaEntry(existing) !== item) return;
      if (content.mathInfo(existing)?.tex.trim() !== info.tex) withEditorHistory(() => writeFormula(existing, info), item);
      mathDialog.close();
      updateButtons();
      return;
    }
    if (!item.node.isConnected || (info.display ? !acceptsBlock(item)
      : (!host?.isConnected || !host.isContentEditable || !host.contains(range.commonAncestorContainer)))) return;
    const formula = document.createElement(info.display ? 'div' : 'span');
    formula.className = 'arithmatex';
    writeFormula(formula, info);
    mathDialog.close();
    withEditorHistory(() => {
      if (info.display) {
        insert(item, 'div', formula);
      } else {
        host.focus({preventScroll: true});
        replaceRange(range, formula);
      }
    }, info.display ? null : item, item);
  });
  mathInput.addEventListener('input', previewMath);
  mathLayout.addEventListener('change', previewMath);
  mathDelete?.addEventListener('click', () => {
    const item = formulaTarget?.item;
    const formula = formulaTarget?.formula;
    if (!editing || !formula || formulaEntry(formula) !== item) return;
    const whole = item.formula || (isFormulaBlock(item) && item.node.querySelectorAll('.arithmatex[data-note-tex]').length === 1);
    mathDialog.close();
    if (whole) {
      withEditorHistory(() => removeBlocks([item]), null, item);
      return;
    }
    withEditorHistory(() => {
      const host = activeHost(formula);
      const caret = document.createRange();
      caret.setStartBefore(formula);
      caret.collapse(true);
      formula.remove();
      host?.focus({preventScroll: true});
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(caret);
      show(notice, '已删除公式，可按 Cmd+Z 撤销。');
      updateButtons();
    }, item);
  });
  byId('note-math-cancel').addEventListener('click', () => mathDialog.close());
  mathDialog.addEventListener('close', () => {
    if (!mathDialog.open) formulaTarget = undefined;
  });

  function toggleEditing(event) {
    if (editing) { leave(); return; }
    editViewport = event.currentTarget === shortcut ? readingPosition() : undefined;
    openDialog('unlock');
  }
  toggle.addEventListener('click', toggleEditing);
  shortcut?.addEventListener('click', toggleEditing);
  byId('note-edit-exit').addEventListener('click', leave);
  addParagraph.addEventListener('click', () => withEditorHistory(() => insert(insertTarget())));
  addHeading.hidden = false;
  for (const button of [addHeading, ...listButtons]) {
    button.addEventListener('pointerdown', event => event.preventDefault());
  }
  addHeading.addEventListener('click', () => {
    const target = contextualInsertTarget();
    if (!editing || !acceptsBlock(target)) return;
    if (!headingDialog) {
      withEditorHistory(() => insert(target, 'h2'), null, target);
      return;
    }
    headingTarget = target;
    const placement = byId('note-heading-placement');
    if (placement) {
      const excerpt = target.node.textContent.trim().replace(/\s+/g, ' ');
      const preview = excerpt.length > 32 ? excerpt.slice(0, 32) + '…' : excerpt;
      show(placement, preview ? '插在「' + preview + '」后面。' : '插在当前块后面。');
    }
    headingDialog.returnValue = '';
    headingDialog.showModal();
  });
  headingDialog?.addEventListener('close', () => {
    const target = headingTarget;
    headingTarget = undefined;
    if (editing && target && /^h[2-6]$/.test(headingDialog.returnValue)) {
      withEditorHistory(() => insert(target, headingDialog.returnValue), null, target);
    }
  });
  for (const button of listButtons) button.addEventListener('click', () => {
    const target = contextualInsertTarget();
    if (!editing || !target) return;
    const tag = button.dataset.noteList;
    withEditorHistory(() => {
      if (target === focused && isParagraph(target)) convertToList(target, tag);
      else insert(target, tag, listWithItem(tag));
    }, null, target);
  });
  addTable.addEventListener('click', () => {
    const target = insertTarget();
    if (!editing || !acceptsBlock(target)) return;
    if (!tableDialog) {
      withEditorHistory(() => insert(target, 'table'), null, target);
      return;
    }
    tableTarget = target;
    tableMarkdown.value = '';
    previewMarkdownTable();
    tableDialog.showModal();
    tableMarkdown.focus();
  });
  tableMarkdown?.addEventListener('input', previewMarkdownTable);
  byId('note-table-form')?.addEventListener('submit', event => {
    event.preventDefault();
    const table = tablePreview.querySelector('table');
    if (table) finishTable(table);
  });
  byId('note-table-empty')?.addEventListener('click', () => finishTable());
  byId('note-table-cancel')?.addEventListener('click', () => tableDialog.close());
  tableDialog?.addEventListener('close', () => { tableTarget = undefined; });
  deleteBlock.addEventListener('click', () => {
    const {items} = deletionTargets();
    if (items.length) withEditorHistory(() => removeBlocks(items));
  });
  undoDelete.addEventListener('click', () => withEditorHistory(restoreDeletedBatch));
  splitBlock?.addEventListener('pointerdown', event => event.preventDefault());
  splitBlock?.addEventListener('click', () => withEditorHistory(isolateParagraphBlock));
  undoMove?.addEventListener('click', () => withEditorHistory(restoreBlockPosition));
  addFormula.addEventListener('pointerdown', event => event.preventDefault());
  addFormula.addEventListener('click', openFormulaDialog);
  for (const control of tableButtons) {
    control.addEventListener('click', () => {
      if (!editing || !focused?.table || control.disabled) return;
      const action = control.dataset.tableAction;
      if (action.startsWith('remove-') && !window.confirm('删除所选的' + (action === 'remove-row' ? '一行' : '一列') + '？')) return;
      withEditorHistory(() => {
        const target = content.editTable(focused.node, focusedCell, action);
        setEditable(focused, true);
        target?.focus();
        if (target) remember(target);
        updateButtons();
      }, focused);
    });
  }
  story.addEventListener('focusin', event => {
    if (!editing) return;
    remember(event.target);
    updateButtons();
  });
  story.addEventListener('input', event => {
    if (editing) {
      remember(event.target);
      const host = activeHost(event.target);
      if (host) repairTrailingLine(host);
      if (!applyingEdit && !event.isComposing && !compositionEdit && nativeEdit) {
        const state = nativeEdit;
        nativeEdit = undefined;
        rememberEdit(state, event.inputType);
      }
    }
    updateButtons();
  });
  story.addEventListener('compositionstart', event => {
    const item = editing && activeEntry(event.target);
    if (item) compositionEdit = captureEdit(item);
  });
  story.addEventListener('compositionend', () => {
    const state = compositionEdit;
    nativeEdit = compositionEdit = undefined;
    if (state) rememberEdit(state);
  });
  story.addEventListener('click', event => {
    if (event.target instanceof Element && editFormula(event.target.closest('[' + formulaAction + ']'))) {
      event.preventDefault();
      return;
    }
    const item = editing && activeEntry(event.target);
    if (!item) return;
    remember(event.target);
    if (event.detail === 1) placeOnBlankLine(event, item);
    updateButtons();
    if (event.target.closest('a')) event.preventDefault();
  });
  story.addEventListener('keydown', event => {
    if ((event.key === 'Enter' || event.key === ' ') && event.target instanceof Element &&
        editFormula(event.target.closest('[' + formulaAction + ']'))) event.preventDefault();
  });
  story.addEventListener('drop', event => {
    if (editing && activeEntry(event.target)) event.preventDefault();
  });
  story.addEventListener('beforeinput', event => {
    const item = editing && activeEntry(event.target);
    if (!item || event.isComposing || compositionEdit || applyingEdit) return;
    if (event.inputType === 'historyUndo' || event.inputType === 'historyRedo') {
      event.preventDefault();
      undoEdit(event.inputType === 'historyRedo');
      return;
    }
    if (event.inputType === 'insertText' && event.data === ' ') {
      const shortcut = listShortcut(item);
      if (shortcut) {
        event.preventDefault();
        withEditorHistory(() => convertToList(item, shortcut.tag, shortcut.start, shortcut.caret));
        return;
      }
    }
    if (event.inputType === 'insertParagraph') {
      event.preventDefault();
      withEditorHistory(() => {
        if (item.table) insertPlain(activeHost(event.target), '\n', true);
        else if (item.list) continueList(item, activeHost(event.target));
        else insert(item);
      }, item.table ? item : null);
      return;
    }
    if (event.inputType === 'insertLineBreak') {
      event.preventDefault();
      if (item.table || item.list || item.node.tagName === 'P') {
        withEditorHistory(() => insertPlain(activeHost(event.target), '\n', true), item);
      }
      return;
    }
    nativeEdit = captureEdit(item);
  });
  story.addEventListener('paste', event => {
    const item = editing && activeEntry(event.target);
    if (!item) return;
    event.preventDefault();
    const text = event.clipboardData.getData('text/plain');
    const table = isParagraph(item) && content.parseMarkdownTable?.(text);
    if (table) {
      withEditorHistory(() => insert(item, 'table', table));
      show(notice, '已从 Markdown 插入表格。');
      return;
    }
    withEditorHistory(() => insertPlain(activeHost(event.target), text, item.table || item.list || item.node.tagName === 'P'), item);
  });

  function insertPlain(host, value, multiline) {
    const selection = window.getSelection();
    if (!host || !selection.rangeCount) return;
    const range = selection.getRangeAt(0);
    if (!host.contains(range.commonAncestorContainer)) return;
    const text = value.replace(/\r\n?/g, '\n');
    const lines = multiline ? text.split('\n') : [text.replaceAll('\n', ' ')];
    const content = document.createDocumentFragment();
    lines.forEach((line, index) => {
      if (index) content.append(document.createElement('br'));
      if (line) content.append(document.createTextNode(line));
    });
    if (content.lastChild) replaceRange(range, content, host);
  }

  function replaceRange(range, node, host) {
    const last = node.nodeType === Node.DOCUMENT_FRAGMENT_NODE ? node.lastChild : node;
    range.deleteContents();
    range.insertNode(node);
    range.setStartAfter(last);
    range.collapse(true);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    if (host) repairTrailingLine(host);
    updateButtons();
  }

  function lastLineContent(parent) {
    for (let child = parent.lastChild; child; child = child.previousSibling) {
      if (child.nodeType === Node.TEXT_NODE && child.textContent.trim()) return child;
      if (!(child instanceof Element) || child.hasAttribute('data-note-caret-pad')) continue;
      if (child.matches('br, img, svg, video, audio, ul, ol, .arithmatex')) return child;
      const content = lastLineContent(child);
      if (content) return content;
    }
    return null;
  }

  function repairTrailingLine(host) {
    if (!host.matches('p, li, td, th')) return;
    const pad = host.querySelector(':scope > br[data-note-caret-pad]');
    const last = lastLineContent(host);
    const trailingBreak = last instanceof Element && last.matches('br') &&
      (host.textContent.trim() || host.querySelector('img, .arithmatex') ||
        host.querySelectorAll('br:not([data-note-caret-pad])').length > 1);
    if (!trailingBreak) {
      pad?.remove();
      return;
    }
    if (pad) {
      if (host.lastChild !== pad) host.append(pad);
      return;
    }
    const continuation = document.createElement('br');
    continuation.setAttribute('data-note-caret-pad', '');
    host.append(continuation);
  }

  function placeOnBlankLine(event, item) {
    const host = activeHost(event.target);
    if (!host || !host.matches('p, li, td, th')) return;
    const pad = host.querySelector(':scope > br[data-note-caret-pad]');
    const range = document.createRange();
    if (pad) {
      range.setStartBefore(pad);
      range.collapse(true);
      const lastLine = pad.getBoundingClientRect();
      if (event.clientY < lastLine.top - 2 || event.clientY > lastLine.bottom + 2) return;
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      return;
    }
    if (event.target !== host || !isParagraph(item) || !host.textContent.trim()) return;
    range.selectNodeContents(host);
    range.collapse(false);
    const end = range.getBoundingClientRect();
    const gap = host.getBoundingClientRect().bottom - end.bottom;
    const lineHeight = parseFloat(getComputedStyle(host).lineHeight) || end.height;
    if (end.height && gap >= lineHeight * .6 && event.clientY > end.bottom + 2) {
      withEditorHistory(() => {
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        insertPlain(host, '\n', true);
      }, item);
    }
  }

  function previewMarkdownTable() {
    const input = tableMarkdown.value;
    const table = content.parseMarkdownTable?.(input);
    tablePreview.replaceChildren();
    tablePreview.hidden = !table;
    tableSubmit.disabled = !table;
    show(tableError, input.trim() && !table ? '请粘贴包含表头和分隔线的 Markdown 表格。' : '');
    if (table) {
      initializeMath(table);
      tablePreview.append(table);
    }
  }

  function finishTable(table) {
    if (!editing || !tableTarget) return;
    const target = tableTarget;
    tableDialog.close();
    withEditorHistory(() => insert(target, 'table', table), null, target);
  }

  function sourceText(item) {
    const {node, text, htmlFormat} = item;
    if (item.deleted) return '';
    if (!isChanged(item)) return text;
    const markdownSource = source.style !== 'html';
    if (item.formula) {
      const inner = content.delimitedMathHTML(content.mathInfo(node), markdownSource);
      const [opening, closing] = htmlFormat ?? ['<div class="arithmatex">', '</div>'];
      return opening + inner + closing + (htmlFormat ? '' : text.match(/(?:\r?\n)+$/)?.[0] ?? '');
    }
    if (item.table) {
      if (htmlFormat && !item.wrapper) return htmlFormat[0] + content.serializeTable(node, {markdownSource, bodyOnly: true}) + htmlFormat[1];
      const table = content.serializeTable(node, {markdownSource});
      if (item.wrapper && !markdownSource) return '<div class="table-scroll">' + table + '</div>';
      return table + (text.match(/(?:\r?\n)+$/)?.[0] ?? '');
    }
    if (item.list) {
      if (!node.textContent.trim() && !node.querySelector('img, .arithmatex')) return '';
      const list = content.serializeList(node, {markdownSource, bodyOnly: Boolean(htmlFormat)});
      return htmlFormat ? htmlFormat[0] + list + htmlFormat[1] : list + (text.match(/(?:\r?\n)+$/)?.[0] ?? '');
    }
    if (htmlFormat) {
      if (!node.textContent.trim()) {
        if (/^H[1-6]$/.test(node.tagName)) throw new Error('请给标题保留文字。');
        if (node.tagName !== 'FIGCAPTION') return '';
      }
      return htmlFormat[0] + content.inlineHTML(node, {markdownSource}) + htmlFormat[1];
    }
    const value = content.toMarkdown(node).trim();
    if (node.tagName === 'P') {
      const paragraph = value.replace(/^(\s*)(#{1,6}|[-+]|\d+[.)])(?=\s)/gm,
        (_, indent, mark) => indent + mark.slice(0, -1) + '\\' + mark.slice(-1));
      return paragraph + (text.endsWith('\n') ? '\n' : '');
    }
    if (!value) throw new Error('请给标题保留文字。');
    const heading = text.match(/^(#{1,6}[ \t]+)(.*?)([ \t]+\{[^{}\n]+\})?(\r?\n)?$/);
    const prefix = heading ? heading[1] : '#'.repeat(Number(node.tagName[1])) + ' ';
    return prefix + value + (heading?.[3] ?? '') + (heading?.[4] ?? '');
  }

  function headerText(item) {
    if (!item.node.textContent.trim()) return '';
    const copy = item.node.cloneNode(true);
    for (const time of copy.querySelectorAll('time[datetime]')) {
      const date = time.textContent.trim().match(/^(\d{4})\s*(?:年|-)\s*(\d{1,2})\s*(?:月|-)\s*(\d{1,2})\s*日?$/);
      if (date) time.setAttribute('datetime', [date[1], date[2].padStart(2, '0'), date[3].padStart(2, '0')].join('-'));
    }
    return content.inlineHTML(copy);
  }

  function draft() {
    if (catalog) return {text: catalog.draft(), written: [], meta: savedMeta, header: savedHeader};
    const parts = [...source.parts];
    const written = [];
    for (const group of groups) {
      const values = group.entries.map(sourceText);
      for (let index = 0; index < values.length; index++) written.push([group.entries[index], values[index]]);
      const blocks = values.filter(text => text.trim());
      parts[group.index] = values.length === 1 ? values[0]
        : blocks.length ? blocks.map(text => text.trimEnd()).join('\n\n') + (parts[group.index].endsWith('\n') ? '\n' : '') : '';
    }
    const meta = {...savedMeta};
    const editedFields = headerEntries.filter(isChanged);
    for (const item of editedFields) {
      const field = item.node.dataset.editField;
      const text = headerText(item);
      if (field === 'title' && !text) throw new Error('请给大标题保留文字。');
      meta[field] = text;
      written.push([item, text]);
    }
    const header = editedFields.length
      ? '<!-- site-editor-meta ' + JSON.stringify(meta).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e') + ' -->\n\n'
      : savedHeader;
    if (source.metaPart != null) parts[source.metaPart] = header;
    return {text: (source.metaPart == null ? header : '') + parts.join(''), written, meta, header};
  }

  function base64(text) {
    const bytes = new TextEncoder().encode(text);
    let raw = '';
    for (let at = 0; at < bytes.length; at += 8192) raw += String.fromCharCode(...bytes.subarray(at, at + 8192));
    return btoa(raw);
  }

  async function github(token, path, options = {}) {
    const headers = {Accept: 'application/vnd.github+json', 'Content-Type': 'application/json'};
    if (token) headers.Authorization = 'Bearer ' + token;
    const response = await fetch('https://api.github.com' + path, {
      ...options, redirect: 'error', credentials: 'omit', cache: 'no-store',
      signal: AbortSignal.timeout(15000),
      headers,
    });
    if (response.ok) return response.json();
    const details = {
      401: 'GitHub 拒绝了这枚令牌。请确认令牌有效。',
      403: '请确认令牌选中了本站仓库，并有 Contents 读写权限。',
      404: '请确认令牌选中了本站仓库，并有 Contents 读写权限。',
      409: '源稿发生了变化。你的草稿留在本页，可以先复制再合并。',
      422: 'GitHub 未接受提交。请核对源稿版本。',
    };
    throw Object.assign(new Error(details[response.status] ?? '暂时无法访问 GitHub。请稍后重试。'), {status: response.status});
  }

  async function checkVersion(token) {
    const latest = await github(token, articlePath + '?ref=main');
    if (latest.sha !== source.sha) {
      throw Object.assign(new Error('源稿已有更新。你的草稿留在本页，可以先复制再合并。'), {sourceSha: latest.sha});
    }
    return latest.sha;
  }

  async function saveToGitHub(token, text) {
    const latestSha = await checkVersion(token);
    const saved = await github(token, articlePath, {
      method: 'PUT',
      body: JSON.stringify({message: 'Edit ' + file + ' from the website', content: base64(text), branch: 'main', sha: latestSha}),
    });
    return saved.content.sha;
  }

  function stopPageRefresh() {
    window.clearTimeout(refreshSession?.timer);
    refreshSession = undefined;
  }

  function refreshIsActive(session) {
    return session && refreshSession === session && dialog.open && dialogMode === 'refresh' && !editing;
  }

  async function refreshPublishedPage(session) {
    if (!refreshIsActive(session) || session.checking) return;
    window.clearTimeout(session.timer);
    session.checking = true;
    const url = new URL(window.location.href);
    url.searchParams.set('edit-version', String(Date.now()));
    try {
      const response = await fetch(url, {cache: 'no-store', redirect: 'error', credentials: 'omit', signal: AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error('Published page unavailable');
      const page = document.createElement('template');
      page.innerHTML = await response.text();
      const version = page.content.querySelector('#note-editor-data');
      const fresh = version && JSON.parse(version.textContent);
      if (refreshIsActive(session) && fresh?.path === file && /^[0-9a-f]{40}$/.test(fresh.sha) && fresh.sha !== source.sha) {
        const current = fresh.sha === session.expectedSha || fresh.sha === (await github(null, articlePath + '?ref=main')).sha;
        if (current && refreshIsActive(session)) {
          show(message, '新版已就绪，正在打开…');
          window.location.replace(url.href);
          stopPageRefresh();
          return;
        }
      }
    } catch {
      // A failed read can retry on the next scheduled check.
    }
    session.checking = false;
    if (!refreshIsActive(session)) return;
    const remaining = session.until - Date.now();
    if (remaining > 0) {
      if (message.textContent !== waitingForPage) show(message, waitingForPage);
      session.timer = window.setTimeout(() => refreshPublishedPage(session), Math.min(6000, remaining));
    } else {
      show(message, '网页还在等待发布。点「检查新版」可继续自动等待。');
    }
  }

  function setDialogMode(mode) {
    dialogMode = mode;
    const unlock = mode === 'unlock';
    const refresh = mode === 'refresh';
    byId('note-publish-title').textContent = unlock ? '解锁编辑' : refresh ? '更新网页版本' : '发布到网站';
    byId('note-token-entry').hidden = !unlock;
    tokenField.required = unlock;
    tokenField.disabled = !unlock;
    submit.textContent = unlock ? '进入编辑' : refresh ? '检查新版' : '发布';
    tokenField.value = '';
  }

  function openDialog(mode) {
    stopPageRefresh();
    setDialogMode(mode);
    show(message, '');
    dialog.showModal();
    (mode === 'unlock' ? tokenField : submit).focus();
  }

  publish.addEventListener('pointerdown', event => event.preventDefault());
  publish.addEventListener('click', () => {
    publishViewport = readingPosition();
    openDialog(accessToken ? 'publish' : 'unlock');
  });
  returnToEdit.addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    tokenField.value = '';
    editViewport = undefined;
    stopPageRefresh();
  });
  dialog.addEventListener('cancel', event => { if (submitting) event.preventDefault(); });
  byId('note-publish-form').addEventListener('submit', async event => {
    event.preventDefault();
    if (submitting) return;
    if (dialogMode === 'refresh') {
      if (refreshIsActive(refreshSession)) {
        refreshSession.until = Date.now() + refreshWindow;
        show(message, waitingForPage);
        refreshPublishedPage(refreshSession);
      }
      return;
    }
    const unlock = dialogMode === 'unlock';
    const token = unlock ? tokenField.value.trim() : accessToken;
    tokenField.value = '';
    if (!token.startsWith('github_pat_')) {
      show(message, '请填写 GitHub 细粒度访问令牌。');
      tokenField.focus();
      return;
    }
    submitting = true;
    submit.disabled = returnToEdit.disabled = tokenField.disabled = true;
    try {
      show(message, unlock ? '正在核对 GitHub 账号…' : '正在提交到 GitHub…');
      if (unlock) {
        const user = await github(token, '/user');
        if (user.login?.toLowerCase() !== 'approchin') throw new Error('请使用 approchin 账号签发的令牌。');
        await checkVersion(token);
        accessToken = token;
        const position = editViewport;
        dialog.close();
        show(notice, '');
        setEditing(true);
        restoreReadingPosition(position);
        return;
      }
      const article = draft();
      const previousSha = source.sha;
      source.sha = await saveToGitHub(token, article.text);
      catalog?.acceptPublished();
      savedMeta = article.meta;
      syncTabTitle(savedMeta);
      savedHeader = article.header;
      for (const [item, text] of article.written) Object.assign(item, {text, snapshot: snapshot(item), saved: true});
      for (const group of groups) group.savedEntries = [...group.entries];
      blockMoves.length = 0;
      for (const item of deletedBatches.splice(0).flat()) {
        item.node.replaceChildren();
        item.snapshot = '';
      }
      const position = publishViewport;
      publishViewport = undefined;
      dialog.close();
      accessToken = '';
      clearEditHistory();
      setEditing(false);
      show(notice, '已保存，页面已更新。');
      restoreReadingPosition(position);
      publishedView?.remember(previousSha);
    } catch (error) {
      if (unlock && !editing && error.sourceSha) {
        setDialogMode('refresh');
        refreshSession = {expectedSha: error.sourceSha, until: Date.now() + refreshWindow};
        show(message, waitingForPage);
        refreshPublishedPage(refreshSession);
      } else if (!unlock && [401, 403, 404].includes(error.status)) {
        accessToken = '';
        setDialogMode('unlock');
        show(message, error.message + ' 草稿留在本页。');
      } else {
        const networkError = error instanceof TypeError || error.name === 'TimeoutError';
        show(message, networkError ? '连接 GitHub 失败。草稿留在本页。' : error.message);
      }
    } finally {
      submitting = false;
      returnToEdit.disabled = false;
      submit.disabled = false;
      tokenField.disabled = dialogMode !== 'unlock';
      if (!tokenField.disabled && dialog.open) tokenField.focus();
      if (dialogMode === 'refresh' && dialog.open) submit.focus();
      updateButtons();
    }
  });

  story.before(bar, notice);
  byId('note-source-link').hidden = true;
  toggle.hidden = false;
  if (shortcut) {
    const observer = new IntersectionObserver(([entry]) => {
      shortcut.hidden = entry.isIntersecting;
    });
    observer.observe(toggle);
  }
  window.addEventListener('beforeunload', event => {
    if (editing && changed()) event.preventDefault();
  });
  window.addEventListener('pagehide', () => { accessToken = ''; });
})();
