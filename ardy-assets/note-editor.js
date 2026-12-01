(() => {
  const byId = id => document.getElementById(id);
  const story = document.querySelector('main');
  const metadata = byId('note-editor-data');
  if (!story || !metadata) return;

  const content = window.siteEditorContent;
  if (!content) return;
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
  initializeMath(story);
  const source = JSON.parse(metadata.textContent);
  const file = source.path ?? 'ardy-notes.md';
  const records = [...story.querySelectorAll('[data-edit-part]')];
  const fields = [...story.querySelectorAll('[data-edit-field]')];
  if ((!records.length && !fields.length) || !/^[0-9a-f]{40}$/.test(source.sha) ||
      !/^(?:[a-z][a-z\d-]*\.md|home\.html|(?:streamtalk|g1-contact-study|agentic-robot|lingbot-wsp|wsp)\/index\.html)$/.test(file)) return;
  const toggle = byId('note-edit-toggle');
  const bar = byId('note-edit-bar');
  const notice = byId('note-edit-notice');
  const addParagraph = byId('note-edit-insert');
  const addHeading = byId('note-edit-heading');
  const headingDialog = byId('note-heading-dialog');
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
  const deletedBlocks = [];
  const blockMoves = [];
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
    if (item.formula) return item.node.dataset.noteTex ?? '';
    let html = item.node.innerHTML;
    if (html.includes(' ' + formulaAction + '=')) {
      const copy = item.node.cloneNode(true);
      for (const math of copy.querySelectorAll('[' + formulaAction + ']')) setFormulaAction(math, false);
      html = copy.innerHTML;
    }
    return item.table ? html.replace(/ contenteditable="true"/g, '') : html;
  }

  function entry(group, node, text, saved, htmlFormat) {
    const item = {group, node, text, saved, htmlFormat, table: node.tagName === 'TABLE', formula: node.matches('div.arithmatex')};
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
  const isChanged = item => item.deleted ? Boolean(item.text) : (item.table && !item.saved) || snapshot(item) !== item.snapshot;
  function layoutChanged(group) {
    const saved = group.entries.filter(item => item.saved);
    return saved.length !== group.savedEntries.length || saved.some((item, index) => item !== group.savedEntries[index]);
  }
  const changed = () => entries().some(isChanged) || groups.some(layoutChanged);
  const blockNode = item => item.wrapper ?? item.node;
  const activeHost = target => target instanceof Element && target.closest('[contenteditable="true"]');
  function activeEntry(target) {
    const host = activeHost(target);
    return host && (nodeEntries.get(host) ?? nodeEntries.get(host.closest('table')));
  }
  function formulaEntry(math) {
    const item = nodeEntries.get(math) ?? activeEntry(math);
    return item?.group && !item.deleted ? item : null;
  }
  function remember(target) {
    const item = activeEntry(target);
    if (!item) return;
    focused = item;
    focusedHost = activeHost(target);
    focusedCell = item.table ? target.closest('th, td') : null;
  }
  const acceptsBlock = item => item?.group && !item.table && item.node.tagName !== 'FIGCAPTION';
  const isParagraph = item => item?.group && item.node.tagName === 'P' && !item.deleted;
  const isSectionHeading = item => item?.group && /^H[2-6]$/.test(item.node.tagName) && !item.deleted;
  const isMovableBlock = item => isParagraph(item) || isSectionHeading(item);
  const isDeletableBlock = item => isMovableBlock(item) || (item?.group && item.table && !item.deleted);
  const blockLabel = item => item.table ? '表格' : item.node.tagName === 'P' ? '段落' : '标题';
  const currentParagraph = () => editing && isParagraph(focused) ? focused.node : null;
  function insertTarget() {
    const anchors = groups.flatMap(group => group.entries).filter(acceptsBlock);
    return focused ?? anchors.find(item => !item.deleted) ?? anchors[0];
  }
  let formatting;
  formatting = window.initSiteEditorFormatting?.({story, bar, isEditing: () => editing, onChange: updateButtons});
  const initBlockGrips = window.initSiteEditorBlockGrips ?? window.initSiteEditorParagraphGrips;
  const blockDrag = initBlockGrips?.({story, bar, move: moveBlock});
  const legacyDragHandle = byId('note-drag-block');
  if (blockDrag && legacyDragHandle) legacyDragHandle.hidden = true;
  function updateButtons() {
    publish.disabled = submitting || !changed();
    addParagraph.disabled = addHeading.disabled = addTable.disabled = !acceptsBlock(insertTarget());
    addFormula.disabled = !editing || !focused?.group || !focusedHost?.isContentEditable;
    const paragraph = currentParagraph();
    deleteBlock.disabled = !editing || !isDeletableBlock(focused);
    const deleteLabel = isDeletableBlock(focused) ? blockLabel(focused) : '段落';
    deleteBlock.textContent = '删除' + deleteLabel;
    deleteBlock.title = '删除当前' + deleteLabel;
    if (splitBlock) splitBlock.disabled = !paragraph;
    blockDrag?.update(editing ? entries().filter(isMovableBlock).map(item => item.node) : []);
    undoDelete.hidden = !deletedBlocks.length;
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

  function setEditing(active) {
    if (!active) blockDrag?.cancel();
    editing = active;
    bar.hidden = !active;
    document.body.classList.toggle('note-editing', active);
    toggle.setAttribute('aria-expanded', String(active));
    toggle.textContent = active ? '结束编辑' : '编辑页面';
    for (const item of entries()) {
      if (!item.table) item.node.hidden = item.deleted || (!active && !item.text.trim());
      setEditable(item, active && !item.deleted);
    }
    updateButtons();
  }

  function setEditable(item, active) {
    if (item.formula) return;
    const targets = item.table ? item.node.querySelectorAll('th, td, caption') : [item.node];
    for (const node of targets) {
      if (active) node.contentEditable = 'true';
      else node.removeAttribute('contenteditable');
    }
  }

  function leave() {
    if (changed() && !window.confirm('放弃这次未发布的修改？')) return;
    for (const item of deletedBlocks.splice(0)) {
      item.deleted = false;
      setBlockHidden(item, false);
    }
    for (const group of groups) {
      for (const item of group.entries) {
        if (!item.saved) blockNode(item).remove();
        else if (snapshot(item) !== item.snapshot) {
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
    setEditing(false);
    show(notice, '');
    toggle.focus({preventScroll: true});
  }

  function insert(after, tag = 'p', preparedTable) {
    if (!acceptsBlock(after)) return;
    const element = tag === 'table' ? (preparedTable ?? content.createTable()) : document.createElement(tag);
    if (tag === 'table') initializeMath(element);
    if (tag !== 'table') element.className = tag === 'p' ? 'note-new-paragraph' : 'note-new-heading';
    const htmlFormat = source.style === 'html' ? [`<${tag}>`, `</${tag}>`] : undefined;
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
    focusedHost = focusedCell ?? element;
    focusedHost.focus();
    updateButtons();
    return item;
  }

  function setBlockHidden(item, hidden) {
    const parent = item.table && item.node.parentElement;
    const tableContainer = parent && parent.matches('.table-scroll') && parent.children.length === 1
      && ![...parent.childNodes].some(node => node.nodeType === Node.TEXT_NODE && node.textContent.trim());
    const visibleBlock = tableContainer ? parent : blockNode(item);
    visibleBlock.hidden = hidden;
  }

  function removeCurrentBlock() {
    if (!editing || !isDeletableBlock(focused)) return;
    const item = focused;
    item.deleted = true;
    setBlockHidden(item, true);
    setEditable(item, false);
    deletedBlocks.push(item);
    focused = undefined;
    focusedHost = undefined;
    focusedCell = null;
    updateButtons();
    undoDelete.focus({preventScroll: true});
    show(notice, '已删除' + blockLabel(item) + '，可在发布前撤销。');
  }

  function restoreDeletedBlock() {
    const item = deletedBlocks.pop();
    if (!editing || !item) return;
    item.deleted = false;
    setBlockHidden(item, false);
    setEditable(item, true);
    const cell = item.table && item.node.querySelector('caption, th, td');
    (cell || item.node).focus();
    show(notice, '已恢复' + blockLabel(item) + '。');
    updateButtons();
  }

  function positionBlock(item, group, index) {
    const origin = item.group.entries;
    origin.splice(origin.indexOf(item), 1);
    const offset = Math.min(index, group.entries.length);
    const previous = group.entries[offset - 1];
    (previous ? blockNode(previous) : group.anchor).after(item.node);
    group.entries.splice(offset, 0, item);
    item.group = group;
  }

  function moveBlock(node, target, after) {
    const item = nodeEntries.get(node);
    const reference = nodeEntries.get(target);
    if (!editing || !isMovableBlock(item) || !isMovableBlock(reference) || node === target || node.parentElement !== target.parentElement) return false;
    if ((after ? target.nextElementSibling : target.previousElementSibling) === node) return false;
    const group = item.group;
    const index = group.entries.indexOf(item);
    const dest = reference.group;
    let offset = dest.entries.indexOf(reference) + Number(after);
    if (dest === group && index < offset) offset -= 1;
    blockMoves.push({item, group, index, previous: group.entries[index - 1], next: group.entries[index + 1]});
    positionBlock(item, dest, offset);
    remember(node);
    show(notice, '已移动' + blockLabel(item) + '。发布前可以撤销移动。');
    updateButtons();
    return true;
  }

  function restoreBlockPosition() {
    const previous = blockMoves.pop();
    if (!editing || !previous) return;
    const {item, group, index} = previous;
    const neighbors = group.entries.filter(other => other !== item);
    const before = neighbors.indexOf(previous.next);
    const after = neighbors.indexOf(previous.previous);
    positionBlock(item, group, before >= 0 ? before : after >= 0 ? after + 1 : index);
    show(notice, '已撤销移动。');
    updateButtons();
    if (undoMove.hidden) blockDrag?.focus(item.node);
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
    byId('note-math-title').textContent = info ? '编辑公式' : '插入公式';
    mathSubmit.textContent = info ? '应用更改' : '插入';
    byId('note-math-block').disabled = !info && !isParagraph(target.item);
    mathLayout.value = info?.display ? 'block' : 'inline';
    mathLayout.disabled = Boolean(info);
    mathInput.value = info?.tex ?? '';
    previewMath();
    mathDialog.showModal();
    mathInput.focus();
  }

  function editFormula(formula) {
    if (!editing || !formula || mathDialog.open) return false;
    const item = formulaEntry(formula);
    if (!item || !content.mathInfo(formula)) return false;
    showFormulaDialog({item, formula});
    return true;
  }

  function openFormulaDialog() {
    if (addFormula.disabled) return;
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
      if (content.mathInfo(existing)?.tex.trim() !== info.tex) writeFormula(existing, info);
      mathDialog.close();
      updateButtons();
      return;
    }
    if (!host.isConnected || !host.isContentEditable || !host.contains(range.commonAncestorContainer)) return;
    const formula = document.createElement('span');
    formula.className = 'arithmatex';
    writeFormula(formula, info);
    mathDialog.close();
    if (info.display) {
      const paragraph = insert(item).node;
      const paragraphRange = document.createRange();
      paragraphRange.selectNodeContents(paragraph);
      replaceRange(paragraphRange, formula);
    } else {
      host.focus({preventScroll: true});
      replaceRange(range, formula);
    }
  });
  mathInput.addEventListener('input', previewMath);
  mathLayout.addEventListener('change', previewMath);
  byId('note-math-cancel').addEventListener('click', () => mathDialog.close());
  mathDialog.addEventListener('close', () => { formulaTarget = undefined; });

  toggle.addEventListener('click', () => {
    if (editing) { leave(); return; }
    openDialog('unlock');
  });
  byId('note-edit-exit').addEventListener('click', leave);
  addParagraph.addEventListener('click', () => insert(insertTarget()));
  addHeading.hidden = false;
  addHeading.addEventListener('click', () => {
    const target = insertTarget();
    if (!editing || !acceptsBlock(target)) return;
    if (!headingDialog) {
      insert(target, 'h2');
      return;
    }
    headingTarget = target;
    headingDialog.returnValue = '';
    headingDialog.showModal();
  });
  headingDialog?.addEventListener('close', () => {
    const target = headingTarget;
    headingTarget = undefined;
    if (editing && target && /^h[2-6]$/.test(headingDialog.returnValue)) insert(target, headingDialog.returnValue);
  });
  addTable.addEventListener('click', () => {
    const target = insertTarget();
    if (!editing || !acceptsBlock(target)) return;
    if (!tableDialog) {
      insert(target, 'table');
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
  deleteBlock.addEventListener('click', removeCurrentBlock);
  undoDelete.addEventListener('click', restoreDeletedBlock);
  splitBlock?.addEventListener('pointerdown', event => event.preventDefault());
  splitBlock?.addEventListener('click', isolateParagraphBlock);
  undoMove?.addEventListener('click', restoreBlockPosition);
  addFormula.addEventListener('pointerdown', event => event.preventDefault());
  addFormula.addEventListener('click', openFormulaDialog);
  for (const control of tableButtons) {
    control.addEventListener('click', () => {
      if (!editing || !focused?.table || control.disabled) return;
      const action = control.dataset.tableAction;
      if (action.startsWith('remove-') && !window.confirm('删除所选的' + (action === 'remove-row' ? '一行' : '一列') + '？')) return;
      const target = content.editTable(focused.node, focusedCell, action);
      setEditable(focused, true);
      target?.focus();
      if (target) remember(target);
      updateButtons();
    });
  }
  story.addEventListener('focusin', event => {
    if (!editing) return;
    remember(event.target);
    updateButtons();
  });
  story.addEventListener('input', event => {
    if (editing) remember(event.target);
    updateButtons();
  });
  story.addEventListener('click', event => {
    if (event.target instanceof Element && editFormula(event.target.closest('[' + formulaAction + ']'))) {
      event.preventDefault();
      return;
    }
    const item = editing && activeEntry(event.target);
    if (!item) return;
    remember(event.target);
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
    if (!item || event.isComposing) return;
    if (event.inputType === 'insertParagraph') {
      event.preventDefault();
      if (item.table) insertPlain(activeHost(event.target), '\n', true);
      else insert(item);
    }
    if (event.inputType === 'insertLineBreak' && !item.table && item.node.tagName !== 'P') event.preventDefault();
  });
  story.addEventListener('paste', event => {
    const item = editing && activeEntry(event.target);
    if (!item) return;
    event.preventDefault();
    const text = event.clipboardData.getData('text/plain');
    const table = isParagraph(item) && content.parseMarkdownTable?.(text);
    if (table) {
      insert(item, 'table', table);
      show(notice, '已从 Markdown 插入表格。');
      return;
    }
    insertPlain(activeHost(event.target), text, item.table || item.node.tagName === 'P');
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
      content.append(document.createTextNode(line));
    });
    replaceRange(range, content);
  }

  function replaceRange(range, node) {
    const last = node.nodeType === Node.DOCUMENT_FRAGMENT_NODE ? node.lastChild : node;
    range.deleteContents();
    range.insertNode(node);
    range.setStartAfter(last);
    range.collapse(true);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    updateButtons();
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
    insert(target, 'table', table);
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

  publish.addEventListener('click', () => openDialog(accessToken ? 'publish' : 'unlock'));
  returnToEdit.addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => {
    tokenField.value = '';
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
        dialog.close();
        show(notice, '');
        setEditing(true);
        return;
      }
      const article = draft();
      source.sha = await saveToGitHub(token, article.text);
      savedMeta = article.meta;
      savedHeader = article.header;
      for (const [item, text] of article.written) Object.assign(item, {text, snapshot: snapshot(item), saved: true});
      for (const group of groups) group.savedEntries = [...group.entries];
      blockMoves.length = 0;
      for (const item of deletedBlocks.splice(0)) {
        item.node.replaceChildren();
        item.snapshot = '';
      }
      dialog.close();
      show(notice, '已保存到 GitHub，可以接着编辑。网页会在后台发布新版。');
      notice.scrollIntoView({block: 'nearest'});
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
  window.addEventListener('beforeunload', event => {
    if (editing && changed()) event.preventDefault();
  });
  window.addEventListener('pagehide', () => { accessToken = ''; });
})();
