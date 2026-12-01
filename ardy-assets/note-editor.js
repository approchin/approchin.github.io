(() => {
  const byId = id => document.getElementById(id);
  const story = document.querySelector('main');
  const metadata = byId('note-editor-data');
  if (!story || !metadata) return;

  for (const math of story.querySelectorAll('span.arithmatex')) {
    const match = math.textContent.match(/^\\\(([\s\S]*)\\\)$/);
    const tex = math.querySelector('annotation[encoding="application/x-tex"]')?.textContent ?? match?.[1];
    if (tex !== undefined) math.dataset.noteTex = tex;
  }
  if (typeof renderMathInElement === 'function') {
    for (const formula of story.querySelectorAll('.arithmatex')) {
      if (formula.querySelector('.katex')) continue;
      renderMathInElement(formula, {
        delimiters: [{left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
        throwOnError: false,
      });
    }
  }

  const source = JSON.parse(metadata.textContent);
  const file = source.path ?? 'ardy-notes.md';
  const records = [...story.querySelectorAll('[data-edit-part]')];
  const fields = [...story.querySelectorAll('[data-edit-field]')];
  const content = window.siteEditorContent;
  if ((!records.length && !fields.length) || !content || !/^[0-9a-f]{40}$/.test(source.sha) ||
      !/^(?:[a-z][a-z\d-]*\.md|home\.html|(?:streamtalk|g1-contact-study|agentic-robot|lingbot-wsp|wsp)\/index\.html)$/.test(file)) return;
  const toggle = byId('note-edit-toggle');
  const bar = byId('note-edit-bar');
  const notice = byId('note-edit-notice');
  const addParagraph = byId('note-edit-insert');
  const addHeading = byId('note-edit-heading');
  const addTable = byId('note-edit-table');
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
  let focused;
  let focusedCell;
  let editing = false;
  let submitting = false;
  let accessToken = '';
  let dialogMode = 'unlock';
  let savedMeta = {...source.meta};
  let savedHeader = source.metaPart == null ? '' : source.parts[source.metaPart];

  function snapshot(item) {
    const html = item.node.innerHTML;
    return item.table ? html.replace(/ contenteditable="true"/g, '') : html;
  }

  function entry(group, node, text, saved, htmlFormat) {
    const item = {group, node, text, saved, htmlFormat, table: node.tagName === 'TABLE'};
    item.html = snapshot(item);
    nodeEntries.set(node, item);
    return item;
  }

  const groups = records.map(node => {
    const index = Number(node.dataset.editPart);
    const group = {index, entries: []};
    group.entries.push(entry(group, node, source.parts[index], true, source.htmlParts?.[index]));
    return group;
  });
  const headerEntries = fields
    .filter(node => ['title', 'subtitle'].includes(node.dataset.editField))
    .map(node => entry(null, node, node.innerHTML, true));
  const entries = () => [...headerEntries, ...groups.flatMap(group => group.entries)];
  const isChanged = item => (item.table && !item.saved) || snapshot(item) !== item.html;
  const changed = () => entries().some(isChanged);
  const activeHost = target => target instanceof Element && target.closest('[contenteditable="true"]');
  function activeEntry(target) {
    const host = activeHost(target);
    return host && (nodeEntries.get(host) ?? nodeEntries.get(host.closest('table')));
  }
  function remember(target) {
    const item = activeEntry(target);
    if (!item) return;
    focused = item;
    focusedCell = item.table ? target.closest('th, td') : null;
  }
  const acceptsBlock = item => item?.group && !item.table && item.node.tagName !== 'FIGCAPTION';
  const insertTarget = () => focused ?? groups.flatMap(group => group.entries).find(acceptsBlock);
  let formatting;
  formatting = window.initSiteEditorFormatting?.({story, bar, isEditing: () => editing, onChange: updateButtons});
  function updateButtons() {
    publish.disabled = submitting || !changed();
    addParagraph.disabled = addHeading.disabled = addTable.disabled = !acceptsBlock(insertTarget());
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
    editing = active;
    bar.hidden = !active;
    document.body.classList.toggle('note-editing', active);
    toggle.setAttribute('aria-expanded', String(active));
    toggle.textContent = active ? '结束编辑' : '编辑页面';
    for (const item of entries()) {
      if (!item.table) item.node.hidden = !active && !item.text.trim();
      setEditable(item, active);
    }
    updateButtons();
  }

  function setEditable(item, active) {
    const targets = item.table ? item.node.querySelectorAll('th, td, caption') : [item.node];
    for (const node of targets) {
      if (active) node.contentEditable = 'true';
      else node.removeAttribute('contenteditable');
    }
  }

  function leave() {
    if (changed() && !window.confirm('放弃这次未发布的修改？')) return;
    for (const group of groups) {
      for (const item of group.entries) {
        if (!item.saved) (item.wrapper ?? item.node).remove();
        else if (snapshot(item) !== item.html) item.node.innerHTML = item.html;
      }
      group.entries = group.entries.filter(item => item.saved);
    }
    for (const item of headerEntries) if (snapshot(item) !== item.html) item.node.innerHTML = item.html;
    focused = undefined;
    focusedCell = null;
    accessToken = '';
    setEditing(false);
    show(notice, '');
    toggle.focus({preventScroll: true});
  }

  function insert(after, tag = 'p') {
    if (!acceptsBlock(after)) return;
    const element = tag === 'table' ? content.createTable() : document.createElement(tag);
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
    (focusedCell ?? element).focus();
    updateButtons();
  }

  for (const math of story.querySelectorAll('[data-note-tex]')) {
    math.contentEditable = 'false';
  }
  for (const item of entries()) item.html = snapshot(item);

  toggle.addEventListener('click', () => {
    if (editing) { leave(); return; }
    openDialog('unlock');
  });
  byId('note-edit-exit').addEventListener('click', leave);
  addParagraph.addEventListener('click', () => insert(insertTarget()));
  addHeading.hidden = false;
  addHeading.addEventListener('click', () => insert(insertTarget(), 'h2'));
  addTable.addEventListener('click', () => insert(insertTarget(), 'table'));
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
    const item = editing && activeEntry(event.target);
    if (!item) return;
    remember(event.target);
    updateButtons();
    if (event.target.closest('a')) event.preventDefault();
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
    insertPlain(activeHost(event.target), event.clipboardData.getData('text/plain'), item.table || item.node.tagName === 'P');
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
    const last = content.lastChild;
    range.deleteContents();
    range.insertNode(content);
    range.setStartAfter(last);
    range.collapse(true);
    selection.removeAllRanges();
    selection.addRange(range);
    updateButtons();
  }

  function sourceText(item) {
    const {node, text, htmlFormat} = item;
    if (!isChanged(item)) return text;
    const markdownSource = source.style !== 'html';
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
    if (!value) throw new Error('请给小标题保留文字。');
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
      parts[group.index] = values.length === 1 ? values[0] : values.filter(text => text.trim()).map(text => text.trimEnd()).join('\n\n') + (parts[group.index].endsWith('\n') ? '\n' : '');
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
    const response = await fetch('https://api.github.com' + path, {
      ...options, redirect: 'error', credentials: 'omit', cache: 'no-store',
      signal: AbortSignal.timeout(15000),
      headers: {Accept: 'application/vnd.github+json', Authorization: `Bearer ${token}`, 'Content-Type': 'application/json'},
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
      throw new Error(editing ? '源稿已有更新。你的草稿留在本页，可以先复制再合并。' : '当前页面的源稿较旧，请刷新后再编辑。');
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

  function setDialogMode(mode) {
    dialogMode = mode;
    const unlock = mode === 'unlock';
    byId('note-publish-title').textContent = unlock ? '解锁编辑' : '发布到网站';
    byId('note-token-entry').hidden = !unlock;
    tokenField.required = unlock;
    tokenField.disabled = !unlock;
    submit.textContent = unlock ? '进入编辑' : '发布';
    tokenField.value = '';
  }

  function openDialog(mode) {
    setDialogMode(mode);
    show(message, '');
    dialog.showModal();
    (mode === 'unlock' ? tokenField : submit).focus();
  }

  publish.addEventListener('click', () => openDialog(accessToken ? 'publish' : 'unlock'));
  returnToEdit.addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => { tokenField.value = ''; });
  dialog.addEventListener('cancel', event => { if (submitting) event.preventDefault(); });
  byId('note-publish-form').addEventListener('submit', async event => {
    event.preventDefault();
    if (submitting) return;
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
    show(message, unlock ? '正在核对 GitHub 账号…' : '正在提交到 GitHub…');
    try {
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
      for (const [item, text] of article.written) Object.assign(item, {text, html: snapshot(item), saved: true});
      dialog.close();
      show(notice, '已提交到 GitHub。站点构建完成后，访客会看到新版。');
      notice.scrollIntoView({block: 'nearest'});
    } catch (error) {
      if (!unlock && [401, 403, 404].includes(error.status)) {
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
