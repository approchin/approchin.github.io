(() => {
  const inlineTags = new Set('A ABBR BDI BDO BR CITE CODE DEL DFN EM IMG INS KBD MARK Q S SAMP SMALL SPAN STRONG SUB SUP TIME U VAR WBR'.split(' '));
  const cellTags = new Set('BLOCKQUOTE DIV LI OL P PRE UL'.split(' '));
  const blockedTags = new Set('AUDIO BUTTON EMBED FORM IFRAME INPUT MATH NOSCRIPT OBJECT SCRIPT SELECT STYLE SVG TEMPLATE TEXTAREA VIDEO'.split(' '));
  const voidTags = new Set(['BR', 'COL', 'IMG', 'WBR']);
  const tableChildren = {
    TABLE: ['CAPTION', 'COLGROUP', 'THEAD', 'TBODY', 'TFOOT', 'TR'],
    COLGROUP: ['COL'],
    THEAD: ['TR'],
    TBODY: ['TR'],
    TFOOT: ['TR'],
    TR: ['TH', 'TD'],
  };
  const alignmentValues = ['left', 'center', 'right', 'justify', 'start', 'end'];
  const colorStyle = document.createElement('span').style;
  const escapes = {'&': '&amp;', '<': '&lt;', '>': '&gt;'};
  const editorName = /^(?:note-(?:edit|publish|new|active|format|insert|color)|site-edit-|apple-)/i;

  function escapeText(value, markdown = false) {
    return value.replace(markdown ? /[&<>{}\\`*_[\]$~|#]/g : /[&<>{}]/g,
      character => escapes[character] ?? `&#${character.charCodeAt(0)};`);
  }

  function elementHTML(tag, attributes, content = '') {
    const name = tag.toLowerCase();
    const attrs = Object.entries(attributes).map(([key, value]) => {
      const safe = escapeText(String(value)).replaceAll('"', '&quot;').replaceAll('\r', '&#13;').replaceAll('\n', '&#10;');
      return ` ${key}="${safe}"`;
    }).join('');
    const open = `<${name}${attrs}>`;
    return voidTags.has(tag) ? open : `${open}${content}</${name}>`;
  }

  function copyAttributes(node, attributes, names) {
    for (const name of names) {
      if (node.hasAttribute(name)) attributes[name] = node.getAttribute(name);
    }
  }

  function commonAttributes(node) {
    const attrs = {};
    copyAttributes(node, attrs, ['title', 'lang', 'aria-label', 'aria-labelledby', 'aria-describedby']);
    const classes = [...node.classList].filter(name => /^[a-z_][a-z\d_-]*$/i.test(name) && !editorName.test(name));
    if (classes.length) attrs.class = classes.join(' ');
    if (node.id && !/\s/.test(node.id) && !editorName.test(node.id)) attrs.id = node.id;
    if (['ltr', 'rtl', 'auto'].includes(node.dir)) attrs.dir = node.dir;
    return attrs;
  }

  function safeURL(value, markdownSource, image = false) {
    const url = value?.trim();
    if (!url || /[\u0000-\u001f\u007f]/.test(url)) return undefined;
    if (image && /^data:image\/(?:avif|gif|jpeg|png|webp);base64,[a-z\d+/]+=*$/i.test(url)) return url;
    let protocol;
    try { protocol = new URL(url, 'https://example.invalid/').protocol; }
    catch { return undefined; }
    if (!['http:', 'https:'].includes(protocol) && (image || !['mailto:', 'tel:'].includes(protocol))) return undefined;
    return markdownSource ? url.replace(/^(?:\.\.\/)+assets\//, 'assets/') : url;
  }

  function safeColor(value) {
    if (!value || !/^(?:#[\da-f]{3,8}|[a-z]+|(?:rgba?|hsla?)\([\de\s.,/%+-]+\))$/i.test(value)) return '';
    colorStyle.color = '';
    colorStyle.color = value;
    return colorStyle.color;
  }

  function textAlignment(node) {
    const value = (node.style.textAlign || node.getAttribute('align'))?.trim().toLowerCase();
    return alignmentValues.includes(value) ? value : '';
  }

  function textStyles(node, attrs, align = false) {
    const {fontWeight, fontStyle, textDecorationLine, textDecoration} = node.style;
    const color = safeColor(node.style.color || node.getAttribute('color')?.trim());
    const declarations = [];
    if (color) declarations.push(`color: ${color}`);
    if (/^(?:normal|bold|bolder|lighter|[1-9]\d{0,2}|1000)$/.test(fontWeight)) declarations.push(`font-weight: ${fontWeight}`);
    if (/^(?:normal|italic|oblique(?: -?\d+(?:\.\d+)?deg)?)$/.test(fontStyle)) declarations.push(`font-style: ${fontStyle}`);
    const lines = (textDecorationLine || textDecoration).split(/\s+/).filter(line => ['underline', 'line-through', 'overline', 'none'].includes(line));
    if (lines.length) declarations.push(`text-decoration-line: ${lines.join(' ')}`);
    const alignment = align && textAlignment(node);
    if (alignment) declarations.push(`text-align: ${alignment}`);
    if (declarations.length) attrs.style = declarations.join('; ');
  }

  function mathInfo(node) {
    if (!node.classList.contains('arithmatex')) return null;
    const matched = node.textContent.match(/^\\(?:\(([\s\S]*)\\\)|\[([\s\S]*)\\\])$/);
    const tex = node.dataset.noteTex ?? node.querySelector('annotation[encoding="application/x-tex"]')?.textContent
      ?? matched?.[1] ?? matched?.[2];
    return tex === undefined ? null : {
      tex,
      display: node.dataset.noteDisplay === 'true' || matched?.[2] !== undefined || Boolean(node.querySelector('.katex-display')),
    };
  }

  function delimitedMathHTML({tex, display}, markdown = false) {
    const delimited = display ? `\\[${tex}\\]` : `\\(${tex}\\)`;
    return escapeText(delimited, markdown).replaceAll('\r', '&#13;').replaceAll('\n', '&#10;');
  }

  function mathSource(node, options) {
    if (node.tagName !== 'SPAN') return undefined;
    const info = mathInfo(node);
    if (!info) return undefined;
    const {tex, display} = info;
    if (options.markdown && !display && tex === tex.trim() && !tex.includes('{{') &&
        /^(?:\\.|[^\\$\u0000-\u001f\u007f])+$/.test(tex)) return `$${tex}$`;
    return elementHTML('SPAN', {class: 'arithmatex'}, delimitedMathHTML(info, options.markdown));
  }

  function inlineChildren(node, options) {
    return [...node.childNodes].map(child => inlineNode(child, options)).join('');
  }

  function inlineNode(node, options) {
    if (node.nodeType === Node.TEXT_NODE) {
      const text = options.markdown ? node.nodeValue.replace(/[\r\n\u00a0]/g, ' ') : node.nodeValue;
      const escaped = escapeText(text, options.markdown);
      return options.markdownSource ? escaped.replaceAll('\r', '&#13;').replaceAll('\n', '&#10;') : escaped;
    }
    if (node.nodeType !== Node.ELEMENT_NODE || node.namespaceURI !== 'http://www.w3.org/1999/xhtml' || blockedTags.has(node.tagName)) return '';
    if (node.hasAttribute('data-note-caret-pad')) return '';
    const math = mathSource(node, options);
    if (math !== undefined) return math;
    if (options.allowBlocks && node.tagName === 'TABLE') return tableNode(node, options);

    const tag = {B: 'STRONG', I: 'EM', STRIKE: 'S', FONT: 'SPAN'}[node.tagName] ?? node.tagName;
    const content = inlineChildren(node, options);
    if (!inlineTags.has(tag) && !(options.allowBlocks && cellTags.has(tag))) return content;
    const attrs = commonAttributes(node);
    textStyles(node, attrs, options.allowBlocks);
    if (tag === 'A') {
      const href = safeURL(node.getAttribute('href'), options.markdownSource);
      if (href !== undefined) {
        attrs.href = href;
        copyAttributes(node, attrs, ['download']);
        if (['_blank', '_self'].includes(node.target)) attrs.target = node.target;
        const rel = [...node.relList].filter(value => value.toLowerCase() !== 'opener');
        if (attrs.target === '_blank' && !rel.includes('noopener')) rel.push('noopener');
        if (rel.length) attrs.rel = rel.join(' ');
      }
    }
    if (tag === 'IMG') {
      const src = safeURL(node.getAttribute('src'), options.markdownSource, true);
      if (!src) return escapeText(node.getAttribute('alt') ?? '', options.markdown);
      attrs.src = src;
      copyAttributes(node, attrs, ['alt', 'width', 'height', 'loading', 'decoding']);
    }
    if (tag === 'OL') copyAttributes(node, attrs, ['start', 'reversed', 'type']);
    if (tag === 'LI') copyAttributes(node, attrs, ['value']);
    if (['DEL', 'INS', 'TIME'].includes(tag)) copyAttributes(node, attrs, ['datetime']);
    return elementHTML(tag, attrs, content);
  }

  function inlineHTML(root, {markdownSource = false} = {}) {
    return inlineChildren(root, {markdownSource});
  }

  function toMarkdown(root) {
    return inlineChildren(root, {markdown: true, markdownSource: true})
      .replace(/^\s*[-=]+\s*$/, text => text.replace(/[-=]/g, character => `&#${character.charCodeAt(0)};`));
  }

  function tableNode(node, options) {
    const tag = node.tagName;
    const attrs = commonAttributes(node);
    textStyles(node, attrs, true);
    if (tag === 'TABLE') copyAttributes(node, attrs, ['summary', 'role', 'border', 'cellpadding', 'cellspacing', 'width']);
    if (tag === 'COLGROUP' || tag === 'COL') {
      if (node.hasAttribute('span')) attrs.span = node.span;
      copyAttributes(node, attrs, ['width']);
    }
    if (tag === 'TD' || tag === 'TH') {
      if (node.hasAttribute('colspan')) attrs.colspan = node.colSpan;
      if (node.hasAttribute('rowspan')) attrs.rowspan = node.rowSpan;
      if (tag === 'TH' && ['row', 'col', 'rowgroup', 'colgroup'].includes(node.scope)) attrs.scope = node.scope;
      copyAttributes(node, attrs, ['headers', 'abbr']);
    }

    const allowed = tableChildren[tag];
    if (!allowed) {
      const content = tag === 'COL' ? '' : inlineChildren(node, options);
      if (tag === 'CAPTION' && !content.trim() && !Object.keys(attrs).length) return '';
      return elementHTML(tag, attrs, content);
    }
    const content = [...node.children].filter(child => allowed.includes(child.tagName))
      .map(child => tableNode(child, options)).filter(Boolean).join(tag === 'TR' ? '' : '\n');
    const body = tag !== 'TR' && content ? `\n${content}\n` : content;
    return tag === 'TABLE' && options.bodyOnly ? body : elementHTML(tag, attrs, body);
  }

  function serializeTable(table, {markdownSource = false, bodyOnly = false} = {}) {
    return table?.tagName === 'TABLE' ? tableNode(table, {markdownSource, bodyOnly, allowBlocks: true}) : '';
  }

  function serializeList(list, {markdownSource = false, bodyOnly = false} = {}) {
    const options = {markdownSource, allowBlocks: true};
    return bodyOnly ? inlineChildren(list, options) : inlineNode(list, options);
  }

  let markdownTableRenderer;

  function inlineFormulaRule(state, silent) {
    const dollar = state.src[state.pos] === '$';
    const left = dollar ? '$' : '\\(';
    const right = dollar ? '$' : '\\)';
    if (!state.src.startsWith(left, state.pos)) return false;
    const start = state.pos + left.length;
    if (dollar && /[\s$]/.test(state.src[start] ?? ' ')) return false;
    let end = start;
    while (end < state.posMax && !state.src.startsWith(right, end)) {
      end += state.src[end] === '\\' ? 2 : 1;
    }
    if (end + right.length > state.posMax) return false;
    const tex = state.src.slice(start, end);
    if (!tex.trim() || /[\r\n]/.test(tex) ||
        (dollar && (/\s$/.test(tex) || /[\d$]/.test(state.src[end + 1] ?? '')))) return false;
    if (!silent) state.push('editor_inline_math', 'span', 0).content = tex;
    state.pos = end + right.length;
    return true;
  }

  function parseMarkdownTable(input) {
    const source = input.trim();
    if (!source.includes('|') || !source.includes('\n') || !window.markdownit) return null;
    if (!markdownTableRenderer) {
      markdownTableRenderer = new window.markdownit({html: false});
      markdownTableRenderer.inline.ruler.before('escape', 'editor_inline_math', inlineFormulaRule);
      markdownTableRenderer.renderer.rules.editor_inline_math = (tokens, index) => elementHTML(
        'SPAN', {class: 'arithmatex'}, delimitedMathHTML({tex: tokens[index].content, display: false}),
      );
    }
    const fenced = source.match(/^```(?:markdown|md|gfm)?[ \t]*\r?\n([\s\S]*?)\r?\n```$/i);
    const template = document.createElement('template');
    template.innerHTML = markdownTableRenderer.render(fenced?.[1] ?? source);
    const table = template.content.firstElementChild;
    return template.content.children.length === 1 && table?.tagName === 'TABLE' ? table : null;
  }

  function isHeaderRow(row) {
    return row.parentElement.tagName === 'THEAD' || [...row.cells].every(cell =>
      cell.tagName === 'TH' && cell.scope !== 'row' && cell.scope !== 'rowgroup');
  }

  function canChangeTable(table, cell, action) {
    if (table?.tagName !== 'TABLE') return false;
    if (action === 'caption') return true;
    if (!cell?.matches('td, th') || cell.closest('table') !== table) return false;
    const row = cell.parentElement;
    const rows = [...table.rows];
    const columns = row.cells.length;
    if (!rows.includes(row) || !columns || rows.some(line => line.cells.length !== columns ||
      [...line.cells].some(entry => entry.colSpan !== 1 || entry.rowSpan !== 1))) return false;
    if (action === 'add-row') return true;
    if (action === 'remove-row') {
      if (isHeaderRow(row)) return false;
      if (row.parentElement.tagName === 'TFOOT') return rows.length > 1;
      return rows.some(line => line !== row && !isHeaderRow(line) && line.parentElement.tagName !== 'TFOOT');
    }
    if (table.querySelector(':scope > colgroup')) return false;
    return action === 'add-column' || (action === 'remove-column' && columns > 1);
  }

  function newCell(row, index, scope = '', template = null) {
    const cell = row.ownerDocument.createElement(scope ? 'th' : 'td');
    if (scope) cell.scope = scope;
    if (template) cell.style.textAlign = textAlignment(template);
    row.insertBefore(cell, row.cells[index] ?? null);
    return cell;
  }

  function editTable(table, cell, action) {
    if (!canChangeTable(table, cell, action)) return null;
    if (action === 'caption') return table.createCaption();
    const row = cell.parentElement;
    const index = cell.cellIndex;
    if (action === 'add-row') {
      let template = row;
      let added;
      if (row.parentElement.tagName === 'THEAD') {
        const body = table.tBodies[0] ?? table.createTBody();
        template = body.rows[0] ?? row;
        added = body.insertRow(0);
      } else {
        added = table.ownerDocument.createElement('tr');
        row.after(added);
      }
      const templateHasRowHeaders = !isHeaderRow(template);
      [...template.cells].forEach((original, column) => {
        const scope = original.tagName === 'TH' && templateHasRowHeaders ? 'row' : '';
        newCell(added, column, scope, original);
      });
      return added.cells[index];
    }
    if (action === 'remove-row') {
      const neighbor = row.nextElementSibling ?? row.previousElementSibling ?? table.rows[row.rowIndex - 1] ?? table.rows[row.rowIndex + 1];
      row.remove();
      return neighbor?.cells[index] ?? null;
    }
    if (action === 'add-column') {
      for (const line of table.rows) newCell(line, index + 1, isHeaderRow(line) ? 'col' : '', line.cells[index]);
      return row.cells[index + 1];
    }
    for (const line of table.rows) line.deleteCell(index);
    return row.cells[Math.min(index, row.cells.length - 1)];
  }

  function createTable() {
    const table = document.createElement('table');
    const head = table.createTHead().insertRow();
    const body = table.createTBody();
    for (let row = 0; row < 2; row++) {
      const line = body.insertRow();
      newCell(line, 0);
      newCell(line, 1);
    }
    newCell(head, 0, 'col').textContent = '列 1';
    newCell(head, 1, 'col').textContent = '列 2';
    return table;
  }

  window.siteEditorContent = {
    inlineHTML, toMarkdown, serializeTable, serializeList, editTable, createTable, canChangeTable,
    mathInfo, delimitedMathHTML, parseMarkdownTable,
  };
})();
