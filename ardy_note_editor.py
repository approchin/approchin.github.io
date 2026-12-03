from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha1
from html import escape
from html.parser import HTMLParser
import json
import re
from urllib.parse import quote, urlsplit
from markdown.extensions.fenced_code import FencedBlockPreprocessor


EDITOR_SCRIPTS = ('markdown-it.min.js', 'editor-content.js', 'editor-formatting.js', 'editor-blocks.js',
                  'editor-catalog.js', 'editor-published.js', 'note-editor.js', 'editor-floating-contents.js')
TEXT_TAGS = {'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'figcaption'}
LIST_TAGS = {'ol', 'ul'}
VOID_TAGS = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link',
             'meta', 'param', 'source', 'track', 'wbr'}
EXCLUDED_PARENTS = {'nav', 'table', 'form', 'pre', 'code', 'svg', 'math', 'script', 'style', 'template'}
COMPLEX_TEXT = re.compile(r'<(?:script|style|video|audio|picture|img|svg|button|form|input|iframe|div|figure|figcaption|table|details|ol|ul|section|p|h[1-6])\b', re.I)
COMPLEX_LIST = re.compile(r'<(?:script|style|video|audio|picture|svg|button|form|input|iframe|div|figure|figcaption|table|details|section|h[1-6])\b', re.I)
MARKER = re.compile(r'\{\{[A-Z_]+\}\}')
META_HEADER = re.compile(r'\A<!-- site-editor-meta (\{[^\r\n]*\}) -->[ \t]*(?:\r?\n(?:[ \t]*\r?\n)?|\Z)')
FIELD_ELEMENT = re.compile(r'(<(?P<tag>h1|p)\b[^>]*? data-edit-field="(?P<key>title|subtitle)"[^>]*>)(.*?)</(?P=tag)>', re.S)
TAB_TITLE_ELEMENT = re.compile(r'(<title\b[^>]*>).*?(</title>)', re.I | re.S)
NAV_ELEMENT = re.compile(r'<nav\b(?P<attrs>[^>]*)>(?P<body>.*?)</nav>', re.I | re.S)
CONTENTS_LABEL = re.compile(r"""\baria-label\s*=\s*["'](?:本文目录|本页目录|实验目录|项目导航)["']""")
NAV_LINK = re.compile(r'<a\b[^>]*>.*?</a>', re.I | re.S)


@dataclass(frozen=True)
class TextBlock:
    tag: str
    start: int
    open_end: int
    close_start: int
    end: int

    def format(self, text):
        return [text[self.start:self.open_end], text[self.close_start:self.end]]

    @property
    def attribute_offset(self):
        return self.start + len(self.tag) + 1


@dataclass(frozen=True)
class OpenElement:
    tag: str
    start: int
    open_end: int
    eligible: bool
    ignored: bool
    table_scroll: bool
    math_block: bool


class TextBlocks(HTMLParser):
    """Locate editable elements without serializing any of the surrounding source."""

    def __init__(self, html, *, inside_main=False):
        super().__init__(convert_charrefs=False)
        self.html = html
        self.inside_main = inside_main
        self.line_starts = [0, *(match.end() for match in re.finditer('\n', html))]
        self.stack = []
        self.blocks = []
        self.unwrapped_tables = []
        self.feed(html)
        self.close()
        lists = [block for block in self.blocks if block.tag in LIST_TAGS]
        self.blocks = [block for block in self.blocks
                       if not any(parent.start < block.start and block.end < parent.end for parent in lists)]

    def position(self):
        line, column = self.getpos()
        return self.line_starts[line - 1] + column

    def handle_starttag(self, tag, attrs):
        if tag in VOID_TAGS:
            return
        attrs = dict(attrs)
        parents = {node.tag for node in self.stack}
        ignored = ('data-edit-ignore' in attrs or attrs.get('aria-live') in {'polite', 'assertive'}
                   or bool(self.stack and self.stack[-1].ignored))
        in_content = not self.inside_main or 'main' in parents
        structural = tag in {'figcaption', 'table'}
        # Markdown can emit a paragraph around a raw figure. The browser
        # implicitly closes the paragraph at the start of the figure.
        text_parents = TEXT_TAGS - {'p'} if structural else TEXT_TAGS
        eligible = in_content and not ignored and not parents.intersection(EXCLUDED_PARENTS | text_parents)
        if not self.inside_main and parents and not structural:
            eligible = False
        wrapped = ('table-scroll' in (attrs.get('class') or '').split()
                   or bool(self.stack and self.stack[-1].table_scroll))
        math_block = tag == 'div' and 'arithmatex' in (attrs.get('class') or '').split()
        start = self.position()
        self.stack.append(OpenElement(tag, start, start + len(self.get_starttag_text()), eligible, ignored, wrapped, math_block))

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        closer = next((i for i in range(len(self.stack) - 1, -1, -1) if self.stack[i].tag == tag), None)
        if closer is None:
            return
        opening = self.stack[closer]
        del self.stack[closer:]
        if not opening.eligible or (tag not in TEXT_TAGS | LIST_TAGS | {'table', 'pre'} and not opening.math_block):
            return
        close_start = self.position()
        end = self.html.index('>', close_start) + 1
        inner = self.html[opening.open_end:close_start]
        if MARKER.search(inner) and (tag != 'pre' or self.inside_main):
            return
        if tag == 'pre' and not re.fullmatch(r'\s*<code\b[^>]*>.*</code>\s*', inner, re.S):
            return
        complex_content = COMPLEX_LIST if tag in LIST_TAGS else COMPLEX_TEXT
        if tag != 'table' and (complex_content.search(inner) or (not inner.strip() and tag != 'figcaption')):
            return
        block = TextBlock(tag, opening.start, opening.open_end, close_start, end)
        self.blocks.append(block)
        if tag == 'table' and not opening.table_scroll:
            self.unwrapped_tables.append(block)


def insert_at(text, inserts):
    pieces = []
    position = 0
    for offset, addition in sorted(inserts, key=lambda item: item[0]):
        pieces.extend((text[position:offset], addition))
        position = offset
    pieces.append(text[position:])
    return ''.join(pieces)


def mark_text(html, marks, attribute='data-edit-part'):
    return insert_at(html, ((offset, f' {attribute}="{index}"') for offset, index in marks))


def wrap_tables(html, label):
    if '<table' not in html.lower():
        return html
    wrapper = f'<div class="table-scroll" role="region" aria-label="{escape(label, quote=True)}" tabindex="0">'
    inserts = []
    for table in TextBlocks(html).unwrapped_tables:
        inserts.extend(((table.start, wrapper), (table.end, '</div>')))
    return insert_at(html, inserts)


def markdown_metadata(source):
    match = META_HEADER.match(source)
    if match:
        try:
            fields = json.loads(match[1])
            if isinstance(fields, dict):
                return fields, match.end()
        except ValueError:
            pass
    return {}, 0


STYLE_VALUES = {
    'color': r'(?:#[0-9a-f]{3}(?:[0-9a-f]|[0-9a-f]{3}(?:[0-9a-f]{2})?)?|[a-z]+|(?:rgb|hsl)a?\([0-9+.,% /-]+\))',
    'font-weight': r'(?:normal|bold|bolder|lighter|[1-9][0-9]{0,2}|1000)',
    'font-style': r'(?:normal|italic|oblique(?: -?[0-9]+(?:\.[0-9]+)?deg)?)',
    'text-decoration-line': r'(?:none|(?:underline|overline|line-through)(?: (?:underline|overline|line-through))*)',
    'text-align': r'(?:left|right|center|start|end|justify)',
}
INLINE_TAGS = {'strong', 'b', 'em', 'i', 'u', 's', 'del', 'strike', 'span', 'time', 'code', 'sub', 'sup', 'a', 'br'}
HIDE_CONTENT = {'script', 'style', 'iframe', 'object', 'template', 'math', 'svg', 'textarea'}


def inline_attrs(tag, attrs):
    result = {}
    if tag == 'span' and 'title-phrase' in attrs.get('class', '').split():
        result['class'] = 'title-phrase'
    if tag == 'time' and attrs.get('datetime'):
        result['datetime'] = attrs['datetime']
    if tag == 'a':
        href = attrs.get('href', '').strip()
        try:
            valid = urlsplit(href).scheme.lower() in {'', 'http', 'https', 'mailto'}
        except ValueError:
            valid = False
        if href and valid and not re.search(r'[\x00-\x1f\x7f\\]', href):
            result['href'] = href
        if attrs.get('title'):
            result['title'] = attrs['title']
        if attrs.get('target') == '_blank':
            result.update(target='_blank', rel='noopener noreferrer')
    style = []
    for declaration in attrs.get('style', '').split(';'):
        name, _, value = declaration.partition(':')
        name, value = name.strip().lower(), value.strip().lower()
        if name in STYLE_VALUES and re.fullmatch(STYLE_VALUES[name], value):
            style.append(f'{name}: {value}')
    if style:
        result['style'] = '; '.join(style)
    return ''.join(f' {key}="{escape(value, quote=True)}"' for key, value in result.items())


class SafeInline(HTMLParser):
    """Keep the title and subtitle inside their template elements."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.output = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        hidden = tag in HIDE_CONTENT or bool(self.stack and self.stack[-1][1])
        if not hidden and tag in INLINE_TAGS:
            attributes = inline_attrs(tag, {key: value or '' for key, value in attrs})
            self.output.append(f'<{tag}{attributes}>')
            if tag == 'br':
                self.text.append(' ')
        if tag not in VOID_TAGS:
            self.stack.append((tag, hidden))

    def handle_endtag(self, tag):
        pos = next((i for i in range(len(self.stack) - 1, -1, -1) if self.stack[i][0] == tag), None)
        if pos is not None:
            self.close_elements(pos)

    def close_elements(self, start):
        for name, hidden in reversed(self.stack[start:]):
            if name in INLINE_TAGS and not hidden:
                self.output.append(f'</{name}>')
        del self.stack[start:]

    def handle_data(self, data):
        if not self.stack or not self.stack[-1][1]:
            self.output.append(escape(data, quote=False))
            self.text.append(data)

    def sanitized(self, fragment):
        self.feed(fragment)
        self.close()
        self.close_elements(0)
        return ''.join(self.output)


def render_header_fields(page, meta):
    if not meta:
        return page
    pending = {key: value for key, value in meta.items() if key in {'title', 'subtitle'} and isinstance(value, str)}
    title = ''

    def replace(match):
        nonlocal title
        key = match['key']
        if key not in pending:
            return match[0]
        inline = SafeInline()
        value = inline.sanitized(pending.pop(key))
        if key == 'title':
            title = ' '.join(''.join(inline.text).split())
        opening = match[1]
        if key == 'subtitle':
            opening = re.sub(r' hidden(?=[ >])', '', opening)
            if not value.strip():
                opening = opening[:-1] + ' hidden>'
        return f"{opening}{value}</{match['tag']}>"

    page = FIELD_ELEMENT.sub(replace, page)
    if title:
        page = TAB_TITLE_ELEMENT.sub(lambda match: match[1] + escape(title, quote=False) + match[2], page, count=1)
    return page


def editor_data(raw, path, parts, html_parts, default_style, meta=None, meta_part=None):
    if ''.join(parts).encode('utf-8') != raw:
        raise ValueError(f'Editor source mismatch for {path}')
    digest = sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    return {'path': path, 'parts': parts, 'htmlParts': html_parts, 'style': default_style, 'sha': digest,
            'meta': meta or {}, 'metaPart': meta_part}


def raw_markdown_blocks(source, render, available):
    # Probe a second rendering. A tag in a code example cannot claim the
    # source range of a real figure/table with identical markup.
    raw_blocks = TextBlocks(source).blocks
    if not raw_blocks:
        return []
    probe = 'data-site-editor-origin'
    while probe in source.lower():
        probe += '-x'
    marked = mark_text(source, ((block.attribute_offset, i) for i, block in enumerate(raw_blocks)), probe)
    shadow = render(marked)
    attr = re.compile(rf' {probe}="(\d+)"')
    origins = defaultdict(list)
    for block in TextBlocks(shadow).blocks:
        opening = shadow[block.start:block.open_end]
        found = attr.search(opening)
        fragment = attr.sub('', opening) + shadow[block.open_end:block.end]
        origins[fragment].append(int(found[1]) if found else None)

    mapped = []
    for fragment, indices in origins.items():
        offsets = available.get(fragment, [])
        if len(indices) != len(offsets):
            continue
        for index, offset in zip(indices, offsets):
            if index is not None:
                mapped.append((raw_blocks[index], offset))
    return sorted(mapped, key=lambda pair: pair[0].start)


def markdown_parts(chunk):
    """Keep fenced code together, including blank lines within the fence."""
    crlf = [match.start() - i for i, match in enumerate(re.finditer(r'\r(?=\n)', chunk))]
    normalized = chunk.replace('\r\n', '\n').replace('\r', '\n')
    blank = r'(\r?\n(?:[ \t]*\r?\n)+)'
    cursor = 0
    for match in FencedBlockPreprocessor.FENCED_BLOCK_RE.finditer(normalized):
        start, end = match.span()
        start += bisect_left(crlf, start)
        end += bisect_left(crlf, end)
        yield from re.split(blank, chunk[cursor:start])
        yield chunk[start:end]
        cursor = end
    yield from re.split(blank, chunk[cursor:])


def markdown_editor(raw, path, render):
    source = raw.decode('utf-8')
    meta, header_end = markdown_metadata(source)
    body = source[header_end:]
    html = render(body)
    available = defaultdict(list)
    for block in TextBlocks(html).blocks:
        available[html[block.start:block.end]].append(block.attribute_offset)

    raw_blocks = raw_markdown_blocks(body, render, available)
    parts = [source[:header_end]] if header_end else []
    marks, html_parts = [], {}
    sources = defaultdict(list)

    def append_markdown(chunk):
        for part in markdown_parts(chunk):
            index = len(parts)
            parts.append(part)
            if not part.strip():
                continue
            fragment = render(part).strip()
            if fragment.startswith('<div class="table-scroll"') and fragment.endswith('</div>'):
                tables = TextBlocks(fragment).blocks
                if len(tables) == 1 and tables[0].tag == 'table':
                    fragment = fragment[tables[0].start:tables[0].end]
            if fragment in available:
                sources[fragment].append(index)

    cursor = 0
    for block, offset in raw_blocks:
        append_markdown(body[cursor:block.start])
        index = len(parts)
        parts.append(body[block.start:block.end])
        html_parts[index] = block.format(body)
        marks.append((offset, index))
        cursor = block.end
    if body.strip():
        append_markdown(body[cursor:])
    else:
        # Keep indentation after the insertion point so the first paragraph
        # cannot become a Markdown code block in an otherwise blank file.
        index = len(parts)
        parts.append('')
        if body:
            parts.append(body)
        html = f'<p data-edit-part="{index}" class="note-new-paragraph" hidden></p>'

    occupied = {offset for offset, _ in marks}
    for fragment, indices in sources.items():
        offsets = [offset for offset in available[fragment] if offset not in occupied]
        if len(indices) == len(offsets):
            marks.extend(zip(offsets, indices))
    return mark_text(html, marks), editor_data(raw, path, parts, html_parts, 'markdown',
                                              meta=meta, meta_part=0 if header_end else None)


def html_editor(raw, path):
    source = raw.decode('utf-8')
    parts, marks, html_parts = [], [], {}
    cursor = 0
    for block in sorted(TextBlocks(source, inside_main=True).blocks, key=lambda item: item.start):
        parts.append(source[cursor:block.start])
        index = len(parts)
        parts.append(source[block.start:block.end])
        html_parts[index] = block.format(source)
        marks.append((block.attribute_offset, index))
        cursor = block.end
    parts.append(source[cursor:])
    return mark_text(source, marks), editor_data(raw, path, parts, html_parts, 'html')


def catalog_editor(raw, path):
    source = raw.decode('utf-8')
    decoder = json.JSONDecoder()
    parts, rows = [], []
    cursor = 0
    start = source.index('[') + 1
    for project in decoder.decode(source):
        while source[start].isspace() or source[start] == ',':
            start += 1
        _, end = decoder.raw_decode(source, start)
        parts.append(source[cursor:start])
        rows.append({'slug': project['slug'], 'section': project.get('section', 'experiments'), 'part': len(parts)})
        parts.append(source[start:end])
        cursor = start = end
    parts.append(source[cursor:])
    return {**editor_data(raw, path, parts, {}, 'catalog'), 'catalog': rows}


def move_page_contents(page):
    for nav in NAV_ELEMENT.finditer(page):
        if not CONTENTS_LABEL.search(nav['attrs']):
            continue
        links = NAV_LINK.findall(nav['body'])
        if not links:
            continue
        items = '\n'.join(f'      <li>{link}</li>' for link in links)
        panel = (
            '<details class="floating-contents">\n'
            '  <summary>目录</summary>\n'
            '  <nav class="floating-contents-panel" aria-label="章节目录">\n'
            f'    <ul>\n{items}\n    </ul>\n'
            '  </nav>\n'
            '</details>\n'
        )
        return page[:nav.start()] + page[nav.end():], panel
    return page, ''


def attach_editor(page, data, base, panel, revision):
    source_url = 'https://github.com/approchin/approchin.github.io/edit/main/' + quote(data['path'])
    catalog = data['style'] == 'catalog'
    floating = ''
    if not catalog and data['path'] != 'essays.md':
        page, floating = move_page_contents(page)
    edit_label = '调整卡片' if catalog else '编辑页面'
    control = (
        '<span class="site-edit-entry">'
        f'<a class="masthead-link note-edit-link" id="note-source-link" href="{escape(source_url)}" '
        'target="_blank" rel="noopener noreferrer">编辑源稿</a>'
        '<button class="masthead-link note-edit-link" type="button" id="note-edit-toggle" '
        f'aria-controls="note-edit-bar" aria-expanded="false" hidden>{edit_label}</button></span>'
    )
    policy = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
              "img-src 'self' data:; connect-src 'self' https://api.github.com; "
              "object-src 'none'; base-uri 'none'; form-action 'none'")
    head = (
        f'  <meta http-equiv="Content-Security-Policy" content="{policy}">\n'
        f'  <link rel="stylesheet" href="{base}assets/ardy/note-editor.css?v={revision}">\n'
    )
    if not catalog and 'assets/katex/katex.min.js' not in page:
        head += (f'  <link rel="stylesheet" href="{base}assets/katex/katex.min.css">\n'
                 f'  <script defer src="{base}assets/katex/katex.min.js"></script>\n')
    scripts = ('editor-catalog.js', 'editor-published.js', 'note-editor.js') if catalog else tuple(
        script for script in EDITOR_SCRIPTS
        if script != 'editor-catalog.js' and (floating or script != 'editor-floating-contents.js'))
    head += ''.join(f'  <script defer src="{base}assets/ardy/{script}?v={revision}"></script>\n'
                    for script in scripts)
    payload = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')
    panel = panel.replace('{{SOURCE_URL}}', escape(source_url, quote=True))
    tools = ''
    if not catalog:
        with_contents = ' data-with-contents' if floating else ''
        tools = (
            f'<div class="note-page-tools"{with_contents}>\n'
            f'{floating}'
            '  <button class="note-edit-shortcut" id="note-edit-shortcut" type="button" '
            'aria-label="编辑页面" aria-haspopup="dialog" aria-controls="note-publish-dialog" hidden>编辑</button>\n'
            '</div>\n'
        )
    tail = f'{panel}\n{tools}  <script type="application/json" id="note-editor-data">{payload}</script>\n'
    marker = '<!-- site-editor-control -->'
    if page.count(marker) != 1:
        raise ValueError(f'Missing editor control in {data["path"]}')
    return page.replace(marker, control, 1).replace('</head>', head + '</head>', 1).replace('</body>', tail + '</body>', 1)
