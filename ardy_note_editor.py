from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha1
from html import escape
from html.parser import HTMLParser
import json
import re
from urllib.parse import quote


TEXT_TAGS = {'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'figcaption'}
VOID_TAGS = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link',
             'meta', 'param', 'source', 'track', 'wbr'}
EXCLUDED_PARENTS = {'nav', 'table', 'details', 'form', 'svg', 'script', 'style', 'template'}
COMPLEX_TEXT = re.compile(r'<(?:script|style|video|audio|picture|img|svg|button|form|input|iframe|div|table|p|h[1-6])\b', re.I)
MARKER = re.compile(r'\{\{[A-Z_]+\}\}')


@dataclass(frozen=True)
class TextBlock:
    tag: str
    start: int
    open_end: int
    close_start: int
    end: int

    def format(self, text):
        return [text[self.start:self.open_end], text[self.close_start:self.end]]


class TextBlocks(HTMLParser):
    def __init__(self, html, *, inside_main=False):
        super().__init__(convert_charrefs=False)
        self.html = html
        self.inside_main = inside_main
        self.line_starts = [0, *(match.end() for match in re.finditer('\n', html))]
        self.stack = []
        self.blocks = []
        self.feed(html)
        self.close()

    def position(self):
        line, column = self.getpos()
        return self.line_starts[line - 1] + column

    def handle_starttag(self, tag, attrs):
        if tag in VOID_TAGS:
            return
        parents = {item[0] for item in self.stack}
        location = ('main' in parents and not (parents & (EXCLUDED_PARENTS | TEXT_TAGS))) if self.inside_main else not parents
        start = self.position()
        self.stack.append((tag, start, start + len(self.get_starttag_text()), location and tag in TEXT_TAGS))

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        closer = next((index for index in range(len(self.stack)-1, -1, -1) if self.stack[index][0] == tag), None)
        if closer is None:
            return
        _, start, open_end, eligible = self.stack[closer]
        del self.stack[closer:]
        if not eligible:
            return
        close_start = self.position()
        end = self.html.index('>', close_start) + 1
        inner = self.html[open_end:close_start]
        if inner.strip() and not (MARKER.search(inner) or COMPLEX_TEXT.search(inner)):
            self.blocks.append(TextBlock(tag, start, open_end, close_start, end))


def mark_text(html, marks):
    for offset, index in sorted(marks, reverse=True):
        html = html[:offset] + f' data-edit-part="{index}"' + html[offset:]
    return html


def editor_data(raw, path, parts, html_parts, default_style):
    if ''.join(parts).encode() != raw:
        raise ValueError(f'Editor source mismatch for {path}')
    digest = sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    return {'path': path, 'parts': parts, 'htmlParts': html_parts, 'style': default_style, 'sha': digest}


def markdown_editor(raw, path, render):
    source = raw.decode('utf-8')
    parts = re.split(r'(\r?\n(?:[ \t]*\r?\n)+)', source)
    html = render(source)
    available = defaultdict(list)
    for block in TextBlocks(html).blocks:
        available[html[block.start:block.end]].append(block.start + len(block.tag) + 1)
    sources = defaultdict(list)
    html_parts = {}
    for index, part in enumerate(parts[::2]):
        if not part.strip():
            continue
        part_index = index * 2
        fragment = render(part).strip()
        if fragment not in available:
            continue
        if part.lstrip().startswith('<'):
            raw_blocks = TextBlocks(part).blocks
            if len(raw_blocks) != 1:
                continue
            block = raw_blocks[0]
            if part[:block.start].strip() or part[block.end:].strip():
                continue
            html_parts[part_index] = [part[:block.open_end], part[block.close_start:]]
        sources[fragment].append(part_index)

    # Match duplicate paragraphs in source order. Reference definitions and
    # multiline constructs that render differently stay in the source file.
    marks = [(offset, index) for fragment, indices in sources.items()
             if len(indices) == len(available[fragment])
             for offset, index in zip(available[fragment], indices)]
    return mark_text(html, marks), editor_data(raw, path, parts, html_parts, 'markdown')


def html_editor(raw, path):
    source = raw.decode('utf-8')
    parts, marks, html_parts = [], [], {}
    cursor = 0
    for block in sorted(TextBlocks(source, inside_main=True).blocks, key=lambda item: item.start):
        parts.append(source[cursor:block.start])
        index = len(parts)
        parts.append(source[block.start:block.end])
        html_parts[index] = block.format(source)
        marks.append((block.start + len(block.tag) + 1, index))
        cursor = block.end
    parts.append(source[cursor:])
    return mark_text(source, marks), editor_data(raw, path, parts, html_parts, 'html')


def attach_editor(page, data, base, panel, revision):
    source_url = 'https://github.com/approchin/approchin.github.io/edit/main/' + quote(data['path'])
    control = (
        '<span class="site-edit-entry">'
        f'<a class="masthead-link note-edit-link" id="note-source-link" href="{escape(source_url)}" '
        'target="_blank" rel="noopener noreferrer">编辑源稿</a>'
        '<button class="masthead-link note-edit-link" type="button" id="note-edit-toggle" '
        'aria-controls="note-edit-bar" aria-expanded="false" hidden>编辑页面</button></span>'
    )
    policy = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
              "img-src 'self' data:; connect-src 'self' https://api.github.com; "
              "object-src 'none'; base-uri 'none'; form-action 'none'")
    head = (
        f'  <meta http-equiv="Content-Security-Policy" content="{policy}">\n'
        f'  <link rel="stylesheet" href="{base}assets/ardy/note-editor.css?v={revision}">\n'
        f'  <script defer src="{base}assets/ardy/note-editor.js?v={revision}"></script>\n'
    )
    payload = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')
    panel = panel.replace('{{SOURCE_URL}}', escape(source_url, quote=True))
    tail = f'{panel}\n  <script type="application/json" id="note-editor-data">{payload}</script>\n'
    marker = '<!-- site-editor-control -->'
    if page.count(marker) != 1:
        raise ValueError(f'Missing editor control in {data["path"]}')
    return page.replace(marker, control, 1).replace('</head>', head + '</head>', 1).replace('</body>', tail + '</body>', 1)
