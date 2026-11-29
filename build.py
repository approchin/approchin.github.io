"""Build the research catalogue and editable articles for GitHub Pages."""

from hashlib import sha256
from html import escape
from pathlib import Path
import json
import re
import shutil

from markdown import markdown
from ardy_note_editor import attach_editor, html_editor, markdown_editor

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
EDITOR_REVISION = sha256(b''.join((ROOT / 'ardy-assets' / file).read_bytes()
                                  for file in ('note-editor.css', 'note-editor.js'))).hexdigest()[:12]


def render_markdown(content, table_label, base=""):
    content = re.sub(r'(?<=["(<])assets/', f"{base}assets/", content)
    body = markdown(
        content,
        extensions=["attr_list", "tables", "fenced_code", "pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    )
    return re.sub(
        r"(<table>.*?</table>)",
        lambda table: (
            f'<div class="table-scroll" role="region" aria-label="{escape(table_label)}" tabindex="0">'
            + table.group(0) + '</div>'
        ),
        body,
        flags=re.S,
    )


def verified_asset(path):
    assert (ROOT / path).is_file(), path
    return path


def build_supermimic():
    clips = json.loads((ROOT / "clips.json").read_text(encoding="utf-8"))
    assert len(clips) == 8 and len({clip["id"] for clip in clips}) == len(clips)
    base = "../"
    for clip in clips:
        for kind, suffix in (("video", "mp4"), ("poster", "jpg")):
            asset = clip[kind]
            assert re.fullmatch(rf"0[2-9]_[a-z_]+\.{suffix}", asset)
            verified_asset(f"assets/media/{asset}")
    hero = next(clip for clip in clips if clip["id"] == "04")
    cards = []
    for clip in clips:
        title = escape(clip["label"], quote=True)
        current = ' aria-current="true"' if clip == hero else ""
        cards.append(
            f'<li><a data-clip-id="{clip["id"]}" data-title="{title}" '
            f'data-poster="{base}assets/media/{clip["poster"]}" '
            f'data-metric="{clip["seconds"]:.2f} 秒 · 关节 MAE {clip["mae"]:.2f}°" '
            f'href="{base}assets/media/{clip["video"]}"{current}>'
            f'<span class="option-id">{clip["id"]}</span><strong>{title}</strong>'
            f'<span class="option-meta">{clip["seconds"]:.2f} 秒</span></a></li>'
        )
    write_page(DIST / "supermimic-pm01" / "index.html", {
        "PROJECT": "supermimic",
        "PROJECT_NAME": "SuperMimic-PM01",
        "DISPLAY_NAME": "SuperMimic",
        "DESCRIPTION": "SuperMimic 在众擎 PM01 上的适配记录：65k 仿真对照、训练与推理、数学推导和实验分析。",
        "TITLE": "SuperMimic-PM01 · 从参考动作到闭环跟踪",
        "BASE": base,
        "DECK": "给众擎 PM01 一段参考动作，观察它如何跟上。下面从 65k 策略的一段仿真对照讲起，串起训练、推理和实验结果。",
        "METHOD_URL": "#training",
        "METHOD_LABEL": "训练",
        "ASSET_CREDIT": "../assets/sonic/licenses/ENGINEAI-NATIVE-SDK-BSD-3-CLAUSE.txt",
        "VIDEO_WIDTH": "1280",
        "VIDEO_HEIGHT": "480",
        "POLICY_LABEL": "策略轨迹",
        "VARIANT_CONTROLS": "",
        "PROTOCOL": "65k · CPU MuJoCo / FP32 ONNX · 仿真",
        "CLIP_COUNT": "8 段",
        "FEATURE_VIDEO": base + "assets/media/" + hero["video"],
        "FEATURE_POSTER": base + "assets/media/" + hero["poster"],
        "FEATURE_LABEL": escape(hero["label"], quote=True),
        "FEATURE_METRICS": f'{hero["seconds"]:.2f} 秒 · 关节 MAE {hero["mae"]:.2f}°',
        "CLIP_LINKS": "\n              ".join(cards),
    }, source="article.md", table_label="固定 200 段仿真复测结果", base=base)


def build_sonic():
    clips = json.loads((ROOT / "sonic-clips.json").read_text(encoding="utf-8"))
    assert len(clips) == 7 and len({clip["id"] for clip in clips}) == len(clips)
    base = "../"
    hero = next(clip for clip in clips if clip["reference"] == "full_turn_dance")
    cards = []
    for clip in clips:
        title = escape(clip["label"], quote=True)
        current = ' aria-current="true"' if clip == hero else ""
        links = {}
        for variant in ('a', 'b'):
            for role, suffix in (("video", "mp4"), ("poster", "jpg")):
                name = clip[variant][role]
                assert re.fullmatch(rf"[a-z_]+-{variant}\.{suffix}", name), name
                links[variant, role] = base + verified_asset(f"assets/sonic/media/{name}")
        cards.append(
            f'<li><a data-clip-id="{clip["id"]}" data-title="{title}" '
            f'data-metric="{clip["seconds"]:.2f} 秒" '
            f'href="{links["a", "video"]}" data-poster="{links["a", "poster"]}" '
            f'data-video-a="{links["a", "video"]}" data-video-b="{links["b", "video"]}" '
            f'data-poster-b="{links["b", "poster"]}"{current}>'
            f'<span class="option-id">{clip["id"]}</span><strong>{title}</strong>'
            f'<span class="option-meta">{clip["seconds"]:.2f} 秒</span></a></li>'
        )
    write_page(DIST / 'sonic-pm01' / 'index.html', {
        "PROJECT": "sonic",
        "PROJECT_NAME": "SONIC-PM01",
        "DISPLAY_NAME": "SONIC",
        "DESCRIPTION": "SONIC 从 G1 适配到众擎 PM01：同参考 A/B 仿真回放、适配公式和固定 500 段评测。",
        "TITLE": "SONIC-PM01 · 同一个动作，两种微调",
        "BASE": base,
        "DECK": "把 G1 上的 SONIC 策略迁到众擎 PM01。对比两种微调方式：固定参考编码器，或者让它和动作解码器一起学习。",
        "METHOD_URL": "#adaptation",
        "METHOD_LABEL": "适配与训练",
        "ASSET_CREDIT": "../assets/sonic/licenses/ENGINEAI-NATIVE-SDK-BSD-3-CLAUSE.txt",
        "VIDEO_WIDTH": "1386",
        "VIDEO_HEIGHT": "438",
        "POLICY_LABEL": "策略 A 轨迹",
        "VARIANT_CONTROLS": (
            '<div class="variant-strip">'
            '<div class="variant-controls" role="group" aria-label="切换 28k 策略方案">'
            '<button type="button" data-variant="a" aria-pressed="true">A · 固定编码器</button>'
            '<button type="button" data-variant="b" aria-pressed="false">B · 微调编码器</button>'
            '</div><span class="variant-note">两组都微调动作解码器</span></div>'
        ),
        "PROTOCOL": "28k · PhysX 物理仿真 · MuJoCo 回放",
        "CLIP_COUNT": "7 组",
        "FEATURE_VIDEO": base + f'assets/sonic/media/{hero["a"]["video"]}',
        "FEATURE_POSTER": base + f'assets/sonic/media/{hero["a"]["poster"]}',
        "FEATURE_LABEL": escape(hero["label"], quote=True),
        "FEATURE_METRICS": f'{hero["seconds"]:.2f} 秒',
        "CLIP_LINKS": "\n              ".join(cards),
    }, source="sonic-article.md", table_label="SONIC-PM01 的方案对照", base=base)


def write_page(path, fields, *, template="page.html", source=None, table_label="", base=""):
    raw_template = (ROOT / template).read_bytes()
    if source:
        article, editor = markdown_editor((ROOT / source).read_bytes(), source,
                                          lambda text: render_markdown(text, table_label, base))
        page = raw_template.decode('utf-8')
        fields = {**fields, 'ARTICLE': article}
    else:
        page, editor = html_editor(raw_template, template)
    page = re.sub(r"\{\{([A-Z_]+)\}\}", lambda marker: fields[marker[1]], page)
    panel = (ROOT / 'site-editor-panel.html').read_text(encoding='utf-8')
    page = attach_editor(page, editor, base, panel, EDITOR_REVISION)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(page, encoding="utf-8")
    print(f"Built {path.relative_to(ROOT)}")


def build_ardy():
    shutil.copytree(ROOT / "ardy-assets", DIST / "assets" / "ardy", dirs_exist_ok=True)
    write_page(DIST / "ardy" / "index.html", {}, template="ardy-page.html",
               source="ardy-article.md", table_label="ARDY 语音指令和 G1 实验结果", base="../")
    write_page(DIST / "ardy" / "notes" / "index.html", {}, template="ardy-notes-page.html",
               source="ardy-notes.md", table_label="ARDY 动作特征与模型输入", base="../../")


def build_catalog():
    projects = json.loads((ROOT / "projects.json").read_text(encoding="utf-8"))
    rows = {"notes": [], "experiments": [], "essays": []}
    essay_text = (ROOT / "essays.md").read_text(encoding="utf-8").strip()
    for index, project in enumerate(projects):
        slug = project["slug"]
        section = project.get("section", "experiments")
        assert section in rows, section
        assert re.fullmatch(r"[a-z0-9-]+(?:/[a-z0-9-]+)*", slug), slug
        assert (DIST / slug / "index.html").is_file()
        cover = project.get("cover")
        image = ""
        if cover:
            assert (DIST / cover).is_file(), cover
            image = (f'<span class="catalog-thumb"><img src="{escape(cover, quote=True)}" '
                     f'alt="{escape(project.get("alt", ""), quote=True)}" loading="lazy" decoding="async"></span>')
        description = project.get("description", "")
        if slug == "essays" and essay_text in ("", "暂未发布随笔。"):
            description = "暂无记录"
        summary = f'<span class="catalog-summary">{escape(description)}</span>' if description else ""
        classes = "catalog-card has-cover" if cover else "catalog-card"
        label_id = f"catalog-entry-{index}"
        rows[section].append(
            f'<li><a class="{classes}" data-project="{slug}" href="{slug}/" aria-labelledby="{label_id}">{image}'
            f'<span class="catalog-copy"><span class="catalog-label"><strong id="{label_id}">{escape(project["title"])}</strong>'
            '<span class="catalog-arrow" aria-hidden="true">→</span></span>'
            f'{summary}</span></a></li>'
        )
    fields = {f"{section.upper()}_ROWS": "\n        ".join(cards) for section, cards in rows.items()}
    fields["HOME_STYLE_REVISION"] = sha256((ROOT / "assets/research-home.css").read_bytes()).hexdigest()[:12]
    write_page(DIST / "index.html", fields, template="home.html")


def build():
    DIST.mkdir(exist_ok=True)
    shutil.copytree(ROOT / "assets", DIST / "assets", dirs_exist_ok=True)
    build_supermimic()
    build_sonic()
    shutil.copytree(ROOT / "streamtalk", DIST / "streamtalk", dirs_exist_ok=True)
    write_page(DIST / "streamtalk" / "index.html", {}, template="streamtalk/index.html", base="../")
    build_ardy()
    write_page(DIST / "essays" / "index.html", {}, template="essays.html", source="essays.md", base="../")
    shutil.copytree(ROOT / "wsp", DIST / "wsp", dirs_exist_ok=True)
    build_catalog()
    (DIST / ".nojekyll").touch()


if __name__ == "__main__":
    build()
