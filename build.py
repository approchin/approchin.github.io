"""Build the research catalogue and editable articles for GitHub Pages."""

from hashlib import sha256
from html import escape
import csv
from pathlib import Path
import json
import re
import shutil

from markdown import markdown
from ardy_note_editor import (EDITOR_SCRIPTS, attach_editor, catalog_editor, html_editor, markdown_editor,
                              markdown_metadata, render_header_fields, wrap_tables)

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
EDITOR_REVISION = sha256(b''.join((ROOT / 'ardy-assets' / file).read_bytes()
                                  for file in ('note-editor.css', *EDITOR_SCRIPTS))).hexdigest()[:12]


def render_markdown(content, table_label, base=""):
    content = re.sub(r'(?<=["(<])assets/', f"{base}assets/", content)
    body = markdown(
        content,
        extensions=["attr_list", "tables", "fenced_code", "pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    )
    return wrap_tables(body, table_label)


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
        "DESCRIPTION": "SuperMimic-PM01 的 65k 仿真回放、固定 200 段复测与检查点对照。",
        "TITLE": "SuperMimic-PM01 · 仿真实验",
        "BASE": base,
        "DECK": "65k 策略的 8 段动作回放、固定 200 段复测与检查点对照。",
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
    build_technical_notes(
        "supermimic-pm01", "SuperMimic-PM01", "supermimic-notes.md",
        "世界模型的拟合、Actor 和 Critic 的更新，以及从 23 维动作到 24 维关节目标的推理。",
        (("training", "训练循环"), ("inference", "关节目标"), ("sources", "源码与参考")),
    )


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
        "DESCRIPTION": "SONIC-PM01 的 A/B 仿真对照、固定 500 段评测与检查点资料。",
        "TITLE": "SONIC-PM01 · 仿真实验",
        "BASE": base,
        "DECK": "比较固定编码器和联合微调两种方案，附 7 组同参考回放与固定 500 段的仿真评测。",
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
    build_technical_notes(
        "sonic-pm01", "SONIC-PM01", "sonic-notes.md",
        "从 G1 到 PM01 的坐标映射、PPO 更新和参考编码到关节目标的计算。",
        (("adaptation", "跨形态适配"), ("training", "PPO 更新"), ("inference", "关节目标"), ("sources", "源码与参考")),
    )


def build_project_article(slug, title, source, description, sections, *,
                          return_url, return_label, table_label):
    base = "../" * (slug.count("/") + 1)
    write_page(DIST / slug / "index.html", {
        "PAGE_TITLE": escape(title),
        "DESCRIPTION": escape(description, quote=True),
        "BASE": base,
        "RETURN_URL": escape(return_url, quote=True),
        "RETURN_LABEL": escape(return_label),
        "SECTION_LINKS": "\n          ".join(
            f'<a href="#{escape(key, quote=True)}">{escape(label)}</a>' for key, label in sections),
    }, template="pm01-notes.html", source=source, table_label=table_label, base=base)


def build_technical_notes(slug, name, source, description, sections):
    build_project_article(
        f"{slug}/notes", f"{name} 技术笔记", source, description, sections,
        return_url="../", return_label="实验记录", table_label=f"{name} 技术说明",
    )


def build_navrl():
    build_project_article(
        "navrl", "NavRL 实验记录", "navrl-article.md",
        "三种 LiDAR 射线配置的仿真录像、12 亿帧训练曲线、独立复评和未见地图测试。",
        (("rollouts", "仿真录像"), ("protocol", "对照设置"), ("results", "训练与复评"),
         ("generalization", "未见地图"), ("migration", "迁移验证")),
        return_url="notes/", return_label="技术笔记", table_label="NavRL 实验结果",
    )
    build_technical_notes(
        "navrl", "NavRL", "navrl-notes.md",
        "从飞行轨迹到 PPO 更新，详解概率比裁剪、GAE、价值损失与课程学习。",
        (("setup", "采样架构"), ("objective", "策略梯度"), ("actor", "Actor 损失"),
         ("gae", "GAE"), ("critic", "Critic 损失"), ("curriculum", "课程学习")),
    )


def write_page(path, fields, *, template="page.html", source=None, catalog_source=None, table_label="", base=""):
    raw_template = (ROOT / template).read_bytes()
    if source:
        article, editor = markdown_editor((ROOT / source).read_bytes(), source,
                                          lambda text: render_markdown(text, table_label, base))
        page = raw_template.decode('utf-8')
        fields = {**fields, 'ARTICLE': article}
    elif catalog_source:
        page = raw_template.decode('utf-8')
        editor = catalog_editor((ROOT / catalog_source).read_bytes(), catalog_source)
    else:
        page, editor = html_editor(raw_template, template)
    page = re.sub(r"\{\{([A-Z_]+)\}\}", lambda marker: fields[marker[1]], page)
    if source:
        page = render_header_fields(page, editor['meta'])
    panel = (ROOT / 'site-editor-panel.html').read_text(encoding='utf-8')
    page = attach_editor(page, editor, base, panel, EDITOR_REVISION)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(page, encoding="utf-8")
    print(f"Built {path.relative_to(ROOT)}")


def build_streamtalk():
    copy_html_project("streamtalk")
    shutil.copytree(ROOT / "streamtalk-assets", DIST / "assets" / "streamtalk", dirs_exist_ok=True)
    write_page(DIST / "streamtalk" / "notes" / "index.html", {}, template="streamtalk-notes-page.html",
               source="streamtalk-notes.md", table_label="StreamTalk 结构与模块参数", base="../../")


def build_ardy():
    shutil.copytree(ROOT / "ardy-assets", DIST / "assets" / "ardy", dirs_exist_ok=True)
    write_page(DIST / "ardy" / "index.html", {}, template="ardy-page.html",
               source="ardy-article.md", table_label="ARDY 语音指令和 G1 实验结果", base="../")
    write_page(DIST / "ardy" / "notes" / "index.html", {}, template="ardy-notes-page.html",
               source="ardy-notes.md", table_label="ARDY 动作特征与模型输入", base="../../")


def build_lingbot_wsp():
    destination = DIST / "lingbot-wsp"
    source = ROOT / "experiments" / "lingbot-wsp"
    copy_html_project("lingbot-wsp")
    shutil.copytree(source / "figures" / "output", destination / "figures", dirs_exist_ok=True)
    data = destination / "data"
    data.mkdir(exist_ok=True)
    evidence = source / "evidence"
    shutil.copyfile(evidence / "bell" / "independent_aggregate.json", data / "bell-independent.json")
    shutil.copyfile(evidence / "bell" / "pairing_audit.json", data / "bell-pairing-audit.json")
    atlas = evidence / "atlas" / "task_summary.csv"
    shutil.copyfile(atlas, data / "atlas-tasks.csv")
    with atlas.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            {
                "task": row["task"],
                "episodes": int(row["episodes"]),
                "successes": int(row["successes"]),
                "failures": int(row["failures"]),
                "success_rate": float(row["success_rate"]),
            }
            for row in csv.DictReader(handle)
        ]
    (data / "atlas-tasks.json").write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copytree(ROOT / "lingbot-wsp-assets", DIST / "assets" / "lingbot-wsp", dirs_exist_ok=True)
    write_page(DIST / "lingbot-wsp" / "notes" / "index.html", {}, template="lingbot-wsp-notes-page.html",
               source="lingbot-wsp-notes.md", table_label="LingBot-VLA 定向权重编辑参数与对照", base="../../")


def build_agentic_robot():
    copy_html_project("agentic-robot")
    shutil.copytree(ROOT / "agentic-robot-assets", DIST / "assets" / "agentic-robot", dirs_exist_ok=True)
    write_page(DIST / "agentic-robot" / "notes" / "index.html", {}, template="agentic-robot-notes-page.html",
               source="agentic-robot-notes.md", table_label="SO-101 视觉闭环控制与归因对照", base="../../")


def build_go2():
    """Render the public note without embedding the authoring controls or source payload."""
    source = (ROOT / "go2-notes.md").read_text(encoding="utf-8")
    meta, start = markdown_metadata(source)
    fields = {
        "TITLE": escape(meta["title"]),
        "SUBTITLE": escape(meta["subtitle"]),
        "ARTICLE": render_markdown(source[start:], "Go2 仿真对照结果", base="../../"),
    }
    template = (ROOT / "go2-notes-page.html").read_text(encoding="utf-8")
    page = re.sub(r"\{\{([A-Z_]+)\}\}", lambda match: fields[match[1]], template)
    path = DIST / "go2" / "notes" / "index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    print(f"Built {path.relative_to(ROOT)}")


def build_catalog():
    projects = json.loads((ROOT / "projects.json").read_text(encoding="utf-8"))
    rows = {"notes": [], "experiments": [], "essays": []}
    essay_source = (ROOT / "essays.md").read_text(encoding="utf-8")
    _, header_end = markdown_metadata(essay_source)
    essay_text = essay_source[header_end:].strip()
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
    write_page(DIST / "index.html", fields, template="home.html", catalog_source="projects.json")


def copy_html_project(slug):
    destination = DIST / slug
    shutil.copytree(ROOT / slug, destination, dirs_exist_ok=True)
    write_page(destination / 'index.html', {}, template=f'{slug}/index.html', base='../')


def build():
    DIST.mkdir(exist_ok=True)
    shutil.copytree(ROOT / "assets", DIST / "assets", dirs_exist_ok=True)
    build_supermimic()
    build_sonic()
    build_navrl()
    build_streamtalk()
    copy_html_project("g1-contact-study")
    build_ardy()
    write_page(DIST / "essays" / "index.html", {}, template="essays.html", source="essays.md", base="../")
    copy_html_project("wsp")
    build_lingbot_wsp()
    build_agentic_robot()
    build_go2()
    build_catalog()
    (DIST / ".nojekyll").touch()


if __name__ == "__main__":
    build()
