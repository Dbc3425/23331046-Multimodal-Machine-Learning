"""Local visual preview of actual CLI results; works without a server."""
from collections import defaultdict
from html import escape
from pathlib import Path

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#182e3d;font:16px/1.55 'Noto Sans CJK SC',sans-serif}
main{max-width:1120px;margin:auto;padding:34px 40px}
header{display:flex;justify-content:space-between;font:600 14px monospace;letter-spacing:1px;color:#146b68}
h1{font-size:30px;line-height:1.3;margin:20px 0 26px}
section{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(275px,1fr))}
article{background:white;padding:18px;border:1px solid #d7e0e3;border-radius:12px;overflow-wrap:anywhere}
article.paper{grid-column:1/-1}img{width:100%;height:190px;object-fit:contain;background:#f2f5f6;border-radius:6px}
a{color:inherit;text-decoration:none;font-weight:600}a:hover{text-decoration:underline}
b{color:#127670;font:600 15px monospace;float:right}
p{font:16px/1.5 Arial,sans-serif;color:#475666;margin:10px 0 0}
ul{list-style:none;border-left:2px solid #b2d6d1;padding-left:16px;margin:12px 0 0;font:15px/1.8 monospace}
code{white-space:pre-wrap}
"""


def link(path, page=None):
    p = Path(path)
    url = escape(p.as_uri()) + (f"#page={page}" if page else "")
    return f'<a href="{url}">{escape(p.name)}</a>'


def write_html(output, cmd, query, result):
    import json
    title, cards = query, []
    if isinstance(result, list):
        for i, item in enumerate(result, 1):
            if isinstance(item, str):
                cards.append(f"<article>{link(item)}</article>")
                continue
            path = item["path"]
            score = f'<b>{item["score"]:.4f}</b>'
            if "page" in item:
                page = item["page"]
                cards.append(f'<article class="paper">{score}{i:02}　{link(path,page)}　·　第 {page} 页'
                             f'<p>{escape(item["snippet"])}</p></article>')
            else:
                cards.append(f'<article><img src="{escape(Path(path).as_uri())}" alt="result {i}">'
                             f'<p>{score}{link(path)}</p></article>')
    elif "papers" in result:
        title = ("归档预览" if result["dry_run"] else "归档结果") + f' · {len(result["papers"])} 篇论文'
        groups = defaultdict(list)
        for row in result["papers"]:
            groups[row["topic"]].append(row)
        for topic, rows in sorted(groups.items()):
            items = "".join(f'<li>{link(r["source"] if result["dry_run"] else r["path"])}</li>' for r in rows)
            cards.append(f'<article><b>{len(rows):02}</b><strong>{escape(topic)}/</strong><ul>{items}</ul></article>')
        if result["errors"]:
            cards.append(f'<article>{escape(str(result["errors"]))}</article>')
    else:
        title = "索引结果"
        cards.append(f'<article><code>{escape(json.dumps(result, ensure_ascii=False, indent=2))}</code></article>')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>{STYLE}</style><main><header>LOCAL LIBRARY <span>python main.py {escape(cmd)}</span></header>
<h1>{escape(title)}</h1><section>{''.join(cards) or '暂无结果'}</section></main></html>"""
    if output.suffix.lower() != ".html":
        raise ValueError("Use an .html file for the preview")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(html, encoding="utf8")
