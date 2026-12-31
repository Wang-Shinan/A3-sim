#!/usr/bin/env python3
"""Render the frozen skill-benchmark registry into a static empty leaderboard.

Mechanical presentation only: copies the registry verbatim, emits an
explicitly unmeasured leaderboard and a static page. No scoring, no
aggregation, no simulator.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = REPO / "configs/eval/skill_benchmark_v1.json"
DEFAULT_OUTPUT = REPO / "storage/benchmarks/a3_skill_benchmark_v1"

BANNER = ("任务定义已登记；分段初态、评分阈值和种子尚未校准，暂不可运行。"
          "未启动仿真/训练/评测。")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_leaderboard(registry, registry_sha):
    """Empty board: every model x profile x task cell explicitly unmeasured."""
    rows = []
    for model in registry["models"]:
        for profile in registry["environment"]["profiles"]:
            rows.append({
                "model_id": model["model_id"],
                "model_name": model["name"],
                "identity_kind": model["identity_kind"],
                "model_sha256": model["sha256"],
                "profile": profile,
                "tasks": {
                    task["task_id"]: {"score": None, "status": "unmeasured"}
                    for task in registry["tasks"]
                },
            })
    return {
        "suite_id": registry["suite_id"],
        "status": registry["status"],
        "registry_sha256": registry_sha,
        "seed_status": registry["comparability"]["seed_status"],
        "rankings": None,
        "composite_scores": None,
        "rows": rows,
    }


def _esc(value):
    return html.escape(str(value), quote=True)


def _thresholds(task):
    items = []
    for key, value in task["thresholds"].items():
        shown = "待校准" if value is None else _esc(value)
        items.append(f'<li><code>{_esc(key)}</code>: {shown}</li>')
    if not items:
        items.append('<li>未登记额外数值阈值；判定见终止条件</li>')
    return "".join(items)


def render_html(registry, registry_sha):
    tasks = registry["tasks"]
    models = registry["models"]
    profiles = registry["environment"]["profiles"]
    env = registry["environment"]

    task_cards = []
    for task in tasks:
        secondary = "".join(f"<li>{_esc(m)}</li>" for m in task["secondary_metrics"])
        task_cards.append(f"""
      <article class="task">
        <h3>{_esc(task["name"])} <code>{_esc(task["task_id"])}</code></h3>
        <dl>
          <dt>起始状态</dt><dd>{_esc(task["start_state"])}</dd>
          <dt>指令</dt><dd>{_esc(task["instruction"])}</dd>
          <dt>终止条件</dt><dd>{_esc(task["stop"])}</dd>
          <dt>主指标</dt><dd>{_esc(task["primary_metric"])}</dd>
          <dt>次要指标</dt><dd><ul>{secondary}</ul></dd>
          <dt>阈值</dt><dd><ul>{_thresholds(task)}</ul></dd>
          <dt>状态</dt>
          <dd><span class="badge pending">fixture: {_esc(task["fixture_status"])}</span>
              <span class="badge pending">scorer: {_esc(task["scorer_status"])}</span>
              <span class="badge pending">runnable: {_esc(task["runnable"])}</span>
              <span class="badge pending">scoring_revision: {_esc(task["scoring_revision"])}</span></dd>
        </dl>
      </article>""")

    def board_table(profile):
        head = "".join(
            f'<th scope="col" title="{_esc(t["task_id"])}">{_esc(t["name"])}</th>'
            for t in tasks)
        body = []
        for model in models:
            cells = "".join(
                f'<td class="unmeasured" title="{_esc(t["task_id"])} / '
                f'{_esc(profile)}: 未测量">— 未测</td>'
                for t in tasks)
            body.append(
                f'<tr><th scope="row" title="identity={_esc(model["identity_kind"])}&#10;'
                f'sha256={_esc(model["sha256"])}&#10;artifact={_esc(model["artifact"])}">'
                f'{_esc(model["name"])}<br><code class="mid">{_esc(model["model_id"])}</code>'
                f"</th>{cells}</tr>")
        return f"""
      <table>
        <thead><tr><th scope="col">模型 \\ 能力</th>{head}</tr></thead>
        <tbody>{"".join(body)}</tbody>
      </table>"""

    tab_buttons = "".join(
        f'<button class="tab{" active" if i == 0 else ""}" data-profile="{_esc(p)}">'
        f'{_esc(p)}</button>' for i, p in enumerate(profiles))
    panels = "".join(
        f'<div class="panel{" show" if i == 0 else ""}" data-profile="{_esc(p)}">'
        f"{board_table(p)}</div>"
        for i, p in enumerate(profiles))

    model_meta = "".join(
        f'<li><strong>{_esc(m["name"])}</strong> '
        f'(<code>{_esc(m["model_id"])}</code>) — '
        f'identity: <code>{_esc(m["identity_kind"])}</code>, '
        f'sha256: <code class="hash">{_esc(m["sha256"])}</code><br>'
        f'artifact: <code class="path">{_esc(m["artifact"])}</code></li>'
        for m in models)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(registry["suite_id"])} · 技能基准任务登记</title>
<style>
  :root {{
    --ivory: #f5efe2; --ivory-soft: #efe7d6;
    --charcoal: #2b2a26; --charcoal-soft: #4a473f;
    --vermilion: #c2402a; --rule: #d8cdb6; --amber: #a67c2e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--ivory); color: var(--charcoal);
    font-family: -apple-system, "PingFang SC", "Microsoft YaHei",
                 "Noto Sans CJK SC", sans-serif; line-height: 1.65;
  }}
  header, main, footer {{ max-width: 1150px; margin: 0 auto; padding: 0 1.5rem; }}
  header {{ padding-top: 3rem; border-bottom: 1px solid var(--rule); }}
  h1, h2, h3 {{ font-family: Georgia, "Songti SC", "SimSun", serif; }}
  h1 {{ font-size: 1.85rem; margin: 0 0 .5rem; }}
  h2 {{ font-size: 1.35rem; margin: 2rem 0 .6rem; }}
  .lede {{ color: var(--charcoal-soft); max-width: 68ch; }}
  .banner {{
    margin: 1.2rem 0 1.6rem; padding: .85rem 1.1rem;
    background: var(--ivory-soft); border-left: 4px solid var(--vermilion);
    font-weight: 600; color: var(--charcoal);
  }}
  .meta-line {{ font-size: .85rem; color: var(--charcoal-soft); }}
  .meta-line code {{ font-size: .78rem; }}
  .tabs {{ margin: .4rem 0 1rem; }}
  .tab {{
    font: inherit; cursor: pointer; padding: .4rem 1.1rem;
    border: 1px solid var(--charcoal-soft); background: var(--ivory);
    color: var(--charcoal); border-radius: 2px; margin-right: .4rem;
  }}
  .tab.active {{ background: var(--charcoal); color: var(--ivory); }}
  .panel {{ display: none; overflow-x: auto; }}
  .panel.show {{ display: block; }}
  table {{ border-collapse: collapse; min-width: 720px; width: 100%; }}
  th, td {{ border: 1px solid var(--rule); padding: .55rem .7rem;
           text-align: left; vertical-align: top; }}
  thead th {{ background: var(--charcoal); color: var(--ivory);
             font-family: Georgia, serif; font-weight: 600; }}
  tbody th {{ background: var(--ivory-soft); min-width: 11rem; }}
  td.unmeasured {{ color: var(--amber); white-space: nowrap; }}
  code.mid, code.hash, code.path {{ font-size: .75rem; word-break: break-all; }}
  .task {{
    background: var(--ivory-soft); border: 1px solid var(--rule);
    border-top: 3px solid var(--charcoal); padding: 1rem 1.2rem; margin: 1rem 0;
  }}
  .task h3 {{ margin: 0 0 .4rem; }}
  .task h3 code {{ font-size: .8rem; color: var(--charcoal-soft); }}
  .task dl {{ margin: 0; }}
  .task dt {{ font-weight: 700; font-size: .85rem; margin-top: .5rem; }}
  .task dd {{ margin: .1rem 0 0; font-size: .92rem; }}
  .task dd ul {{ margin: .15rem 0; padding-left: 1.3rem; }}
  .badge {{
    display: inline-block; font-size: .72rem; letter-spacing: .04em;
    border: 1px solid var(--rule); border-radius: 2px;
    padding: .05rem .5rem; margin-right: .35rem; color: var(--charcoal-soft);
  }}
  .badge.pending {{ border-color: var(--amber); color: var(--amber); }}
  .links a {{ color: var(--charcoal); }}
  footer {{ padding-bottom: 3rem; font-size: .82rem; color: var(--charcoal-soft); }}
  @media (max-width: 760px) {{
    h1 {{ font-size: 1.45rem; }}
    .panel {{ margin: 0 -1.5rem; padding: 0 .5rem; }}
  }}
</style>
</head>
<body>
<header>
  <h1>A3 技能基准 · 任务登记表（空榜单）</h1>
  <p class="lede">本页按冻结登记文件 <code>{_esc(registry["suite_id"])}</code>（schema v{_esc(registry["schema_version"])}, 状态 <code>{_esc(registry["status"])}</code>）原样呈现：{_esc(registry["scope"])}</p>
  <div class="banner">{_esc(BANNER)}</div>
  <p class="meta-line">registry sha256: <code class="hash">{_esc(registry_sha)}</code> ·
    环境: {_esc(env["family"])} / {_esc(env["task"])} · source_column {_esc(env["source_column"])} ·
    控制 {_esc(env["control_hz"])}Hz · 步数上限 {_esc(env["episode_step_cap"])} ·
    seeds: {_esc(registry["comparability"]["seed_status"])}</p>
</header>
<main>
  <h2>成绩榜（未测量）</h2>
  <p class="meta-line">basic 与 medium 两个档位分别计分、互不混排。所有单元格为 <code>null / 未测</code>；无排名、无综合分。以下为登记定义，非测量结果。</p>
  <div class="tabs">{tab_buttons}</div>
  {panels}
  <h2>任务定义（逐字引用登记文件）</h2>
  {"".join(task_cards)}
  <h2>参评模型身份</h2>
  <ul class="models">{model_meta}</ul>
  <p class="links">机器可读副本：<a href="registry.json">registry.json</a>（原始登记逐字拷贝）· <a href="leaderboard.json">leaderboard.json</a>（空榜单）</p>
</main>
<footer>
  <p>本页由 <code>scripts/build_skill_leaderboard.py</code> 从冻结登记文件确定性生成；未改动、未推断任何阈值、种子或成绩。历史整段 episode 结果不属于分段分数，不纳入此榜。</p>
</footer>
<script>
  var tabs = document.querySelectorAll(".tab");
  tabs.forEach(function (tab) {{
    tab.addEventListener("click", function () {{
      tabs.forEach(function (t) {{ t.classList.remove("active"); }});
      tab.classList.add("active");
      document.querySelectorAll(".panel").forEach(function (p) {{
        p.classList.toggle("show", p.dataset.profile === tab.dataset.profile);
      }});
    }});
  }});
</script>
</body>
</html>
"""


README_TEMPLATE = """# {suite_id} — 技能基准任务登记（空榜单）

状态: `{status}` — {scope}

本目录由 `scripts/build_skill_leaderboard.py` 从 `configs/eval/skill_benchmark_v1.json`
确定性生成。仅作展示,不含任何测量结果。

- `registry.json` — 源登记文件的逐字拷贝(sha256 `{sha}`)
- `leaderboard.json` — 空榜单:3 模型 x 2 档位 x 4 任务,全部 `unmeasured`,无排名/综合分
- `index.html` — 静态展示页(本地 HTTP 或直接用浏览器打开)

{banner}

生成方式:

    .venv/bin/python scripts/build_skill_leaderboard.py \\
        --registry configs/eval/skill_benchmark_v1.json \\
        --output {output}

重新生成会覆盖上述四个产物文件(含本 README),不触碰其他历史产物。
"""


def build(registry_path, output_dir):
    registry_path = Path(registry_path)
    output_dir = Path(output_dir)
    if not registry_path.is_file():
        sys.exit(f"registry not found: {registry_path}")
    if not output_dir.parent.is_dir():
        sys.exit(f"output parent directory missing: {output_dir.parent}")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("results"):
        sys.exit("registry.results is non-empty; this builder only supports an empty board")
    registry_sha = sha256(registry_path)

    output_dir.mkdir(parents=False, exist_ok=True)
    shutil.copyfile(registry_path, output_dir / "registry.json")
    leaderboard = build_leaderboard(registry, registry_sha)
    (output_dir / "leaderboard.json").write_text(
        json.dumps(leaderboard, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "index.html").write_text(
        render_html(registry, registry_sha), encoding="utf-8")
    (output_dir / "README.md").write_text(README_TEMPLATE.format(
        suite_id=registry["suite_id"], status=registry["status"],
        scope=registry["scope"], sha=registry_sha, banner=BANNER,
        output=output_dir), encoding="utf-8")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    out = build(args.registry, args.output)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
