#!/usr/bin/env python3
"""Render the frozen skill-case gallery from replay receipts.

Presentation only: reads plan + completion_audit.json (produced by the
replay job), verifies integrity, copies the plan verbatim and emits a
static Chinese gallery plus an unmeasured leaderboard. No simulation,
no scoring, no metric computation.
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
DEFAULT_PLAN = REPO / "configs/eval/skill_cases_v1_20261109.json"
DEFAULT_OUTPUT = REPO / "storage/benchmarks/a3_skill_cases_v1_20261109"
MODEL_REGISTRY = REPO / "configs/eval/skill_benchmark_v1.json"

BANNER = ("真实环境案例库；尚未运行模型。定位/夹取评分仍待校准。"
          "历史成功/失败标签不是本榜模型成绩。")

TASK_COLUMNS = [
    ("localization_alignment", "定位与对齐"),
    ("grasp_lift_transport", "夹取与搬运"),
    ("failure_recovery", "失败恢复"),
    ("quantity_correction", "数量纠错"),
    ("color_replacement", "颜色替换"),
    ("thickness_replacement", "厚度替换"),
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message):
    sys.exit(f"render_skill_cases_v1: {message}")


def load_audit(output_dir, plan_sha):
    audit_path = Path(output_dir) / "completion_audit.json"
    if not audit_path.is_file():
        fail(f"missing completion audit: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("passed") is not True:
        fail("completion audit is not passed")
    if audit.get("plan_sha256") != plan_sha:
        fail("audit plan_sha256 does not match the supplied plan file")
    if not isinstance(audit.get("cases"), list) or not audit["cases"]:
        fail("audit contains no case receipts")
    return audit


def verify_receipt(output_dir, receipt):
    case_id = receipt.get("case_id")
    if not case_id:
        fail("case receipt without case_id")
    for key in ("image", "state_file", "metadata_file"):
        rel = receipt.get(key)
        if not rel:
            fail(f"case {case_id}: missing {key} field")
        path = Path(output_dir) / rel
        if not path.is_file():
            fail(f"case {case_id}: missing file {rel}")
    state_sha = sha256(Path(output_dir) / receipt["state_file"])
    if receipt.get("snapshot_sha256") != state_sha:
        fail(f"case {case_id}: snapshot_sha256 differs from state file hash")
    metadata = json.loads((Path(output_dir) / receipt["metadata_file"]).read_text())
    if metadata.get("state_sha256") != state_sha:
        fail(f"case {case_id}: metadata state_sha256 differs from state file hash")
    for key in ("counts", "renderer", "snapshot_sha256", "source_id",
                "task", "role", "label"):
        if key not in receipt:
            fail(f"case {case_id}: missing field {key}")


def build_leaderboard(plan, models_registry):
    registry = json.loads(Path(models_registry).read_text(encoding="utf-8"))
    rows = []
    for model in registry["models"]:
        rows.append({
            "model_id": model["model_id"],
            "model_name": model["name"],
            "identity_kind": model["identity_kind"],
            "model_sha256": model["sha256"],
            "profile": plan["profile"],
            "tasks": {task_id: {"score": None, "status": "unmeasured"}
                      for task_id, _ in TASK_COLUMNS},
        })
    return {
        "suite_id": plan["suite_id"],
        "status": "registered_cases_unmeasured",
        "rankings": None,
        "composite_scores": None,
        "basic_profile": "uninitialized",
        "rows": rows,
    }


def _esc(value):
    return html.escape(str(value), quote=True)


def _variant_text(receipt):
    variant = receipt.get("variant") or {}
    kind = variant.get("kind", "control")
    if kind == "color":
        rgba = variant.get("rgba")
        return (f"颜色替换 {variant.get('color')}；仅修改 RGBA={rgba}，"
                "物理参数不变。")
    if kind == "thickness":
        fixed = "、".join(variant.get("fixed", []))
        return (f"厚度替换 factor={variant.get('factor')}（仅厚度轴，±15% 内）；"
                f"固定项：{fixed}；视觉与碰撞模型均按新厚度重建，非图像缩放。")
    return "原始场景（control）。"


def _counts_text(counts):
    return (f"target={_esc(counts.get('target'))} · source={_esc(counts.get('source'))} · "
            f"outside={_esc(counts.get('outside'))} · "
            f"success_hold={_esc(counts.get('success_hold'))} · "
            f"native_success={_esc(counts.get('native_success'))}")


def _source_block(plan, receipt):
    sources = {s["source_id"]: s for s in plan["sources"]}
    source = sources.get(receipt["source_id"], {})
    outcome = source.get("source_outcome", {})
    return (
        f'source_id=<code>{_esc(receipt["source_id"])}</code> · '
        f'历史标签（非本榜成绩）: strict_success={_esc(outcome.get("strict_success"))} '
        f'{_esc(outcome.get("target"))}/{_esc(outcome.get("source"))} · '
        f'scene_seed={_esc(source.get("scene_seed"))} · '
        f'原轨迹步数={_esc(source.get("steps"))} · '
        f'原策略 sha256=<code class="hash">{_esc(source.get("policy_sha256"))}</code><br>'
        f'result: <code class="path">{_esc(source.get("result_path"))}</code><br>'
        f'capture manifest: <code class="hash">{_esc(source.get("manifest_sha256"))}</code>'
    )


def _verify_badges(receipt):
    replay = receipt.get("replay_verified")
    replay_text = ("未重放（变体）" if replay is None
                   else ("已重放验证" if replay else "重放失败"))
    restore = receipt.get("restore_verified")
    restore_text = ("已恢复验证" if restore else "恢复验证缺失")
    return (f'<span class="badge">{_esc(replay_text)}</span>'
            f'<span class="badge">{_esc(restore_text)}</span>'
            f'<span class="badge">snapshot_sha256: '
            f'{_esc(str(receipt.get("snapshot_sha256"))[:16])}…</span>')


def render_html(plan, audit, board):
    scoring = plan["scoring"]
    case_cards = []
    for receipt in audit["cases"]:
        renderer = receipt.get("renderer", {})
        role = receipt.get("role", "")
        role_note = ""
        if "not_model_challenge" in role:
            role_note = '<span class="badge pending">评分正对照，不参与模型挑战</span>'
        elif "candidate" in role:
            role_note = '<span class="badge pending">候选初态，待阶段标注</span>'
        validation = (receipt.get("color_validation") or receipt.get("size_validation")
                      or receipt.get("thickness_validation"))
        validation_text = (f'<div class="meta">variant 校验: <code>{_esc(json.dumps(validation, ensure_ascii=False))}</code></div>'
                           if validation else "")
        case_cards.append(f"""
      <article class="case">
        <h3>{_esc(receipt["label"])} <code>{_esc(receipt["case_id"])}</code></h3>
        <img src="{_esc(receipt["image"])}" alt="{_esc(receipt["case_id"])} 三相机视图" loading="lazy">
        <div class="meta">视角顺序：front · left_wrist · right_wrist（横向拼接）</div>
        <dl>
          <dt>任务</dt><dd><code>{_esc(receipt["task"])}</code> {role_note}</dd>
          <dt>变体</dt><dd>{_variant_text(receipt)}{validation_text}</dd>
          <dt>来源步</dt><dd>step {_esc(receipt.get("source_step"))}</dd>
          <dt>计数</dt><dd>{_counts_text(receipt["counts"])}</dd>
          <dt>渲染证据</dt><dd>{_esc(renderer.get("vendor"))} / {_esc(renderer.get("renderer"))} / {_esc(renderer.get("version"))}</dd>
          <dt>验证</dt><dd>{_verify_badges(receipt)}</dd>
          <dt>来源</dt><dd>{_source_block(plan, receipt)}</dd>
          <dt>下载</dt><dd class="links">
            <a href="{_esc(receipt["metadata_file"])}">snapshot.json</a> ·
            <a href="{_esc(receipt["state_file"])}">state.npz</a></dd>
        </dl>
      </article>""")

    head = "".join(f"<th>{_esc(name)}</th>" for _, name in TASK_COLUMNS)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(plan["suite_id"])} · 环境案例库</title>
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
    font-weight: 600;
  }}
  .meta, .meta-line {{ font-size: .85rem; color: var(--charcoal-soft); }}
  code.hash, code.path {{ font-size: .72rem; word-break: break-all; }}
  table {{ border-collapse: collapse; min-width: 720px; width: 100%; }}
  th, td {{ border: 1px solid var(--rule); padding: .55rem .7rem;
           text-align: left; vertical-align: top; }}
  thead th {{ background: var(--charcoal); color: var(--ivory);
             font-family: Georgia, serif; }}
  tbody th {{ background: var(--ivory-soft); }}
  td.unmeasured {{ color: var(--amber); white-space: nowrap; }}
  .tablewrap {{ overflow-x: auto; }}
  .case {{
    background: var(--ivory-soft); border: 1px solid var(--rule);
    border-top: 3px solid var(--charcoal); padding: 1rem 1.2rem; margin: 1rem 0;
  }}
  .case img {{ display: block; width: 100%; max-width: 768px; height: auto;
              border: 1px solid var(--rule); background: var(--charcoal); }}
  .case h3 {{ margin: 0 0 .5rem; font-size: 1.05rem; }}
  .case h3 code {{ font-size: .75rem; color: var(--charcoal-soft); }}
  .case dl {{ margin: .4rem 0 0; }}
  .case dt {{ font-weight: 700; font-size: .82rem; margin-top: .4rem; }}
  .case dd {{ margin: .05rem 0 0; font-size: .88rem; }}
  .badge {{
    display: inline-block; font-size: .72rem; border: 1px solid var(--rule);
    border-radius: 2px; padding: .05rem .5rem; margin-right: .35rem;
    color: var(--charcoal-soft);
  }}
  .badge.pending {{ border-color: var(--amber); color: var(--amber); }}
  .links a {{ color: var(--charcoal); }}
  footer {{ padding-bottom: 3rem; font-size: .82rem; color: var(--charcoal-soft); }}
  @media (max-width: 760px) {{ h1 {{ font-size: 1.45rem; }} }}
</style>
</head>
<body>
<header>
  <h1>A3 技能案例库 v1 · 真实环境快照（空榜单）</h1>
  <p class="lede">{_esc(plan["scope"])} 本页按冻结 plan 与重放审计逐字呈现快照与计数；快照恢复/重放经过渲染验证，不等于任何模型成功。</p>
  <div class="banner">{_esc(BANNER)}</div>
  <p class="meta-line">profile={_esc(plan["profile"])}（仅 medium；basic 未初始化，不混入）·
    渲染: {_esc(plan["rendering"]["renderer"])} / {_esc(plan["rendering"]["backend"])} / driver {_esc(plan["rendering"]["driver"])} ·
    相机顺序 {_esc(" · ".join(plan["rendering"]["cameras"]))}</p>
</header>
<main>
  <h2>成绩榜（未测量，medium）</h2>
  <p class="meta-line">六个任务列均来自冻结定义；basic 档未初始化，不在此混入。无排名、无综合分；历史 episode 标签只是来源标注。</p>
  <div class="tablewrap">
    <table>
      <thead><tr><th>模型 \\ 能力</th>{head}</tr></thead>
      <tbody>
        {"".join(
            "<tr>"
            + f'<th>{_esc(m["model_name"])}<br><code class="hash">{_esc(m["model_id"])}</code></th>'
            + "".join('<td class="unmeasured">— 未测</td>' for _ in TASK_COLUMNS)
            + "</tr>"
            for m in board["rows"]
        )}
      </tbody>
    </table>
  </div>
  <h2>评分状态（逐字引用 plan.scoring）</h2>
  <div class="case"><dl>
    <dt>定位阶段</dt><dd>{_esc(scoring["stage_localization"])}</dd>
    <dt>夹取阶段</dt><dd>{_esc(scoring["stage_grasp"])}</dd>
    <dt>成功定义</dt><dd>{_esc(scoring["success"])}</dd>
    <dt>聚合</dt><dd>{_esc(scoring["aggregation"])}</dd>
  </dl></div>
  <h2>案例（{len(audit["cases"])}）</h2>
  {"".join(case_cards)}
  <p class="links">机器可读副本：<a href="plan.json">plan.json</a>（冻结 plan 逐字拷贝）· <a href="leaderboard.json">leaderboard.json</a>（空榜单）</p>
</main>
<footer>
  <p>颜色变体仅替换 RGBA；厚度变体仅改变厚度轴 ±15%，质量/摩擦/布局网格/相机/颜色固定，视觉与碰撞模型均重建而非图像缩放。本页由 <code>scripts/render_skill_cases_v1.py</code> 确定性生成；不含任何模型测量。</p>
</footer>
</body>
</html>
"""


def render(plan_path, output_dir, models_registry=MODEL_REGISTRY):
    plan_path = Path(plan_path)
    output_dir = Path(output_dir)
    if not plan_path.is_file():
        fail(f"plan not found: {plan_path}")
    plan_sha = sha256(plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    audit = load_audit(output_dir, plan_sha)
    for receipt in audit["cases"]:
        verify_receipt(output_dir, receipt)
    shutil.copyfile(plan_path, output_dir / "plan.json")
    board = build_leaderboard(plan, models_registry)
    (output_dir / "leaderboard.json").write_text(
        json.dumps(board, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "index.html").write_text(
        render_html(plan, audit, board), encoding="utf-8")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=str(DEFAULT_PLAN))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    print(f"wrote {render(args.plan, args.output)}")


if __name__ == "__main__":
    main()
