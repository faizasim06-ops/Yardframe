"""Portable, self-contained evaluation report. No media leaves the run folder."""

from html import escape
from urllib.parse import quote

from .evaluation import Rate, Summary


def rates(items: dict[str, Rate]) -> str:
    return "".join(f"<tr><td>{escape(k)}</td><td>{v.display()}</td></tr>" for k, v in items.items())


def html_report(report: Summary) -> str:
    rows = []
    for shot in report.shots:
        truth = shot.truth
        verdict = "unlabeled"
        if truth:
            verdict = "miss" if shot.play else "abstain"
            if shot.play == truth.label:
                verdict = "match"
        link = quote(report.videos[shot.clip])
        outcome = escape(truth.result) if truth else ""
        actual: str = truth.label if truth else "—"
        if truth and truth.side:
            actual += f" / {truth.side}"
        note = escape(shot.note)
        details = " · ".join(escape(e) for e in shot.events)
        if shot.facing:
            details += "<small>QB facing · " + escape(" → ".join(shot.facing)) + "</small>"
        elif shot.orientations:
            details += "<small>QB orientation · no sustained direction</small>"
        field = f"{shot.mapped / shot.frames:.0%}" if shot.eligible else "—"
        ball = f"{shot.ball_seen / shot.frames:.0%}" if shot.eligible else "—"
        rows.append(f"""<tr data-state="{verdict}">
        <td><a href="./{link}#t={shot.start_s:.3f},{shot.end_s:.3f}">{escape(shot.clip)}</a>
        <small>Shot {shot.segment:02} / {shot.start_s:.1f}-{shot.end_s:.1f} s</small></td>
        <td>{field}</td><td>{ball}</td><td>{shot.play or "—"}<small>{shot.side or ""}</small></td>
        <td>{actual}<small>{outcome}</small></td><td class="{verdict}">{verdict}</td>
        <td>{details}<small>{note}</small></td></tr>""")
    issues = [f"{escape(name)} — {escape(err)}" for name, err in report.errors.items()]
    issues.extend(
        f"{escape(name)} — duplicate of {escape(first)}"
        for name, first in report.duplicates.items()
    )
    issues.extend(f"{escape(name)} — excluded" for name in report.excluded)
    issues.extend(
        f"{escape(name)} — {escape(msg)}"
        for name, notes in report.warnings.items()
        for msg in notes
    )
    matrix = "".join(
        f"<tr><td>{label.title()}</td><td>{d['run']}</td><td>{d['pass']}</td>"
        f"<td>{d['abstain']}</td></tr>"
        for label, d in report.confusion.items()
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Film evaluation · NFL Clip Analyzer</title><style>
*{{box-sizing:border-box}}body{{background:#101417;color:#faf7ec;font:15px/1.5 system-ui;
margin:auto;max-width:1280px;padding:3vw;font-variant-numeric:tabular-nums}}
h1{{font:italic 900 clamp(24px,4vw,46px) Arial;letter-spacing:-.05em;margin:0}}
header{{border-bottom:3px solid #ffcb46;padding:0 0 15px}}strong,a,.abstain{{color:#ffcb46}}
h2{{font-size:19px;margin:24px 0 8px}}p,small{{color:#bbcad1}}small{{display:block}}
div.grid{{display:grid;gap:4vw;grid-template-columns:1fr 1fr}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #354047;
padding:8px;text-align:left;vertical-align:top}}th{{white-space:nowrap;color:#a5bac4}}
.grid td:last-child{{text-align:right;white-space:nowrap}}
.match{{color:#93e5bd}}.miss{{color:#ff9888}}.unlabeled{{color:#9cb1be}}
select{{font:inherit;background:#1e292e;color:white;border:1px solid #60767f;
padding:6px 12px;margin:0 0 10px}}.scroll{{overflow:auto}}
@media(max-width:760px){{div.grid{{grid-template-columns:1fr}}body{{font-size:14px}}}}
</style><header><strong>/// NFL CLIP ANALYZER &nbsp; / &nbsp; {report.mode.upper()}</strong>
<h1>FILM EVALUATION</h1>Verified exports &nbsp; {report.exports.display()}</header>
<div class="grid"><section><h2>Stage coverage</h2>
<table>{rates(report.coverage)}</table><p>Player, field, ball and possession rates use all
frames in eligible wide shots unless marked from snap. Those rows run from each detected snap
through the end of its shot. Fitted positions fill short gaps. Coverage measures availability.
It cannot establish tracking accuracy.</p></section>
<section><h2>Manual review</h2><table>{rates(report.accuracy)}</table>
<h2>Run or pass</h2><table><tr><th>Actual</th><th>Called run</th><th>Called pass</th>
<th>Abstained</th></tr>{matrix}</table>
<p>Only manual labels count. A dash means there were no examples. Review different angles of
the same play together and label it once. Use separate games for a held-out test.</p>
<h2>Run notes</h2><p>{"<br>".join(issues) or "No file errors or exclusions."}</p></section></div>
<h2>Review by shot</h2>
<label>Show <select onchange="for(const r of document.querySelectorAll('[data-state]'))
r.hidden=this.value!='all'&amp;&amp;r.dataset.state!=this.value">
<option value="all">All shots</option><option value="miss">Misses</option>
<option value="abstain">Abstentions</option><option value="match">Matches</option>
<option value="unlabeled">Unlabeled shots</option></select></label>
<div class="scroll"><table><tr><th>Open film</th><th>Mapped</th><th>Ball seen</th>
<th>Call</th><th>Actual</th><th>Verdict</th><th>Events and limits</th></tr>
{"".join(rows)}</table></div></html>"""
