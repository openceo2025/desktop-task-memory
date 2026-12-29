"""After the nightly organization: can Codex take the work out through MCP? (2026-12-15)

Nobody writes a cases.json by hand. The acceptance cases are chosen from the published version:
an old job, a new job and an unrecorded control request. Each expectation is
fixed from the original recording read only (the route's observations and the
result image's file bytes), never from what the MCP answers. The MCP is then
asked the way Codex asks it: search, the whole procedure page by page, the
input fields, and the final image.

Limits stated in the report: the requests are written from the recorded words
of the procedure (not paraphrased by a person), so this measures whether the
published work can be taken out, not how well other wording finds it. Nothing
is executed on a screen.

Writes only under the output folder (default ``reports/acceptance-<time>``):
``report.json`` holds counts only and can be shared; ``cases.json`` holds the
recorded words and stays on this PC.

Run it after ``run.py --nightly-now``: ``python tools/nightly_acceptance.py --data <data folder>``.
"""
from contextlib import closing
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# A request no recorded job answers. Only its candidate count is reported.
CONTROL_QUERY = '記録にない作業の対照: 南極観測船の燃料補給の予定表を作って提出する'
QUERY_CHARS = 200


def _asset_hash(root, value):
    """SHA-256 of a recorded image's bytes, looked up by name in the original asset folder."""
    if not value:
        return None
    name = PureWindowsPath(str(value)).name
    path = (root / 'memory.assets' / name)
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _local_day(stamp):
    try:
        when = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone().date().isoformat()


def auto_cases(root, *, per_group=2):
    """Choose old/new acceptance cases from the published version, witnessed by the recording.

    Returns ``(cases, summary)``. ``summary`` holds counts only.
    """
    from r10a.clipboard import secret_reason
    from r10a.knowledge_reader import readonly
    from r10a.physical_fields import fields_for_procedure

    root = Path(root).resolve()
    summary = {'procedures': 0, 'candidates': 0, 'skipped': {}}

    def skip(reason):
        summary['skipped'][reason] = summary['skipped'].get(reason, 0) + 1

    with readonly(root / 'knowledge.sqlite3') as db:
        row = db.execute('SELECT revision_id FROM knowledge_active WHERE singleton=1').fetchone()
        revision = row[0] if row else None
        value = db.execute('SELECT data FROM knowledge_revisions WHERE id=?', (revision,)).fetchone() if revision else None
    doc = json.loads(value[0]) if value else {}
    if not doc.get('settings', {}).get('nightly_projection', {}).get('index_schema'):
        summary['state'] = 'no_nightly_publication'
        return [], summary
    summary['revision_present'] = True
    procedures = doc.get('procedures', [])
    summary['procedures'] = len(procedures)
    labels = {}
    for p in procedures:
        label = (p.get('task', {}).get('label') or '').strip()
        labels[label] = labels.get(label, 0) + 1

    chosen = []
    with readonly(root / 'memory.sqlite3') as db:
        def raw(observation_ids):
            rows = db.execute("""SELECT id,data FROM observations WHERE deleted_at IS NULL
                AND id IN (SELECT value FROM json_each(?))""", (json.dumps(observation_ids),)).fetchall()
            return {r['id']: json.loads(r['data']) for r in rows}

        for p in procedures:
            entries = sorted(p.get('entries', []), key=lambda e: -len(e.get('source_observation_ids', [])))
            if not entries:
                skip('no_route'); continue
            entry = entries[0]
            steps = list(entry.get('source_observation_ids', []))
            task = p.get('task', {})
            label = (task.get('label') or '').strip()
            if not steps:
                skip('no_route'); continue
            if not label or secret_reason(label):
                skip('no_searchable_words'); continue
            if labels.get(label, 0) > 1:
                # The same words name several recorded jobs (a daily routine on
                # different days): the request alone cannot say which one is meant.
                skip('same_words_as_another_job'); continue
            records = raw(steps)
            if len(records) != len(steps):
                skip('recording_no_longer_kept'); continue
            stamps = [records[oid].get('created_at') or '' for oid in steps]
            if stamps != sorted(stamps):
                skip('route_out_of_recorded_order'); continue
            outcomes = records[steps[-1]].get('raw_event', {}).get('outcomes') or [{}]
            result = _asset_hash(root, outcomes[-1].get('screenshot_path'))
            if not result:
                skip('no_result_image'); continue
            bindings = []
            for field in fields_for_procedure(doc, entry):
                provenance = field.get('value_provenance') or {}
                if not (field.get('role') and field.get('value_type') and field.get('commit_observation_id') in steps):
                    continue
                witnessed = _asset_hash(root, field.get('after_image'))
                if witnessed and witnessed == provenance.get('image_sha256'):
                    bindings.append({'role': field['role'], 'value_type': field['value_type'],
                                     'commit_observation_id': field['commit_observation_id'],
                                     'value_evidence_sha256': witnessed})
            chosen.append({'procedure_id': p['id'], 'query': label[:QUERY_CHARS], 'routes': len(entries),
                           'expected_steps': steps, 'result_sha256': result, 'bindings': bindings,
                           'recorded_at': stamps[-1], 'day': _local_day(stamps[-1]),
                           'speech_pending': bool(task.get('speech_explanation_pending'))})
    summary['candidates'] = len(chosen)
    days = sorted({c['day'] for c in chosen if c['day']})
    summary['recorded_days'] = len(days)
    if len(days) < 2:
        summary['state'] = 'single_recorded_day' if chosen else 'no_candidates'
        return [], summary

    def pick(group, newest):
        # One route only first (the request then means one route), with input
        # fields first, then the oldest or the newest recording.
        ordered = sorted(group, key=lambda c: c['recorded_at'], reverse=newest)
        ordered = sorted(ordered, key=lambda c: (c['routes'] > 1, not c['bindings']))
        return ordered[:per_group]

    new = pick([c for c in chosen if c['day'] == days[-1]], True)
    old = pick([c for c in chosen if c['day'] != days[-1]], False)
    cases = []
    for history, group in (('old', old), ('new', new)):
        for number, c in enumerate(group, 1):
            case = {'name': f'{history}-{number}', 'query': c['query'], 'expected': c['procedure_id'],
                    'history': history, 'expected_steps': c['expected_steps'], 'result_sha256': c['result_sha256'],
                    'query_source': 'recorded_label', 'speech_pending': c['speech_pending']}
            if c['bindings']:
                case['bindings'] = c['bindings']
            cases.append(case)
    cases.append({'name': 'control', 'query': CONTROL_QUERY})
    summary['state'] = 'ready'
    return cases, summary


def evaluate(root, embedder, cases):
    """Ask the MCP like Codex would; separate the retrieval verdict from the one-hour budget."""
    from audit_nightly import audit_copy

    checks = audit_copy(root, embedder, cases)
    positives = [c for c in cases if 'expected' in c]
    fields_ok = checks['field_checks'] > 0 and checks['field_matches'] == checks['field_checks']
    retrieval = (checks['semantic_ready'] and checks['old_witnesses'] > 0 and checks['new_witnesses'] > 0
                 and checks['top1_correct'] == checks['positive'] == checks['ordered_routes'] == checks['evidence_matches'])
    checks['speech_pending_cases'] = sum(bool(c.get('speech_pending')) for c in positives)
    checks['old_cases'] = sum(c.get('history') == 'old' for c in positives)
    checks['new_cases'] = sum(c.get('history') == 'new' for c in positives)
    checks['fields_available'] = checks['field_checks'] > 0
    checks['codex_ready'] = bool(retrieval and fields_ok and checks['all_observations_covered'])
    checks['retrieval_ready'] = bool(retrieval)
    checks['query_source'] = 'recorded_label'
    return checks


def explain(checks, summary):
    """Japanese lines for the screen. Counts only, no recorded words."""
    mark = lambda ok: '○' if ok else '×'
    positive = checks['positive']
    lines = []
    if checks['codex_ready']:
        lines.append('受入: 合格。翌朝のCodexは、公開した版からMCPで手順・入力欄・最終画像を取り出せます。')
    elif checks['retrieval_ready'] and not checks['fields_available']:
        lines.append('受入: 手順と最終画像は取り出せました。入力欄のある手順が見つからず、入力欄は確かめられませんでした。')
    else:
        lines.append('受入: まだ合格していません。下の×の所が、Codexが取り出せなかった所です。')
    lines.append(f'  試した依頼: 古い仕事{checks["old_cases"]}件・新しい仕事{checks["new_cases"]}件・記録にない対照の依頼{checks["negative"]}件')
    lines.append(f'  {mark(checks["old_witnesses"] > 0 and checks["new_witnesses"] > 0)} 古い仕事と新しい仕事の両方で最終画像まで取れた'
                 f'（古い{checks["old_witnesses"]}件・新しい{checks["new_witnesses"]}件）')
    lines.append(f'  {mark(checks["top1_correct"] == positive)} 一番目の候補が正しい手順: {checks["top1_correct"]}/{positive}件')
    lines.append(f'  {mark(checks["ordered_routes"] == positive)} 手順を最後まで記録どおりの順に読めた: {checks["ordered_routes"]}/{positive}件')
    lines.append(f'  {mark(checks["evidence_matches"] == positive)} 最終画像が記録の画像と一致: {checks["evidence_matches"]}/{positive}件')
    if checks['fields_available']:
        lines.append(f'  {mark(checks["field_matches"] == checks["field_checks"])} 入力欄が記録どおり: {checks["field_matches"]}/{checks["field_checks"]}件')
    else:
        lines.append('  － 入力欄: 確かめられる手順がありませんでした')
    lines.append(f'  {mark(checks["semantic_ready"])} 768次元の検索が公開中の版で使える')
    lines.append(f'  {mark(checks["all_observations_covered"])} 全部の記録が整理の対象に入っている')
    if checks['negative_with_candidate']:
        lines.append(f'  対照の依頼にも候補が{checks["negative_with_candidate"]}件出ました（似た画面を探すため。Codexは画面と結果で確かめます）。')
    if checks['speech_pending_cases']:
        lines.append(f'  うち{checks["speech_pending_cases"]}件は「声の説明まだ」の手順です（声以外で取り出せるかを見ています）。')
    lines.append('  依頼の文は記録した手順の言葉から作っています。言い換えた頼み方で見つかるかは、Codexで実際に頼んで確かめてください。')
    return lines


def why_no_cases(summary):
    state = summary.get('state')
    if state == 'no_nightly_publication':
        return '受入: 夜間整理の公開版がまだありません。夜間整理が「完了しました」まで進んでから行います。'
    if state == 'single_recorded_day':
        return '受入: 記録が1日分しかなく、古い仕事と新しい仕事を分けられません。別の日にも記録してから行います。'
    return ('受入: 確かめられる手順が見つかりませんでした'
            f'（公開した手順{summary.get("procedures", 0)}件、理由別 {json.dumps(summary.get("skipped", {}), ensure_ascii=False)}）。')


def run_acceptance(data, output=None, *, start_model=True, out=print):
    """Returns 0 when Codex can use the version, 1 otherwise. Never changes the data."""
    from r10a.embedding import EmbeddingServer, LocalEmbedder

    data = Path(data).resolve()
    output = Path(output) if output else ROOT / 'reports' / ('acceptance-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    out('翌朝Codexが使えるかを確かめます（受入）。依頼は公開した版と元の記録から自動で選びます。')
    cases, summary = auto_cases(data)
    output.mkdir(parents=True, exist_ok=True)
    if not cases:
        (output / 'report.json').write_text(json.dumps({'state': summary.get('state'), 'selection': summary,
                                                        'codex_ready': False}, ensure_ascii=False, indent=2), encoding='utf-8')
        out(why_no_cases(summary))
        return 1
    (output / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf-8')
    embedder = LocalEmbedder()
    from urllib.parse import urlparse
    port = urlparse(embedder.url).port
    if start_model and port is not None:
        with closing(EmbeddingServer(output / 'embedding', port=port, background=True)) as server:
            server.start()
            checks = evaluate(data, embedder, cases)
    else:
        checks = evaluate(data, embedder, cases)
    report = {'state': 'checked', 'selection': summary, **checks}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for line in explain(checks, summary):
        out(line)
    out(f'  結果: {output}\\report.json（件数だけ。共有できます）。cases.json は記録した言葉を含むので、このPCに置いたままにします。')
    return 0 if checks['codex_ready'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-model-start', action='store_true')
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if not (args.data / 'knowledge.sqlite3').is_file():
        print(f'整理した版が見つかりません: {args.data}。先に run.py --nightly-now で整理してください。', flush=True)
        return 1
    return run_acceptance(args.data, args.output, start_model=not args.no_model_start,
                          out=lambda text: print(text, flush=True))


if __name__ == '__main__':
    raise SystemExit(main())
