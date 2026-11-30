"""Blind human labeling of exchanges: sampling, the offline labeling page, and agreement math."""

from collections import Counter
from itertools import combinations
import html
import json
import random

from earnings_signal.review.schema import VERDICT_ORDINAL, VERDICTS
from earnings_signal.validation.annotation_agreement import quadratic_weighted_kappa


def stratified_sample(items: list[dict], practice: int, gold: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Practice items first (spread across calls), then a gold set drawn evenly from the low,
    middle and high thirds of the rules evasion score, so it isn't nearly all 'answered'."""
    rng = random.Random(seed)
    pool = list(items)
    rng.shuffle(pool)
    by_call: dict[str, list[dict]] = {}
    for item in pool:
        by_call.setdefault(item["call_id"], []).append(item)
    practice_items: list[dict] = []
    calls = sorted(by_call)
    while len(practice_items) < practice and any(by_call.values()):
        for call in calls:
            if by_call[call] and len(practice_items) < practice:
                practice_items.append(by_call[call].pop())
    chosen = {item["exchange_id"] for item in practice_items}
    remaining = sorted((item for item in pool if item["exchange_id"] not in chosen),
                       key=lambda item: (item["rules_evasion"], item["exchange_id"]))
    if not remaining:
        return practice_items, []
    thirds = [remaining[: len(remaining) // 3], remaining[len(remaining) // 3: 2 * len(remaining) // 3],
              remaining[2 * len(remaining) // 3:]]
    per = [gold // 3 + (1 if index < gold % 3 else 0) for index in range(3)]
    gold_items: list[dict] = []
    leftovers: list[dict] = []
    for stratum, (bucket, count) in enumerate(zip(thirds, per)):
        bucket = list(bucket)
        rng.shuffle(bucket)
        for item in bucket[:count]:
            gold_items.append({**item, "stratum": ["low", "middle", "high"][stratum]})
        leftovers.extend({**item, "stratum": ["low", "middle", "high"][stratum]} for item in bucket[count:])
    rng.shuffle(leftovers)
    while len(gold_items) < gold and leftovers:
        gold_items.append(leftovers.pop())
    rng.shuffle(gold_items)
    rng.shuffle(practice_items)
    return practice_items, gold_items


def fleiss_kappa(table: list[list[str]], categories: tuple[str, ...] = VERDICTS) -> float | None:
    """``table`` = one list of labels per item, every item rated by the same number of raters."""
    if not table:
        return None
    raters = len(table[0])
    if raters < 2 or any(len(row) != raters for row in table):
        return None
    n_items = len(table)
    counts = [[row.count(category) for category in categories] for row in table]
    p_j = [sum(row[j] for row in counts) / (n_items * raters) for j in range(len(categories))]
    p_i = [(sum(c * c for c in row) - raters) / (raters * (raters - 1)) for row in counts]
    p_bar = sum(p_i) / n_items
    p_e = sum(p * p for p in p_j)
    if p_e == 1:
        return None
    return (p_bar - p_e) / (1 - p_e)


def majority(labels: list[str]) -> str | None:
    """Label chosen by more than half of the raters, or None."""
    counts = Counter(labels)
    label, count = counts.most_common(1)[0]
    return label if count * 2 > len(labels) else None


def qwk(a: list[str], b: list[str]) -> float | None:
    return quadratic_weighted_kappa([VERDICT_ORDINAL[x] for x in a], [VERDICT_ORDINAL[x] for x in b], 1, 3)


def classification_report(truth: list[str], predicted: list[str]) -> dict:
    total = len(truth)
    confusion = {t: {p: 0 for p in VERDICTS} for t in VERDICTS}
    for t, p in zip(truth, predicted):
        confusion[t][p] += 1
    f1s = []
    for label in VERDICTS:
        tp = confusion[label][label]
        fp = sum(confusion[t][label] for t in VERDICTS if t != label)
        fn = sum(confusion[label][p] for p in VERDICTS if p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"n": total,
            "accuracy": round(sum(t == p for t, p in zip(truth, predicted)) / total, 4) if total else None,
            "macro_f1": round(sum(f1s) / len(f1s), 4) if total else None,
            "weighted_kappa": round(qwk(truth, predicted), 4) if total and qwk(truth, predicted) is not None else None,
            "confusion": confusion}


def agreement_summary(labels_by_rater: dict[str, dict[str, str]], item_ids: list[str]) -> dict:
    raters = sorted(labels_by_rater)
    complete = [item for item in item_ids if all(item in labels_by_rater[r] for r in raters)]
    table = [[labels_by_rater[r][item] for r in raters] for item in complete]
    pairs = {}
    for left, right in combinations(raters, 2):
        a = [labels_by_rater[left][item] for item in complete]
        b = [labels_by_rater[right][item] for item in complete]
        kappa = qwk(a, b) if complete else None
        pairs[f"{left} vs {right}"] = {
            "exact_agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 4) if a else None,
            "weighted_kappa": round(kappa, 4) if kappa is not None else None}
    kappa = fleiss_kappa(table)
    return {"raters": raters, "items_complete": len(complete), "items_total": len(item_ids),
            "fleiss_kappa": round(kappa, 4) if kappa is not None else None,
            "all_agree_share": round(sum(len(set(row)) == 1 for row in table) / len(table), 4) if table else None,
            "pairwise": pairs,
            "label_counts": {r: dict(Counter(labels_by_rater[r][i] for i in complete)) for r in raters}}


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--navy:#051E39;--gold:#B39051;--dark-gold:#8F713D;--diploma:#F9F6E5;--lawn:#066034;--buzz:#EAAA00;--azalea:#D90368}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:var(--diploma);color:var(--navy)}
header{background:var(--navy);color:#fff;padding:14px 24px;position:sticky;top:0;z-index:2;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header h1{font-size:17px;margin:0;font-weight:600}header .grow{flex:1}
header input{padding:7px 10px;border-radius:6px;border:1px solid var(--gold);font:inherit;width:190px}
button{font:inherit;font-weight:600;border-radius:6px;padding:8px 14px;cursor:pointer;border:2px solid var(--gold);background:var(--gold);color:var(--navy)}
button:disabled{opacity:.5;cursor:not-allowed}
.progress{font-weight:500}main{max-width:980px;margin:0 auto;padding:20px}
.card{background:#fff;border-radius:10px;padding:18px 20px;margin:0 0 18px;border:1px solid #e4dccb}
.rubric table{border-collapse:collapse;width:100%}.rubric td,.rubric th{border-top:1px solid #eee;padding:6px 8px;text-align:left;vertical-align:top}
.meta{color:#4b5563;font-size:13px;margin-bottom:6px;font-weight:500}.label{font-weight:600;margin:10px 0 4px}
.q{background:#f6f3ea;border-left:4px solid var(--gold);padding:10px 12px;border-radius:4px;white-space:pre-wrap}
.a{padding:8px 12px;border-left:4px solid #cfd6df;margin:6px 0;white-space:pre-wrap}.speaker{font-weight:600}
.choices{display:flex;gap:10px;margin-top:12px;flex-wrap:wrap}.choices label{border:2px solid #cfd6df;border-radius:20px;padding:6px 14px;cursor:pointer;font-weight:600}
.choices input{margin-right:6px}.choices label.on-answered{border-color:var(--lawn);background:#e6f2ec}
.choices label.on-partial{border-color:var(--buzz);background:#fdf3d6}.choices label.on-deflected{border-color:var(--azalea);background:#fbe3ee}
textarea{width:100%;margin-top:10px;font:inherit;padding:8px;border-radius:6px;border:1px solid #cfd6df;min-height:38px}
.done{outline:2px solid var(--lawn)}.note{font-size:13px;color:#4b5563}
</style></head><body>
<header><h1>__TITLE__</h1><span class="grow"></span><span class="progress" id="progress"></span>
<input id="rater" placeholder="Your first name" aria-label="Your first name"><button id="download">Download my labels</button></header>
<main>
<section class="card rubric"><h2 style="margin-top:0;font-size:18px">How to label</h2>
<p>For each exchange, judge <b>only whether management gave the analyst what was asked</b>. Ignore tone, confidence, and whether the news is good. Work alone and don't discuss items until everyone has submitted.</p>
<table><tr><th>Answered</th><td>Gives the specific thing asked: a number, a direction, a timeline, or a named reason.</td></tr>
<tr><th>Partial</th><td>Answers some parts but not others, or gives a general direction when something specific (such as a number) was asked.</td></tr>
<tr><th>Deflected</th><td>Doesn't give what was asked: refuses, defers, changes the subject, recites a talking point, or answers a different question.</td></tr></table>
<p class="note">If a question has several parts: Answered only if every part was answered, Deflected only if every part was deflected, otherwise Partial. Your progress is saved in this browser as you go. When done, click <b>Download my labels</b> and send the CSV to Kavin.</p></section>
<div id="items"></div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
(function(){
  var data = JSON.parse(document.getElementById('data').textContent);
  var key = 'review-labels-' + data.set;
  var state = {};
  try { state = JSON.parse(localStorage.getItem(key) || '{}'); } catch (e) { state = {}; }
  var rater = document.getElementById('rater');
  try { rater.value = localStorage.getItem(key + '-rater') || ''; } catch (e) {}
  function save(){ try { localStorage.setItem(key, JSON.stringify(state)); localStorage.setItem(key + '-rater', rater.value); } catch (e) {} }
  rater.addEventListener('input', save);
  var container = document.getElementById('items');
  function el(tag, cls, text){ var n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
  function progress(){
    var done = data.items.filter(function(it){ return state[it.item_id] && state[it.item_id].verdict; }).length;
    document.getElementById('progress').textContent = done + ' of ' + data.items.length + ' labeled';
  }
  data.items.forEach(function(item, index){
    var card = el('section', 'card'); card.id = item.item_id;
    card.appendChild(el('div', 'meta', item.item_id + '  ·  ' + (index + 1) + ' of ' + data.items.length + '  ·  ' + item.fiscal_quarter));
    card.appendChild(el('div', 'label', 'Question from ' + (item.analyst || 'analyst') + (item.firm ? ' (' + item.firm + ')' : '')));
    card.appendChild(el('div', 'q', item.question));
    card.appendChild(el('div', 'label', 'Management answer'));
    item.answer_turns.forEach(function(turn){
      var a = el('div', 'a'); var s = el('span', 'speaker', turn.speaker + (turn.title ? ' (' + turn.title + ')' : '') + ': ');
      a.appendChild(s); a.appendChild(document.createTextNode(turn.text)); card.appendChild(a);
    });
    var choices = el('div', 'choices');
    ['answered', 'partial', 'deflected'].forEach(function(v){
      var lab = el('label'); var input = document.createElement('input');
      input.type = 'radio'; input.name = 'v-' + item.item_id; input.value = v;
      if (state[item.item_id] && state[item.item_id].verdict === v) { input.checked = true; lab.className = 'on-' + v; card.classList.add('done'); }
      input.addEventListener('change', function(){
        state[item.item_id] = state[item.item_id] || {}; state[item.item_id].verdict = v;
        Array.prototype.forEach.call(choices.children, function(c){ c.className = ''; }); lab.className = 'on-' + v;
        card.classList.add('done'); save(); progress();
      });
      lab.appendChild(input); lab.appendChild(document.createTextNode(v.charAt(0).toUpperCase() + v.slice(1))); choices.appendChild(lab);
    });
    card.appendChild(choices);
    var notes = el('textarea'); notes.placeholder = 'Optional note (what made this hard?)';
    notes.value = (state[item.item_id] && state[item.item_id].notes) || '';
    notes.addEventListener('input', function(){ state[item.item_id] = state[item.item_id] || {}; state[item.item_id].notes = notes.value; save(); });
    card.appendChild(notes);
    container.appendChild(card);
  });
  progress();
  function csvCell(v){ v = (v == null ? '' : String(v)); return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
  document.getElementById('download').addEventListener('click', function(){
    var name = rater.value.trim();
    if (!name) { alert('Please type your first name at the top first.'); rater.focus(); return; }
    var missing = data.items.filter(function(it){ return !(state[it.item_id] && state[it.item_id].verdict); });
    if (missing.length && !confirm(missing.length + ' item(s) are not labeled yet. Download anyway?')) { location.hash = missing[0].item_id; return; }
    var rows = [['item_id', 'rater', 'verdict', 'notes']];
    data.items.forEach(function(it){ var s = state[it.item_id] || {}; rows.push([it.item_id, name, s.verdict || '', s.notes || '']); });
    var blob = new Blob([rows.map(function(r){ return r.map(csvCell).join(','); }).join('\\n') + '\\n'], {type: 'text/csv'});
    var a = document.createElement('a'); a.href = URL.createObjectURL(blob);
    a.download = 'labels_' + data.set + '_' + name.toLowerCase().replace(/[^a-z0-9]+/g, '-') + '.csv';
    document.body.appendChild(a); a.click(); a.remove();
  });
})();
</script></body></html>
"""


def labeling_page(title: str, set_name: str, items: list[dict]) -> str:
    public = [{key: item[key] for key in ("item_id", "fiscal_quarter", "analyst", "firm", "question", "answer_turns")}
              for item in items]
    payload = json.dumps({"set": set_name, "items": public}, ensure_ascii=False).replace("</", "<\\/")
    return _PAGE.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload)
