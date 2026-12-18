"""Browse saved test predictions locally, without a model or network access."""
import argparse
import json
from html import escape
from pathlib import Path

from .data import TOKEN, entities


def sample(row):
    text = row["text"]
    tokens = list(TOKEN.finditer(text))
    if [t.group() for t in tokens] != row["tokens"] or len(tokens) != len(row["gold_bio"]):
        raise ValueError(f"Token tidak sesuai pada {row['sentence_id']}")
    gold = [(tokens[a].start(), tokens[b-1].end(), c)
            for a, b, c in entities(row["gold_bio"])]
    pred = [(p["start"], p["end"], p["category"]) for p in row["predictions"]]
    confidence = {k: p["confidence"] for k, p in zip(pred, row["predictions"])}
    if not pred and not gold:
        status = "Tanpa entitas"
    elif gold == pred:
        status = "Sesuai"
    elif not pred:
        status = "Terlewat"
    elif not gold:
        status = "Prediksi tambahan"
    else:
        status = "Berbeda"

    def highlight(spans, other, model):
        pos = 0
        result = []
        for a, b, cat in spans:
            if not pos <= a < b <= len(text):
                raise ValueError(f"Offset tidak valid pada {row['sentence_id']}")
            key = a, b, cat
            color = "ok" if key in other else ("extra" if model else "miss")
            score = f" {confidence[key]:.1%}" if model else ""
            result.append(escape(text[pos:a]))
            result.append(f'<mark class="{color}">{escape(text[a:b])}<b>{escape(cat)}{score}</b></mark>')
            pos = b
        return "".join(result) + escape(text[pos:])

    categories = sorted({c for _, _, c in gold + pred})
    # Saved predictions are spans. Reconstruct canonical BIO at the same
    # token positions as the reference, including tokens outside all spans.
    starts = {t.start(): i for i, t in enumerate(tokens)}
    ends = {t.end(): i + 1 for i, t in enumerate(tokens)}
    predicted = ["O"] * len(tokens)
    for a, b, cat in pred:
        if a not in starts or b not in ends or a >= b:
            raise ValueError(f"Entitas tidak sejajar dengan token pada {row['sentence_id']}")
        left, right = starts[a], ends[b]
        predicted[left] = "B-" + cat
        predicted[left + 1:right] = ["I-" + cat] * (right - left - 1)
    fixes = [
        [token, guess, actual]
        for token, guess, actual in zip(row["tokens"], predicted, row["gold_bio"], strict=True)
        if guess != actual
    ]
    return status, categories, highlight(pred, gold, True), highlight(gold, pred, False), fixes


def build(source, out):
    rows = []
    with source.open(encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            status, cats, pred, gold, fixes = sample(row)
            rows.append([str(row["sentence_id"]), row["text"], status, cats, pred, gold, fixes])
    # Prioritize readable sentences with multiple entities without dropping short fragments.
    rows.sort(key=lambda r: (not r[3], not 45 <= len(r[1]) <= 160, -len(r[3])))
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    out.write_text(PAGE.replace("__ROWS__", data), encoding="utf8")
    print(f"{len(rows)} fragmen: {out}")


PAGE = """<!doctype html><html lang="id"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prediksi NER HVAC</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff3f7;color:#162e44;font:15px system-ui}
main{max-width:1080px;margin:auto;padding:32px 4%}h1{font-size:32px;letter-spacing:-1px;margin:6px 0}
small,h3{font:bold 12px system-ui;letter-spacing:1px;color:#516a83;text-transform:uppercase}
nav,header,footer,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
nav{margin:24px 0 12px}input,select,button{padding:11px;border:1px solid #cbd8e5;border-radius:8px;background:white;color:inherit;font:inherit}
input{flex:1;min-width:180px}button{cursor:pointer}button:disabled{opacity:.45}
article{background:white;border-radius:14px;padding:22px;margin:16px 0;border:1px solid #dbe4eb}
header,footer{justify-content:space-between}header{border-bottom:1px solid #e0e8ef;padding-bottom:14px}
p{line-height:2.15;margin:0;white-space:pre-wrap;overflow-wrap:anywhere;font-size:17px}
h3{margin:18px 0 5px}mark,.legend span{border-radius:5px;padding:4px 6px;box-decoration-break:clone;-webkit-box-decoration-break:clone}
b{font: bold 11px system-ui;margin-left:7px;white-space:nowrap}.ok{background:#cff4e6;color:#005e47}
.extra{background:#ffe4d4;color:#93350a}.miss{background:#e4e7ff;color:#37389b}
.legend{font-size:13px;margin:18px 0}footer{justify-content:center}#count{color:#516a83}
main{max-width:1480px;padding:32px 3%}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}
h2{display:flex;align-items:center;justify-content:space-between;font-size:19px;padding:14px 16px;border-radius:10px;margin:0}
h2 span{font-size:14px}article{padding:18px}p{font-size:16px}
table{width:100%;table-layout:fixed;border-collapse:collapse;margin-top:16px;font-size:13px}
td,th{text-align:left;padding:9px;overflow-wrap:anywhere;border-top:1px solid #dbe4eb}
td:first-child{font-weight:600;width:26%}td:nth-child(2){color:#993c10;background:#fff6ef}td:last-child{color:#393a8a;background:#f4f5ff;font-weight:600}
@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:20px 4%}}
</style><main><small>HVAC &nbsp; / &nbsp; NER &nbsp; / &nbsp; Data test</small>
<h1>Prediksi benar dan salah</h1>
Satu fragmen dinilai benar jika seluruh kategori dan batas entitas sesuai acuan. Persentase menunjukkan confidence rata-rata token entitas.
<nav><input id="q" type="search" placeholder="Cari teks atau ID kalimat" aria-label="Cari">
<select id="cat" aria-label="Kategori"><option value="">Semua kategori</option></select>
<select id="status" aria-label="Hasil"><option value="">Semua hasil</option></select></nav>
<div class="legend"><span class="ok">Sesuai acuan</span><span class="extra">Prediksi keliru</span><span class="miss">Label benar</span> B = awal, I = lanjutan, O = di luar entitas</div>
<div class="grid">
<section id="correct"><h2 class="ok">Prediksi benar<span></span></h2><div></div><footer></footer></section>
<section id="wrong"><h2 class="extra">Prediksi salah<span></span></h2><div></div><footer></footer></section>
</div></main>
<script>
const rows=__ROWS__;
const el=id=>document.getElementById(id), size=5;
for(const name of [...new Set(rows.flatMap(r=>r[3]))].sort()) el('cat').add(new Option(name,name));
for(const name of new Set(rows.map(r=>r[2]))) el('status').add(new Option(name,name));
function show(id,items,page=0){
 const section=el(id), body=section.querySelector('div'), foot=section.querySelector('footer');
 const start=page*size;
 body.replaceChildren();foot.replaceChildren();
 section.querySelector('span').textContent=items.length.toLocaleString('id-ID')+' fragmen';
 if(!items.length){body.textContent='Tidak ada fragmen yang sesuai filter.';return}
 for(const [key,text,status,cats,pred,gold,fixes] of items.slice(start,start+size)){
  const card=document.createElement('article');
  card.innerHTML='<header><small></small><strong></strong></header><h3>Prediksi model</h3><p>'+pred+'</p>';
  card.querySelector('small').textContent=key;
  card.querySelector('strong').textContent=status;
  if(fixes.length){
   const ref=document.createElement('div');
   ref.innerHTML='<h3>Label benar dalam kalimat</h3><p>'+gold+'</p>';
   const table=document.createElement('table');
   table.innerHTML='<thead><tr><th>Token</th><th>Prediksi (BIO)</th><th>Label acuan (BIO)</th></tr></thead>';
   const tbody=table.createTBody();
   for(const correction of fixes){
    const line=tbody.insertRow();
    for(const value of correction) line.insertCell().textContent=value;
   }
   const note=document.createElement('div');
   note.style.cssText='font-size:13px;color:#516a83;margin-top:10px';
   note.textContent='Hanya token yang berbeda ditampilkan. Label BIO prediksi disusun dari batas entitas model.';
   card.append(ref,table,note);
  }
  body.append(card);
 }
 function button(label,delta,disabled){
  const b=document.createElement('button');b.textContent=label;b.disabled=disabled;
  b.onclick=()=>{show(id,items,page+delta);section.scrollIntoView()};return b;
 }
 foot.append(button('Sebelumnya',-1,!page),(page+1)+' / '+Math.ceil(items.length/size),
             button('Berikutnya',1,start+size>=items.length));
}
function filter(){
 const q=el('q').value.toLowerCase(),cat=el('cat').value,status=el('status').value;
 const filtered=rows.filter(r=>(!cat||r[3].includes(cat))&&(!status||r[2]===status)&&(!q||(r[0]+' '+r[1]).toLowerCase().includes(q)));
 show('correct',filtered.filter(r=>!r[6].length));
 show('wrong',filtered.filter(r=>r[6].length));
}
for(const id of ['q','status','cat']) el(id).oninput=filter;
filter();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/rtx5060_batch96/prediction/test_jsonl/predictions.jsonl"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    build(args.input, args.out or args.input.with_name("samples.html"))
