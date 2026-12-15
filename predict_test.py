import argparse, csv, json
from pathlib import Path
import torch
from hvac.model import restore
from hvac.predict import predict

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, default=Path("runs/rtx5060_batch96"))
p.add_argument("--batch", type=int, default=16)
p.add_argument("--data", type=Path, default=Path("data/contextual"))
p.add_argument("--out", type=Path)
a = p.parse_args()
if a.batch < 1:
    p.error("Batch harus positif")
sessions = a.run / "sessions.json"
groups = (json.loads(sessions.read_text(encoding="utf-8-sig"))[-1]["split"]
          if sessions.exists() else json.loads(Path("split.json").read_text(encoding="utf-8-sig")))
files = [a.data / (name + ".jsonl") for name in groups["test"]]
for path in files:
    if not path.is_file():
        raise FileNotFoundError(path)
print("Test:", files)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
model, vocab = restore(a.run / "best.pt", device)
out = a.out or a.run / "prediction" / "test_jsonl"
out.mkdir(parents=True, exist_ok=False)
fields = ["document","page","section","sentence_id","entity","category","start","end","confidence"]
n = 0
with (out / "entities.csv").open("w",encoding="utf-8-sig",newline="") as f, (out / "predictions.jsonl").open("w",encoding="utf8") as g:
    writer = csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
    writer.writeheader()
    def process(rows):
        grouped = {r["sentence_id"]: [] for r in rows}
        for item in predict((dict(r, boxes=[]) for r in rows),model,vocab,device,a.batch):
            writer.writerow(item)
            item.pop("boxes")
            grouped[item["sentence_id"]].append(item)
        for r in rows:
            print(json.dumps({"sentence_id":r["sentence_id"],"text":r["text"],"gold_bio":r["labels"],"tokens":r["tokens"],"predictions":grouped[r["sentence_id"]]},ensure_ascii=False),file=g)
    for path in files:
        rows = []
        with path.open(encoding="utf-8-sig") as src:
            for line in src:
                row = json.loads(line)
                if row.get("reviewed") is not True or row.get("annotation_source") != "codex_context":
                    continue
                rows.append(row)
                n += 1
                if len(rows)==a.batch:
                    process(rows)
                    rows.clear()
                if n%1000==0:
                    print(n,flush=True)
        if rows:
            process(rows)
print(n,"fragmen selesai:",out)
