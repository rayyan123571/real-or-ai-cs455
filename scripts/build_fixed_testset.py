import pandas as pd, pyarrow.parquet as pq, io
from pathlib import Path
from PIL import Image
from huggingface_hub import HfFileSystem
PER_GEN, REAL_N, SEED = 50, 350, 0
d = pd.read_csv("colab_predictions.csv"); d["idx"] = d.filepath.str.extract(r"_(\d{6})\.")[0].astype(int)
o = pd.read_csv("order_4.0.0.csv")
d = d.merge(o, on=["orig_split", "idx"])
assert (d.gen == d.generator).all()
ai = d[d.label == 1].groupby("generator").sample(PER_GEN, random_state=SEED)
real = d[d.label == 0].sample(REAL_N, random_state=SEED)
s = pd.concat([real, ai]).reset_index(drop=True)
print(s.groupby(["set", "generator"]).size().to_string())
fs = HfFileSystem(); root = "datasets/TheKernel01/Tiny-GenImage/data"
out = Path("testset"); out.mkdir(exist_ok=True); rows = []
for shard, g in s.groupby("shard"):
    with fs.open(f"{root}/{shard}", "rb", block_size=4 * 2**20) as fh:
        pf = pq.ParquetFile(fh); starts, acc = [], 0
        for r in range(pf.num_row_groups):
            starts.append(acc); acc += pf.metadata.row_group(r).num_rows
        need = {}
        for _, row in g.iterrows():
            rg = max(i for i, st in enumerate(starts) if st <= row.row)
            need.setdefault(rg, []).append(row)
        for rg, items in need.items():
            t = pf.read_row_group(rg, columns=["image"]).column("image").to_pylist()
            for row in items:
                data = t[row.row - starts[rg]]["bytes"]
                im = Image.open(io.BytesIO(data))
                name = Path(row.filepath).name
                (out / name).write_bytes(data)
                rows.append({"file": name, "label": int(row.label), "generator": row.generator, "set": row["set"],
                             "colab_prob_ai": float(row.prob_ai), "colab_pred": int(row.pred),
                             "size_match": (im.size == (row.width, row.height)) and im.format == row.format})
    print(shard, len(rows), flush=True)
m = pd.DataFrame(rows); m.to_csv(out / "manifest.csv", index=False)
print("saved", len(m), "size/format match:", m.size_match.mean())
