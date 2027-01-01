"""Cache pooled, frozen MiniLM features for real RAGBench test questions and passages."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
from pathlib import Path
import pyarrow.parquet as pq
import time, hashlib


def rows(p):
    return pq.read_table(
        p,
        columns=[
            "question",
            "documents",
            "documents_sentences",
            "all_relevant_sentence_keys",
        ],
    ).to_pylist()


def texts(p):
    data = pq.read_table(p, columns=["question", "documents"]).to_pylist()
    docs = list(dict.fromkeys(d for row in data for d in row["documents"]))
    qs = list(dict.fromkeys(row["question"] for row in data))
    return docs, qs


def digest(t):
    return hashlib.sha256("\0".join(t).encode()).hexdigest()


def main():
    import tokenizers, onnxruntime as ort

    ort.disable_telemetry_events()
    tok = tokenizers.Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 5
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        "model/model_quint8_avx2.onnx", opts, providers=["CPUExecutionProvider"]
    )
    Path("cached").mkdir(exist_ok=True)
    start = time.time()
    for p in sorted(Path("raw").glob("*.parquet"), key=lambda p: p.stat().st_size):
        if p.stem not in ("covidqa", "cuad", "delucionqa", "emanual", "expertqa"):
            continue
        path = Path("cached") / (p.stem + ".npz")
        if path.is_file():
            continue
        docs, qs = texts(p)
        seq = docs + qs
        ids = [tok.encode(t).ids for t in seq]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out = np.empty((len(seq), 3, 384), np.float64)
        for i in range(0, len(ids), 24):
            ix = order[i : i + 24]
            x = np.zeros((len(ix), len(ids[ix[-1]])), dtype=np.int64)
            mask = np.zeros_like(x)
            for a, j in enumerate(ix):
                x[a, : len(ids[j])] = ids[j]
                mask[a, : len(ids[j])] = 1
            y = session.run(
                None,
                {
                    "input_ids": x,
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(x),
                },
            )[0].astype(np.float64)
            w = mask[:, :, None]
            y *= w
            out[ix, 0] = y.sum(1) / w.sum(1)
            t = np.sqrt(1 + (y * y).sum(2, keepdims=True))
            for b in (1, 2):
                v = (t**b * y).sum(1)
                s = (w * t ** (b + 1)).sum(1)
                out[ix, b] = v / np.sqrt(s**2 - (v * v).sum(1, keepdims=True))
            if i % 1200 == 0:
                print(p.stem, i, len(seq), round(time.time() - start, 1), flush=True)
        assert np.isfinite(out).all()
        np.savez(path, feat=out, digest=digest(seq), lengths=list(map(len, ids)))
        print(
            p.stem,
            "done",
            len(docs),
            len(qs),
            round(time.time() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
