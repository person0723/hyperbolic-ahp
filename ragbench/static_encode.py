"""Pool pretrained potion-base-8M token vectors. No training or label use."""

from encode import Path, np, texts, digest, hashlib
import tokenizers, json


def main():
    path = Path("static/model.safetensors")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2"
    )
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        assert json.loads(f.read(n)) == {
            "embeddings": {
                "dtype": "F32",
                "shape": [29528, 256],
                "data_offsets": [0, 30236672],
            }
        }
        E = np.fromfile(f, "<f4").reshape(29528, 256).astype(float)
    tok = tokenizers.Tokenizer.from_file("static/tokenizer.json")
    tok.no_truncation()
    tok.no_padding()
    unk = tok.token_to_id("[UNK]")
    t = np.sqrt(1 + np.sum(E * E, axis=1, keepdims=True))
    M = np.hstack([E, t * E, t * t, t * t * E, t * t * t])
    Path("potion").mkdir(exist_ok=True)
    for p in sorted(Path("raw").glob("*.parquet")):
        docs, qs = texts(p)
        seq = docs + qs
        out = np.empty((len(seq), 3, 256))
        lengths = []
        for i, s in enumerate(seq):
            ids = [j for j in tok.encode(s, add_special_tokens=False).ids if j != unk]
            lengths.append(len(ids))
            if not ids:
                out[i] = 0
                continue
            m = M[ids].mean(axis=0)
            out[i, 0] = m[:256]
            for j, pos in enumerate([256, 513], start=1):
                v = m[pos : pos + 256]
                out[i, j] = v / np.sqrt(m[pos + 256] ** 2 - v @ v)
        assert np.isfinite(out).all()
        print(
            p.stem,
            len(seq),
            lengths.count(0),
            np.percentile(np.arcsinh(np.linalg.norm(out[:, 2], axis=1)), [5, 50, 95]),
            flush=True,
        )
        np.savez(
            "potion/" + p.stem + ".npz", feat=out, digest=digest(seq), lengths=lengths
        )


if __name__ == "__main__":
    main()
