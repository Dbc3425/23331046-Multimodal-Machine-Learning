"""Image-text inference with optional group-level consistency checking."""
import argparse
import csv
import json
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from assistant.encoders import IMAGE_MODEL, batches, encoder, read_rgb

TEMPLATES = ("a photo of a {}.", "a close-up photo of the {}.", "a picture of {}.")


def similarities(rows, labels, source):
    model = encoder("image")
    prompts = [t.format(label) for label in labels for t in TEMPLATES]
    centers = model.texts(prompts).reshape(len(labels), len(TEMPLATES), -1).mean(1)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    vectors = []
    with (nullcontext(None) if source.is_dir() else zipfile.ZipFile(source)) as archive:
        if archive:
            entries = {Path(n).name: n for n in archive.namelist() if not n.startswith("__MACOSX/")}
        for names in batches([row["filename"] for row in rows]):
            images = []
            for name in names:
                if archive:
                    with archive.open(entries[name]) as fp:
                        images.append(read_rgb(fp))
                else:
                    images.append(read_rgb(source / name))
            vectors.append(model.images(images))
    return np.concatenate(vectors) @ centers.T


def rank(scores, given):
    pred = scores.argmax(1)
    margin = scores.max(1) - scores[np.arange(len(given)), given]
    return pred, margin, np.argsort(-margin, kind="stable")


def detect(data, output, count=50):
    rows = json.loads((data / "experiment_1_infos.json").read_text(encoding="utf8"))
    labels = sorted({row["annotation_cls"] for row in rows})
    if len({r["filename"] for r in rows}) != len(rows) or not 0 < count <= len(rows):
        raise ValueError("Non-unique filenames or invalid count")
    source = data / "Experiment1_Image"
    scores = similarities(rows, labels, source if source.is_dir() else source.with_suffix(".zip"))
    given = np.array([labels.index(r["annotation_cls"]) for r in rows])
    pred, margin, order = rank(scores, given)
    chosen = order[:count]
    if np.any(margin[chosen] <= 0):
        raise ValueError("Too few disagreements to identify the requested number of errors.")
    summary = dict(model=IMAGE_MODEL, images=len(rows), classes=len(labels), selected=count,
                   individual_disagreements=int((pred != given).sum()),
                   last_selected_margin=float(margin[chosen[-1]]),
                   next_margin=float(margin[order[count]]) if count < len(rows) else None)

    # Post-hoc diagnostic only. Never change the individual ranking or predicted labels.
    codes = np.array([row["filename"].split("_")[0] for row in rows])
    pooled = np.empty_like(pred)
    for code in np.unique(codes):
        mask = codes == code
        pooled[mask] = scores[mask].mean(0).argmax()
    summary.update(group_disagreements=int((pooled != given).sum()),
                   overlap_with_group=int((pooled[chosen] != given[chosen]).sum()),
                   same_correction=int((pred[chosen] == pooled[chosen]).sum()))
    output.mkdir(exist_ok=True, parents=True)

    def save(name, value):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    def records(indices, predictions):
        return [dict(filename=rows[i]["filename"], true_label=labels[predictions[i]]) for i in indices]

    save("noisy_labels.json", records(chosen, pred))
    save("summary.json", summary)
    print(json.dumps(summary, indent=2))
    with (output / "audit.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rank", "filename", "annotation_cls", "individual", "given_score",
                         "best_score", "margin", "group_diagnostic", "selected"])
        for position, i in enumerate(order, 1):
            writer.writerow([position, rows[i]["filename"], labels[given[i]], labels[pred[i]],
                             f"{scores[i, given[i]]:.6f}", f"{scores[i, pred[i]]:.6f}",
                             f"{margin[i]:.6f}", labels[pooled[i]], int(i in chosen)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    detect(args.data, args.out or Path("experiment1/results"), args.count)
