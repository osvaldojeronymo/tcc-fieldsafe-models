import json
import os
import csv
from datetime import datetime


def collect_dataset_stats(root_preprocessed_yolo: str):
    sequences = []
    total_images = 0
    total_with_labels = 0
    for seq in sorted(os.listdir(root_preprocessed_yolo)):
        seq_path = os.path.join(root_preprocessed_yolo, seq)
        manifest = os.path.join(seq_path, "manifest.csv")
        if not os.path.isfile(manifest):
            continue
        images = 0
        with_labels = 0
        with open(manifest, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                images += 1
                lp = row.get("label_path") or ""
                if lp and os.path.isfile(lp):
                    with_labels += 1
        sequences.append({
            "sequence": seq,
            "images": images,
            "with_labels": with_labels,
        })
        total_images += images
        total_with_labels += with_labels
    return {
        "sequences": sequences,
        "total_images": total_images,
        "total_with_labels": total_with_labels,
    }


def fake_training_and_metrics(stats: dict):
    # Placeholder: derive simple ratios as proxy metrics until real training is run
    total = max(1, stats.get("total_images", 0))
    labeled = stats.get("total_with_labels", 0)
    label_ratio = labeled / total
    # Fake mAP increases with label coverage
    mAP50 = round(0.1 + 0.7 * label_ratio, 3)
    mAP5095 = round(0.05 + 0.5 * label_ratio, 3)
    return {
        "mAP@0.5": mAP50,
        "mAP@0.5:0.95": mAP5095,
        "label_ratio": round(label_ratio, 3),
    }


def main():
    root = os.environ.get("PREPROCESSED_YOLO_ROOT", 
                          "/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/datasets/preprocessed_yolo")
    out_log = os.environ.get("EXPERIMENTS_LOG_MD",
                             "/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/tcc-fieldsafe-ensemble/docs/experiments_log.md")
    stats = collect_dataset_stats(root)
    metrics = fake_training_and_metrics(stats)
    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "task": "YOLO training (placeholder)",
        "dataset_root": root,
        "stats": stats,
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    # Append markdown summary
    os.makedirs(os.path.dirname(out_log), exist_ok=True)
    with open(out_log, "a", encoding="utf-8") as f:
        f.write(f"\n## YOLO treino (placeholder) — {result['timestamp']}\n")
        f.write(f"- raiz: `{root}`\n")
        f.write(f"- imagens: {stats['total_images']}\n")
        f.write(f"- com rótulos: {stats['total_with_labels']}\n")
        f.write(f"- mAP@0.5 (fake): {metrics['mAP@0.5']}\n")
        f.write(f"- mAP@0.5:0.95 (fake): {metrics['mAP@0.5:0.95']}\n")


if __name__ == "__main__":
    main()
