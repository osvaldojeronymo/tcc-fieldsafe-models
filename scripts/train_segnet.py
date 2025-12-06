import json
import os
import csv
from datetime import datetime


def collect_dataset_stats(root_preprocessed_segnet: str):
    sequences = []
    total_images = 0
    total_with_labels = 0
    for seq in sorted(os.listdir(root_preprocessed_segnet)):
        seq_path = os.path.join(root_preprocessed_segnet, seq)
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
    total = max(1, stats.get("total_images", 0))
    labeled = stats.get("total_with_labels", 0)
    label_ratio = labeled / total
    # Fake mIoU increases with label coverage
    miou = round(0.1 + 0.6 * label_ratio, 3)
    pixel_acc = round(0.2 + 0.6 * label_ratio, 3)
    return {
        "mIoU": miou,
        "pixel_acc": pixel_acc,
        "label_ratio": round(label_ratio, 3),
    }


def main():
    root = os.environ.get("PREPROCESSED_SEGNET_ROOT", 
                          "/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/datasets/preprocessed_segnet")
    out_log = os.environ.get("EXPERIMENTS_LOG_MD",
                             "/home/osvaldo/Área de Trabalho/TCC_FieldSAFE/tcc-fieldsafe-ensemble/docs/experiments_log.md")
    stats = collect_dataset_stats(root)
    metrics = fake_training_and_metrics(stats)
    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "task": "SegNet training (placeholder)",
        "dataset_root": root,
        "stats": stats,
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    os.makedirs(os.path.dirname(out_log), exist_ok=True)
    with open(out_log, "a", encoding="utf-8") as f:
        f.write(f"\n## SegNet treino (placeholder) — {result['timestamp']}\n")
        f.write(f"- raiz: `{root}`\n")
        f.write(f"- imagens: {stats['total_images']}\n")
        f.write(f"- com rótulos: {stats['total_with_labels']}\n")
        f.write(f"- mIoU (fake): {metrics['mIoU']}\n")
        f.write(f"- Pixel Acc (fake): {metrics['pixel_acc']}\n")


if __name__ == "__main__":
    main()
