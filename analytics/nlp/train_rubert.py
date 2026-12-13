"""Шаг 3 задачи 3: дообучение RuBERT на multi-label классификацию (is_complaint + категории).

Взвешенный BCE под дисбаланс классов и ранняя остановка по micro-F1 — перенесено из TagsAI/test.py.
Веса в git не коммитим (models/ в .gitignore).

    pip install -r nlp/requirements-nlp.txt        # на CPU: сначала pip install torch --index-url https://download.pytorch.org/whl/cpu

    # обучить (на CPU быстрее взять --base-model cointegrated/rubert-tiny2)
    python -m nlp.train_rubert train data/labeling/train.csv --gold data/labeling/gold.csv --out models/rubert-v1

    # разметить все посты уже обученной моделью и записать в vk.post_labels (model = имя папки)
    python -m nlp.train_rubert predict models/rubert-v1

Обучать можно где угодно (Colab, машина с GPU) — для train нужен только CSV, ClickHouse не нужен.
Потом скопируйте папку модели сюда и выполните predict.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .labels import label_cols, read_labeled, scores

DEFAULT_BASE = "DeepPavlov/rubert-base-cased"
MAX_LEN, BATCH, LR, SEED, THRESHOLD = 256, 16, 2e-5, 42, 0.5


def train(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset, DatasetDict
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments)

    cols = label_cols()
    data = read_labeled(args.train_csv)
    data = data[data["text"].fillna("").str.len() > 0]
    data["labels"] = data[cols].astype(float).values.tolist()
    train_df, val_df = train_test_split(data[["text", "labels"]], test_size=0.15, random_state=SEED)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    ds = DatasetDict({"train": Dataset.from_pandas(train_df, preserve_index=False),
                      "validation": Dataset.from_pandas(val_df, preserve_index=False)})
    ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN), batched=True)
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    positives = np.array(train_df["labels"].tolist()).sum(axis=0)
    pos_weight = torch.tensor([(len(train_df) - p) / p if p > 0 else 1.0 for p in positives], dtype=torch.float32)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels").float()
            outputs = model(**inputs)
            loss = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(outputs.logits.device))(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    def metrics(pred):
        preds = (1 / (1 + np.exp(-pred.predictions)) >= THRESHOLD).astype(int)
        return {"f1_micro": f1_score(pred.label_ids, preds, average="micro", zero_division=0),
                "f1_macro": f1_score(pred.label_ids, preds, average="macro", zero_division=0)}

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(cols), problem_type="multi_label_classification",
        id2label=dict(enumerate(cols)), label2id={c: i for i, c in enumerate(cols)},
    )
    device = "GPU: " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Базовая модель {args.base_model}, обучение {len(train_df)}, валидация {len(val_df)}, устройство {device}")
    trainer = WeightedTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out / "checkpoints"), eval_strategy="epoch", save_strategy="epoch",
            per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH, num_train_epochs=args.epochs,
            learning_rate=LR, weight_decay=0.01, warmup_ratio=0.1, save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="f1_micro", fp16=torch.cuda.is_available(),
            seed=SEED, report_to="none",
        ),
        train_dataset=ds["train"], eval_dataset=ds["validation"], processing_class=tok,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    print("Валидация:", trainer.evaluate())

    if args.gold:
        gold = read_labeled(args.gold)
        probs = predict_proba(trainer.model, tok, gold["text"].fillna("").tolist())
        print("Золотой набор:", scores(gold[cols].values, (probs >= THRESHOLD).astype(int), cols))
    print(f"Модель сохранена в {args.out}. Разметить все посты: python -m nlp.train_rubert predict {args.out}")


def predict_proba(model, tok, texts: list[str], batch: int = 64) -> np.ndarray:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            out.append(torch.sigmoid(model(**enc).logits).cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, len(label_cols())))


def predict(args: argparse.Namespace) -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from vkcity import db

    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(args.model_dir))
    cols = [model.config.id2label[i] for i in range(model.config.num_labels)]
    posts = db.posts("keywords")
    print(f"Размечаем {len(posts)} постов моделью {args.model_dir} …")
    probs = predict_proba(model, tok, posts["text"].fillna("").tolist())
    out = posts[["group_id", "post_id"]].copy()
    ci = cols.index("is_complaint") if "is_complaint" in cols else None
    cat_idx = [i for i, c in enumerate(cols) if c != "is_complaint"]
    out["is_complaint"] = (probs[:, ci] >= THRESHOLD).astype(int) if ci is not None else 0
    out["categories"] = [[cols[i] for i in cat_idx if row[i] >= THRESHOLD] for row in probs]
    out["score"] = probs[:, cat_idx].max(axis=1) if cat_idx else 0.0
    name = args.model_name or Path(args.model_dir).name
    db.write_labels(out, name)
    print(f"Записано {len(out)} меток в vk.post_labels (model = {name})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("train_csv", type=Path)
    t.add_argument("--gold", type=Path)
    t.add_argument("--out", type=Path, default=Path("models/rubert-v1"))
    t.add_argument("--base-model", default=DEFAULT_BASE)
    t.add_argument("--epochs", type=int, default=6)
    p = sub.add_parser("predict")
    p.add_argument("model_dir", type=Path)
    p.add_argument("--model-name", help="имя модели в vk.post_labels (по умолчанию — имя папки)")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else predict(args)


if __name__ == "__main__":
    main()
