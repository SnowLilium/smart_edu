import time

import evaluate
from datasets import load_from_disk
from transformers import AutoModelForTokenClassification, Trainer, TrainingArguments, \
    DataCollatorForTokenClassification, AutoTokenizer, EvalPrediction, EarlyStoppingCallback

from configuration import config

model = AutoModelForTokenClassification.from_pretrained(config.CHECKPOINT_DIR/ 'ner' / 'best_model')

test_dataset = load_from_disk(config.DATA_DIR/'ner'/'processed'/'test')

tokenizer = AutoTokenizer.from_pretrained(config.CHECKPOINT_DIR/ 'ner' / 'best_model')

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer,padding=True,return_tensors='pt')

seqeval = evaluate.load('seqeval')

def compute_metrics(prediction: EvalPrediction):
    logits = prediction.predictions
    preds = logits.argmax(axis=-1)

    labels = prediction.label_ids

    unpad_labels = []
    unpad_preds = []
    for pred, label in zip(preds, labels):
        # 去掉填充
        unpad_label = label[label != -100]
        unpad_pred = pred[label != -100]
        # 转标签
        unpad_pred = [model.config.id2label[id] for id in unpad_pred]
        unpad_label = [model.config.id2label[id] for id in unpad_label]
        unpad_labels.append(unpad_label)
        unpad_preds.append(unpad_pred)
    return seqeval.compute(predictions=unpad_preds, references=unpad_labels)

trainer = Trainer(
    model=model,
    data_collator=data_collator,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

print(trainer.evaluate())






