from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset


# 1. Load a pretrained transformer and its tokenizer
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)


# 2. Create a tiny example dataset
examples = {
    "text": [
        "Only fools would disagree with this obvious truth.",
        "The quarterly report shows a 4 percent increase in sales.",
        "They are trying to destroy everything you care about.",
        "The meeting starts at 10 AM in room 204.",
    ],
    "label": [1, 0, 1, 0],
}

dataset = Dataset.from_dict(examples)


# 3. Tokenize the text so the model can read it
def tokenize_function(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)


tokenized_dataset = dataset.map(tokenize_function, batched=True)
tokenized_dataset = tokenized_dataset.remove_columns(["text"])
tokenized_dataset.set_format("torch")


# 4. Define basic training settings
training_args = TrainingArguments(
    output_dir="demo_output",
    eval_strategy="no",
    save_strategy="no",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    report_to="none",
)


# 5. Create the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    processing_class=tokenizer,
)


# 6. Start fine-tuning
trainer.train()


# 7. Make a prediction on new text
test_text = "This message is designed to make you fear the other side."
inputs = tokenizer(test_text, return_tensors="pt", truncation=True, padding=True, max_length=128)
outputs = model(**inputs)

predicted_class = outputs.logits.argmax(dim=1).item()
print("Predicted label:", predicted_class)
