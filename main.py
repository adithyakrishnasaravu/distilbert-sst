"""Fine-tunes DistilBERT on the SST sentiment dataset and evaluates accuracy vs. epoch and training size."""

import os
import argparse
from typing import List, Union

import numpy as np
import pandas as pd
import polars as pl

import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import matplotlib.pyplot as plt


def load_model_and_tokenizer(model_name: str = "distilbert-base-uncased",
                             num_labels: int = 2):
    """Load a Hugging Face model and tokenizer for sequence classification.

    Args:
        model_name: Model identifier loadable from the Transformers hub.
        num_labels: Number of classification output labels.

    Returns:
        Tuple of (tokenizer, model).
    """
    print(f"Loading model and tokenizer from: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    print("Model and tokenizer loaded.")
    return tokenizer, model


def tokenize_function(tokenizer, examples: dict):
    """Tokenize the 'sentence' column of a dataset batch.

    Pads all sentences to max_length and truncates those that exceed it.

    Args:
        tokenizer: AutoTokenizer instance.
        examples: Batch dict containing a 'sentence' key.

    Returns:
        Tokenized output dict compatible with the Trainer.
    """
    return tokenizer(examples['sentence'], padding="max_length", truncation=True)


def convert_df_to_dataset(df_train: pd.DataFrame,
                          df_valid: pd.DataFrame) -> DatasetDict:
    """Convert training and validation DataFrames into a Hugging Face DatasetDict.

    Args:
        df_train: Training split as a pandas DataFrame.
        df_valid: Validation split as a pandas DataFrame.

    Returns:
        DatasetDict with 'train' and 'validation' splits.
    """
    train_ds = Dataset.from_pandas(df_train)
    valid_ds = Dataset.from_pandas(df_valid)

    dataset_dict = DatasetDict({
        "train": train_ds,
        "validation": valid_ds,
    })

    return dataset_dict


def compute_metrics(eval_pred):
    """Compute accuracy for the Trainer evaluation loop.

    Args:
        eval_pred: EvalPrediction object containing logits and labels.

    Returns:
        Dict with key 'accuracy' and float value.
    """
    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)
    accuracy = get_accuracy(list_gt=labels, list_pred=predictions)

    return {"accuracy": accuracy}


def train_model(model,
                train_dataset, valid_dataset,
                num_epochs: int,
                output_dir: str = './models',
                logging_dir: str = './logs',
                bestmodel_dir: str = 'mybestmodel') -> None:
    """Train the model using the Hugging Face Trainer API.

    Saves the best checkpoint (by validation metric) to output_dir/bestmodel_dir.

    Args:
        model: Initialized AutoModelForSequenceClassification instance.
        train_dataset: Tokenized training dataset.
        valid_dataset: Tokenized validation dataset.
        num_epochs: Number of training epochs.
        output_dir: Root directory for saving checkpoints.
        logging_dir: Directory for TensorBoard logs.
        bestmodel_dir: Subdirectory name for the best model checkpoint.
    """
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        logging_dir=logging_dir,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        compute_metrics=compute_metrics,
    )

    print("Starting training")
    trainer.train()

    print(f"\nBest performing model being saved to {os.path.join(output_dir, bestmodel_dir)}")
    trainer.save_model(os.path.join(output_dir, bestmodel_dir))

    print("\nTraining finished. Evaluating model on validation set")
    eval_results = trainer.evaluate()
    print(f"\nFinal Evaluation Results:\n{eval_results}")


def load_model(model_dir: str, model_name: str = "distilbert-base-uncased"):
    """Load a fine-tuned model and its tokenizer from a saved checkpoint directory.

    Args:
        model_dir: Path to the saved model directory.
        model_name: Base model identifier used to load the tokenizer.

    Returns:
        Tuple of (tokenizer, model).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    return tokenizer, model


def predict_sentiment(tokenizer, model, text: str) -> int:
    """Predict the sentiment label for a single text string.

    Args:
        tokenizer: Loaded AutoTokenizer.
        model: Loaded AutoModelForSequenceClassification.
        text: Input text to classify.

    Returns:
        1 for positive sentiment, 0 for negative.
    """
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(model.device)

    with torch.no_grad():
        logits = model(**inputs).logits

    predicted_class_id = logits.argmax().item()

    return 1 if model.config.id2label[predicted_class_id] == 'LABEL_1' else 0


def decide_train_size(pd_train, train_size: int) -> pd.DataFrame:
    """Return a stratified subsample of the training DataFrame with exactly train_size rows.

    Args:
        pd_train: Full training DataFrame with a 'label' column.
        train_size: Desired number of rows.

    Returns:
        Subsampled DataFrame.
    """
    if train_size >= len(pd_train):
        return pd_train.sample(n=len(pd_train), random_state=42).reset_index(drop=True)

    stratified_split = StratifiedShuffleSplit(n_splits=1, train_size=train_size, random_state=42)
    idx, _ = next(stratified_split.split(pd_train, pd_train['label']))
    pd_train = pd_train.iloc[idx].reset_index(drop=True)
    return pd_train


def get_accuracy(list_gt: np.array, list_pred: np.array):
    """Compute element-wise accuracy between ground truth and predicted label arrays.

    Args:
        list_gt: Array of ground-truth labels.
        list_pred: Array of predicted labels.

    Returns:
        Accuracy as a float in [0, 1].
    """
    return np.mean(np.array(list_gt) == np.array(list_pred))


def plot_result(epoch_list, val_acc_per_epoch, test_acc_per_epoch,
                train_sizes, val_acc_per_size, test_acc_per_size) -> None:
    """Save two accuracy plots: one vs. epochs and one vs. training data size.

    Args:
        epoch_list: List of epoch numbers.
        val_acc_per_epoch: Validation accuracy per epoch.
        test_acc_per_epoch: Test accuracy per epoch.
        train_sizes: List of training set sizes.
        val_acc_per_size: Validation accuracy per training size.
        test_acc_per_size: Test accuracy per training size.
    """
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epoch_list, val_acc_per_epoch, label='Validation Accuracy')
    plt.plot(epoch_list, test_acc_per_epoch, label='Test Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Epochs')
    plt.legend()
    plt.savefig('per_epoch.png')
    plt.close()

    plt.subplot(1, 2, 2)
    plt.plot(train_sizes, val_acc_per_size, label='Validation Accuracy')
    plt.plot(train_sizes, test_acc_per_size, label='Test Accuracy')
    plt.xlabel('Training Data Size')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Training Data Size')
    plt.legend()
    plt.savefig('per_size.png')
    plt.close()

    plt.show()


def test(model_name: str, model_dir: str, pl_data: pl.DataFrame):
    """Load a model and evaluate it on a Polars DataFrame.

    Args:
        model_name: Base model identifier for the tokenizer.
        model_dir: Path to the saved model checkpoint.
        pl_data: Polars DataFrame with 'sentence' and 'label' columns.

    Returns:
        Accuracy as a float in [0, 1].
    """
    tokenizer, model = load_model(model_dir=model_dir, model_name=model_name)

    pl_data = pl_data.with_columns(
        prediction=pl.col('sentence').map_elements(lambda x: predict_sentiment(tokenizer, model, x))
    )

    return get_accuracy(pl_data['label'].to_list(), pl_data['prediction'].to_list())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Sentiment analysis with DistilBERT on SST')

    parser.add_argument('--model_name', default='distilbert-base-uncased',
                        help='Model to fine-tune for sentiment analysis')
    parser.add_argument('--file_folder', default='./',
                        help='Folder containing train, validation, and test dataset files')
    parser.add_argument('--epoch', type=int, default=2,
                        help='Number of training epochs')
    parser.add_argument('--train_size', type=int, default=800,
                        help='Number of training samples to use')

    parser.add_argument('--model_dir', default='./models',
                        help='Directory to save model checkpoints')
    parser.add_argument('--best_model_name',
                        help='Subdirectory name for the best model checkpoint')
    parser.add_argument('--plot_name', default='./test.png',
                        help='Output filename for the result plot')

    parser.add_argument('--train', action='store_true',
                        help='Run training mode')
    parser.add_argument('--test', action='store_true',
                        help='Run evaluation mode')

    args = parser.parse_args()

    if args.train:
        pl_train = pl.read_json(os.path.join(args.file_folder, 'sst_train.json')).to_pandas()
        pl_train = decide_train_size(pl_train, args.train_size)
        pl_valid = pl.read_json(os.path.join(args.file_folder, 'sst_valid.json')).to_pandas()

        dataset = convert_df_to_dataset(pl_train, pl_valid)

        tokenizer, model = load_model_and_tokenizer(model_name=args.model_name)

        tokenized_datasets = dataset.map(
            lambda x: tokenize_function(tokenizer, x),
            batched=True)

        train_dataset = tokenized_datasets['train']
        valid_dataset = tokenized_datasets['validation']
        print(f"Using {len(train_dataset)} samples for training and {len(valid_dataset)} for validation.")

        train_model(model=model,
                    train_dataset=train_dataset, valid_dataset=valid_dataset,
                    num_epochs=args.epoch,
                    output_dir=args.model_dir, bestmodel_dir=(args.best_model_name or 'mybestmodel'))

        pos_sentence = "This movie was fantastic, I really loved it."
        neg_sentence = "It was a complete waste of time and money."

        print(f"Sentence: '{pos_sentence}' -> Sentiment: {predict_sentiment(tokenizer, model, pos_sentence)}")
        print(f"Sentence: '{neg_sentence}' -> Sentiment: {predict_sentiment(tokenizer, model, neg_sentence)}")

    elif args.test:
        pl_valid = pl.read_json(os.path.join(args.file_folder, 'sst_valid.json'))
        pl_test = pl.read_json(os.path.join(args.file_folder, 'sst_test.json'))

        if args.best_model_name:
            model_dir = os.path.join(args.model_dir, args.best_model_name)
            test_accuracy = test(model_name=args.model_name, model_dir=model_dir,
                                 pl_data=pl_test)
        else:
            list_model_names = []
            list_valid_score = []
            list_test_score = []
            for md in os.listdir(args.model_dir):
                model_dir = os.path.join(args.model_dir, md)

                valid_accuracy = test(model_name=args.model_name, model_dir=model_dir,
                                      pl_data=pl_valid)
                test_accuracy = test(model_name=args.model_name, model_dir=model_dir,
                                     pl_data=pl_test)

                list_model_names.append(md)
                list_valid_score.append(valid_accuracy)
                list_test_score.append(test_accuracy)

            epoch_list = []
            val_acc_per_epoch = []
            test_acc_per_epoch = []
            train_sizes = []
            val_acc_per_size = []
            test_acc_per_size = []
            for md, valid_acc, test_acc in zip(list_model_names, list_valid_score, list_test_score):
                if md.startswith('per_epoch_'):
                    epoch_num = int(md.split('_')[-1])
                    epoch_list.append(epoch_num)
                    val_acc_per_epoch.append(valid_acc)
                    test_acc_per_epoch.append(test_acc)
                elif md.startswith('per_size_'):
                    train_size = int(md.split('_')[-1])
                    train_sizes.append(train_size)
                    val_acc_per_size.append(valid_acc)
                    test_acc_per_size.append(test_acc)

            if len(epoch_list) > 0:
                plot_result(epoch_list, val_acc_per_epoch, test_acc_per_epoch,
                            [], [], [])
            if len(train_sizes) > 0:
                plot_result([], [], [],
                            train_sizes, val_acc_per_size, test_acc_per_size)

    elif args.experiment:
        fixed_train_size = 800
        epoch_list = list(range(1, 11))
        val_acc_per_epoch = []
        test_acc_per_epoch = []

        for epoch in epoch_list:
            pl_train = pl.read_json(os.path.join(args.file_folder, 'sst_train.json')).to_pandas()
            pl_train = decide_train_size(pl_train, fixed_train_size)
            pl_valid = pl.read_json(os.path.join(args.file_folder, 'sst_valid.json')).to_pandas()

            dataset = convert_df_to_dataset(pl_train, pl_valid)

            tokenizer, model = load_model_and_tokenizer(model_name=args.model_name)

            tokenized_datasets = dataset.map(
                lambda x: tokenize_function(tokenizer, x),
                batched=True)

            train_dataset = tokenized_datasets['train']
            valid_dataset = tokenized_datasets['validation']
            print(f"Using {len(train_dataset)} samples for training and {len(valid_dataset)} for validation.")

            train_model(model=model,
                        train_dataset=train_dataset, valid_dataset=valid_dataset,
                        num_epochs=epoch, output_dir=args.model_dir, bestmodel_dir=f'per_epoch_{epoch}')

            pl_test = pl.read_json(os.path.join(args.file_folder, 'sst_test.json'))
            model_dir = os.path.join(args.model_dir, f'per_epoch_{epoch}')

            val_accuracy = test(model_name=args.model_name, model_dir=model_dir, pl_data=pl_valid)
            test_accuracy = test(model_name=args.model_name, model_dir=model_dir, pl_data=pl_test)

            val_acc_per_epoch.append(val_accuracy)
            test_acc_per_epoch.append(test_accuracy)
            print(f"Epoch {epoch}: Val {val_accuracy:.3f}, Test {test_accuracy:.3f}")

        plot_result(epoch_list, val_acc_per_epoch, test_acc_per_epoch, [], [], [])

        fixed_epoch = 3
        train_sizes = [50, 100, 400, 800]
        val_acc_per_size = []
        test_acc_per_size = []

        for train_size in train_sizes:
            pl_train = pl.read_json(os.path.join(args.file_folder, 'sst_train.json')).to_pandas()
            pl_train = decide_train_size(pl_train, train_size)
            pl_valid = pl.read_json(os.path.join(args.file_folder, 'sst_valid.json')).to_pandas()

            dataset = convert_df_to_dataset(pl_train, pl_valid)

            tokenizer, model = load_model_and_tokenizer(model_name=args.model_name)

            tokenized_datasets = dataset.map(
                lambda x: tokenize_function(tokenizer, x),
                batched=True)

            train_dataset = tokenized_datasets['train']
            valid_dataset = tokenized_datasets['validation']
            print(f"Using {len(train_dataset)} samples for training and {len(valid_dataset)} for validation.")

            train_model(model=model,
                        train_dataset=train_dataset, valid_dataset=valid_dataset,
                        num_epochs=fixed_epoch, output_dir=args.model_dir, bestmodel_dir=f'per_size_{train_size}')

            pl_test = pl.read_json(os.path.join(args.file_folder, 'sst_test.json'))
            model_dir = os.path.join(args.model_dir, f'per_size_{train_size}')

            val_accuracy = test(model_name=args.model_name, model_dir=model_dir, pl_data=pl_valid)
            test_accuracy = test(model_name=args.model_name, model_dir=model_dir, pl_data=pl_test)

            val_acc_per_size.append(val_accuracy)
            test_acc_per_size.append(test_accuracy)
            print(f"Train Size {train_size}: Val {val_accuracy:.3f}, Test {test_accuracy:.3f}")

        plot_result([], [], [], train_sizes, val_acc_per_size, test_acc_per_size)

    else:
        print("Need to select either train or test option.")
