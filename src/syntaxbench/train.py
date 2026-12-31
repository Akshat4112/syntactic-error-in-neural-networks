import os
from pathlib import Path

import datasets
import evaluate
import gensim
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
from datasets import Dataset
from keras.initializers import Constant
from keras.layers import Dense, Embedding, LSTM, Dropout
from keras.models import Sequential
from .dataset import fit_training_texts
from .artifacts import write_manifest
from .lstm import LSTM_FILES, LSTM_PREPROCESSING
from transformers import TrainingArguments, AutoModelForSequenceClassification, Trainer, AutoTokenizer

try:
    from keras.preprocessing.text import Tokenizer
    from keras.utils import pad_sequences, to_categorical
    from keras.optimizers import RMSprop
except ImportError:
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.optimizers import RMSprop


class training_model:
    def __init__(self, project_root=None):
        self.project_root = Path(project_root or Path.cwd()).resolve()
        tf.random.set_seed(7)
        os.environ.setdefault("WANDB_DISABLED", "true")
        print("Num GPUs Available for tf: ", len(tf.config.list_physical_devices('GPU')))
        print(f'PyTorch version: {torch.__version__}')
        if torch.cuda.is_available():
            print(f'CUDNN version: {torch.backends.cudnn.version()}')
            print(f'Available GPU devices for Torch: {torch.cuda.device_count()}')
            print(f'Device Name: {torch.cuda.get_device_name()}')
        else:
            print('No CUDA GPU available for PyTorch, using CPU')

        self.df_train = pd.read_csv(self.project_root / 'data' / 'train_df.csv', keep_default_na=False)
        self.df_val = pd.read_csv(self.project_root / 'data' / 'validation_df.csv', keep_default_na=False)
        self.df_test = pd.read_csv(self.project_root / 'data' / 'test_df.csv', keep_default_na=False)

    def prepare_training(self):
        tokenizer = Tokenizer(oov_token="<OOV>")
        self.tokenizer = tokenizer
        w2v_model = fit_training_texts(
            self.df_train, tokenizer,
            lambda sentences: gensim.models.Word2Vec(
                sentences=sentences, vector_size=250, window=10, min_count=1, epochs=10),
        )
        encoded_vec = tokenizer.texts_to_sequences(self.df_train['text'])

        self.max_len = 47
        self.vocab_size = len(tokenizer.word_index) + 1
        self.embedding_dim = 250

        pad = pad_sequences(encoded_vec, maxlen=self.max_len, padding='post', truncating='pre')

        self.embed_matrix = np.zeros(shape=(self.vocab_size, self.embedding_dim))
        for word, i in tokenizer.word_index.items():
            if word in w2v_model.wv:
                self.embed_matrix[i] = w2v_model.wv[word]

        self.x_train = pad
        self.y_train = to_categorical(self.df_train['labels'], num_classes=2)
        self.x_val = pad_sequences(tokenizer.texts_to_sequences(self.df_val['text']),
                                   maxlen=self.max_len, padding='post')
        self.y_val = to_categorical(self.df_val['labels'], num_classes=2)

    def train_lstm(self, num_epochs=2):
        (self.project_root / "models").mkdir(exist_ok=True)
        (self.project_root / "figures").mkdir(exist_ok=True)
        model = Sequential()
        model.add(Embedding(input_dim=self.vocab_size, output_dim=self.embedding_dim, input_length=self.max_len,
                            embeddings_initializer=Constant(self.embed_matrix), mask_zero=True))
        model.add(LSTM(128, return_sequences=False))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.50))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.20))
        model.add(Dense(2, activation='softmax'))

        model.compile(optimizer=RMSprop(learning_rate=1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
        History = model.fit(self.x_train, self.y_train, epochs=num_epochs, batch_size=64, validation_data=(self.x_val, self.y_val))

        model.save(str(self.project_root / "models" / "LSTM_model.keras"))
        (self.project_root / "models" / "LSTM_tokenizer.json").write_text(
            self.tokenizer.to_json(), encoding="utf-8")
        write_manifest(self.project_root / "models", "lstm", LSTM_FILES,
                       {"max_length": self.max_len, "vocab_size": self.vocab_size,
                        "embedding_dim": self.embedding_dim, "parameter_count": model.count_params(),
                        "architecture": "embedding-lstm128-dense64-dense64-softmax2",
                        "epochs": num_epochs,
                        "optimizer": "RMSprop", "learning_rate": 1e-3}, LSTM_PREPROCESSING)

        # Plot training & validation accuracy and loss curves
        plt.figure()
        plt.plot(History.history['loss'])
        plt.plot(History.history['val_loss'])
        plt.title('model loss')
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.legend(['train', 'validation'], loc='upper left')
        plt.savefig(str(self.project_root / "figures" / "model_loss_LSTM.png"))

        plt.figure()
        plt.plot(History.history['accuracy'])
        plt.plot(History.history['val_accuracy'])
        plt.title('model accuracy')
        plt.ylabel('accuracy')
        plt.xlabel('epoch')
        plt.legend(['train', 'validation'], loc='upper left')
        plt.savefig(str(self.project_root / "figures" / "model_accuracy_LSTM.png"))
        print("Figures saved successfully")

    def train_bert_hugging_face(self, num_epochs=10):
        ds_train = Dataset.from_pandas(self.df_train)
        ds_test = Dataset.from_pandas(self.df_test)
        ds = datasets.DatasetDict({"train": ds_train, "validation": Dataset.from_pandas(self.df_val), "test": ds_test})
        tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

        def tokenize_function(examples):
            return tokenizer(examples["text"], padding="max_length", truncation=True)

        metric = evaluate.load("accuracy")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            return metric.compute(predictions=predictions, references=labels)

        tokenized_datasets = ds.map(tokenize_function, batched=True)
        train_dataset = tokenized_datasets["train"]
        eval_dataset = tokenized_datasets["validation"]
        test_dataset = tokenized_datasets["test"]
        model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)
        training_args = TrainingArguments(
            output_dir=str(self.project_root / "models" / "test_trainer"),
            evaluation_strategy="epoch",
            report_to=None,
            num_train_epochs=num_epochs,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,
        )

        trainer.train()
        trainer.save_model(str(self.project_root / "models" / "training_model_bert_full_data"))
        trainer.predict(test_dataset)
