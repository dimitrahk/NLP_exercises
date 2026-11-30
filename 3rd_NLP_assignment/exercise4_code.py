from pathlib import Path
from importlib.metadata import version
import hashlib
import io
import os
import re
import tarfile
import time
import unicodedata
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader

#ρυθμίσεις: seed, φάκελοι, ονόματα και χρώματα κλάσεων
SEED = 2026
DATA_DIR = Path('data')
DATA_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR = Path('checkpoints')
CHECKPOINT_DIR.mkdir(exist_ok=True)
CLASS_NAMES = ['Negative', 'Positive']
NEG, POS, INK = '#d26936', '#286fb5', '#233247'
CLASS_COLORS = [NEG, POS]

# εμφάνιση των διαγραμμάτων
plt.rcParams.update({
    'figure.figsize': (9, 4.3), 'figure.dpi': 115,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold', 'axes.titlesize': 12,
    'font.size': 10.5, 'axes.axisbelow': True,
    'grid.color': '#e4e7ec', 'grid.alpha': 0.8,
})

# ίδιο seed παντού για να βγαίνουν ίδια αποτελέσματα κάθε φορά
np.random.seed(SEED)
torch.manual_seed(SEED)

# GPU αν υπάρχει, αλλιώς CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

# εκδόσεις των libraries
print('Package versions:')
for package in ['scikit-learn', 'numpy', 'scipy', 'pandas', 'matplotlib', 'torch']:
    print(f'{package}: {version(package)}')



# download το αρχείο μία φορά και ελέγχουμε ότι είναι το σωστό (SHA-256)
DATA_URL = 'https://www.cs.cornell.edu/people/pabo/movie-review-data/review_polarity.tar.gz'
ARCHIVE = DATA_DIR / 'review_polarity.tar.gz'
EXPECTED_SHA256 = 'fc0dccc2671af5db3c5d8f81f77a1ebfec953ecdd422334062df61ede36b2179'
if not ARCHIVE.exists():
    try:
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            payload = response.read()
    except OSError as exc:
        raise RuntimeError('Put the supplied review_polarity.tar.gz in data/ and rerun.') from exc
    if hashlib.sha256(payload).hexdigest() != EXPECTED_SHA256:
        raise ValueError('Unexpected download checksum.')
    ARCHIVE.write_bytes(payload)
payload = ARCHIVE.read_bytes()
assert hashlib.sha256(payload).hexdigest() == EXPECTED_SHA256
print('Verified original Cornell archive:', len(payload), 'bytes')



# read όλες τις κριτικές (ετικέτα 1 = θετική, 0 = αρνητική)
rows = []
with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
    for member in sorted(archive.getmembers(), key=lambda item: item.name):
        parts = Path(member.name).parts
        if (member.isfile() and len(parts) == 3 and parts[0] == 'txt_sentoken'
                and parts[1] in {'neg', 'pos'} and parts[2].endswith('.txt')):
            rows.append({'text': archive.extractfile(member).read().decode('utf-8'),
                         'label': int(parts[1] == 'pos'), 'file': member.name})
reviews = pd.DataFrame(rows)

# check: 2000 κριτικές, 1000 ανά κλάση, όχι κενά κείμενα, όχι διπλότυπα
assert reviews.shape[0] == 2000
assert reviews.label.value_counts().sort_index().tolist() == [1000, 1000]
assert reviews.text.str.strip().ne('').all()
dedup_text = reviews.text.str.replace(r'\s+', ' ', regex=True).str.strip()
assert not dedup_text.duplicated().any(), 'Resolve duplicated texts before splitting.'

# κρατάμε το 30% ως test, το χρησιμοποιούμε μόνο στο τέλος
trainval, sealed_test = train_test_split(
    reviews, test_size=0.30, stratify=reviews.label, random_state=SEED)
trainval = trainval.reset_index(drop=True)
X_trainval = trainval.text.to_numpy()
y_trainval = trainval.label.to_numpy()
print(f'{len(reviews)} reviews: {len(trainval)} training + validation; {len(sealed_test)} sealed test.')
print('Class mapping:', dict(enumerate(CLASS_NAMES)))



# πεζά γράμματα και οι αρνήσεις (isn't, can't...) γίνονται "not"
def normalize_text(text):
    text = unicodedata.normalize('NFKC', str(text)).replace('’', "'").lower()
    text = re.sub(r"\bcan't\b", 'can not', text)
    text = re.sub(r"\bwon't\b", 'will not', text)
    text = re.sub(r"\bshan't\b", 'shall not', text)
    text = re.sub(r"\bcannot\b", 'can not', text)
    text = re.sub(r"\bca\s+n't\b", 'can not', text)
    text = re.sub(r"\bwo\s+n't\b", 'will not', text)
    text = re.sub(r"n['’]t\b", ' not', text)
    return re.sub(r'\s+', ' ', text).strip()

# test ότι η συνάρτηση δουλεύει
assert normalize_text("I can't recommend this film.") == 'i can not recommend this film.'
assert normalize_text("This isn't good.") == 'this is not good.'
assert normalize_text('I can’t recommend this film.') == 'i can not recommend this film.'
assert normalize_text("it did n't work") == 'it did not work'



# το υπόλοιπο 70% χωρίζεται σε train (75%) και dev (25%)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, random_state=SEED,
    stratify=y_trainval,
)
assert len(X_train) == 1050 and len(X_val) == 350 and len(sealed_test) == 600
assert not set(trainval.file) & set(sealed_test.file)
print('Training class counts:', np.bincount(y_train), '| Validation class counts:', np.bincount(y_val))

# κείμενα και ετικέτες του test
X_test = sealed_test.text.to_numpy()
y_test = sealed_test.label.to_numpy()



from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDF: λέξεις (και ζευγάρια λέξεων), το πολύ 5000 χαρακτηριστικά
def make_tfidf(ngram_range=(1, 2)):
    return TfidfVectorizer(preprocessor=normalize_text, ngram_range=ngram_range,
                           min_df=2, max_features=5000, sublinear_tf=True,
                           stop_words=None, norm='l2')

# check ότι το "not good" γίνεται ένα χαρακτηριστικό
negation_vectorizer = TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2))
negation_vectorizer.fit(["This isn't good.", 'This is good.'])
assert 'not good' in negation_vectorizer.vocabulary_



from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from sklearn.metrics import accuracy_score

# P, R, F1 και PR-AUC για κάθε κλάση, και ο μέσος όρος τους (macro)
def compute_metrics(model, X, y):
    assert list(model.classes_) == [0, 1]
    prediction = model.predict(X)
    proba = model.predict_proba(X)
    row = {}
    for label, class_name in enumerate(CLASS_NAMES):
        row[f'{class_name} P'] = precision_score(y, prediction, pos_label=label, zero_division=0)
        row[f'{class_name} R'] = recall_score(y, prediction, pos_label=label, zero_division=0)
        row[f'{class_name} F1'] = f1_score(y, prediction, pos_label=label, zero_division=0)
        row[f'{class_name} PR-AUC'] = average_precision_score(y, proba[:, label], pos_label=label)
    for metric in ['P', 'R', 'F1', 'PR-AUC']:
        row[f'Macro {metric}'] = np.mean([row[f'{c} {metric}'] for c in CLASS_NAMES])
    return row



# logistic regression 
# δοκιμάζουμε κάθε C με unigrams και με unigrams+bigrams και βαθμολογούμε στο dev
C_values = [0.01, 0.1, 1, 10, 100]
ngram_options = [(1, 1), (1, 2)]
tuning_rows = []
for ngram_range in ngram_options:
    vec = make_tfidf(ngram_range)
    X_tr = vec.fit_transform(X_train)
    X_dv = vec.transform(X_val)
    for C in C_values:
        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(X_tr, y_train)
        tuning_rows.append({
            'ngram_range': ngram_range,
            'C': C,
            'Train macro F1': f1_score(y_train, clf.predict(X_tr), average='macro'),
            'Dev macro F1': f1_score(y_val, clf.predict(X_dv), average='macro'),
        })
tuning = pd.DataFrame(tuning_rows)

# κρατάμε τη ρύθμιση με το καλύτερο macro F1 στο dev
best = tuning.loc[tuning['Dev macro F1'].idxmax()]
best_ngram, best_C = best['ngram_range'], best['C']
print('Logistic regression, best on dev:', best_ngram, 'C =', best_C,
      '| dev macro F1 =', round(best['Dev macro F1'], 3))



from sklearn.decomposition import TruncatedSVD

# TF-IDF για το τελικό μοντέλο (fit μόνο στο train)
final_vectorizer = make_tfidf(best_ngram)
X_train_final = final_vectorizer.fit_transform(X_train)
X_dev_final = final_vectorizer.transform(X_val)
X_test_final = final_vectorizer.transform(X_test)

# SVD: μικραίνουμε τα 5000 χαρακτηριστικά σε 500, ώστε το MLP να έχει λιγότερα βάρη
# fit μόνο στο train
SVD_DIM = 500
svd = TruncatedSVD(n_components=SVD_DIM, random_state=SEED)
X_train_svd = svd.fit_transform(X_train_final)
X_dev_svd = svd.transform(X_dev_final)
X_test_svd = svd.transform(X_test_final)
print(X_train_svd.shape, X_dev_svd.shape, X_test_svd.shape)
print('Variance kept by SVD:', round(svd.explained_variance_ratio_.sum(), 3))




X_train_tensor = torch.tensor(X_train_svd, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

X_val_tensor = torch.tensor(X_dev_svd, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

X_test_tensor = torch.tensor(X_test_svd, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# τα δεδομένα μπαίνουν σε ζευγάρια (κείμενο, ετικέτα) και χωρίζονται σε mini-batches των 64
BATCH_SIZE = 64
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)



# το MLP: όσα κρυφά επίπεδα δώσουμε στη λίστα hidden_dims,
# καθένα με ReLU και dropout, και στο τέλος 2 έξοδοι (μία ανά κλάση)
class MLP(nn.Module):

    def __init__(self, input_dim: int, hidden_dims: list, output_dim: int, dropout: float):
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            self.hidden_layers.append(nn.Linear(previous_dim, hidden_dim))
            previous_dim = hidden_dim
        self.output_layer = nn.Linear(previous_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    # η είσοδος περνάει από κάθε επίπεδο: dense -> ReLU -> dropout
    # η έξοδος είναι logits (χωρίς softmax, το κάνει η συνάρτηση κόστους)
    def forward(self, input):
        x = input
        for layer in self.hidden_layers:
            x = self.dropout(F.relu(layer(x)))
        return self.output_layer(x)



# εκπαίδευση: σε κάθε εποχή μαθαίνει από το train, μετράει loss/accuracy/F1 στο dev,
# και σώζει τα βάρη όταν η loss στο dev είναι η μικρότερη μέχρι τώρα
def train_with_history(
    model: nn.Module,
    epochs: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    checkpoint_prefix: str = 'mlp',
    verbose: bool = True,
) -> tuple[dict[str, list[float]], str]:
    best_val_loss = float("inf")
    best_model_path = None

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "train_f1_score": [],
        "val_f1_score": [],
    }

    model.to(device)
    start_training_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        train_outputs = []
        train_labels = []

        # για κάθε mini-batch: πρόβλεψη, υπολογισμός λάθους, διόρθωση βαρών
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_outputs.append(outputs.detach())
            train_labels.append(labels)

        # μετρικές στο train για αυτή την εποχή
        train_outputs = torch.cat(train_outputs)
        train_classes = torch.cat(train_labels)
        train_predicted_classes = torch.argmax(train_outputs, dim=1)

        train_loss = running_loss / len(train_loader)
        train_accuracy = accuracy_score(train_classes.cpu(), train_predicted_classes.cpu())
        train_f1 = f1_score(train_classes.cpu(), train_predicted_classes.cpu(), average="macro")
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["train_f1_score"].append(train_f1)

        # αξιολόγηση στο dev (χωρίς dropout και χωρίς αλλαγή βαρών)
        model.eval()
        val_running_loss = 0.0
        all_outputs = []
        all_labels = []

        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item()

                all_outputs.append(outputs)
                all_labels.append(labels)

        # μετρικές στο dev για αυτή την epoche
        all_outputs = torch.cat(all_outputs)
        true_classes = torch.cat(all_labels)
        predicted_classes = torch.argmax(all_outputs, dim=1)

        val_loss = val_running_loss / len(val_loader)
        val_accuracy = accuracy_score(true_classes.cpu(), predicted_classes.cpu())
        val_f1 = f1_score(true_classes.cpu(), predicted_classes.cpu(), average="macro")
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["val_f1_score"].append(val_f1)

        # τυπώνουμε την πρόοδο
        if verbose or (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Accuracy: {val_accuracy:.4f} | Val F1: {val_f1:.4f}"
            )

        # αν η loss στο dev είναι η καλύτερη ως τώρα, σώζουμε το μοντέλο
        # και σβήνουμε το προηγούμενο αρχείο
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            new_model_path = str(CHECKPOINT_DIR / f"{checkpoint_prefix}_best_epoch_{epoch+1}.pth")
            if best_model_path is not None and os.path.exists(best_model_path):
                os.remove(best_model_path)
            torch.save(model.state_dict(), new_model_path)
            best_model_path = new_model_path

    elapsed = time.time() - start_training_time
    print(f"Training complete in {elapsed:.1f} seconds! Best checkpoint: {best_model_path} (val loss {best_val_loss:.4f})")

    return history, best_model_path



# tuning του MLP: δοκιμάζουμε 1 ή 2 κρυφά επίπεδα και dropout 0.2 ή 0.5
MAX_EPOCHS = 60
LEARNING_RATE = 0.001
hidden_options = [[256], [512, 256]]
dropout_options = [0.2, 0.5]

mlp_tuning_rows = []
histories = {}
for hidden_dims in hidden_options:
    for dropout in dropout_options:
        config_name = f'hidden={hidden_dims}, dropout={dropout}'
        print(f'\n=== {config_name} ===')

        # νέο μοντέλο με το ίδιο seed, ώστε όλες οι ρυθμίσεις να ξεκινούν δίκαια
        torch.manual_seed(SEED)
        model = MLP(input_dim=SVD_DIM, hidden_dims=hidden_dims,
                    output_dim=len(CLASS_NAMES), dropout=dropout)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                                  generator=torch.Generator().manual_seed(SEED))
        optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
        criterion = nn.CrossEntropyLoss()

        # εκπαίδευση και αποθήκευση της καλύτερης εποχής
        prefix = f"mlp_h{'-'.join(str(d) for d in hidden_dims)}_d{dropout}"
        history, best_model_path = train_with_history(
            model, MAX_EPOCHS, train_loader, val_loader, optimizer, criterion,
            checkpoint_prefix=prefix, verbose=False)

        # καταγράφουμε την καλύτερη εποχή και τα αποτελέσματά της στο dev
        best_epoch = int(np.argmin(history['val_loss'])) + 1
        histories[config_name] = history
        mlp_tuning_rows.append({
            'config': config_name,
            'hidden_dims': hidden_dims,
            'dropout': dropout,
            'Best epoch': best_epoch,
            'Dev loss': history['val_loss'][best_epoch - 1],
            'Dev macro F1': history['val_f1_score'][best_epoch - 1],
            'checkpoint': best_model_path,
        })

mlp_tuning = pd.DataFrame(mlp_tuning_rows)
display(mlp_tuning.drop(columns=['hidden_dims', 'checkpoint']).round(3))

# κρατάμε τη ρύθμιση με το καλύτερο macro F1 στο dev
best_mlp = mlp_tuning.loc[mlp_tuning['Dev macro F1'].idxmax()]
print('MLP, best on dev:', best_mlp['config'], '| epoch', best_mlp['Best epoch'],
      '| dev macro F1 =', round(best_mlp['Dev macro F1'], 3))



# καμπύλες loss σε train και dev ανά εποχή, ένα διάγραμμα για κάθε ρύθμιση
# (η διακεκομμένη γραμμή δείχνει την καλύτερη εποχή)
fig, axes = plt.subplots(1, len(histories), figsize=(4.2 * len(histories), 3.8), sharey=True)
for ax, (config_name, history) in zip(axes, histories.items()):
    epochs_axis = range(1, len(history['train_loss']) + 1)
    best_epoch = int(np.argmin(history['val_loss'])) + 1
    ax.plot(epochs_axis, history['train_loss'], label='Training loss')
    ax.plot(epochs_axis, history['val_loss'], label='Development loss')
    ax.axvline(best_epoch, color=INK, ls='--', label=f'Best epoch: {best_epoch}')
    ax.set(title=config_name, xlabel='Epoch')
    ax.legend(fontsize=8)
axes[0].set_ylabel('Cross-entropy loss')
plt.tight_layout(); plt.show()



# φορτώνουμε το καλύτερο MLP από το αρχείο που σώθηκε
best_model = MLP(input_dim=SVD_DIM, hidden_dims=best_mlp['hidden_dims'],
                 output_dim=len(CLASS_NAMES), dropout=best_mlp['dropout'])
best_model.load_state_dict(torch.load(best_mlp['checkpoint'], map_location=device, weights_only=True))
best_model.to(device)
best_model.eval()

# πόσες παράμετροι (βάρη και biases) έχει
total_params = sum(p.numel() for p in best_model.parameters())
print(f"Total number of parameters: {total_params}")



# "περιτύλιγμα" για το MLP, ώστε να έχει predict και predict_proba
# όπως τα μοντέλα του scikit-learn και να δουλεύει με την compute_metrics
class TorchMLPClassifier:

    def __init__(self, model, svd):
        self.model = model
        self.svd = svd
        self.classes_ = np.array([0, 1])

    # TF-IDF -> SVD -> MLP -> softmax: πιθανότητα για κάθε κλάση
    def predict_proba(self, X):
        features = torch.tensor(self.svd.transform(X), dtype=torch.float32).to(device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(features)
            proba = torch.softmax(logits, dim=1)
        return proba.cpu().numpy()

    # η κλάση με τη μεγαλύτερη πιθανότητα
    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)



# τα τρία τελικά μοντέλα: majority, λογιστική παλινδρόμηση, MLP
final_models = {
    'Majority baseline': DummyClassifier(strategy='most_frequent').fit(X_train_final, y_train),
    'Logistic regression': LogisticRegression(C=best_C, max_iter=1000).fit(X_train_final, y_train),
    'MLP': TorchMLPClassifier(best_model, svd),
}

# ένας πίνακας αποτελεσμάτων για train, dev και test
subsets = {'Train': (X_train_final, y_train),
           'Development': (X_dev_final, y_val),
           'Test': (X_test_final, y_test)}
tables = {}
for subset_name, (X, y) in subsets.items():
    tables[subset_name] = pd.DataFrame(
        {model_name: compute_metrics(model, X, y) for model_name, model in final_models.items()}).T
    print(f'\n=== {subset_name} ===')
    display(tables[subset_name].round(3))



# στατιστικά των δεδομένων για το report
stats = pd.DataFrame({
    name: {'Documents': len(texts),
           'Negative': int((labels == 0).sum()),
           'Positive': int((labels == 1).sum()),
           'Mean length (tokens)': np.mean([len(t.split()) for t in texts])}
    for name, (texts, labels) in {'Train': (X_train, y_train),
                                  'Development': (X_val, y_val),
                                  'Test': (X_test, y_test)}.items()}).T
display(stats.round(1))

# μέγεθος λεξιλογίου
all_words = TfidfVectorizer(preprocessor=normalize_text).fit(X_train)
all_terms = TfidfVectorizer(preprocessor=normalize_text, ngram_range=best_ngram, min_df=2).fit(X_train)
print('Distinct words in train:', len(all_words.vocabulary_))
print(f'Terms {best_ngram} with min_df=2 in train:', len(all_terms.vocabulary_))
print('Features kept (max_features):', len(final_vectorizer.vocabulary_))

# στοιχεία του SVD και του MLP για το report
print('SVD dimensions:', SVD_DIM, '| variance kept:', round(svd.explained_variance_ratio_.sum(), 3))
print('Best MLP:', best_mlp['config'], '| epoch', best_mlp['Best epoch'], '| parameters:', total_params)
