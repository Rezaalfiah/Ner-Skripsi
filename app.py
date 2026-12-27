import os
import re
import pickle
import mimetypes
import inspect
import json
import zipfile
import numpy as np
from datetime import datetime
from threading import RLock
from time import perf_counter
from unicodedata import normalize as unicode_normalize

from flask import Flask, render_template, request
from markupsafe import escape


# Kurangi log native saat TensorFlow dimuat. Pada Windows, oneDNN dinonaktifkan
# untuk menghindari pesan fallback CPU; pengguna tetap dapat mengubahnya lewat env.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if os.name == "nt":
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# Pastikan aset WebP memiliki Content-Type yang benar di semua sistem operasi.
mimetypes.add_type("image/webp", ".webp")


# =========================================================
# Flask Config
# =========================================================

app = Flask(
    __name__,
    static_folder="static",
    template_folder="templates",
)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = int(
    os.environ.get("STATIC_CACHE_SECONDS", "86400")
)

MAX_ABSTRACT_CHARS = 10_000
MAX_TOKENS = 1_000


# =========================================================
# Form Validation Rules
# =========================================================

TITLE_ALLOWED_SYMBOLS = set(" .,;:!?()[]'’\"&/+-–—%")
AUTHOR_ALLOWED_SYMBOLS = set(" .,'’-–")


def contains_only_alphanumerics_and_symbols(value, allowed_symbols):
    return all(char.isalnum() or char in allowed_symbols for char in value)


def corrupted_text_excerpt(text):
    """Deteksi konservatif rangkaian simbol rusak, bukan angka/satuan ilmiah."""
    for match in re.finditer(r"[\W\d_]+", text, flags=re.UNICODE):
        visible = "".join(match.group().split())
        unusual = sum(char in "#!$&|~@" for char in visible)
        if len(visible) >= 20 and unusual >= 6 and unusual / len(visible) >= 0.25:
            return " ".join(match.group().split())[:80]
    return None


def validate_analysis_form(judul, penulis, tahun, abstrak):
    errors = {}

    if not judul:
        errors["judul"] = "Judul jurnal wajib diisi."
    elif len(judul) < 3:
        errors["judul"] = "Judul jurnal minimal terdiri dari 3 karakter."
    elif len(judul) > 300:
        errors["judul"] = "Judul jurnal tidak boleh lebih dari 300 karakter."
    elif not contains_only_alphanumerics_and_symbols(judul, TITLE_ALLOWED_SYMBOLS):
        errors["judul"] = (
            "Judul hanya boleh berisi huruf, angka, spasi, dan tanda baca judul."
        )

    if not penulis:
        errors["penulis"] = "Nama penulis wajib diisi."
    elif len(penulis) < 2:
        errors["penulis"] = "Nama penulis minimal terdiri dari 2 karakter."
    elif len(penulis) > 200:
        errors["penulis"] = "Nama penulis tidak boleh lebih dari 200 karakter."
    elif not contains_only_alphanumerics_and_symbols(penulis, AUTHOR_ALLOWED_SYMBOLS):
        errors["penulis"] = (
            "Nama penulis hanya boleh berisi huruf, angka, spasi, koma, titik, "
            "apostrof, dan tanda hubung."
        )

    current_year = datetime.now().year
    if not tahun:
        errors["tahun"] = "Tahun terbit wajib diisi."
    elif not tahun.isascii() or not tahun.isdigit():
        errors["tahun"] = "Tahun terbit hanya boleh menggunakan angka."
    elif len(tahun) != 4:
        errors["tahun"] = "Tahun terbit harus terdiri dari 4 angka."
    elif not 1000 <= int(tahun) <= current_year:
        errors["tahun"] = f"Tahun terbit harus berada antara 1000 dan {current_year}."

    if not abstrak:
        errors["abstrak"] = "Abstrak jurnal wajib diisi."
    elif len(abstrak) > MAX_ABSTRACT_CHARS:
        errors["abstrak"] = (
            f"Abstrak tidak boleh lebih dari {MAX_ABSTRACT_CHARS:,} karakter."
            .replace(",", ".")
        )
    elif damaged_excerpt := corrupted_text_excerpt(abstrak):
        errors["abstrak"] = (
            "Abstrak memuat rangkaian simbol yang tampak rusak: "
            f"“{damaged_excerpt}”. Salin ulang bagian tersebut dari sumber asli "
            "atau gunakan hasil OCR yang sudah diperiksa sebelum analisis."
        )
    elif len(tokenize(abstrak)) > MAX_TOKENS:
        errors["abstrak"] = (
            f"Abstrak tidak boleh lebih dari {MAX_TOKENS:,} token. "
            "Persingkat teks agar seluruh isi dapat dianalisis."
        ).replace(",", ".")

    return errors


# =========================================================
# Model Paths
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MAPPING_PATH = os.path.join(MODEL_DIR, "ner_mappings.pkl")
BILSTM_MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_ner_model.keras")
NB_MODEL_PATH = os.path.join(MODEL_DIR, "multinb_ner_model.pkl")
if not os.path.isfile(NB_MODEL_PATH):
    NB_MODEL_PATH = os.path.join(MODEL_DIR, "naive_bayes_ner_model.pkl")


def require_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}\n"
            f"Pastikan file tersebut berada di folder models."
        )


require_file(MAPPING_PATH)
require_file(BILSTM_MODEL_PATH)
require_file(NB_MODEL_PATH)


# Model berukuran besar dimuat satu kali saat pertama kali digunakan.
# Ini membuat halaman Flask dapat mulai tanpa menunggu proses impor TensorFlow.
_MODEL_LOAD_LOCK = RLock()
_INFERENCE_LOCK = RLock()
_tensorflow = None
_bilstm_model = None
_nb_model = None


def get_tensorflow():
    global _tensorflow

    if _tensorflow is None:
        with _MODEL_LOAD_LOCK:
            if _tensorflow is None:
                import tensorflow as tensorflow_module

                tensorflow_module.get_logger().setLevel("ERROR")
                _tensorflow = tensorflow_module

    return _tensorflow


# =========================================================
# Load Mapping
# =========================================================

with open(MAPPING_PATH, "rb") as f:
    mappings = pickle.load(f)

word2idx = mappings["word2idx"]
tag2idx = mappings["tag2idx"]
idx2tag = mappings["idx2tag"]

# Pastikan idx2tag key bertipe integer
idx2tag = {int(k): v for k, v in idx2tag.items()}

MAX_LEN = int(mappings.get("max_len", 150))
BEST_THRESHOLD = float(mappings.get("best_threshold", 0.45))
# Jangan menambahkan ambang yang tidak ikut diekspor dari pelatihan NB.
BEST_NB_THRESHOLD = mappings.get("best_nb_threshold")
if BEST_NB_THRESHOLD is not None:
    BEST_NB_THRESHOLD = float(BEST_NB_THRESHOLD)
LOWER_TOKEN = bool(mappings.get("lower_token", True))
USE_CLASS_SPECIFIC_THRESHOLD = bool(
    mappings.get("use_class_specific_threshold", False)
)
LABEL_THRESHOLDS = mappings.get("class_specific_thresholds", {})

PAD_TAG = mappings.get("pad_tag", "<PAD>")
UNK_TOKEN = mappings.get("unk_token", "<UNK>")

UNK_ID = word2idx.get(
    UNK_TOKEN,
    word2idx.get("<UNK>", word2idx.get("UNK", 1))
)

VOCAB_SIZE = len(word2idx)
TAG_SIZE = len(tag2idx)


# =========================================================
# Load Saved BiLSTM Architecture and Weights
# =========================================================

def load_bilstm_model():
    tf = get_tensorflow()

    class StripMask(tf.keras.layers.Layer):
        """Lepaskan mask keluaran tanpa mengubah nilai prediksi model."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.supports_masking = True

        def call(self, inputs):
            return tf.identity(inputs)

        def compute_mask(self, inputs, mask=None):
            return None

    with zipfile.ZipFile(BILSTM_MODEL_PATH) as archive:
        config = json.loads(archive.read("config.json"))

    # Prediksi tidak memerlukan loss, optimizer, atau metrik kustom saat training.
    config.pop("compile_config", None)

    def adapt_layer_config(value):
        if isinstance(value, dict):
            layer_name = value.get("class_name")
            settings = value.get("config")
            if layer_name in {"Embedding", "Dense"} and isinstance(settings, dict):
                layer_class = getattr(tf.keras.layers, layer_name)
                parameters = inspect.signature(layer_class.__init__).parameters
                if "quantization_config" not in parameters and "quantization_config" in settings:
                    # Keras 3.13 menyimpan null ini; Keras 3.12 di Python 3.10
                    # belum menerima argumennya. Hanya abaikan konfigurasi kosong.
                    if settings["quantization_config"] is not None:
                        raise ValueError(
                            "Model terkuantisasi memerlukan versi Keras yang mendukungnya."
                        )
                    settings.pop("quantization_config")
            for item in value.values():
                adapt_layer_config(item)
        elif isinstance(value, list):
            for item in value:
                adapt_layer_config(item)

    adapt_layer_config(config)
    # Pulihkan arsitektur dari arsip, lalu muat seluruh bobot secara ketat.
    # Penyesuaian konfigurasi hanya terjadi di memori; file .keras tetap asli.
    model = tf.keras.models.model_from_json(
        json.dumps(config), custom_objects={"StripMask": StripMask}
    )
    model.load_weights(BILSTM_MODEL_PATH)

    if (
        model.input_shape != (None, MAX_LEN)
        or model.output_shape != (None, MAX_LEN, TAG_SIZE)
        or model.get_layer("embedding").input_dim != VOCAB_SIZE
    ):
        raise ValueError(
            "Model BiLSTM dan ner_mappings.pkl tidak cocok. "
            "Gunakan kedua file dari ekspor pelatihan yang sama."
        )
    return model


def get_bilstm_model():
    global _bilstm_model

    if _bilstm_model is None:
        with _MODEL_LOAD_LOCK:
            if _bilstm_model is None:
                _bilstm_model = load_bilstm_model()

    return _bilstm_model


# =========================================================
# Load Naive Bayes Model
# =========================================================


class _NBUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Ekspor notebook menyertakan referensi helper __main__ sebagai metadata.
        # Inferensi web memakai BIO helper lokal dan tidak merekonstruksi dataset.
        if module == "__main__" and name in {
            "fix_bio_sequence", "reconstruct_sentences"
        }:
            return None
        return super().find_class(module, name)


def get_nb_model():
    global _nb_model

    if _nb_model is None:
        with _MODEL_LOAD_LOCK:
            if _nb_model is None:
                with open(NB_MODEL_PATH, "rb") as model_file:
                    _nb_model = _NBUnpickler(model_file).load()

    return _nb_model


# =========================================================
# Model Information for Template
# =========================================================

MODEL_INFO = {
    "bilstm": {
        "name": "Bidirectional Long Short-Term Memory (BiLSTM)",
        "short_name": "BiLSTM",
        "description": "BiLSTM membaca konteks sebelum dan sesudah setiap token untuk menentukan label entitas.",
        "role": "Model utama",
        "score": "F1 mikro pada data uji internal: 91,92%",
    },
    "naive_bayes": {
        "name": "Multinomial Naive Bayes (MNB)",
        "short_name": "MNB",
        "description": "MNB menentukan label entitas dari fitur kata dan konteks di sekitar setiap token.",
        "role": "Model pembanding",
        "score": "F1 mikro pada data uji internal: 69,94%",
    },
}


# =========================================================
# Text Cleaning & Tokenization
# =========================================================

def clean_text_for_ner(text):
    text = str(text)

    text = text.replace("\n", " ")

    text = re.sub(r"\banti\s+inflamasi\b", "antiinflamasi", text, flags=re.IGNORECASE)
    text = re.sub(r"\banti\s+bakteri\b", "antibakteri", text, flags=re.IGNORECASE)
    text = re.sub(r"\banti\s+oksidan\b", "antioksidan", text, flags=re.IGNORECASE)

    text = re.sub(r"\s+", " ", text).strip()

    return text


TOKEN_PATTERN = re.compile(
    r"\banti\s+(?:inflamasi|bakteri|oksidan)\b|\d+(?:[.,]\d+)+|\w+|[^\w\s]",
    flags=re.UNICODE | re.IGNORECASE,
)


def token_spans(text):
    # Offset merujuk ke input asli. Normalisasi untuk model tidak mengubah
    # ejaan, angka, satuan, atau spasi pada teks yang ditampilkan.
    return [
        (clean_text_for_ner(match.group()), match.start(), match.end())
        for match in TOKEN_PATTERN.finditer(str(text))
    ]


def tokenize(text):
    return [token for token, _, _ in token_spans(text)]


def normalize_token(token):
    token = str(token)
    return token.lower() if LOWER_TOKEN else token


def prediction_tokens(text, max_tokens):
    tokens = tokenize(text)
    if len(tokens) > max_tokens:
        raise ValueError(f"Teks melebihi batas {max_tokens} token.")
    return tokens


# =========================================================
# BIO Utilities
# =========================================================

def fix_bio_sequence(tags):
    fixed = []
    prev = "O"

    for tag in tags:
        tag = str(tag)

        if tag.startswith("I-"):
            entity = tag[2:]
            valid_prev = {f"B-{entity}", f"I-{entity}"}

            if prev not in valid_prev:
                tag = f"B-{entity}"

        fixed.append(tag)
        prev = tag

    return fixed


def normalize_entity_label(tag):
    tag = str(tag)

    if tag == "O":
        return "O"

    if "-" in tag:
        return tag.split("-", 1)[1]

    return tag


def apply_context_rules(predicted):
    """Aturan anotasi aplikasi: ekstrak + tanaman merupakan satu TREATMENT.

    Ini postprocessing eksplisit, bukan hasil pelatihan ulang model. HERB yang
    berdiri sendiri tetap dipertahankan. Ejaan input tidak ditulis ulang.
    """
    tokens = [token for token, _ in predicted]
    tags = fix_bio_sequence([tag for _, tag in predicted])
    plant_parts = {"daun", "rimpang", "akar", "batang", "bunga", "biji", "buah", "kulit"}

    for start, token in enumerate(tokens):
        # 'Esktrak' muncul pada contoh pengguna; hanya diperlakukan sebagai
        # penanda ekstrak jika benar-benar diikuti entitas tanaman.
        if token.casefold() not in {"ekstrak", "esktrak"}:
            continue
        herb_start = start + 1
        while (
            herb_start < len(tokens)
            and tokens[herb_start].casefold() in plant_parts
            and normalize_entity_label(tags[herb_start]) in {"O", "BODY_PART"}
        ):
            herb_start += 1
        if herb_start >= len(tokens) or normalize_entity_label(tags[herb_start]) != "HERB":
            continue
        end = herb_start + 1
        while end < len(tokens) and tags[end] == "I-HERB":
            end += 1
        tags[start] = "B-TREATMENT"
        tags[start + 1:end] = ["I-TREATMENT"] * (end - start - 1)

    return list(zip(tokens, tags))


# =========================================================
# BiLSTM Prediction
# =========================================================

def predict_bilstm_tokens(tokens, repair_bio=True):
    if not tokens:
        return []

    chunk_tokens = tokens[:MAX_LEN]
    normalized_tokens = [normalize_token(t) for t in chunk_tokens]

    x = np.zeros((1, MAX_LEN), dtype=np.int32)

    for i, token in enumerate(normalized_tokens):
        x[0, i] = word2idx.get(token, UNK_ID)

    with _INFERENCE_LOCK:
        pred_proba = get_bilstm_model().predict(x, verbose=0)[0]
    pred_ids = np.argmax(pred_proba, axis=-1)
    pred_scores = np.max(pred_proba, axis=-1)

    tags = []

    for i in range(len(chunk_tokens)):
        tag = idx2tag.get(int(pred_ids[i]), "O")

        if tag == PAD_TAG:
            tag = "O"

        if tag != "O":
            threshold = (
                LABEL_THRESHOLDS.get(tag, BEST_THRESHOLD)
                if USE_CLASS_SPECIFIC_THRESHOLD
                else BEST_THRESHOLD
            )

            if pred_scores[i] < threshold:
                tag = "O"

        tags.append(tag)

    if repair_bio:
        tags = fix_bio_sequence(tags)
    return list(zip(chunk_tokens, tags))


def predict_bilstm(text, max_tokens=MAX_TOKENS):
    tokens = prediction_tokens(text, max_tokens)

    if not tokens:
        return []

    all_predictions = []

    for start in range(0, len(tokens), MAX_LEN):
        chunk = tokens[start:start + MAX_LEN]
        # Perbaiki BIO setelah potongan digabung agar I- di batas potongan
        # dapat melanjutkan entitas dari potongan sebelumnya.
        all_predictions.extend(predict_bilstm_tokens(chunk, repair_bio=False))

    all_tokens = [item[0] for item in all_predictions]
    all_tags = [item[1] for item in all_predictions]

    all_tags = fix_bio_sequence(all_tags)

    return apply_context_rules(list(zip(all_tokens, all_tags)))


# =========================================================
# Naive Bayes Prediction
# =========================================================

def token_shape(token):
    token = str(token)

    if token.isdigit():
        return "digit"
    if token.isupper():
        return "upper"
    if token.istitle():
        return "title"
    if token.islower():
        return "lower"

    return "mixed"


def word_to_features(tokens, index):
    word = str(tokens[index])

    features = {
        "bias": 1.0,
        "word.lower": word.lower(),
        "word[-1:]": word[-1:],
        "word[-2:]": word[-2:],
        "word[-3:]": word[-3:],
        "word[:1]": word[:1],
        "word[:2]": word[:2],
        "word.isdigit": word.isdigit(),
        "word.shape": token_shape(word),
        "position": index,
        "relative_position": round(index / max(len(tokens), 1), 2),
    }

    if index > 0:
        prev_word = str(tokens[index - 1])

        features.update({
            "prev.word.lower": prev_word.lower(),
            "prev.word[-3:]": prev_word[-3:],
            "prev.word.shape": token_shape(prev_word),
        })
    else:
        features["BOS"] = True

    if index < len(tokens) - 1:
        next_word = str(tokens[index + 1])

        features.update({
            "next.word.lower": next_word.lower(),
            "next.word[-3:]": next_word[-3:],
            "next.word.shape": token_shape(next_word),
        })
    else:
        features["EOS"] = True

    return features


def sent2features(tokens):
    return [word_to_features(tokens, i) for i in range(len(tokens))]


def multinb_features(tokens):
    """Gunakan nama fitur yang tersimpan di vectorizer ekspor MultinomialNB."""
    features = []
    for index, token in enumerate(tokens):
        row = {
            "bias": 1.0,
            "token": token,
            "token.lower()": token.lower(),
            "is_numeric": token.isdigit(),
        }
        if index:
            previous = tokens[index - 1]
            row.update({"prev_token": previous, "prev_token.lower()": previous.lower()})
        else:
            row["BOS"] = True
        if index + 1 < len(tokens):
            following = tokens[index + 1]
            row.update({"next_token": following, "next_token.lower()": following.lower()})
        else:
            row["EOS"] = True
        features.append(row)
    return features


def predict_nb(text, max_tokens=MAX_TOKENS):
    original_tokens = prediction_tokens(text, max_tokens)

    if not original_tokens:
        return []

    normalized_tokens = [normalize_token(t) for t in original_tokens]
    with _INFERENCE_LOCK:
        model = get_nb_model()
        if isinstance(model, dict):
            features = multinb_features(normalized_tokens)
            matrix = model["vectorizer"].transform(features)
            classifier = model["model"]
            probabilities = classifier.predict_proba(matrix)
            classes = classifier.classes_
        else:
            # Tetap dukung ekspor lama berupa sklearn Pipeline.
            probabilities = model.predict_proba(sent2features(normalized_tokens))
            classes = model.classes_

    class_ids = np.argmax(probabilities, axis=1)
    tags = []

    for row, class_id in zip(probabilities, class_ids):
        tag = str(classes[class_id])
        if (
            tag != "O"
            and BEST_NB_THRESHOLD is not None
            and row[class_id] < BEST_NB_THRESHOLD
        ):
            tag = "O"

        tags.append(tag)

    tags = fix_bio_sequence(tags)

    return apply_context_rules(list(zip(original_tokens, tags)))


# =========================================================
# Output Formatting
# =========================================================

def format_processing_time(seconds):
    # Bulatkan sebelum membagi menit agar tidak muncul "60,00 detik".
    centiseconds = round(max(0.0, seconds) * 100)
    if centiseconds == 0:
        return "< 0,01 detik"

    minutes, remainder = divmod(centiseconds, 6000)
    seconds_text = f"{remainder / 100:.2f}".replace(".", ",")
    if minutes:
        return f"{minutes} menit {seconds_text} detik"
    return f"{seconds_text} detik"


ENTITY_LABELS = [
    "HERB",
    "BODY_PART",
    "DISEASE",
    "COMPOUND",
    "EFFECT",
    "TREATMENT",
    "METHOD",
    "POPULATION",
]


def entity_token_spans(predicted):
    """Rentang BIO [start, end), digunakan bersama oleh tabel dan sorotan."""
    spans = []
    start = None
    current_label = None
    for index, item in enumerate(predicted):
        tag = str(item[1])
        prefix, _, label = tag.partition("-")
        valid = prefix in {"B", "I"} and label in ENTITY_LABELS
        continues = valid and prefix == "I" and start is not None and label == current_label
        if not continues:
            if start is not None:
                spans.append((start, index, current_label))
            start = index if valid else None
            current_label = label if valid else None
    if start is not None:
        spans.append((start, len(predicted), current_label))
    return spans


def extract_entities(predicted):
    return [
        {"entity": " ".join(item[0] for item in predicted[start:end]), "label": label}
        for start, end, label in entity_token_spans(predicted)
    ]


def detokenize_html(parts):
    text = " ".join(parts)

    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def unique_entity_rows(entities):
    """Satu baris per frasa untuk tabel detail, dengan seluruh label yang ditemukan."""
    by_text = {}
    for item in entities:
        name = item["entity"]
        key = unicode_normalize("NFC", name).casefold()
        if key not in by_text:
            by_text[key] = {"entity": name, "labels": []}
        # generate_output sudah menghilangkan duplikat dalam setiap kategori.
        by_text[key]["labels"].append(item["label"])
    return list(by_text.values())


def generate_output(predicted, original_text=None):
    if original_text is None:
        original_text = detokenize_html([item[0] for item in predicted])
    offsets = token_spans(original_text)
    if [item[0] for item in offsets] != [item[0] for item in predicted]:
        raise ValueError("Token prediksi tidak cocok dengan teks asli.")

    output_parts = []
    entity_sets = {label: {} for label in ENTITY_LABELS}
    entities = []
    cursor = 0
    for start, end, label in entity_token_spans(predicted):
        char_start, char_end = offsets[start][1], offsets[end - 1][2]
        entity_text = original_text[char_start:char_end]
        output_parts.append(str(escape(original_text[cursor:char_start])))
        output_parts.append(f"<span class='highlight-{label}'>{escape(entity_text)}</span>")
        cursor = char_end

        entity = " ".join(entity_text.split()).strip(" .,;:!?()[]{}")
        key = unicode_normalize("NFC", entity).casefold()
        if label == "TREATMENT" and key.startswith("esktrak "):
            key = "ekstrak " + key[len("esktrak "):]
        if entity and key not in entity_sets[label]:
            entry = {"entity": entity, "label": label}
            entity_sets[label][key] = entry
            entities.append(entry)
        elif entity and label == "TREATMENT" and entity.casefold().startswith("ekstrak "):
            entry = entity_sets[label][key]
            if entry["entity"].casefold().startswith("esktrak "):
                # Pilih ejaan benar jika memang ada pada input; sorotan tetap
                # memakai ejaan tiap kemunculan, termasuk salah ketik aslinya.
                entry["entity"] = entity

    output_parts.append(str(escape(original_text[cursor:])))
    highlighted_text = "".join(output_parts)
    summaries = {
        label: ", ".join(items[key]["entity"] for key in sorted(items))
        for label, items in entity_sets.items()
    }

    return {
        "output_text": highlighted_text,
        "herbs": summaries["HERB"],
        "body_parts": summaries["BODY_PART"],
        "diseases": summaries["DISEASE"],
        "compounds": summaries["COMPOUND"],
        "effects": summaries["EFFECT"],
        "treatments": summaries["TREATMENT"],
        "methods": summaries["METHOD"],
        "populations": summaries["POPULATION"],
        "entities": entities,
    }


# =========================================================
# Flask Routes
# =========================================================

@app.route("/about")
def about():
    # Halaman informasi proyek, dataset, model, dan ruang lingkup penelitian.
    return render_template("about.html")


@app.route("/")
def index():
    # Beranda hanya menampilkan pengantar proyek dan tidak menjalankan prediksi.
    return render_template("index.html")


@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    # Nilai awal dipakai saat halaman pertama kali dibuka melalui request GET.
    input_text = ""
    form_errors = {}
    processing_time = None

    result = {
        "output_text": "",
        "herbs": "",
        "body_parts": "",
        "diseases": "",
        "compounds": "",
        "effects": "",
        "treatments": "",
        "methods": "",
        "populations": "",
        "entities": [],
    }

    judul = ""
    penulis = ""
    tahun = ""
    model_choice = "bilstm"

    timestamp = datetime.now().strftime("%d/%m/%Y, %H:%M:%S")

    if request.method == "POST":
        # Ambil dan rapikan seluruh nilai dari form sebelum divalidasi.
        input_text = request.form.get("abstrak", "").strip()
        raw_model_choice = request.form.get("model", "bilstm")

        judul = request.form.get("judul", "").strip()
        penulis = request.form.get("penulis", "").strip()
        tahun = request.form.get("tahun", "").strip()

        form_errors = validate_analysis_form(judul, penulis, tahun, input_text)
        model_choice = {
            "bilstm": "bilstm", "lstm": "bilstm",
            "naive_bayes": "naive_bayes", "nb": "naive_bayes",
        }.get(raw_model_choice, "bilstm")
        if raw_model_choice not in {"bilstm", "lstm", "naive_bayes", "nb"}:
            form_errors["model"] = "Pilih model BiLSTM atau Multinomial Naive Bayes (MNB)."

        # Ukur pemrosesan di server: tokenisasi, pemuatan model bila diperlukan,
        # prediksi, dan penyusunan hasil. Waktu jaringan/render halaman tidak termasuk.
        if not form_errors:
            started_at = perf_counter()

            if model_choice == "bilstm":
                predicted = predict_bilstm(input_text)
            else:
                predicted = predict_nb(input_text)

            result = generate_output(predicted, original_text=input_text)
            processing_time = format_processing_time(perf_counter() - started_at)

    model_name = MODEL_INFO[model_choice]["name"]
    model_output_title = f"Hasil {MODEL_INFO[model_choice]['short_name']}"
    model_description = MODEL_INFO[model_choice]["description"]
    model_role = MODEL_INFO[model_choice]["role"]
    model_score = MODEL_INFO[model_choice]["score"]

    # Seluruh nilai form, hasil prediksi, dan error dikirim dalam satu context.
    return render_template(
        "analyze.html",
        input_text=input_text,
        output_text=result["output_text"],
        herbs=result["herbs"],
        body_parts=result["body_parts"],
        diseases=result["diseases"],
        compounds=result["compounds"],
        effects=result["effects"],
        treatments=result["treatments"],
        methods=result["methods"],
        populations=result["populations"],
        entities=unique_entity_rows(result["entities"]),
        processing_time=processing_time,
        timestamp=timestamp,
        judul=judul,
        penulis=penulis,
        tahun=tahun,
        model_choice=model_choice,
        model_name=model_name,
        model_output_title=model_output_title,
        model_description=model_description,
        model_role=model_role,
        model_score=model_score,
        models=MODEL_INFO,
        best_threshold=BEST_THRESHOLD,
        form_errors=form_errors,
        current_year=datetime.now().year,
    )


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "").lower() in {"1", "true", "yes"}
    app.run(debug=debug_mode)
