import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

SLANG_MAP = {
    "yg": "yang",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "gk": "tidak",
    "tdk": "tidak",
    "gimana": "bagaimana",
    "gmn": "bagaimana",
    "brp": "berapa",
    "kpn": "kapan",
    "dmn": "dimana",
    "utk": "untuk",
    "dgn": "dengan",
    "mhs": "mahasiswa",
    "matkul": "mata kuliah",
    "mk": "mata kuliah",
    "bgt": "banget",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "krn": "karena",
    "sm": "sama",
    "jd": "jadi",
    "klo": "kalau",
    "kl": "kalau",
}

GREETING_WORDS = {
    "halo",
    "hai",
    "hi",
    "hello",
    "pagi",
    "siang",
    "sore",
    "malam",
    "permisi",
    "assalamualaikum",
}

THANKS_WORDS = {
    "terima kasih",
    "makasih",
    "thanks",
    "thank you",
    "trims",
}

DEFAULT_SUGGESTIONS = [
    "Boleh pakai Windows 11 untuk tes online?",
    "Apakah mahasiswa Arsitektur dapat mengikuti MBKM?",
    "Bagaimana prosedur pembayaran SPP?",
]


def clean_text(text: str) -> str:
    """Membersihkan teks dan menormalisasi singkatan informal bahasa Indonesia."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    normalized = [SLANG_MAP.get(tok, tok) for tok in tokens]
    return " ".join(normalized)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


class AcademicChatbot:
    """Mesin inferensi chatbot akademik 2-tahap (LinearSVC + Cosine Similarity)."""

    def __init__(
        self,
        model_path: str | Path = "models/chatbot_model.joblib",
        metadata_path: str | Path = "models/metadata.json",
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Berkas model tidak ditemukan di {self.model_path}. "
                "Silakan latih model di Google Colab atau jalankan `python train.py`."
            )

        bundle = joblib.load(self.model_path)
        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]
        self.classes = np.array(bundle["classes"])
        self.kb_matrix = bundle["kb_matrix"]
        self.kb_questions: list[str] = bundle["kb_questions"]
        self.kb_answers: list[str] = bundle["kb_answers"]
        self.kb_intents: list[str] = bundle["kb_intents"]
        self.intent_to_indices: dict[str, list[int]] = bundle["intent_to_indices"]

        self.metadata: dict[str, Any] = {}
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _check_smalltalk(self, cleaned: str) -> dict[str, Any] | None:
        words = cleaned.split()
        if not words or len(words) > 4:
            return None
        if any(phrase in cleaned for phrase in THANKS_WORDS):
            return {
                "answer": "Sama-sama! Jika ada pertanyaan lain seputar akademik kampus, silakan tanyakan.",
                "intent": "ucapan_terima_kasih",
                "confidence": 1.0,
                "similarity": 1.0,
                "matched_question": cleaned,
                "is_fallback": False,
                "suggestions": [],
            }
        if all(w in GREETING_WORDS or w in {"selamat", "kak", "min", "bot"} for w in words):
            return {
                "answer": (
                    "Halo! Saya asisten informasi akademik kampus. "
                    "Silakan tanyakan seputar perkuliahan, MBKM, laboratorium, SPP, atau layanan kampus."
                ),
                "intent": "salam",
                "confidence": 1.0,
                "similarity": 1.0,
                "matched_question": cleaned,
                "is_fallback": False,
                "suggestions": [],
            }
        return None

    def _build_suggestions(self, all_sims: np.ndarray, limit: int = 3) -> list[str]:
        """Mengambil hingga `limit` saran pertanyaan unik yang paling mendekati."""
        ranked = np.argsort(all_sims)[::-1]
        suggestions: list[str] = []
        seen: set[str] = set()
        for idx in ranked:
            if float(all_sims[idx]) <= 0.05:
                break
            q_text = self.kb_questions[int(idx)].strip()
            if q_text and q_text not in seen:
                seen.add(q_text)
                suggestions.append(q_text)
            if len(suggestions) >= limit:
                break
        return suggestions if suggestions else list(DEFAULT_SUGGESTIONS[:limit])

    def reply(
        self,
        query: str,
        top_k: int = 3,
        in_intent_threshold: float = 0.30,
        global_threshold: float = 0.35,
    ) -> dict[str, Any]:
        """Menghasilkan jawaban terbaik dengan klasifikasi intent lalu pencarian kemiripan kosinus."""
        cleaned = clean_text(query)
        if not cleaned:
            return {
                "answer": "Silakan tuliskan pertanyaan Anda terlebih dahulu.",
                "intent": "kosong",
                "confidence": 0.0,
                "similarity": 0.0,
                "matched_question": "",
                "is_fallback": True,
                "suggestions": list(DEFAULT_SUGGESTIONS),
            }

        smalltalk = self._check_smalltalk(cleaned)
        if smalltalk is not None:
            return smalltalk

        query_vec = self.vectorizer.transform([cleaned])

        # Tahap 1: Prediksi Top-K intent menggunakan LinearSVC decision_function
        scores = self.classifier.decision_function(query_vec)[0]
        probs = _softmax(scores)
        top_indices = np.argsort(scores)[::-1][:top_k]
        top_intents = [str(self.classes[i]) for i in top_indices]

        # Tahap 2: Pencarian jawaban paling mirip di dalam kandidat Top-K intent
        candidate_indices: list[int] = []
        for intent_name in top_intents:
            candidate_indices.extend(self.intent_to_indices.get(intent_name, []))

        best_idx = -1
        best_sim = -1.0
        if candidate_indices:
            sims = cosine_similarity(query_vec, self.kb_matrix[candidate_indices])[0]
            local_pos = int(np.argmax(sims))
            best_sim = float(sims[local_pos])
            best_idx = candidate_indices[local_pos]

        # Fallback pencarian global jika kemiripan di Top-K intent rendah
        if best_sim < in_intent_threshold:
            all_sims = cosine_similarity(query_vec, self.kb_matrix)[0]
            global_pos = int(np.argmax(all_sims))
            global_sim = float(all_sims[global_pos])
            if global_sim >= global_threshold:
                matched_intent = self.kb_intents[global_pos]
                intent_idx = int(np.where(self.classes == matched_intent)[0][0])
                return {
                    "answer": self.kb_answers[global_pos],
                    "intent": matched_intent,
                    "confidence": float(probs[intent_idx]),
                    "similarity": global_sim,
                    "matched_question": self.kb_questions[global_pos],
                    "is_fallback": False,
                    "suggestions": [],
                }
            return {
                "answer": (
                    "Maaf, saya belum menemukan informasi yang cukup relevan untuk pertanyaan tersebut. "
                    "Coba pilih salah satu saran pertanyaan di bawah atau gunakan kata kunci yang lebih spesifik."
                ),
                "intent": top_intents[0] if top_intents else "tidak_diketahui",
                "confidence": float(probs[top_indices[0]]) if len(top_indices) else 0.0,
                "similarity": max(best_sim, global_sim),
                "matched_question": "",
                "is_fallback": True,
                "suggestions": self._build_suggestions(all_sims, limit=3),
            }

        matched_intent = self.kb_intents[best_idx]
        intent_pos = int(np.where(self.classes == matched_intent)[0][0])
        return {
            "answer": self.kb_answers[best_idx],
            "intent": matched_intent,
            "confidence": float(probs[intent_pos]),
            "similarity": best_sim,
            "matched_question": self.kb_questions[best_idx],
            "is_fallback": False,
            "suggestions": [],
        }
