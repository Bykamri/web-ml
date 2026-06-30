"""
Engine rekomendasi course berbasis K-Nearest Neighbor (KNN).

Logika di file ini adalah port langsung dari notebook
`Rekomendasi_Course_KNN_Udemy.ipynb` (Kelompok 2 - Machine Learning,
Teknik Informatika, Untag Surabaya), dibungkus sebagai modul Python
yang dimuat sekali (singleton) saat Django start, supaya dataset
(83 ribuan baris) tidak perlu dibaca ulang setiap ada request.
"""
from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.path.join(DATA_DIR, "udemy_course_dataset.csv")
TOPIC_PATH = os.path.join(DATA_DIR, "udemy_list_topics.txt")

COL = {
    "topic": "subject",        # kode angka 1-405
    "duration": "durations",   # menit
    "level": "level",          # 1=Beginner .. 4=All Levels
    "price": "price",          # Rupiah (0 = gratis)
    "title": "course_title",
    "lecturer": "lecturer_name",
    "rating": "ratings",
    "url": "url",
}

LEVEL_LABELS = {1: "Beginner", 2: "Intermediate", 3: "Expert", 4: "All Levels"}

GLOBAL_K = 25
GLOBAL_METRIC = "cosine"


@dataclass
class RecommendationResult:
    anchor: dict
    learning_path: list = field(default_factory=list)


class RecommendationError(Exception):
    """Dilempar saat tidak ada course yang cocok dengan input pengguna."""


class _RecommenderEngine:
    """Membungkus dataset + scaler + pencarian KNN. Dibuat sekali (singleton)."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._load()
        return cls._instance

    # ------------------------------------------------------------------ #
    # Pemuatan & pembersihan data (= Bagian 1 & 3 di notebook)
    # ------------------------------------------------------------------ #
    def _load(self):
        df = pd.read_csv(DATA_PATH)

        code2topic = {}
        with open(TOPIC_PATH, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^(\d+)\.\s+(.+)$", line.strip())
                if m:
                    code2topic[int(m.group(1))] = m.group(2).strip()
        topic2code = {v: k for k, v in code2topic.items()}

        work = df.copy()
        for c in [COL["duration"], COL["level"], COL["price"], COL["topic"]]:
            work[c] = pd.to_numeric(work[c], errors="coerce")
        work = work.dropna(subset=list(
            {COL["duration"], COL["level"], COL["price"], COL["topic"]}
        ))

        num_cols = [COL["duration"], COL["level"], COL["price"]]
        scaler = StandardScaler().fit(work[num_cols])

        self.df = df
        self.work = work
        self.code2topic = code2topic
        self.topic2code = topic2code
        self.topics_sorted = [code2topic[k] for k in sorted(code2topic)]
        self.num_cols = num_cols
        self.scaler = scaler

    # ------------------------------------------------------------------ #
    # Inti sistem (= Bagian 4 di notebook: rekomendasi_course())
    # ------------------------------------------------------------------ #
    def resolve_topic_code(self, topik) -> int:
        if isinstance(topik, str):
            kode = self.topic2code.get(topik)
            if kode is None:
                cand = [c for t, c in self.topic2code.items() if topik.lower() in t.lower()]
                kode = cand[0] if cand else None
            if kode is None:
                raise RecommendationError(f"Topik '{topik}' tidak ditemukan di daftar topik.")
            return kode
        return int(topik)

    def recommend(self, topik, jam_per_hari: float, level_user: int,
                   harga_min: int, harga_max: int,
                   k: int = GLOBAL_K, metric: str = GLOBAL_METRIC) -> RecommendationResult:
        kode = self.resolve_topic_code(topik)

        pool = self.work[
            (self.work[COL["topic"]] == kode)
            & (self.work[COL["price"]] >= harga_min)
            & (self.work[COL["price"]] <= harga_max)
        ]
        if pool.empty:
            nama_topik = self.code2topic.get(kode, kode)
            raise RecommendationError(
                f"Tidak ada course '{nama_topik}' dalam budget "
                f"Rp{harga_min:,}-Rp{harga_max:,}.".replace(",", ".")
            )

        # Titik query: durasi netral = median pool, level sesuai input,
        # harga = titik tengah budget.
        q = self.scaler.transform(pd.DataFrame(
            [[pool[COL["duration"]].median(), level_user, (harga_min + harga_max) / 2]],
            columns=self.num_cols,
        ))

        k_aktual = min(k, len(pool))
        nn = NearestNeighbors(n_neighbors=k_aktual, metric=metric, algorithm="brute")
        nn.fit(self.scaler.transform(pool[self.num_cols]))
        _, ix = nn.kneighbors(q)
        rec = pool.iloc[ix[0]].copy()

        rec["estimasi_hari"] = np.ceil(
            rec[COL["duration"]] / (jam_per_hari * 60)
        ).astype(int)

        records = self._to_records(rec)
        return RecommendationResult(anchor=records[0], learning_path=records[1:])

    def _to_records(self, rec_df: pd.DataFrame) -> list[dict]:
        records = []
        for _, row in rec_df.reset_index(drop=True).iterrows():
            records.append({
                "title": row.get(COL["title"], "-"),
                "lecturer": row.get(COL["lecturer"], "-"),
                "topic": self.code2topic.get(int(row[COL["topic"]]), row[COL["topic"]]),
                "level": LEVEL_LABELS.get(int(row[COL["level"]]), "-"),
                "price": int(row[COL["price"]]),
                "duration_minutes": int(row[COL["duration"]]),
                "estimated_days": int(row["estimasi_hari"]),
                "rating": (
                    round(float(row[COL["rating"]]), 2)
                    if COL["rating"] in row and pd.notna(row[COL["rating"]])
                    else None
                ),
                "url": row.get(COL["url"], None),
            })
        return records


def get_engine() -> _RecommenderEngine:
    """Titik akses tunggal ke engine (lazy singleton, thread-safe)."""
    return _RecommenderEngine()
