"""
Engine rekomendasi course berbasis K-Nearest Neighbor (KNN).

Logika di file ini adalah port langsung dari notebook
`Rekomendasi_Course_KNN_Udemy.ipynb` (Kelompok 2 - Machine Learning,
Teknik Informatika, Untag Surabaya), dibungkus sebagai modul Python
yang dimuat sekali (singleton) saat Django start, supaya dataset
(83 ribuan baris) tidak perlu dibaca ulang setiap ada request.

Jalur belajar terstruktur per level:
  - level_user = Beginner     → Anchor: Beginner  | Path: Intermediate → Expert
  - level_user = Intermediate → Anchor: Beginner  | Path: Intermediate → Expert
  - level_user = Expert       → Anchor: Expert    | Path: All Levels
  - level_user = All Levels   → Anchor: All Levels | Path: All Levels (semua)
"""
from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class _Scaler:
    """Numpy-based StandardScaler (menggantikan sklearn untuk hemat bundle size)."""

    def fit(self, arr: np.ndarray) -> "_Scaler":
        self.mean_ = arr.mean(axis=0)
        self.std_  = arr.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, arr) -> np.ndarray:
        return (np.array(arr, dtype=float) - self.mean_) / self.std_


def _cosine_knn(X: np.ndarray, q: np.ndarray, n: int) -> np.ndarray:
    """Kembalikan indeks top-n baris X yang paling dekat ke q (cosine similarity)."""
    norm_X = np.linalg.norm(X, axis=1, keepdims=True)
    norm_X = np.where(norm_X == 0, 1e-10, norm_X)
    norm_q = np.linalg.norm(q) or 1e-10
    sims   = (X / norm_X) @ (q / norm_q)
    return np.argsort(-sims)[:n]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.path.join(DATA_DIR, "udemy_course_dataset.csv")
TOPIC_PATH = os.path.join(DATA_DIR, "udemy_list_topics.txt")

COL = {
    "topic":    "subject",        # kode angka 1-405
    "duration": "durations",      # menit
    "level":    "level",          # 1=Beginner, 2=Intermediate, 3=Expert, 4=All Levels
    "price":    "price",          # Rupiah (0 = gratis)
    "title":    "course_title",
    "lecturer": "lecturer_name",
    "rating":   "ratings",
    "url":      "url",
}

LEVEL_LABELS = {1: "Beginner", 2: "Intermediate", 3: "Expert", 4: "All Levels"}

GLOBAL_K      = 25
GLOBAL_METRIC = "cosine"

# Proporsi slot per level (dalam pecahan dari total path k-1)
# level_user: (anchor_level, [(path_level, bobot), ...])
# Bobot akan dinormalisasi → jumlah slot aktual
_SLOT_DEF = {
    1: (1, [(2, 0.35), (3, 0.65)]),   # Beginner: ~35% Intermediate, ~65% Expert
    2: (1, [(2, 0.35), (3, 0.65)]),   # Intermediate: sama, mulai dari Beginner
    3: (3, [(4, 1.0)]),               # Expert: anchor Expert, path All Levels
    4: (4, [(4, 1.0)]),               # All Levels: anchor & path All Levels
}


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
    # Pemuatan & pembersihan data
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
        scaler = _Scaler().fit(work[num_cols].values)

        self.df        = df
        self.work      = work
        self.code2topic  = code2topic
        self.topic2code  = topic2code
        self.topics_sorted = [code2topic[k] for k in sorted(code2topic)]
        self.num_cols  = num_cols
        self.scaler    = scaler

    # ------------------------------------------------------------------ #
    # Helper: KNN pada subset, ambil top-n
    # ------------------------------------------------------------------ #
    def _knn_top(self, subset: pd.DataFrame, n: int,
                 query_level: int, harga_mid: float,
                 metric: str = GLOBAL_METRIC) -> pd.DataFrame:
        if subset.empty or n <= 0:
            return pd.DataFrame(columns=subset.columns if not subset.empty else self.num_cols)
        n   = min(n, len(subset))
        X   = self.scaler.transform(subset[self.num_cols].values)
        q   = self.scaler.transform(
            np.array([[subset[COL["duration"]].median(), query_level, harga_mid]])
        )[0]
        idx = _cosine_knn(X, q, n)
        return subset.iloc[idx]

    # ------------------------------------------------------------------ #
    # Resolve topic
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

    # ------------------------------------------------------------------ #
    # Rekomendasi utama — jalur terstruktur Beginner → Expert
    # ------------------------------------------------------------------ #
    def recommend(self, topik, jam_per_hari: float, level_user: int,
                  harga_min: int, harga_max: int,
                  k: int = GLOBAL_K, metric: str = GLOBAL_METRIC) -> RecommendationResult:
        kode      = self.resolve_topic_code(topik)
        harga_mid = (harga_min + harga_max) / 2

        # Pool topik + budget
        pool = self.work[
            (self.work[COL["topic"]] == kode)
            & (self.work[COL["price"]] >= harga_min)
            & (self.work[COL["price"]] <= harga_max)
        ]
        if pool.empty:
            nama = self.code2topic.get(kode, kode)
            raise RecommendationError(
                f"Tidak ada course '{nama}' dalam budget "
                f"Rp{harga_min:,}–Rp{harga_max:,}.".replace(",", ".")
            )

        k = min(k, len(pool))   # tidak bisa lebih dari pool
        n_path = k - 1          # slot untuk path (setelah anchor)

        # Sub-pool per level
        by_lv = {lv: pool[pool[COL["level"]] == lv] for lv in [1, 2, 3, 4]}

        anc_lv, path_weights = _SLOT_DEF.get(level_user, _SLOT_DEF[1])

        # ── Anchor ──────────────────────────────────────────────────────
        anchor_pool = by_lv[anc_lv] if not by_lv[anc_lv].empty else pool
        anchor_df   = self._knn_top(anchor_pool, 1, anc_lv, harga_mid, metric)
        used_idx    = set(anchor_df.index)

        # ── Path: ambil per level sesuai bobot ──────────────────────────
        # Hitung slot ideal per level (proporsional), pastikan jumlah = n_path
        total_w   = sum(w for _, w in path_weights)
        raw_slots = [(lv, max(1, round(w / total_w * n_path))) for lv, w in path_weights]
        # Koreksi total agar tepat n_path
        diff = n_path - sum(s for _, s in raw_slots)
        if diff != 0 and raw_slots:
            # Tambah/kurangi dari slot terbesar
            idx_max = max(range(len(raw_slots)), key=lambda i: raw_slots[i][1])
            raw_slots[idx_max] = (raw_slots[idx_max][0], raw_slots[idx_max][1] + diff)

        path_frames = []
        for lv, n_slot in raw_slots:
            avail = by_lv[lv].drop(index=list(used_idx & set(by_lv[lv].index)), errors="ignore")
            got   = self._knn_top(avail, n_slot, lv, harga_mid, metric)
            path_frames.append(got)
            used_idx |= set(got.index)

        path_df = pd.concat(path_frames) if path_frames else pd.DataFrame()

        # ── Isi sisa slot jika total belum mencapai k ───────────────────
        # Prioritas pengisian: level tinggi dulu (Expert → Intermediate → All Levels → Beginner)
        current_total = 1 + len(path_df)
        if current_total < k:
            shortage = k - current_total
            fill_priority = [3, 2, 4, 1]
            fill_frames   = []
            for lv in fill_priority:
                if shortage <= 0:
                    break
                avail = by_lv[lv].drop(index=list(used_idx & set(by_lv[lv].index)), errors="ignore")
                if avail.empty:
                    continue
                got = self._knn_top(avail, shortage, lv, harga_mid, metric)
                fill_frames.append(got)
                used_idx |= set(got.index)
                shortage  -= len(got)
            if fill_frames:
                path_df = pd.concat([path_df] + fill_frames) if not path_df.empty else pd.concat(fill_frames)

        # Urutkan path berdasarkan level (Beginner→Intermediate→Expert→All Levels)
        if not path_df.empty:
            path_df = path_df.sort_values(COL["level"]).reset_index(drop=True)

        # Estimasi hari — gunakan .loc agar tidak trigger SettingWithCopyWarning
        anchor_df = anchor_df.copy()
        anchor_df.loc[:, "estimasi_hari"] = np.ceil(
            anchor_df[COL["duration"]] / (jam_per_hari * 60)
        ).astype(int)
        if not path_df.empty:
            path_df = path_df.copy()
            path_df.loc[:, "estimasi_hari"] = np.ceil(
                path_df[COL["duration"]] / (jam_per_hari * 60)
            ).astype(int)

        records_anchor = self._to_records(anchor_df)
        records_path   = self._to_records(path_df)

        # Pool lengkap untuk visualisasi scatter background
        pool_full = pool.copy()
        pool_full["estimasi_hari"] = np.ceil(
            pool_full[COL["duration"]] / (jam_per_hari * 60)
        ).astype(int)
        selected_idx = used_idx
        pool_full["is_selected"] = pool_full.index.isin(selected_idx)

        result = RecommendationResult(
            anchor=records_anchor[0],
            learning_path=records_path,
        )
        # Titik query KNN (median durasi pool = titik referensi yang dipakai _knn_top)
        q_duration = int(pool[COL["duration"]].median())
        q_est_days = int(np.ceil(q_duration / (jam_per_hari * 60)))

        result.pool_scatter = [
            {
                "x":        int(row[COL["duration"]]),
                "y":        int(row["estimasi_hari"]),
                "duration": int(row[COL["duration"]]),
                "level":    int(row[COL["level"]]),
                "title":    str(row.get(COL["title"], "-"))[:40],
                "selected": bool(row["is_selected"]),
            }
            for _, row in pool_full.iterrows()
        ]
        result.query_point = {"x": q_duration, "y": q_est_days}
        return result

    def _to_records(self, rec_df: pd.DataFrame) -> list[dict]:
        records = []
        for _, row in rec_df.reset_index(drop=True).iterrows():
            records.append({
                "title":            row.get(COL["title"], "-"),
                "lecturer":         row.get(COL["lecturer"], "-"),
                "topic":            self.code2topic.get(int(row[COL["topic"]]), row[COL["topic"]]),
                "level":            LEVEL_LABELS.get(int(row[COL["level"]]), "-"),
                "price":            int(row[COL["price"]]),
                "duration_minutes": int(row[COL["duration"]]),
                "estimated_days":   int(row["estimasi_hari"]),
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
