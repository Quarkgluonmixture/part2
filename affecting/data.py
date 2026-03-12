from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


FILE_PATTERN = re.compile(r"^([CP]\d+)([ND])\.mat$")


@dataclass(frozen=True)
class FileMeta:
    path: Path
    file_name: str
    subject_id: str
    condition: str
    subject_type: str


@dataclass(frozen=True)
class WindowRecord:
    subject_id: str
    subject_type: str
    file_name: str
    file_path: str
    window_start: int
    window_end: int
    label: int
    activity: int


def parse_file_name(file_name: str) -> tuple[str, str, str]:
    match = FILE_PATTERN.match(file_name)
    if not match:
        raise ValueError(f"Unexpected file name format: {file_name}")
    subject_id, condition = match.groups()
    subject_type = "C" if subject_id.startswith("C") else "P"
    return subject_id, condition, subject_type


class DataRepository:
    def __init__(self, roots: Iterable[str | Path]) -> None:
        self.roots = [Path(root) for root in roots]
        self._cache: dict[Path, np.ndarray] = {}
        self._file_by_name: dict[str, FileMeta] = {}

    def discover_files(self) -> list[FileMeta]:
        files: list[FileMeta] = []
        for root in self.roots:
            if not root.exists():
                raise FileNotFoundError(f"Data root does not exist: {root}")
            for path in sorted(root.glob("*.mat")):
                subject_id, condition, subject_type = parse_file_name(path.name)
                meta = FileMeta(
                    path=path,
                    file_name=path.name,
                    subject_id=subject_id,
                    condition=condition,
                    subject_type=subject_type,
                )
                files.append(meta)
                self._file_by_name[path.name] = meta
        if not files:
            raise RuntimeError("No .mat files found in data roots")
        return files

    def get_file_meta(self, file_name: str) -> FileMeta:
        if file_name not in self._file_by_name:
            raise KeyError(f"Unknown file name: {file_name}")
        return self._file_by_name[file_name]

    def load_array(self, file_path: str | Path) -> np.ndarray:
        path = Path(file_path)
        if path not in self._cache:
            mat = sio.loadmat(path)
            if "data" not in mat:
                raise KeyError(f"No 'data' matrix in file: {path}")
            arr = np.asarray(mat["data"], dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] < 70:
                raise ValueError(f"Expected matrix with >=70 columns, got {arr.shape} in {path}")
            self._cache[path] = arr
        return self._cache[path]

    def compute_feature_stats(self, subject_ids: set[str], files: list[FileMeta]) -> tuple[np.ndarray, np.ndarray]:
        total_count = 0
        sum_vec = np.zeros(70, dtype=np.float64)
        sq_sum_vec = np.zeros(70, dtype=np.float64)

        selected_files = [f for f in files if f.subject_id in subject_ids]
        if not selected_files:
            raise RuntimeError("No files selected for computing feature stats")

        for meta in selected_files:
            arr = self.load_array(meta.path)
            x = arr[:, :70].astype(np.float64)
            total_count += x.shape[0]
            sum_vec += x.sum(axis=0)
            sq_sum_vec += np.square(x).sum(axis=0)

        mean = sum_vec / max(total_count, 1)
        var = (sq_sum_vec / max(total_count, 1)) - np.square(mean)
        var = np.maximum(var, 1e-8)
        std = np.sqrt(var)
        return mean.astype(np.float32), std.astype(np.float32)


def _mode_int(values: np.ndarray) -> int:
    unique, counts = np.unique(values.astype(int), return_counts=True)
    return int(unique[np.argmax(counts)])


def build_window_records(
    repository: DataRepository,
    files: list[FileMeta],
    window_size: int,
    stride: int,
    label_ratio: float,
    inference: bool = False,
    max_windows_per_file: int | None = None,
) -> list[WindowRecord]:
    records: list[WindowRecord] = []

    for meta in files:
        arr = repository.load_array(meta.path)
        n_frames = arr.shape[0]
        if n_frames < window_size:
            continue

        activities = arr[:, 70].astype(np.int32) if arr.shape[1] > 70 else np.zeros(n_frames, dtype=np.int32)
        frame_labels = arr[:, 72].astype(np.int32) if arr.shape[1] > 72 else np.zeros(n_frames, dtype=np.int32)

        starts = range(0, n_frames - window_size + 1, stride)
        if max_windows_per_file is not None:
            starts = list(starts)[:max_windows_per_file]

        for start in starts:
            end = start + window_size
            if inference:
                label = -1
            else:
                label = int(np.mean(frame_labels[start:end]) >= label_ratio)
            activity = _mode_int(activities[start:end])

            records.append(
                WindowRecord(
                    subject_id=meta.subject_id,
                    subject_type=meta.subject_type,
                    file_name=meta.file_name,
                    file_path=str(meta.path),
                    window_start=int(start),
                    window_end=int(end),
                    label=label,
                    activity=activity,
                )
            )

    if not records:
        raise RuntimeError("No windows were created; check window size/stride and data")
    return records


def loso_subjects(records: list[WindowRecord]) -> list[str]:
    return sorted({r.subject_id for r in records})


def split_train_test_records(records: list[WindowRecord], test_subject: str) -> tuple[list[WindowRecord], list[WindowRecord]]:
    train_records = [r for r in records if r.subject_id != test_subject]
    test_records = [r for r in records if r.subject_id == test_subject]
    if not train_records:
        raise RuntimeError(f"No training records remain for fold with test subject: {test_subject}")
    if not test_records:
        raise RuntimeError(f"No test records for subject: {test_subject}")
    return train_records, test_records


def split_train_val_subjects(
    train_subjects: list[str],
    seed: int,
    val_ratio: float,
    min_subjects: int,
) -> list[str]:
    if len(train_subjects) <= 1:
        return []

    rng = np.random.default_rng(seed)
    shuffled = list(train_subjects)
    rng.shuffle(shuffled)

    target_val = max(min_subjects, int(round(len(train_subjects) * val_ratio)))
    target_val = max(1, min(target_val, len(train_subjects) - 1))

    controls = [s for s in shuffled if s.startswith("C")]
    patients = [s for s in shuffled if s.startswith("P")]

    selected: list[str] = []
    if controls and patients and target_val >= 2:
        selected.append(controls[0])
        selected.append(patients[0])

    for sid in shuffled:
        if len(selected) >= target_val:
            break
        if sid not in selected:
            selected.append(sid)

    return sorted(selected)


class WindowDataset(Dataset):
    def __init__(
        self,
        repository: DataRepository,
        records: list[WindowRecord],
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
    ) -> None:
        self.repository = repository
        self.records = records
        self.feature_mean = feature_mean.astype(np.float32)
        self.feature_std = feature_std.astype(np.float32)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, object]:
        record = self.records[idx]
        arr = self.repository.load_array(record.file_path)
        x = arr[record.window_start : record.window_end, :70].astype(np.float32)
        x = (x - self.feature_mean) / self.feature_std

        return {
            "x": torch.from_numpy(x),
            "y": torch.tensor(record.label, dtype=torch.float32),
            "subject_id": record.subject_id,
            "subject_type": record.subject_type,
            "file_name": record.file_name,
            "window_start": record.window_start,
            "window_end": record.window_end,
            "activity": record.activity,
        }


def window_collate_fn(batch: list[dict[str, object]]) -> tuple[torch.Tensor, torch.Tensor, dict[str, list[object]]]:
    x = torch.stack([item["x"] for item in batch])
    y = torch.stack([item["y"] for item in batch])
    meta = {
        "subject_id": [item["subject_id"] for item in batch],
        "subject_type": [item["subject_type"] for item in batch],
        "file_name": [item["file_name"] for item in batch],
        "window_start": [item["window_start"] for item in batch],
        "window_end": [item["window_end"] for item in batch],
        "activity": [item["activity"] for item in batch],
    }
    return x, y, meta
