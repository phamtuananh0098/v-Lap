"""Persistent Project Manager, Auto-Resume Workspace State & Action History Engine for v-Lap.

Ensures projects NEVER reset when closing the app or shutting down Windows:
- Persists every opened/worked project into `%USERPROFILE%/.vlap/projects/<project_id>.json`
  plus a fast index `%USERPROFILE%/.vlap/projects/index.json` (atomic writes!).
- Restores exact clip list, ratings, decisions, notes, timestamped feedbacks, trim In/Out,
  Storyboard Timeline order, active tab, sort order, selected clip, and full Action History Log!
- Supports Undo stack for curation actions (Decision, Star Rating, Trim In/Out, Notes).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from core.models import ClipDecision, VideoAnalysisResult
from core.paths import get_app_data_dir


def get_projects_dir(create: bool = True) -> Path:
    d = get_app_data_dir(create=create) / "projects"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def project_id_for_folder(folder: Path) -> str:
    norm = str(folder.resolve()).lower()
    return hashlib.md5(norm.encode("utf-8", errors="ignore")).hexdigest()[:14]


@dataclass
class ActionLogEntry:
    """Single timestamped user operation recorded in a project's Action History Log."""

    timestamp: str              # ISO-like "2026-12-27 22:55:10"
    category: str               # Mở dự án | Chọn/Loại | Chấm sao | Cắt Trim | Ghi chú | Timeline | Âm thanh | Xuất file | Cloud | Kéo thả
    action: str                 # Short verb summary
    target: str = ""            # Clip filename or folder name
    details: str = ""           # Extra details (e.g. "0★ → 5★", "0.0s → 4.5s")
    undo_data: Dict[str, Any] = field(default_factory=dict)  # Optional reversible state

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ActionLogEntry":
        return cls(
            timestamp=str(d.get("timestamp", "")),
            category=str(d.get("category", "Chung")),
            action=str(d.get("action", "")),
            target=str(d.get("target", "")),
            details=str(d.get("details", "")),
            undo_data=dict(d.get("undo_data", {}) or {}),
        )


@dataclass
class ProjectSummary:
    """Lightweight metadata stored in projects/index.json for instant Project History browsing."""

    project_id: str
    name: str
    folder_path: str
    created_at: str
    last_opened_at: str
    last_modified_at: str
    pinned: bool = False
    total_clips: int = 0
    picked_count: int = 0
    rejected_count: int = 0
    starred_count: int = 0
    mono_count: int = 0
    sequence_count: int = 0
    total_size_mb: float = 0.0
    profiles_summary: str = ""
    cloud_synced_at: str = ""
    cloud_provider: str = ""
    cloud_remote_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ProjectSummary":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ProjectSnapshot:
    """Full persisted project workspace state (re-openable at any time with zero reset!)."""

    summary: ProjectSummary
    active_tab: str = "all"
    sort_by: str = "name"
    selected_clip_path: str = ""
    sequence_paths: List[str] = field(default_factory=list)
    extra_clip_paths: List[str] = field(default_factory=list)  # Clips dragged-and-dropped from outside folder
    clips_cache: List[Dict[str, Any]] = field(default_factory=list)
    action_history: List[ActionLogEntry] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "summary": self.summary.to_dict(),
            "active_tab": self.active_tab,
            "sort_by": self.sort_by,
            "selected_clip_path": self.selected_clip_path,
            "sequence_paths": list(self.sequence_paths),
            "extra_clip_paths": list(self.extra_clip_paths),
            "clips_cache": self.clips_cache,
            "action_history": [a.to_dict() for a in self.action_history[-1000:]],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ProjectSnapshot":
        return cls(
            summary=ProjectSummary.from_dict(d.get("summary", {})),
            active_tab=str(d.get("active_tab", "all")),
            sort_by=str(d.get("sort_by", "name")),
            selected_clip_path=str(d.get("selected_clip_path", "")),
            sequence_paths=list(d.get("sequence_paths", []) or []),
            extra_clip_paths=list(d.get("extra_clip_paths", []) or []),
            clips_cache=list(d.get("clips_cache", []) or []),
            action_history=[ActionLogEntry.from_dict(x) for x in (d.get("action_history", []) or [])],
        )


def _now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class ProjectManager:
    """Manages project history index, atomic workspace snapshots, and per-project action logs."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._dir = base_dir or get_projects_dir(create=True)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_file = self._dir / "index.json"

    def _project_file(self, project_id: str) -> Path:
        return self._dir / f"proj_{project_id}.json"

    def _load_index_raw(self) -> Dict[str, ProjectSummary]:
        if not self._index_file.exists():
            return {}
        try:
            raw = json.loads(self._index_file.read_text(encoding="utf-8"))
            out: Dict[str, ProjectSummary] = {}
            for pid, pdata in raw.get("projects", {}).items():
                out[pid] = ProjectSummary.from_dict(pdata)
            return out
        except Exception:
            return {}

    def _save_index_raw(self, index: Dict[str, ProjectSummary]) -> None:
        payload = {
            "version": 1,
            "updated_at": _now_str(),
            "projects": {pid: s.to_dict() for pid, s in index.items()},
        }
        _atomic_write_json(self._index_file, payload)

    def list_projects(self) -> List[ProjectSummary]:
        """Return all projects ordered by pinned first, then most recently worked."""
        items = list(self._load_index_raw().values())
        items.sort(key=lambda p: (0 if p.pinned else 1, p.last_opened_at or p.last_modified_at), reverse=False)
        # Keep pinned at top, and within each group sort newest first
        pinned = sorted([p for p in items if p.pinned], key=lambda x: x.last_opened_at or x.last_modified_at, reverse=True)
        normal = sorted([p for p in items if not p.pinned], key=lambda x: x.last_opened_at or x.last_modified_at, reverse=True)
        return pinned + normal

    def get_summary(self, project_id: str) -> Optional[ProjectSummary]:
        return self._load_index_raw().get(project_id)

    def load_snapshot(self, project_id: str) -> Optional[ProjectSnapshot]:
        pf = self._project_file(project_id)
        if not pf.exists():
            return None
        try:
            raw = json.loads(pf.read_text(encoding="utf-8"))
            return ProjectSnapshot.from_dict(raw)
        except Exception:
            return None

    def restore_clips_from_snapshot(self, snap: ProjectSnapshot) -> List[VideoAnalysisResult]:
        """Rebuild VideoAnalysisResult objects from snapshot (filtering out deleted files cleanly)."""
        clips: List[VideoAnalysisResult] = []
        for cdict in snap.clips_cache:
            try:
                res = VideoAnalysisResult.from_cache_dict(cdict)
                if res.file_path.exists():
                    clips.append(res)
            except Exception:
                continue
        return clips

    def save_project(
        self,
        folder: Path,
        clips: Sequence[VideoAnalysisResult],
        sequence_clips: Sequence[VideoAnalysisResult],
        action_history: Sequence[ActionLogEntry],
        active_tab: str = "all",
        sort_by: str = "name",
        selected_clip: Optional[VideoAnalysisResult] = None,
        project_name: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> ProjectSummary:
        """Atomically persist the complete active project state & update the project history index."""
        pid = project_id or project_id_for_folder(folder)
        index = self._load_index_raw()
        prev = index.get(pid)
        now = _now_str()

        # Compute crisp project statistics
        from collections import Counter

        prof_cnt = Counter(c.metadata.camera_profile.profile_name for c in clips)
        prof_str = ", ".join(f"{k} ({v})" for k, v in prof_cnt.most_common(3))
        total_mb = round(sum(max(0.0, c.metadata.file_size_mb) for c in clips), 1)

        summary = ProjectSummary(
            project_id=pid,
            name=(project_name or (prev.name if prev else "") or folder.name or str(folder)),
            folder_path=str(folder),
            created_at=prev.created_at if prev else now,
            last_opened_at=now,
            last_modified_at=now,
            pinned=prev.pinned if prev else False,
            total_clips=len(clips),
            picked_count=sum(1 for c in clips if c.decision == ClipDecision.PICKED),
            rejected_count=sum(1 for c in clips if c.decision == ClipDecision.REJECTED),
            starred_count=sum(1 for c in clips if c.rating > 0),
            mono_count=sum(1 for c in clips if c.needs_stereo_fix),
            sequence_count=len(sequence_clips),
            total_size_mb=total_mb,
            profiles_summary=prof_str,
            cloud_synced_at=prev.cloud_synced_at if prev else "",
            cloud_provider=prev.cloud_provider if prev else "",
            cloud_remote_path=prev.cloud_remote_path if prev else "",
        )

        # Track clips dragged-and-dropped from outside the base folder
        folder_res = str(folder.resolve()).lower()
        extras: List[str] = []
        for c in clips:
            try:
                if not str(c.file_path.resolve()).lower().startswith(folder_res):
                    extras.append(str(c.file_path))
            except Exception:
                pass

        snap = ProjectSnapshot(
            summary=summary,
            active_tab=active_tab,
            sort_by=sort_by,
            selected_clip_path=str(selected_clip.file_path) if selected_clip else "",
            sequence_paths=[str(c.file_path) for c in sequence_clips],
            extra_clip_paths=extras,
            clips_cache=[c.to_cache_dict() for c in clips],
            action_history=list(action_history)[-1000:],
        )

        _atomic_write_json(self._project_file(pid), snap.to_dict())
        index[pid] = summary
        self._save_index_raw(index)
        return summary

    def rename_project(self, project_id: str, new_name: str) -> bool:
        new_name = new_name.strip()
        if not new_name:
            return False
        index = self._load_index_raw()
        if project_id not in index:
            return False
        index[project_id].name = new_name
        self._save_index_raw(index)
        snap = self.load_snapshot(project_id)
        if snap:
            snap.summary.name = new_name
            _atomic_write_json(self._project_file(project_id), snap.to_dict())
        return True

    def toggle_pin(self, project_id: str) -> bool:
        index = self._load_index_raw()
        if project_id not in index:
            return False
        index[project_id].pinned = not index[project_id].pinned
        self._save_index_raw(index)
        snap = self.load_snapshot(project_id)
        if snap:
            snap.summary.pinned = index[project_id].pinned
            _atomic_write_json(self._project_file(project_id), snap.to_dict())
        return index[project_id].pinned

    def mark_cloud_synced(self, project_id: str, provider: str, remote_path: str) -> None:
        index = self._load_index_raw()
        now = _now_str()
        if project_id in index:
            index[project_id].cloud_synced_at = now
            index[project_id].cloud_provider = provider
            index[project_id].cloud_remote_path = remote_path
            self._save_index_raw(index)
        snap = self.load_snapshot(project_id)
        if snap:
            snap.summary.cloud_synced_at = now
            snap.summary.cloud_provider = provider
            snap.summary.cloud_remote_path = remote_path
            _atomic_write_json(self._project_file(project_id), snap.to_dict())

    def remove_project_from_history(self, project_id: str) -> bool:
        """Remove a project entry & snapshot from v-Lap history (NEVER touches user's video files!)."""
        index = self._load_index_raw()
        if project_id not in index:
            return False
        del index[project_id]
        self._save_index_raw(index)
        pf = self._project_file(project_id)
        try:
            pf.unlink(missing_ok=True)
        except Exception:
            pass
        return True

    def project_snapshot_file(self, project_id: str) -> Path:
        return self._project_file(project_id)

    @staticmethod
    def make_log_entry(
        category: str,
        action: str,
        target: str = "",
        details: str = "",
        undo_data: Optional[Dict[str, Any]] = None,
    ) -> ActionLogEntry:
        return ActionLogEntry(
            timestamp=_now_str(),
            category=category,
            action=action,
            target=target,
            details=details,
            undo_data=dict(undo_data or {}),
        )

    @staticmethod
    def export_action_history_csv(entries: Sequence[ActionLogEntry], out_path: Path) -> None:
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Thời gian", "Danh mục", "Thao tác", "Đối tượng", "Chi tiết"])
            for e in entries:
                w.writerow([e.timestamp, e.category, e.action, e.target, e.details])
