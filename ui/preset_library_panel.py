"""Folder-Organized Personal Preset & LUT Collection Tree Panel for v-Lap V1.1.

Supports:
- Built-in 19 Camera Film Simulations folder
- Custom user folders for personal `.xmp` (Lightroom/ACR), `.cube` / `.3dl` (3D LUTs),
  `.costyle` (Capture One Styles), and `.json` (v-Lap Recipes)
- Multi-file import into chosen/new folder or auto-categorized by format
- Full directory import preserving subfolder structure
- Live LUT Intensity (0–100%) slider for stacked `.cube`/`.3dl` LUTs
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.capture_one_grade import CAMERA_FILM_PRESETS, CaptureOneGrade
from core.preset_library import (
    LUT_EXTS,
    LoadedCubeLUT,
    PresetEntry,
    create_library_folder,
    delete_library_folder,
    delete_preset_file,
    get_preset_library_root,
    import_preset_directory,
    import_preset_files,
    list_library_folders,
    load_grade_from_entry,
    load_lut_file,
    scan_user_library,
)


class PresetLibraryPanel(QWidget):
    """Folder-tree browser for personal .xmp, .cube, .3dl, .costyle, .json presets & built-in 19 camera films."""

    grade_selected = Signal(object, str)          # (CaptureOneGrade, display_name)
    lut_selected = Signal(object, float)          # (Optional[LoadedCubeLUT], strength 0..1)
    lut_strength_changed = Signal(float)          # 0..1

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._active_lut: Optional[LoadedCubeLUT] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(6)

        # Search bar
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("🔍 Tìm preset, .xmp, .cube, máy ảnh...")
        self.ed_search.textChanged.connect(self.refresh_tree)
        lay.addWidget(self.ed_search)

        # Import & Folder Action Buttons
        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(4)
        self.btn_add_files = QPushButton("+ Thêm .xmp/.cube")
        self.btn_add_files.setObjectName("PrimaryBtn")
        self.btn_add_files.setToolTip("Thêm 1 hoặc nhiều file .xmp, .cube, .3dl, .costyle, .json vào thư mục chọn")
        self.btn_add_files.clicked.connect(lambda: self._import_files_dialog(None))

        self.btn_add_dir = QPushButton("📂 Nhập thư mục")
        self.btn_add_dir.setToolTip("Nhập nguyên thư mục chứa bộ sưu tập LUT / Preset (giữ cấu trúc thư mục con)")
        self.btn_add_dir.clicked.connect(self._import_directory_dialog)
        btn_row1.addWidget(self.btn_add_files, 1)
        btn_row1.addWidget(self.btn_add_dir, 1)
        lay.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(4)
        self.btn_new_folder = QPushButton("📁 + Thư mục mới")
        self.btn_new_folder.clicked.connect(self._create_new_folder)
        self.btn_delete = QPushButton("🗑 Xóa")
        self.btn_delete.clicked.connect(self._delete_selected)
        self.btn_open_dir = QPushButton("↗ Mở kho")
        self.btn_open_dir.setToolTip("Mở thư mục lưu bộ sưu tập Preset/LUT trên Windows Explorer")
        self.btn_open_dir.clicked.connect(self._open_library_folder)
        btn_row2.addWidget(self.btn_new_folder, 1)
        btn_row2.addWidget(self.btn_delete)
        btn_row2.addWidget(self.btn_open_dir)
        lay.addLayout(btn_row2)

        # Organized Folder Tree
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.setStyleSheet(
            "QTreeWidget { background:#0E1015; border:1px solid #262B36; border-radius:6px; font-size:11px; }"
            "QTreeWidget::item { padding:4px 2px; }"
            "QTreeWidget::item:selected { background:#1E3A8A; color:#FFFFFF; }"
        )
        lay.addWidget(self.tree, 1)

        # Active Personal 3D LUT Control Box
        lut_box = QFrame()
        lut_box.setStyleSheet("background:#151822; border:1px solid #2B3345; border-radius:6px;")
        lb_lay = QVBoxLayout(lut_box)
        lb_lay.setContentsMargins(7, 5, 7, 5)
        lb_lay.setSpacing(4)

        top_l = QHBoxLayout()
        self.lbl_active_lut = QLabel("3D LUT cá nhân: Chưa bật")
        self.lbl_active_lut.setStyleSheet("color:#9CA3AF; font-size:10px; font-weight:600; border:none;")
        self.btn_clear_lut = QPushButton("✕ Tắt LUT")
        self.btn_clear_lut.setFixedHeight(20)
        self.btn_clear_lut.setStyleSheet("font-size:10px; padding:1px 6px;")
        self.btn_clear_lut.setEnabled(False)
        self.btn_clear_lut.clicked.connect(self.clear_active_lut)
        top_l.addWidget(self.lbl_active_lut, 1)
        top_l.addWidget(self.btn_clear_lut)
        lb_lay.addLayout(top_l)

        sl_row = QHBoxLayout()
        lbl_i = QLabel("Cường độ LUT:")
        lbl_i.setStyleSheet("color:#D1D5DB; font-size:10px; border:none;")
        self.sl_lut_str = QSlider(Qt.Horizontal)
        self.sl_lut_str.setRange(0, 100)
        self.sl_lut_str.setValue(100)
        self.sl_lut_str.setEnabled(False)
        self.sl_lut_str.valueChanged.connect(self._on_lut_strength_changed)
        self.lbl_lut_pct = QLabel("100%")
        self.lbl_lut_pct.setFixedWidth(34)
        self.lbl_lut_pct.setAlignment(Qt.AlignRight)
        self.lbl_lut_pct.setStyleSheet("color:#38BDF8; font-size:10px; font-weight:700; border:none;")
        sl_row.addWidget(lbl_i)
        sl_row.addWidget(self.sl_lut_str, 1)
        sl_row.addWidget(self.lbl_lut_pct)
        lb_lay.addLayout(sl_row)
        lay.addWidget(lut_box)

        self.refresh_tree()

    def active_lut(self) -> Optional[LoadedCubeLUT]:
        return self._active_lut

    def active_lut_strength(self) -> float:
        return self.sl_lut_str.value() / 100.0

    def clear_active_lut(self) -> None:
        self._active_lut = None
        self.lbl_active_lut.setText("3D LUT cá nhân: Chưa bật")
        self.lbl_active_lut.setStyleSheet("color:#9CA3AF; font-size:10px; font-weight:600; border:none;")
        self.btn_clear_lut.setEnabled(False)
        self.sl_lut_str.setEnabled(False)
        self.lut_selected.emit(None, 0.0)

    def _on_lut_strength_changed(self, val: int) -> None:
        self.lbl_lut_pct.setText(f"{val}%")
        self.lut_strength_changed.emit(val / 100.0)

    def refresh_tree(self) -> None:
        q = self.ed_search.text().strip().lower()
        self.tree.clear()

        # 1. Built-in 19 Camera Film Simulations Folder
        builtin_root = QTreeWidgetItem([f"🎞 19 Máy Ảnh & Film (Mặc định)"])
        builtin_root.setData(0, Qt.UserRole, ("folder_builtin", "builtin"))
        builtin_matches = 0
        for name in CAMERA_FILM_PRESETS.keys():
            if q and q not in name.lower():
                continue
            entry = PresetEntry(name=name, folder="builtin", kind="builtin")
            child = QTreeWidgetItem([f"[FILM]  {name}"])
            child.setData(0, Qt.UserRole, ("entry", entry))
            builtin_root.addChild(child)
            builtin_matches += 1
        if builtin_matches > 0 or not q:
            builtin_root.setText(0, f"🎞 19 Máy Ảnh & Film ({builtin_matches})")
            self.tree.addTopLevelItem(builtin_root)
            builtin_root.setExpanded(not bool(q) or builtin_matches > 0)

        # 2. User-Organized Folders (~/.vlap/preset_library/<Folder>/)
        user_lib = scan_user_library()
        for folder_name, entries in user_lib.items():
            matched_entries = [e for e in entries if (not q or q in e.name.lower() or q in folder_name.lower() or q in e.kind)]
            if q and not matched_entries:
                continue
            f_item = QTreeWidgetItem([f"📁 {folder_name} ({len(matched_entries)})"])
            f_item.setData(0, Qt.UserRole, ("folder_user", folder_name))
            for e in matched_entries:
                child = QTreeWidgetItem([f"[{e.badge}]  {e.name}"])
                child.setData(0, Qt.UserRole, ("entry", e))
                f_item.addChild(child)
            self.tree.addTopLevelItem(f_item)
            f_item.setExpanded(len(matched_entries) > 0)

    def _selected_user_folder(self) -> Optional[str]:
        cur = self.tree.currentItem()
        if not cur:
            return None
        meta = cur.data(0, Qt.UserRole)
        if not meta:
            return None
        kind, payload = meta
        if kind == "folder_user":
            return str(payload)
        if kind == "entry" and isinstance(payload, PresetEntry) and payload.kind != "builtin":
            return payload.folder
        return None

    def _choose_target_folder(self, preselected: Optional[str] = None) -> Optional[str]:
        folders = list_library_folders()
        choices = ["(Tự phân loại theo đuôi .cube / .xmp / .costyle)"] + folders + ["+ Tạo thư mục mới..."]
        default_idx = 0
        if preselected and preselected in folders:
            default_idx = folders.index(preselected) + 1
        chosen, ok = QInputDialog.getItem(
            self, "Chọn thư mục phân loại Preset / LUT", "Lưu các file thêm vào thư mục nào?", choices, default_idx, False
        )
        if not ok:
            return None
        if chosen.startswith("(Tự phân loại"):
            return ""
        if chosen == "+ Tạo thư mục mới...":
            new_name, ok2 = QInputDialog.getText(self, "Tạo thư mục mới", "Tên thư mục bộ sưu tập (VD: Wedding_LUTs, Fuji_XMP):")
            if not ok2 or not new_name.strip():
                return None
            create_library_folder(new_name.strip())
            return new_name.strip()
        return chosen

    def _import_files_dialog(self, preset_folder: Optional[str]) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn các file Preset / LUT cá nhân (.xmp, .cube, .3dl, .costyle, .json)",
            str(Path.home()),
            "Tất cả Preset & LUT (*.xmp *.cube *.3dl *.costyle *.json);;3D LUT (*.cube *.3dl);;Lightroom Preset (*.xmp);;Capture One Style (*.costyle);;v-Lap Recipe (*.json)",
        )
        if not files:
            return
        folder = preset_folder if preset_folder is not None else self._choose_target_folder(self._selected_user_folder())
        if folder is None:
            return
        added, errs = import_preset_files([Path(f) for f in files], target_folder=(folder or None))
        self.refresh_tree()
        msg = f"Đã thêm {added} preset / LUT vào bộ sưu tập!"
        if errs:
            msg += "\n\nLưu ý:\n• " + "\n• ".join(errs[:5])
        QMessageBox.information(self, "Nhập Preset / LUT thành công", msg)

    def _import_directory_dialog(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa bộ sưu tập .xmp / .cube / .costyle", str(Path.home()))
        if not chosen:
            return
        src_dir = Path(chosen)
        added, errs = import_preset_directory(src_dir)
        self.refresh_tree()
        QMessageBox.information(
            self,
            "Nhập thư mục hoàn tất",
            f"Đã nhập {added} file Preset / LUT từ '{src_dir.name}' (tự phân loại theo cấu trúc thư mục con)!"
            + (f"\nLỗi: {len(errs)}" if errs else ""),
        )

    def _create_new_folder(self) -> None:
        name, ok = QInputDialog.getText(self, "Tạo thư mục bộ sưu tập mới", "Tên thư mục (VD: Sony_SLog3_LUTs, Kodak_XMP, Cuoi_2026):")
        if not ok or not name.strip():
            return
        create_library_folder(name.strip())
        self.refresh_tree()

    def _delete_selected(self) -> None:
        cur = self.tree.currentItem()
        if not cur:
            return
        meta = cur.data(0, Qt.UserRole)
        if not meta:
            return
        kind, payload = meta
        if kind == "folder_builtin" or (kind == "entry" and payload.kind == "builtin"):
            QMessageBox.information(self, "Mặc định hệ thống", "Không thể xóa bộ 19 máy ảnh/film mặc định.")
            return
        if kind == "folder_user":
            ans = QMessageBox.warning(
                self, "Xóa thư mục bộ sưu tập", f"Xóa thư mục '{payload}' và toàn bộ preset bên trong?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if ans == QMessageBox.Yes:
                delete_library_folder(str(payload))
                self.refresh_tree()
        elif kind == "entry" and isinstance(payload, PresetEntry):
            ans = QMessageBox.question(self, "Xóa Preset / LUT", f"Xóa '{payload.name}' khỏi thư mục '{payload.folder}'?")
            if ans == QMessageBox.Yes:
                if self._active_lut and payload.file_path and self._active_lut.path == payload.file_path:
                    self.clear_active_lut()
                delete_preset_file(payload)
                self.refresh_tree()

    def _open_library_folder(self) -> None:
        root = get_preset_library_root(create=True)
        if os.name == "nt":
            subprocess.Popen(["explorer", str(root)])

    def _on_context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        menu = QMenu(self)
        a_new = menu.addAction("📁 Tạo thư mục mới...")
        folder = self._selected_user_folder()
        a_imp = menu.addAction(f"+ Thêm file vào '{folder}'..." if folder else "+ Thêm file (.xmp/.cube/.costyle)...")
        a_dir = menu.addAction("📂 Nhập nguyên thư mục LUT/Preset...")
        a_del = None
        if item:
            meta = item.data(0, Qt.UserRole)
            if meta and meta[0] in ("folder_user", "entry"):
                menu.addSeparator()
                a_del = menu.addAction("🗑 Xóa mục đang chọn")
        chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
        if chosen == a_new:
            self._create_new_folder()
        elif chosen == a_imp:
            self._import_files_dialog(folder)
        elif chosen == a_dir:
            self._import_directory_dialog()
        elif a_del and chosen == a_del:
            self._delete_selected()

    def _on_item_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        meta = item.data(0, Qt.UserRole)
        if not meta or meta[0] != "entry":
            return
        entry: PresetEntry = meta[1]

        # Built-in 19 Camera Film Simulations
        if entry.kind == "builtin":
            if entry.name in CAMERA_FILM_PRESETS:
                g = CaptureOneGrade.from_dict(CAMERA_FILM_PRESETS[entry.name].to_dict())
                self.grade_selected.emit(g, entry.name)
            return

        # Personal 3D/1D LUT (.cube / .3dl)
        if f".{entry.kind}" in LUT_EXTS and entry.file_path:
            try:
                lut = load_lut_file(entry.file_path)
                self._active_lut = lut
                self.lbl_active_lut.setText(f"LUT: {lut.title} ({lut.size}{'³' if lut.is_3d else 'D'})")
                self.lbl_active_lut.setStyleSheet("color:#34D399; font-size:10px; font-weight:700; border:none;")
                self.btn_clear_lut.setEnabled(True)
                self.sl_lut_str.setEnabled(True)
                self.lut_selected.emit(lut, self.active_lut_strength())
            except Exception as exc:
                QMessageBox.warning(self, "Lỗi đọc file LUT", f"Không thể nạp '{entry.name}':\n{exc}")
            return

        # Personal Lightroom (.xmp), Capture One (.costyle), or v-Lap (.json)
        try:
            grade = load_grade_from_entry(entry)
            if grade is not None:
                self.grade_selected.emit(grade, f"[{entry.badge}] {entry.name}")
        except Exception as exc:
            QMessageBox.warning(self, "Lỗi đọc Preset", f"Không thể phân tích '{entry.name}':\n{exc}")
