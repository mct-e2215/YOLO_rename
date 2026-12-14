"""YOLO画像・ラベルの安全な一括リネームGUI (Windows / Tkinter)."""

from __future__ import annotations

import math
import json
import os
import queue
import random
import re
import shutil
import threading
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Iterable

from PIL import Image, ImageDraw, ImageFont, ImageTk


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PREVIEW_SIZE = (480, 300)
TABLE_PAGE_SIZE = 100
ISSUE_PAGE_SIZE = 100
DEFAULT_SETTINGS = {
    "image_dir": "",
    "label_dir": "",
    "output_dir": "",
    "output_folder_name": "renamed_dataset",
    "image_only": "0",
    "prefix": "dataset",
    "start_number": "1",
    "digits": "3",
}


def settings_file_path() -> Path:
    """Use the Windows per-user local app data directory for saved preferences."""
    app_data = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    base = Path(app_data) if app_data else Path.cwd()
    return base / "YOLO_rename" / "settings.json"


def load_settings(path: Path | None = None) -> dict[str, str]:
    settings = dict(DEFAULT_SETTINGS)
    try:
        raw = json.loads((path or settings_file_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return settings
    if not isinstance(raw, dict):
        return settings
    for key, default in DEFAULT_SETTINGS.items():
        value = raw.get(key, default)
        if isinstance(value, str):
            settings[key] = value
        elif isinstance(value, int) and not isinstance(value, bool):
            settings[key] = str(value)
    return settings


def save_settings(values: dict[str, object], path: Path | None = None) -> None:
    target = path or settings_file_path()
    settings = {key: str(values.get(key, default)) for key, default in DEFAULT_SETTINGS.items()}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


@dataclass(frozen=True)
class LabelBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass(frozen=True)
class FileIssue:
    files: tuple[Path, ...]
    reason: str


@dataclass(frozen=True)
class PairPlan:
    image: Path
    label: Path | None
    new_stem: str
    boxes: tuple[LabelBox, ...]


@dataclass
class ProcessingPlan:
    image_dir: Path
    label_dir: Path | None
    output_dir: Path
    output_folder_name: str
    prefix: str
    start_number: int
    digits: int
    pairs: list[PairPlan] = field(default_factory=list)
    issues: list[FileIssue] = field(default_factory=list)
    source_file_count: int = 0
    output_block_reason: str = ""

    @property
    def dataset_dir(self) -> Path:
        return self.output_dir / self.output_folder_name

    @property
    def warning_file_count(self) -> int:
        return len({path for issue in self.issues for path in issue.files})

    @property
    def skipped_file_count(self) -> int:
        return self.warning_file_count


@dataclass
class CopyResult:
    image_count: int = 0
    label_count: int = 0
    warning_count: int = 0
    skipped_count: int = 0
    error_count: int = 0
    issues: list[FileIssue] = field(default_factory=list)


def _sorted_files(folder: Path, predicate: Callable[[Path], bool]) -> list[Path]:
    try:
        return sorted(
            (entry for entry in folder.iterdir() if entry.is_file() and predicate(entry)),
            key=lambda path: (path.name.casefold(), path.name),
        )
    except OSError as exc:
        raise ValueError(f"フォルダを読み込めません: {folder}\n{exc}") from exc


def _parse_yolo_label(path: Path) -> tuple[LabelBox, ...]:
    """Read and validate standard five-column normalized YOLO boxes."""
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("UTF-8形式で読み取れません") from exc
    except OSError as exc:
        raise ValueError(f"ラベルを読み込めません: {exc}") from exc

    boxes: list[LabelBox] = []
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{line_number}行目: 5項目の物体検出形式ではありません")
        if not re.fullmatch(r"\+?\d+", fields[0]):
            raise ValueError(f"{line_number}行目: class_idは0以上の整数にしてください")
        try:
            class_id = int(fields[0], 10)
        except ValueError as exc:
            raise ValueError(f"{line_number}行目: class_idは0以上の整数にしてください") from exc
        if class_id < 0:
            raise ValueError(f"{line_number}行目: class_idは0以上の整数にしてください")
        try:
            x_center, y_center, width, height = (float(value) for value in fields[1:])
        except ValueError as exc:
            raise ValueError(f"{line_number}行目: 座標と幅・高さは数値にしてください") from exc
        if not all(math.isfinite(value) for value in (x_center, y_center, width, height)):
            raise ValueError(f"{line_number}行目: 数値にNaNまたは無限大は使えません")
        if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
            raise ValueError(f"{line_number}行目: 中心座標は0から1の範囲にしてください")
        if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
            raise ValueError(f"{line_number}行目: 幅・高さは0より大きく1以下にしてください")
        tolerance = 1e-9
        if (x_center - width / 2 < -tolerance or x_center + width / 2 > 1 + tolerance
                or y_center - height / 2 < -tolerance or y_center + height / 2 > 1 + tolerance):
            raise ValueError(f"{line_number}行目: バウンディングボックスが画像の範囲外です")
        boxes.append(LabelBox(class_id, x_center, y_center, width, height))
    return tuple(boxes)


def _check_image(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as exc:
        raise ValueError(f"画像を読み込めません: {exc}") from exc


def _validate_prefix(prefix: str) -> str:
    prefix = prefix.strip()
    if not prefix:
        raise ValueError("接頭部分を入力してください。")
    invalid = '<>:/\\|?*"'
    if any(character in invalid or ord(character) < 32 for character in prefix):
        raise ValueError('接頭部分には \\ / : * ? " < > | を使えません。')
    if prefix.endswith((".", " ")):
        raise ValueError("接頭部分の末尾にピリオドや空白は使えません。")
    return prefix


def _validate_folder_name(folder_name: str) -> str:
    folder_name = folder_name.strip()
    if not folder_name:
        raise ValueError("作成するフォルダ名を入力してください。")
    invalid = '<>:/\\|?*"'
    if any(character in invalid or ord(character) < 32 for character in folder_name):
        raise ValueError('フォルダ名には \\ / : * ? " < > | を使えません。')
    if folder_name in {".", ".."} or folder_name.endswith((".", " ")):
        raise ValueError("フォルダ名に「.」「..」や末尾のピリオド・空白は使えません。")
    device_name = folder_name.split(".", 1)[0].upper()
    if device_name in {"CON", "PRN", "AUX", "NUL"} or re.fullmatch(r"(?:COM|LPT)[1-9]", device_name):
        raise ValueError("Windowsで予約されているフォルダ名は使えません。")
    return folder_name


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def build_plan(
    image_dir: Path,
    label_dir: Path | None,
    output_dir: Path,
    prefix: str,
    start_number: int,
    digits: int,
    output_folder_name: str = "renamed_dataset",
) -> ProcessingPlan:
    """Scan inputs, pair by basename and validate labels before showing review."""
    image_dir = image_dir.expanduser().resolve()
    if label_dir is not None:
        label_dir = label_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_folder_name = _validate_folder_name(output_folder_name)
    dataset_dir = output_dir / output_folder_name
    if not image_dir.is_dir():
        raise ValueError(f"画像フォルダが見つかりません:\n{image_dir}")
    if label_dir is not None and not label_dir.is_dir():
        raise ValueError(f"ラベルフォルダが見つかりません:\n{label_dir}")
    prefix = _validate_prefix(prefix)
    if start_number < 0:
        raise ValueError("最初の番号は0以上にしてください。")
    if not (1 <= digits <= 12):
        raise ValueError("桁数は1から12の範囲にしてください。")
    source_dirs = (image_dir,) if label_dir is None else (image_dir, label_dir)
    if any(_is_within(dataset_dir, source_dir) or _is_within(source_dir, dataset_dir) for source_dir in source_dirs):
        raise ValueError("作成フォルダが画像フォルダまたはラベルフォルダと重なっています。別の出力先を指定してください。")

    plan = ProcessingPlan(image_dir, label_dir, output_dir, output_folder_name, prefix, start_number, digits)
    images = _sorted_files(image_dir, lambda path: path.suffix.casefold() in IMAGE_EXTENSIONS)
    labels = _sorted_files(label_dir, lambda path: path.suffix.casefold() == ".txt") if label_dir is not None else []
    plan.source_file_count = len(images) + len(labels)

    if label_dir is None:
        accepted: list[tuple[Path, Path | None, tuple[LabelBox, ...]]] = []
        for image in images:
            try:
                _check_image(image)
            except ValueError as exc:
                plan.issues.append(FileIssue((image,), str(exc)))
                continue
            accepted.append((image, None, ()))
    else:
        image_groups: dict[str, list[Path]] = {}
        label_groups: dict[str, list[Path]] = {}
        for path in images:
            image_groups.setdefault(path.stem.casefold(), []).append(path)
        for path in labels:
            label_groups.setdefault(path.stem.casefold(), []).append(path)

        consumed_label_keys: set[str] = set()
        accepted = []
        for key, group in image_groups.items():
            image_label_group = label_groups.get(key, [])
            if len(group) > 1:
                affected = tuple(group + image_label_group)
                plan.issues.append(FileIssue(affected, "同じbasenameの画像が複数あります。対応を特定できないため出力しません。"))
                if image_label_group:
                    consumed_label_keys.add(key)
                continue
            image = group[0]
            if not image_label_group:
                plan.issues.append(FileIssue((image,), "対応するラベルファイルがありません。"))
                continue
            if len(image_label_group) > 1:
                plan.issues.append(FileIssue(tuple([image] + image_label_group), "同じbasenameのラベルが複数あります。対応を特定できないため出力しません。"))
                consumed_label_keys.add(key)
                continue
            label = image_label_group[0]
            consumed_label_keys.add(key)
            try:
                _check_image(image)
                boxes = _parse_yolo_label(label)
            except ValueError as exc:
                plan.issues.append(FileIssue((image, label), str(exc)))
                continue
            accepted.append((image, label, boxes))

        for key, group in label_groups.items():
            if key not in consumed_label_keys:
                plan.issues.append(FileIssue(tuple(group), "対応する画像ファイルがありません。"))

    if dataset_dir.exists():
        plan.output_block_reason = f"作成先フォルダがすでに存在します。既存データを保護するため処理できません:\n{dataset_dir}"
    for offset, (image, label, boxes) in enumerate(accepted):
        sequence = start_number + offset
        plan.pairs.append(PairPlan(image, label, f"{prefix}_{sequence:0{digits}d}", boxes))
    return plan


def _copy_exclusive(source: Path, destination: Path) -> None:
    """Copy bytes without replacing any existing destination file."""
    created = False
    try:
        with source.open("rb") as source_file:
            with destination.open("xb") as destination_file:
                created = True
                shutil.copyfileobj(source_file, destination_file, length=1024 * 1024)
    except Exception:
        if created:
            try:
                destination.unlink()
            except OSError:
                pass
        raise


def execute_plan(plan: ProcessingPlan, progress: Callable[[int, int, str], None]) -> CopyResult:
    result = CopyResult(issues=list(plan.issues))
    result.warning_count = len(plan.issues)
    result.skipped_count = plan.skipped_file_count
    if plan.output_block_reason:
        raise FileExistsError(plan.output_block_reason)

    image_output = plan.dataset_dir / "images"
    label_output = plan.dataset_dir / "labels"
    created_dirs: list[Path] = []
    try:
        plan.output_dir.mkdir(parents=True, exist_ok=True)
        plan.dataset_dir.mkdir(exist_ok=False)
        created_dirs.append(plan.dataset_dir)
        # Create only needed folders, exclusively, to guard against races.
        output_folders = (image_output,) if plan.label_dir is None else (image_output, label_output)
        for folder in output_folders:
            folder.mkdir(exist_ok=False)
            created_dirs.append(folder)
    except Exception:
        for folder in reversed(created_dirs):
            try:
                folder.rmdir()
            except OSError:
                pass
        raise

    total = len(plan.pairs)
    for index, pair in enumerate(plan.pairs, start=1):
        image_destination = image_output / f"{pair.new_stem}{pair.image.suffix}"
        label_destination = label_output / f"{pair.new_stem}.txt" if pair.label is not None else None
        created: list[Path] = []
        try:
            _copy_exclusive(pair.image, image_destination)
            created.append(image_destination)
            if pair.label is not None and label_destination is not None:
                _copy_exclusive(pair.label, label_destination)
                created.append(label_destination)
                result.label_count += 1
            result.image_count += 1
        except Exception as exc:
            for path in created:
                try:
                    path.unlink()
                except OSError:
                    pass
            result.error_count += 1
            failed_files = (pair.image, pair.label) if pair.label is not None else (pair.image,)
            result.skipped_count += len(failed_files)
            reason = f"コピーに失敗しました: {exc}"
            result.issues.append(FileIssue(failed_files, reason))
        progress(index, total, pair.image.name)
    return result


def _render_preview(pair: PairPlan, size: tuple[int, int] = PREVIEW_SIZE) -> Image.Image:
    """Render overlays into a temporary in-memory image; never save over source."""
    with Image.open(pair.image) as source:
        canvas = source.convert("RGB")
    original_width, original_height = canvas.size
    canvas.thumbnail(size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas)
    scale_x = canvas.width / original_width
    scale_y = canvas.height / original_height
    font = ImageFont.load_default()
    for box in pair.boxes:
        left = (box.x_center - box.width / 2) * original_width * scale_x
        right = (box.x_center + box.width / 2) * original_width * scale_x
        top = (box.y_center - box.height / 2) * original_height * scale_y
        bottom = (box.y_center + box.height / 2) * original_height * scale_y
        draw.rectangle((left, top, right, bottom), outline="#ff2d55", width=max(2, round(canvas.width / 320)))
        label = str(box.class_id)
        bounds = draw.textbbox((left, top), label, font=font)
        draw.rectangle((bounds[0] - 2, bounds[1] - 1, bounds[2] + 2, bounds[3] + 1), fill="#ff2d55")
        draw.text((left, top), label, fill="white", font=font)
    return canvas


class ScrollableFrame(ttk.Frame):
    def __init__(self, master: tk.Misc, **kwargs: object) -> None:
        super().__init__(master, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0, background="#f5f6f8")
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner_window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.inner.bind("<Configure>", lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(self.inner_window, width=event.width))
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel, add="+")

    def _on_mousewheel(self, event: tk.Event) -> None:
        if self.winfo_exists():
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class YoloRenamerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("YOLOデータセット リネームツール")
        root.geometry("900x700")
        root.minsize(760, 600)
        self.style = ttk.Style(root)
        try:
            self.style.theme_use("vista")
        except tk.TclError:
            pass
        self.style.configure("Title.TLabel", font=("Yu Gothic UI", 18, "bold"))
        self.style.configure("Section.TLabel", font=("Yu Gothic UI", 11, "bold"))
        self.style.configure("Hint.TLabel", foreground="#586174")

        saved = load_settings()
        self.image_dir = tk.StringVar(value=saved["image_dir"])
        self.label_dir = tk.StringVar(value=saved["label_dir"])
        self.output_dir = tk.StringVar(value=saved["output_dir"])
        self.output_folder_name = tk.StringVar(value=saved["output_folder_name"])
        self.image_only = tk.BooleanVar(value=saved["image_only"] == "1")
        self.prefix = tk.StringVar(value=saved["prefix"])
        self.start_number = tk.StringVar(value=saved["start_number"])
        self.digits = tk.StringVar(value=saved["digits"])
        has_saved_paths = any(saved[key] for key in ("image_dir", "label_dir", "output_dir"))
        initial_status = "前回の設定を読み込みました。必要に応じて変更してください。" if has_saved_paths else "画像・ラベル・出力先フォルダを選択してください。"
        self.status = tk.StringVar(value=initial_status)
        self.queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.busy = False
        self.current_plan: ProcessingPlan | None = None
        self._build_main()
        self._toggle_image_only(save=False)
        root.protocol("WM_DELETE_WINDOW", self._close)

    def _save_settings(self) -> None:
        try:
            save_settings({
                "image_dir": self.image_dir.get(),
                "label_dir": self.label_dir.get(),
                "output_dir": self.output_dir.get(),
                "output_folder_name": self.output_folder_name.get(),
                "image_only": "1" if self.image_only.get() else "0",
                "prefix": self.prefix.get(),
                "start_number": self.start_number.get(),
                "digits": self.digits.get(),
            })
        except OSError as exc:
            self.status.set(f"前回の設定を保存できませんでした: {exc}")

    def _close(self) -> None:
        self._save_settings()
        self.root.destroy()

    def _build_main(self) -> None:
        outer = ttk.Frame(self.root, padding=(28, 22))
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="YOLOデータセット リネームツール", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="画像とラベルの組を確認してコピーします。ラベルなしで画像だけの処理もできます。", style="Hint.TLabel").pack(anchor="w", pady=(4, 20))

        folders = ttk.LabelFrame(outer, text="1. フォルダを選択", padding=14)
        folders.pack(fill="x", pady=(0, 14))
        self._folder_row(folders, 0, "画像フォルダ", self.image_dir)
        self.label_entry, self.label_browse_button = self._folder_row(folders, 1, "ラベルフォルダ", self.label_dir)
        self._folder_row(folders, 2, "出力先フォルダ", self.output_dir)
        ttk.Label(folders, text="作成フォルダ名", width=15).grid(row=3, column=0, sticky="w", pady=5)
        ttk.Entry(folders, textvariable=self.output_folder_name).grid(row=3, column=1, sticky="ew", padx=(8, 10), pady=5)
        ttk.Label(folders, text="出力先の中に作成", style="Hint.TLabel").grid(row=3, column=2, sticky="w", pady=5)
        ttk.Checkbutton(
            folders,
            text="画像のみ（ラベルフォルダを使わない）",
            variable=self.image_only,
            command=self._toggle_image_only,
        ).grid(row=4, column=1, sticky="w", padx=8, pady=(5, 0))

        naming = ttk.LabelFrame(outer, text="2. 新しいファイル名を設定", padding=14)
        naming.pack(fill="x", pady=(0, 14))
        ttk.Label(naming, text="接頭部分").grid(row=0, column=0, sticky="w")
        ttk.Entry(naming, textvariable=self.prefix, width=26).grid(row=0, column=1, sticky="w", padx=(10, 24))
        ttk.Label(naming, text="最初の番号").grid(row=0, column=2, sticky="w")
        ttk.Entry(naming, textvariable=self.start_number, width=9).grid(row=0, column=3, sticky="w", padx=(10, 24))
        ttk.Label(naming, text="桁数").grid(row=0, column=4, sticky="w")
        ttk.Entry(naming, textvariable=self.digits, width=7).grid(row=0, column=5, sticky="w", padx=(10, 0))
        ttk.Label(naming, text="例: 接頭部分=dataset、最初の番号=5、桁数=3 → dataset_005.jpg / dataset_005.txt", style="Hint.TLabel").grid(row=1, column=1, columnspan=5, sticky="w", padx=10, pady=(8, 0))

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(6, 0))
        self.review_button = ttk.Button(actions, text="内容を確認する", command=self.begin_scan)
        self.review_button.pack(side="right")
        self.progress = ttk.Progressbar(outer, mode="indeterminate", length=300)
        self.progress.pack(fill="x", pady=(18, 5))
        ttk.Label(outer, textvariable=self.status, wraplength=820).pack(anchor="w")
        ttk.Label(outer, text="元ファイルは変更しません。確認画面で一覧とプレビューを確認してから実行します。", style="Hint.TLabel").pack(anchor="w", pady=(20, 0))

    def _folder_row(self, parent: ttk.LabelFrame, row: int, title: str, variable: tk.StringVar) -> tuple[ttk.Entry, ttk.Button]:
        ttk.Label(parent, text=title, width=15).grid(row=row, column=0, sticky="w", pady=5)
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", padx=(8, 10), pady=5)
        button = ttk.Button(parent, text="参照…", command=lambda: self._choose_folder(variable))
        button.grid(row=row, column=2, pady=5)
        parent.columnconfigure(1, weight=1)
        return entry, button

    def _toggle_image_only(self, save: bool = True) -> None:
        state = "disabled" if self.image_only.get() else "normal"
        self.label_entry.configure(state=state)
        self.label_browse_button.configure(state=state)
        if save:
            self._save_settings()

    def _choose_folder(self, variable: tk.StringVar) -> None:
        selected = filedialog.askdirectory(parent=self.root, title="フォルダを選択")
        if selected:
            variable.set(selected)
            self._save_settings()

    def begin_scan(self) -> None:
        if self.busy:
            return
        try:
            image_dir = Path(self.image_dir.get().strip())
            label_dir = None if self.image_only.get() else Path(self.label_dir.get().strip())
            output_dir = Path(self.output_dir.get().strip())
            output_folder_name = _validate_folder_name(self.output_folder_name.get())
            if not self.image_dir.get().strip() or not self.output_dir.get().strip():
                raise ValueError("画像フォルダと出力先フォルダを指定してください。")
            if label_dir is not None and not self.label_dir.get().strip():
                raise ValueError("ラベルフォルダを指定するか、「画像のみ」を選択してください。")
            prefix = _validate_prefix(self.prefix.get())
            start_number = int(self.start_number.get().strip())
            digits = int(self.digits.get().strip())
            if start_number < 0:
                raise ValueError("最初の番号は0以上にしてください。")
            if not 1 <= digits <= 12:
                raise ValueError("桁数は1から12の範囲にしてください。")
        except (ValueError, OSError) as exc:
            messagebox.showerror("入力を確認してください", str(exc), parent=self.root)
            return
        self._save_settings()
        self._set_busy(True, "ファイルとラベルを確認しています…")
        def scan() -> None:
            try:
                plan = build_plan(
                    image_dir, label_dir, output_dir, prefix, start_number, digits,
                    output_folder_name=output_folder_name,
                )
                self.queue.put(("scan_done", plan))
            except Exception as exc:
                self.queue.put(("failure", ("スキャンに失敗しました", str(exc))))
        threading.Thread(target=scan, daemon=True).start()
        self.root.after(100, self._poll_queue)

    def _set_busy(self, busy: bool, message: str) -> None:
        self.busy = busy
        self.review_button.configure(state="disabled" if busy else "normal")
        self.status.set(message)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "scan_done":
                    self._set_busy(False, "確認内容を表示しています。")
                    self.current_plan = payload  # type: ignore[assignment]
                    ReviewWindow(self, self.current_plan)
                elif kind == "progress":
                    current, total, filename = payload  # type: ignore[misc]
                    self.status.set(f"コピー中: {current}/{total} ペア — {filename}")
                elif kind == "copy_done":
                    self._set_busy(False, "処理が完了しました。")
                    ResultWindow(self, payload)  # type: ignore[arg-type]
                elif kind == "failure":
                    self._set_busy(False, "処理を開始できませんでした。")
                    title, details = payload  # type: ignore[misc]
                    messagebox.showerror(title, details, parent=self.root)
        except queue.Empty:
            pass
        if self.busy:
            self.root.after(100, self._poll_queue)

    def begin_copy(self, plan: ProcessingPlan, review: tk.Toplevel) -> None:
        if self.busy:
            return
        if plan.output_block_reason:
            messagebox.showerror("出力先を確認してください", plan.output_block_reason, parent=review)
            return
        if not plan.pairs:
            messagebox.showinfo("出力対象がありません", "正常な画像・ラベルのペアがありません。\n警告タブで理由を確認してください。", parent=review)
            return
        if not messagebox.askyesno("コピーを実行しますか？", f"{len(plan.pairs)}ペアを出力します。\n元のファイルは変更しません。", parent=review):
            return
        review.destroy()
        self._set_busy(True, "出力フォルダを作成しています…")
        def copy_work() -> None:
            try:
                def send_progress(current: int, total: int, name: str) -> None:
                    if current <= 10 or current % 25 == 0 or current == total:
                        self.queue.put(("progress", (current, total, name)))
                result = execute_plan(plan, send_progress)
                self.queue.put(("copy_done", result))
            except Exception as exc:
                self.queue.put(("failure", ("出力を開始できませんでした", str(exc))))
        threading.Thread(target=copy_work, daemon=True).start()
        self.root.after(100, self._poll_queue)


class ReviewWindow:
    def __init__(self, app: YoloRenamerApp, plan: ProcessingPlan) -> None:
        self.app = app
        self.plan = plan
        self.window = tk.Toplevel(app.root)
        self.window.title("実行前の確認")
        screen_width = self.window.winfo_screenwidth()
        screen_height = self.window.winfo_screenheight()
        initial_width = min(1120, max(640, screen_width - 80))
        initial_height = min(850, max(480, screen_height - 120))
        self.window.resizable(width=True, height=True)
        self.window.minsize(min(760, initial_width), min(520, initial_height))
        x = max(0, (screen_width - initial_width) // 2)
        y = max(0, (screen_height - initial_height) // 2)
        self.window.geometry(f"{initial_width}x{initial_height}+{x}+{y}")
        self.page_number = 0
        self.preview_images: list[ImageTk.PhotoImage] = []
        self._build()

    def _build(self) -> None:
        outer = ttk.Frame(self.window, padding=16)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="実行前の確認", style="Title.TLabel").pack(anchor="w")
        details = ttk.Frame(outer)
        details.pack(fill="x", pady=(8, 10))
        label_summary = str(self.plan.label_dir) if self.plan.label_dir is not None else "なし（画像のみ）"
        count_summary = (
            f"正常なペア: {len(self.plan.pairs)}"
            if self.plan.label_dir is not None
            else f"正常に処理できる画像: {len(self.plan.pairs)}"
        )
        summary = (
            f"画像: {self.plan.image_dir}\nラベル: {label_summary}\n作成先: {self.plan.dataset_dir}\n"
            f"接頭部分: {self.plan.prefix}　最初の番号: {self.plan.start_number}　桁数: {self.plan.digits}\n"
            f"{count_summary}　警告対象ファイル: {self.plan.warning_file_count}　スキップ: {self.plan.skipped_file_count}"
        )
        ttk.Label(details, text=summary, justify="left", wraplength=1050).pack(anchor="w")
        if self.plan.output_block_reason:
            ttk.Label(details, text=self.plan.output_block_reason, foreground="#b42318", wraplength=1050).pack(anchor="w", pady=(5, 0))

        notebook = ttk.Notebook(outer)
        notebook.pack(fill="both", expand=True)
        self.table_tab = ttk.Frame(notebook, padding=8)
        self.preview_tab = ttk.Frame(notebook, padding=8)
        self.issue_tab = ttk.Frame(notebook, padding=8)
        notebook.add(self.table_tab, text="変更一覧")
        notebook.add(self.preview_tab, text="矩形プレビュー")
        notebook.add(self.issue_tab, text=f"警告・スキップ ({len(self.plan.issues)})")
        self._build_table()
        self._build_preview()
        self._build_issues()

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(12, 0))
        ttk.Button(footer, text="閉じる", command=self.window.destroy).pack(side="right", padx=(8, 0))
        self.run_button = ttk.Button(footer, text="確認してコピーを実行", command=lambda: self.app.begin_copy(self.plan, self.window))
        self.run_button.pack(side="right")
        if self.plan.output_block_reason or not self.plan.pairs:
            self.run_button.configure(state="disabled")

    def _build_table(self) -> None:
        top = ttk.Frame(self.table_tab)
        top.pack(fill="x", pady=(0, 6))
        self.table_page_label = ttk.Label(top)
        self.table_page_label.pack(side="left")
        ttk.Button(top, text="前へ", command=lambda: self._show_table_page(self.page_number - 1)).pack(side="right", padx=4)
        ttk.Button(top, text="次へ", command=lambda: self._show_table_page(self.page_number + 1)).pack(side="right")
        columns = ("kind", "before", "after")
        self.tree = ttk.Treeview(self.table_tab, columns=columns, show="headings", height=14)
        self.tree.heading("kind", text="種類")
        self.tree.heading("before", text="変更前")
        self.tree.heading("after", text="変更後")
        self.tree.column("kind", width=90, anchor="center")
        self.tree.column("before", width=390)
        self.tree.column("after", width=390)
        scrollbar = ttk.Scrollbar(self.table_tab, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self._show_table_page(0)

    def _show_table_page(self, page: int) -> None:
        pages = max(1, math.ceil(len(self.plan.pairs) / TABLE_PAGE_SIZE))
        self.page_number = max(0, min(page, pages - 1))
        first = self.page_number * TABLE_PAGE_SIZE
        subset = self.plan.pairs[first:first + TABLE_PAGE_SIZE]
        for item in self.tree.get_children():
            self.tree.delete(item)
        for pair in subset:
            self.tree.insert("", "end", values=("画像", pair.image.name, f"{pair.new_stem}{pair.image.suffix}"))
            if pair.label is not None:
                self.tree.insert("", "end", values=("ラベル", pair.label.name, f"{pair.new_stem}.txt"))
        self.table_page_label.configure(text=f"{first + 1 if subset else 0}–{first + len(subset)} / {len(self.plan.pairs)} 件")

    def _build_preview(self) -> None:
        heading = ttk.Frame(self.preview_tab)
        heading.pack(fill="x", pady=(0, 8))
        preview_hint = (
            "今回の対象からランダムに最大5枚を表示します（画像のみモードでは矩形ラベルはありません）。"
            if self.plan.label_dir is None
            else "今回の対象からランダムに最大5枚を選び、ラベル位置を重ねて表示します。"
        )
        ttk.Label(heading, text=preview_hint, style="Hint.TLabel").pack(side="left")
        ttk.Button(heading, text="別の画像をランダム表示", command=self._refresh_previews).pack(side="right")
        self.preview_scroll = ScrollableFrame(self.preview_tab)
        self.preview_scroll.pack(fill="both", expand=True)
        self._refresh_previews()

    def _refresh_previews(self) -> None:
        self.preview_images.clear()
        for child in self.preview_scroll.inner.winfo_children():
            child.destroy()
        samples = random.sample(self.plan.pairs, min(5, len(self.plan.pairs)))
        if not samples:
            ttk.Label(self.preview_scroll.inner, text="プレビューできる正常なペアがありません。").pack(anchor="w", padx=12, pady=12)
            return
        for index, pair in enumerate(samples, start=1):
            card = ttk.LabelFrame(self.preview_scroll.inner, text=f"プレビュー {index}", padding=10)
            card.pack(fill="x", padx=8, pady=6)
            try:
                rendered = _render_preview(pair)
                photo = ImageTk.PhotoImage(rendered, master=self.window)
                self.preview_images.append(photo)
                image_label = ttk.Label(card, image=photo, cursor="hand2")
                image_label.grid(row=0, column=0, rowspan=3, sticky="nw", padx=(0, 12))
                image_label.bind("<Button-1>", lambda _event, selected=pair: self._open_zoom(selected))
                ttk.Label(card, text=f"出力画像: {pair.new_stem}{pair.image.suffix}", wraplength=470).grid(row=0, column=1, sticky="nw")
                if pair.label is None:
                    ttk.Label(card, text="ラベル: なし（画像のみ）", wraplength=470).grid(row=1, column=1, sticky="nw", pady=(4, 0))
                else:
                    classes = ", ".join(str(box.class_id) for box in pair.boxes) if pair.boxes else "物体なし（空ラベル）"
                    ttk.Label(card, text=f"対応ラベル: {pair.new_stem}.txt", wraplength=470).grid(row=1, column=1, sticky="nw", pady=(4, 0))
                    ttk.Label(card, text=f"class_id: {classes}", wraplength=470).grid(row=2, column=1, sticky="nw", pady=(4, 0))
                card.columnconfigure(1, weight=1)
            except Exception as exc:
                ttk.Label(card, text=f"プレビューを作成できません: {pair.image.name}\n{exc}", foreground="#b42318").pack(anchor="w")

    def _open_zoom(self, pair: PairPlan) -> None:
        zoom = tk.Toplevel(self.window)
        zoom.title(f"プレビュー — {pair.new_stem}{pair.image.suffix}")
        zoom.geometry("1000x760")
        try:
            rendered = _render_preview(pair, (1400, 1000))
            photo = ImageTk.PhotoImage(rendered, master=zoom)
            label = ttk.Label(zoom, image=photo)
            label.image = photo
            label.pack(fill="both", expand=True, padx=10, pady=10)
            label_details = (
                "画像のみ（ラベルなし）"
                if pair.label is None
                else "class_id: " + (", ".join(str(box.class_id) for box in pair.boxes) if pair.boxes else "物体なし")
            )
            ttk.Label(zoom, text=f"{pair.new_stem}{pair.image.suffix}  |  {label_details}", wraplength=950).pack(pady=(0, 10))
        except Exception as exc:
            messagebox.showerror("プレビューエラー", str(exc), parent=zoom)

    def _build_issues(self) -> None:
        top = ttk.Frame(self.issue_tab)
        top.pack(fill="x", pady=(0, 6))
        self.issue_page_label = ttk.Label(top)
        self.issue_page_label.pack(side="left")
        ttk.Button(top, text="前へ", command=lambda: self._show_issue_page(self.issue_page_number - 1)).pack(side="right", padx=4)
        ttk.Button(top, text="次へ", command=lambda: self._show_issue_page(self.issue_page_number + 1)).pack(side="right")
        columns = ("files", "reason")
        self.issue_tree = ttk.Treeview(self.issue_tab, columns=columns, show="headings", height=15)
        self.issue_tree.heading("files", text="対象ファイル")
        self.issue_tree.heading("reason", text="理由")
        self.issue_tree.column("files", width=440)
        self.issue_tree.column("reason", width=520)
        scrollbar = ttk.Scrollbar(self.issue_tab, orient="vertical", command=self.issue_tree.yview)
        self.issue_tree.configure(yscrollcommand=scrollbar.set)
        self.issue_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.issue_page_number = 0
        self._show_issue_page(0)

    def _show_issue_page(self, page: int) -> None:
        pages = max(1, math.ceil(len(self.plan.issues) / ISSUE_PAGE_SIZE))
        self.issue_page_number = max(0, min(page, pages - 1))
        first = self.issue_page_number * ISSUE_PAGE_SIZE
        subset = self.plan.issues[first:first + ISSUE_PAGE_SIZE]
        for item in self.issue_tree.get_children():
            self.issue_tree.delete(item)
        for issue in subset:
            self.issue_tree.insert("", "end", values=("、".join(path.name for path in issue.files), issue.reason))
        self.issue_page_label.configure(text=f"警告 {first + 1 if subset else 0}–{first + len(subset)} / {len(self.plan.issues)} 件")


class ResultWindow:
    def __init__(self, app: YoloRenamerApp, result: CopyResult) -> None:
        self.app = app
        self.result = result
        self.window = tk.Toplevel(app.root)
        self.window.title("処理結果")
        self.window.geometry("900x650")
        self.window.minsize(760, 520)
        self.issue_page_number = 0
        self._build()

    def _build(self) -> None:
        outer = ttk.Frame(self.window, padding=18)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="処理結果", style="Title.TLabel").pack(anchor="w")
        stats = ttk.LabelFrame(outer, text="出力件数", padding=12)
        stats.pack(fill="x", pady=(12, 10))
        for label, value in (
            ("画像", self.result.image_count), ("ラベル", self.result.label_count),
            ("警告数", self.result.warning_count), ("スキップ", self.result.skipped_count),
            ("エラー", self.result.error_count),
        ):
            ttk.Label(stats, text=f"{label}: {value}").pack(anchor="w", pady=1)
        output = str(self.app.current_plan.dataset_dir) if self.app.current_plan else ""
        ttk.Label(outer, text=f"出力先: {output}", wraplength=850).pack(anchor="w", pady=(0, 8))

        ttk.Label(outer, text="警告・スキップ・エラーの詳細", style="Section.TLabel").pack(anchor="w")
        issue_controls = ttk.Frame(outer)
        issue_controls.pack(fill="x", pady=(4, 0))
        self.issue_page_label = ttk.Label(issue_controls)
        self.issue_page_label.pack(side="left")
        ttk.Button(issue_controls, text="前へ", command=lambda: self._show_issue_page(self.issue_page_number - 1)).pack(side="right", padx=4)
        ttk.Button(issue_controls, text="次へ", command=lambda: self._show_issue_page(self.issue_page_number + 1)).pack(side="right")
        columns = ("files", "reason")
        self.tree = ttk.Treeview(outer, columns=columns, show="headings", height=13)
        self.tree.heading("files", text="対象ファイル")
        self.tree.heading("reason", text="理由")
        self.tree.column("files", width=350)
        self.tree.column("reason", width=470)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True, pady=(6, 8))
        scrollbar.pack(side="right", fill="y", pady=(6, 8))
        self._show_issue_page(0)
        footer = ttk.Frame(outer)
        footer.pack(fill="x", side="bottom", pady=(6, 0))
        ttk.Button(footer, text="出力先をエクスプローラーで開く", command=self._open_output).pack(side="left")
        ttk.Button(footer, text="閉じる", command=self.window.destroy).pack(side="right")

    def _open_output(self) -> None:
        if not self.app.current_plan:
            return
        try:
            os.startfile(str(self.app.current_plan.dataset_dir))  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("フォルダを開けません", str(exc), parent=self.window)

    def _show_issue_page(self, page: int) -> None:
        pages = max(1, math.ceil(len(self.result.issues) / ISSUE_PAGE_SIZE))
        self.issue_page_number = max(0, min(page, pages - 1))
        first = self.issue_page_number * ISSUE_PAGE_SIZE
        subset = self.result.issues[first:first + ISSUE_PAGE_SIZE]
        for item in self.tree.get_children():
            self.tree.delete(item)
        for issue in subset:
            self.tree.insert("", "end", values=("、".join(path.name for path in issue.files), issue.reason))
        self.issue_page_label.configure(text=f"詳細 {first + 1 if subset else 0}–{first + len(subset)} / {len(self.result.issues)} 件")


def main() -> None:
    root = tk.Tk()
    YoloRenamerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

