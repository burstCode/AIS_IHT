"""Preview or apply inventory-number filenames in one folder."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import uuid

from recognizer import MODEL, Reader, Reading

FORMATS = {".jpg", ".jpeg", ".jfif", ".png", ".tif", ".tiff", ".bmp", ".webp"}
LOCK = ".find-ocr-transaction"
MANIFEST = "plan.json"


def key(name):
    return name.casefold()


def order(name):
    return [int(p) if p.isdigit() else p.casefold() for p in re.split(r"(\d+)", name)]


def identity(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


@dataclass
class Item:
    source: Path
    stamp: tuple
    result: Reading
    target: str = ""
    note: str = ""


def scan(folder, reader, progress=None):
    items = []
    for path in sorted(folder.iterdir(), key=lambda f: (order(f.name), f.name)):
        if (
            path.suffix.lower() not in FORMATS
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        if progress:
            progress(path.name)
        try:
            stamp = identity(path)
            reading = reader.read(path)
            item = Item(path, stamp, reading)
            if identity(path) != stamp:
                item = Item(path, (), Reading(), note="Файл изменился во время чтения")
        except Exception as e:
            item = Item(path, (), Reading(), note=f"Ошибка чтения: {e}")
        items.append(item)
    return items


def plan(folder, items):
    groups = {}
    fixed = {key(p.name) for p in folder.iterdir()}
    for item in items:
        item.target = item.source.name
        number = item.result.number
        if number:
            if not re.fullmatch(r"[0-9]+", number):
                raise ValueError("Некорректный номер")
            fixed.discard(key(item.source.name))
            groups.setdefault(number, []).append(item)
    for number, group in sorted(groups.items()):
        # Retain actual formats. All common JPEG extensions become .jpg.
        extensions = {
            i.source: (
                ".jpg"
                if i.source.suffix.lower() in {".jpg", ".jpeg", ".jfif"}
                else i.source.suffix.lower()
            )
            for i in group
        }
        bare_taken = any(key(number + ext) in fixed for ext in extensions.values())
        numbered = len(group) > 1 or bare_taken
        slots = set()
        # Existing indexes are retained when they already lie in the wanted range.
        existing = re.compile(re.escape(number) + r" \(([1-9][0-9]*)\)$")
        pending = []
        for item in sorted(group, key=lambda i: (order(i.source.name), i.source.name)):
            match = existing.fullmatch(item.source.stem)
            idx = int(match[1]) if match else 0
            ext = extensions[item.source]
            target = f"{number} ({idx}){ext}"
            if (
                numbered
                and 0 < idx <= len(group)
                and idx not in slots
                and key(target) not in fixed
            ):
                item.target = target
                fixed.add(key(target))
                slots.add(idx)
            else:
                pending.append(item)
        idx = 1
        for item in pending:
            ext = extensions[item.source]
            if numbered:
                while idx in slots or key(f"{number} ({idx}){ext}") in fixed:
                    idx += 1
                item.target = f"{number} ({idx}){ext}"
                slots.add(idx)
                idx += 1
            else:
                item.target = number + ext
            fixed.add(key(item.target))
    return items


def move_new(src, dst):
    # Windows rename fails if the destination exists. POSIX rename replaces it.
    if os.name == "nt":
        src.rename(dst)
    else:
        os.link(src, dst)
        src.unlink()


def load_manifest(lock):
    with (lock / MANIFEST).open(encoding="utf-8") as f:
        entries = json.load(f)
    for row in entries:
        for name in (row["src"], row["dst"], row["tmp"]):
            if Path(name).name != name or name in {"", ".", ".."}:
                raise ValueError("Повреждён журнал переименования")
    return entries


def recover(folder):
    lock = folder / LOCK
    entries = load_manifest(lock)
    present = {p.name for p in folder.iterdir()}
    # Gather moved files first, so even cycles and case-only renames roll back.
    for row in entries:
        src, dst, tmp = folder / row["src"], folder / row["dst"], lock / row["tmp"]
        stamp = tuple(row["stamp"])
        if tmp.exists():
            if identity(tmp) != stamp:
                raise RuntimeError(f"Изменён временный файл: {tmp}")
            continue
        if src.name in present and src.exists() and identity(src) == stamp:
            continue
        for candidate in (src, dst):
            if candidate.exists() and identity(candidate) == stamp:
                move_new(candidate, tmp)
                break
        else:
            raise RuntimeError(f"Проверьте файл вручную: {row['src']}. Журнал: {lock}")
    for row in entries:
        tmp = lock / row["tmp"]
        if tmp.exists():
            move_new(tmp, folder / row["src"])
    (lock / MANIFEST).unlink()
    lock.rmdir()


def apply(folder, items):
    changes = [i for i in items if i.result.number and i.target != i.source.name]
    if not changes:
        return 0
    lock = folder / LOCK
    lock.mkdir()  # an existing transaction must be resolved first
    entries = []
    try:
        for i in changes:
            if identity(i.source) != i.stamp:
                raise RuntimeError(f"Файл изменился после просмотра: {i.source.name}")
            entries.append(
                dict(
                    src=i.source.name, dst=i.target, tmp=uuid.uuid4().hex, stamp=i.stamp
                )
            )
        with (lock / MANIFEST).open("x", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        (lock / MANIFEST).unlink(missing_ok=True)
        lock.rmdir()
        raise
    try:
        for row in entries:
            move_new(folder / row["src"], lock / row["tmp"])
        for row in entries:
            move_new(lock / row["tmp"], folder / row["dst"])
    except BaseException:
        recover(folder)
        raise
    (lock / MANIFEST).unlink()
    lock.rmdir()
    return len(changes)


def report(path, items):
    # Exclusive creation prevents an existing report or input being overwritten.
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "Исходное имя",
                "Предложенное имя",
                "Номер",
                "Метод",
                "Оценка сходства",
                "Примечание",
            ]
        )
        for i in items:
            w.writerow(
                [
                    i.source.name,
                    i.target,
                    i.result.number,
                    i.result.method,
                    round(i.result.score, 3),
                    i.note or ("" if i.result.number else "Проверить вручную"),
                ]
            )


def main():
    p = argparse.ArgumentParser(
        description="Распознавание индивидуальных номеров находок"
    )
    p.add_argument("folder", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="применить переименование")
    mode.add_argument(
        "--recover", action="store_true", help="откатить прерванное переименование"
    )
    p.add_argument("--report", type=Path, help="записать таблицу CSV в новый файл")
    p.add_argument("--model", type=Path, default=MODEL)
    a = p.parse_args()
    folder = a.folder.resolve()
    if a.recover:
        recover(folder)
        return
    if (folder / LOCK).exists():
        p.error(
            "Обнаружена незавершённая операция. Закройте другие экземпляры и используйте --recover."
        )
    items = plan(folder, scan(folder, Reader(a.model)))
    for i in items:
        print(
            f"{i.source.name} -> {i.target}"
            if i.result.number
            else f"{i.source.name} | {i.note or 'Проверить вручную'}"
        )
    if a.report:
        report(a.report, items)
    print(f"Распознано {sum(bool(i.result.number) for i in items)} из {len(items)}.")
    if a.apply:
        print(f"Переименовано файлов: {apply(folder, items)}")


if __name__ == "__main__":
    main()
