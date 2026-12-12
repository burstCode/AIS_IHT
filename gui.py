"""Desktop folder picker, review list and batch renaming."""

import os
import subprocess
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from find_ocr import LOCK, apply, plan, scan
from recognizer import Reader, Reading


class Window:
    def __init__(self, root):
        self.root = root
        root.title("Номера археологических находок")
        root.geometry("880x540")
        root.minsize(650, 380)
        frame = ttk.Frame(root, padding=14)
        frame.pack(expand=True, fill="both")
        toolbar = ttk.Frame(frame)
        toolbar.pack(fill="x")
        self.choose = ttk.Button(toolbar, text="Выбрать папку…", command=self.pick)
        self.choose.pack(side="left")
        self.folder_text = tk.StringVar()
        ttk.Label(toolbar, textvariable=self.folder_text).pack(side="left", padx=12)
        table = ttk.Frame(frame)
        table.pack(expand=True, fill="both", pady=12)
        self.table = ttk.Treeview(
            table, columns=("old", "new", "status"), show="headings"
        )
        for column, title, width in (
            ("old", "Исходное имя", 240),
            ("new", "Предложенное имя", 225),
            ("status", "Проверка", 240),
        ):
            self.table.column(column, width=width)
            self.table.heading(column, text=title)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", expand=True, fill="both")
        scroll.pack(side="right", fill="y")
        self.table.bind("<Double-1>", self.open_image)
        self.status = tk.StringVar(value="Выберите папку с фотографиями.")
        ttk.Label(frame, textvariable=self.status, wraplength=820).pack(anchor="w")
        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(12, 0))
        self.omit = ttk.Button(
            actions,
            text="Оставить выбранные без изменений",
            command=self.exclude,
            state="disabled",
        )
        self.omit.pack(side="left")
        self.rename = ttk.Button(
            actions,
            text="Применить переименование",
            command=self.commit,
            state="disabled",
        )
        self.rename.pack(side="right")
        self.items = []
        self.queue = Queue()
        self.reader = None

    def pick(self):
        folder = filedialog.askdirectory(title="Папка с фотографиями находок")
        if not folder:
            return
        selected = Path(folder)
        if (selected / LOCK).exists():
            messagebox.showerror(
                "Переименование",
                "В этой папке есть журнал операции. "
                "Закройте другие экземпляры программы. Восстановление описано в README.",
            )
            return
        self.folder = selected
        self.folder_text.set(folder)
        self.items = []
        self.table.delete(*self.table.get_children())
        for button in (self.choose, self.rename, self.omit):
            button.configure(state="disabled")
        self.status.set("Загружаю модель…")
        Thread(target=self.worker, args=(self.folder,), daemon=True).start()
        self.root.after(100, self.poll)

    def worker(self, folder):
        try:
            if self.reader is None:
                self.reader = Reader()
            items = scan(folder, self.reader, lambda n: self.queue.put(("progress", n)))
            self.queue.put(("done", plan(folder, items)))
        except Exception as e:
            self.queue.put(("error", str(e)))

    def poll(self):
        try:
            while True:
                event, value = self.queue.get_nowait()
                if event == "progress":
                    self.status.set(f"Читаю {value}…")
                else:
                    self.choose.configure(state="normal")
                    if event == "error":
                        self.status.set("Обработка прервана.")
                        messagebox.showerror("Распознавание", value)
                    else:
                        self.items = value
                        self.refresh()
                    return
        except Empty:
            self.root.after(100, self.poll)

    def refresh(self):
        self.table.delete(*self.table.get_children())
        for idx, i in enumerate(self.items):
            status = i.note or (
                "Номер распознан" if i.result.number else "Проверить вручную"
            )
            self.table.insert(
                "", "end", iid=str(idx), values=(i.source.name, i.target, status)
            )
        count = sum(bool(i.result.number) for i in self.items)
        changes = sum(i.target != i.source.name for i in self.items)
        self.status.set(
            f"Распознано {count} из {len(self.items)}. К переименованию: {changes}. "
            "Двойной щелчок открывает фотографию."
        )
        self.omit.configure(state="normal" if changes else "disabled")
        self.rename.configure(state="normal" if changes else "disabled")

    def open_image(self, event):
        row = self.table.identify_row(event.y)
        if row:
            try:
                path = self.items[int(row)].source.resolve()
                if os.name == "nt":
                    os.startfile(path)
                else:
                    subprocess.Popen(["xdg-open", str(path)])
            except OSError as e:
                messagebox.showerror("Открытие фотографии", str(e))

    def exclude(self):
        for idx in self.table.selection():
            item = self.items[int(idx)]
            item.result = Reading()
            item.note = "Оставлено пользователем"
        plan(self.folder, self.items)
        self.refresh()

    def commit(self):
        try:
            changed = apply(self.folder, self.items)
        except Exception as e:
            messagebox.showerror("Переименование", str(e))
            self.rename.configure(state="disabled")
            self.omit.configure(state="disabled")
            return
        for i in self.items:
            i.source = self.folder / i.target
        self.status.set(
            f"Переименовано файлов: {changed}. Фотографии можно открыть двойным щелчком."
        )
        self.rename.configure(state="disabled")
        self.omit.configure(state="disabled")


if __name__ == "__main__":
    window = tk.Tk()
    Window(window)
    window.mainloop()
