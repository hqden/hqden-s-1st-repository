import json
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk

from src.desktop.client import ApiClient, ApiError


class App(tk.Tk):
    def __init__(self, client: ApiClient):
        super().__init__()
        self.client = client
        self.title("Клиент сервиса (ЛР4)")
        self.geometry("620x520")
        self.results: queue.Queue = queue.Queue()
        self.buttons: list[tk.Button] = []

        self._build_ui()
        self.after(100, self.poll)

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}

        form = ttk.LabelFrame(self, text="Параметры для предсказания (/predict)")
        form.pack(fill="x", padx=10, pady=8)

        ttk.Label(form, text="Город (city):").grid(row=0, column=0, sticky="w", **pad)
        self.city_var = tk.StringVar(value="москва")
        self.city_box = ttk.Combobox(
            form,
            textvariable=self.city_var,
            values=["москва", "санкт-петербург", "прочие"],
            state="readonly",
            width=25,
        )
        self.city_box.grid(row=0, column=1, sticky="ew", **pad)

        ttk.Label(form, text="Дата (created_at):").grid(
            row=1, column=0, sticky="w", **pad
        )
        self.date_var = tk.StringVar(value="2024-03-01")
        ttk.Entry(form, textvariable=self.date_var).grid(
            row=1, column=1, sticky="ew", **pad
        )

        ttk.Label(form, text="Площадь (area):").grid(row=2, column=0, sticky="w", **pad)
        self.area_var = tk.StringVar(value="42.0")
        ttk.Entry(form, textvariable=self.area_var).grid(
            row=2, column=1, sticky="ew", **pad
        )

        ttk.Label(form, text="Текст (text):").grid(row=3, column=0, sticky="w", **pad)
        self.text_var = tk.StringVar(value="светлая квартира")
        ttk.Entry(form, textvariable=self.text_var).grid(
            row=3, column=1, sticky="ew", **pad
        )

        form.columnconfigure(1, weight=1)

        group_frame = ttk.LabelFrame(
            self, text="Статистика группы (/groups/{name}/stats)"
        )
        group_frame.pack(fill="x", padx=10, pady=4)

        ttk.Label(group_frame, text="Группа:").pack(side="left", **pad)
        self.group_var = tk.StringVar(value="москва")
        ttk.Entry(group_frame, textvariable=self.group_var).pack(
            side="left", fill="x", expand=True, **pad
        )

        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill="x", padx=10, pady=8)

        b1 = tk.Button(btn_frame, text="Проверить сервер", command=self.on_health)
        b2 = tk.Button(btn_frame, text="Статистика группы", command=self.on_group_stats)
        b3 = tk.Button(btn_frame, text="Топ признаков", command=self.on_top_features)
        b4 = tk.Button(btn_frame, text="Предсказать", command=self.on_predict)

        for b in (b1, b2, b3, b4):
            b.pack(side="left", expand=True, fill="x", padx=4)
            self.buttons.append(b)

        out_frame = ttk.LabelFrame(self, text="Ответ сервиса")
        out_frame.pack(fill="both", expand=True, padx=10, pady=4)

        self.output = tk.Text(out_frame, height=12, wrap="word")
        self.output.pack(fill="both", expand=True, padx=6, pady=6)

        self.status = tk.Label(self, text="Готово", anchor="w", relief="sunken")
        self.status.pack(fill="x", side="bottom", padx=2, pady=2)

    def _set_busy(self, busy: bool):
        state = "disabled" if busy else "normal"
        for btn in self.buttons:
            btn.config(state=state)

    def _show_output(self, text: str):
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)

    def _send(self, call):
        self._set_busy(True)
        self.status.config(text="Запрос отправлен")
        threading.Thread(target=self._run, daemon=True, args=(call,)).start()

    def _run(self, call):
        try:
            self.results.put(("ok", call()))
        except ApiError as error:
            self.results.put(("error", str(error)))
        except Exception as error:
            self.results.put(("error", f"Непредвиденная ошибка: {error}"))

    def on_health(self):
        self._send(self.client.health)

    def on_group_stats(self):
        name = self.group_var.get().strip()
        self._send(lambda: self.client.group_stats(name))

    def on_top_features(self):
        self._send(lambda: self.client.top_features(10))

    def on_predict(self):
        area_raw = self.area_var.get().strip()
        payload = {
            "city": self.city_var.get().strip(),
            "created_at": self.date_var.get().strip(),
            "area": area_raw,
            "text": self.text_var.get().strip(),
        }
        self._send(lambda: self.client.predict(payload))

    def poll(self):
        while not self.results.empty():
            kind, payload = self.results.get()
            self._set_busy(False)
            if kind == "ok":
                self._show_output(json.dumps(payload, ensure_ascii=False, indent=2))
                self.status.config(text="Сервер ответил")
            else:
                self._show_output(payload)
                self.status.config(text=payload)
        self.after(100, self.poll)


def main():
    api_url = os.getenv("API_URL", "http://127.0.0.1:8000")
    client = ApiClient(base_url=api_url)
    app = App(client)
    app.mainloop()


if __name__ == "__main__":
    main()
