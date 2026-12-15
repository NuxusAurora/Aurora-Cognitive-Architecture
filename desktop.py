"""Windows desktop client for offline ACA learning."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import tkinter as tk
from tkinter import font, messagebox, simpledialog

STATE = Path(__file__).resolve().parent / "state"
INK, MUTE, GREEN, SIDE = "#202e30", "#536767", "#126652", "#eef3f1"
FONT = "Microsoft YaHei UI"


def open_memory(folder):
    from brain.episodic import EpisodeEncoder
    from brain.meaning_session import MeaningSession
    from brain.service_store import ServiceStore
    store = ServiceStore(folder / "memory.safetensors", "local-chat")
    session = MeaningSession(store, EpisodeEncoder())
    session.start()
    return session


def suggested_name(text):
    match = re.fullmatch(r"我是([一-鿿A-Za-z]{2,8})[。！!]?", text)
    if match and not re.search(r"谁|什么|不是|吗|呢|吧|一个|来自|不确定", text):
        return match[1]


def respond(session, text):
    from brain.memory_language import display
    reply = session.handle(text)
    return display(reply) if reply else "请输入内容。"


def button(parent, title, action, primary=False):
    return tk.Button(parent, text=title, command=action, relief="flat", bd=0,
                     bg=GREEN if primary else parent["bg"], fg="white" if primary else INK,
                     activebackground="#d1e6dd", activeforeground=INK,
                     cursor="hand2", padx=13, pady=7, font=(FONT, 11))


class Desktop:
    def __init__(self, root, state=STATE):
        self.root, self.state = root, state
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        self.current = self.session = None
        root.title("ACA · 记忆对话")
        # Tk scales point fonts with DPI, while geometry and padding use pixels.
        scale = min(root.winfo_fpixels("1i") / 96, root.winfo_screenwidth() / 800,
                    root.winfo_screenheight() / 620)
        root.tk.call("tk", "scaling", scale * 96 / 72)
        width = min(round(960 * scale), root.winfo_screenwidth() - 48)
        height = min(round(680 * scale), root.winfo_screenheight() - 120)
        root.geometry(f"{width}x{height}")
        root.minsize(min(width, round(760 * scale)), min(height, round(520 * scale)))
        root.configure(bg="white")
        root.protocol("WM_DELETE_WINDOW", self.close)
        heading = font.Font(root=root, family=FONT, size=16, weight="bold")
        side = tk.Frame(root, bg=SIDE, width=max(214, heading.measure("ACA   记忆对话") + 48))
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="ACA   记忆对话", font=heading,
                 bg=SIDE, fg=GREEN).pack(anchor="w", padx=20, pady=24)
        self.new = button(side, "＋  新对话", lambda: self.switch(self.current), True)
        self.new.pack(fill="x", padx=16)
        tk.Label(side, text="保留当前记忆", bg=SIDE, fg=MUTE, font=(FONT, 9)).pack(pady=6)
        tk.Label(side, text="本机记忆", bg=SIDE, fg=MUTE, font=(FONT, 10)).pack(
            anchor="w", padx=20, pady=(28, 8))
        self.create = button(side, "＋  新建独立记忆", self.add)
        self.create.pack(side="bottom", pady=16)
        self.listing = tk.Listbox(side, bg=SIDE, fg=INK, font=(FONT, 12), bd=0,
                                  highlightthickness=0, selectbackground="#cfe6dd",
                                  selectforeground=GREEN, exportselection=False, activestyle="none")
        horizontal = tk.Scrollbar(side, orient="horizontal", command=self.listing.xview)
        self.listing.configure(xscrollcommand=lambda a, b: self.scroll_names(horizontal, a, b))
        self.listing.pack(fill="both", expand=True, padx=16)
        self.listing.bind("<<ListboxSelect>>", self.select)
        main = tk.Frame(root, bg="white")
        main.pack(fill="both", expand=True, padx=28, pady=22)
        self.title = tk.Label(main, text="记忆对话", bg="white", fg=INK, font=(FONT, 16, "bold"))
        self.title.pack(anchor="w")
        self.status = tk.Label(main, bg="white", fg=MUTE, font=(FONT, 10))
        self.status.pack(anchor="w", pady=(3, 14))
        box = tk.Frame(main, bg="#f5f7f6", highlightbackground="#bbcec7", highlightthickness=1)
        box.pack(side="bottom", fill="x")
        self.send = button(box, "发送", self.submit, True)
        self.send.pack(side="right", padx=9, pady=9)
        self.input = tk.Entry(box, font=(FONT, 12), relief="flat", bg=box["bg"], fg=INK)
        self.input.pack(fill="x", expand=True, padx=14)
        self.input.bind("<Return>", self.submit)
        actions = tk.Frame(main, bg="white")
        actions.pack(side="bottom", fill="x", pady=6)
        for label, text in [("示例", "我们只测了登录，重启还没测。"), ("理解", "/理解 "),
                            ("采用", "/采用"), ("依据", "/依据"), ("撤销", "/撤销"), ("取消", "/取消")]:
            button(actions, label, lambda value=text: self.fill(value)).pack(side="left")
        scroll = tk.Scrollbar(main)
        scroll.pack(side="right", fill="y")
        self.log = tk.Text(main, wrap="char", font=(FONT, 12), fg=INK, bg="white", bd=0,
                           highlightthickness=0, state="disabled", padx=6, spacing2=5,
                           yscrollcommand=scroll.set)
        self.log.pack(fill="both", expand=True)
        scroll.configure(command=self.log.yview)
        for tag, color in [("你", MUTE), ("ACA", GREEN), ("提示", MUTE)]:
            self.log.tag_configure(tag, foreground=color, font=(FONT, 10, "bold"), spacing1=16, spacing3=5)
        self.switch("my-test")

    def scroll_names(self, bar, first, last):
        bar.set(first, last)
        if float(first) > 0 or float(last) < 1:
            if not bar.winfo_manager():
                bar.pack(side="bottom", fill="x", padx=16, before=self.listing)
        else:
            bar.pack_forget()

    def line(self, who, text):
        self.log.configure(state="normal")
        self.log.insert("end", who + "\n", who)
        self.log.insert("end", text + "\n")
        self.log.configure(state="disabled")
        self.log.see("end")

    def run(self, work, done):
        self.busy = True
        self.status.configure(text="正在处理…")
        for widget in (self.new, self.create, self.send, self.listing, self.input):
            widget.configure(state="disabled")
        future = self.pool.submit(work)

        def poll():
            if not future.done():
                self.root.after(40, poll)
                return
            self.busy = False
            for widget in (self.new, self.create, self.send, self.listing, self.input):
                widget.configure(state="normal")
            try:
                done(future.result())
            except Exception as exc:
                messagebox.showerror("操作失败", str(exc))
            self.status.configure(text="离线学习  ·  记忆保存在本机" if self.session else "未载入，请新建或切换记忆")
            self.input.focus_set()
        poll()

    def select(self, event):
        indices = self.listing.curselection()
        if indices and not self.busy:
            name = self.listing.get(indices[0]).strip()
            if name != self.current:
                self.highlight()
                self.switch(name)

    def highlight(self):
        self.listing.selection_clear(0, "end")
        if self.current:
            index = self.names.index(self.current)
            self.listing.selection_set(index)
            self.listing.see(index)

    def switch(self, name):
        if self.busy:
            return
        name = name or "my-test"

        def loaded(session):
            self.session, self.current = session, name
            self.names = sorted({name, *(p.parent.name for p in self.state.glob("*/memory.safetensors"))})
            self.listing.delete(0, "end")
            for item in self.names:
                self.listing.insert("end", "  " + item)
            self.highlight()
            self.title.configure(text=name, wraplength=max(260, self.log.winfo_width() - 10))
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.line("ACA", "想让我记住什么？\n\n试试告诉我「我们只测了登录，重启还没测。」\n再问「下一步做什么？」")
            self.fill("")
        self.run(lambda: open_memory(self.state / name), loaded)

    def add(self):
        name = simpledialog.askstring("新建独立记忆", "记忆名称（最多 18 个字）", parent=self.root)
        if not name:
            return
        if not re.fullmatch(r"[\w-]{1,18}", name) or (self.state / name).is_reserved():
            messagebox.showwarning("名称不可用", "请使用中文、字母、数字、下划线或短横线。")
            return
        try:
            (self.state / name).mkdir(parents=True)
        except FileExistsError:
            messagebox.showwarning("名称已存在", "请选择其他名称。")
            return
        except OSError as exc:
            messagebox.showerror("创建失败", str(exc))
            return
        self.switch(name)

    def fill(self, text):
        if not self.busy:
            self.input.delete(0, "end")
            self.input.insert(0, text)
            self.input.focus_set()

    def submit(self, event=None):
        text = self.input.get().strip()
        if self.busy or not text or not self.session:
            return
        if text in ("/退出", "/exit"):
            self.close()
            return
        self.fill("")
        self.line("你", text)
        name = suggested_name(text)
        if name:
            if not messagebox.askyesno("确认称呼", f"要把「{name}」记为你的名字吗？",
                                       parent=self.root, default="no"):
                self.line("提示", "没有保存名字。")
                return
            text = "我叫" + name
            self.line("提示", "已确认「" + text + "」")
        self.run(lambda: respond(self.session, text), lambda answer: self.line("ACA", answer))

    def close(self):
        if self.busy:
            self.status.configure(text="正在处理，完成后自动关闭…")
            self.root.after(100, self.close)
            return
        self.pool.shutdown()
        self.root.destroy()


if __name__ == "__main__":
    import ctypes
    ctypes.windll.user32.SetProcessDPIAware()
    window = tk.Tk()
    Desktop(window)
    window.mainloop()
