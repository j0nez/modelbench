"""Portwatch: which programs listen on which ports, with stop / details / open folder.

Run with the modelbench venv (it has psutil):  .venv/Scripts/pythonw.exe tools/portwatch/portwatch.pyw
or double-click "Portwatch.lnk" next to this file.
"""
import ctypes
import datetime as dt
import os
import subprocess
import time
import tkinter as tk
import webbrowser
from tkinter import font as tkfont
from tkinter import messagebox, ttk

import psutil

SYSTEM_NAMES = {"system", "svchost.exe", "lsass.exe", "wininit.exe", "services.exe", "spoolsv.exe", "system idle process"}
PROTECTED_PIDS = {0, 4}
LOCAL_ADDRS = {"127.0.0.1", "::1", "localhost"}
INTERPRETERS = {"python.exe", "pythonw.exe", "python3.exe", "py.exe", "node.exe", "bun.exe", "deno.exe", "ruby.exe", "java.exe", "javaw.exe"}
REFRESH_MS = 3000

# Palette (dark)
BG = "#1b1c1f"
SURFACE = "#232428"
ROW_ALT = "#27292d"
RAISED = "#2e3035"
HOVER = "#383a40"
BORDER = "#34363c"
TEXT = "#e8e9eb"
MUTED = "#9a9ea6"
ACCENT = "#4f8cff"
SELECT = "#2c4a80"
WARN = "#f2a93b"
NET_ROW = "#33291b"
NET_ROW_ALT = "#382d1d"
DANGER = "#e5484d"
DANGER_HOVER = "#f2555a"
OK = "#46c46a"

COLUMNS = ("port", "proto", "label", "pid", "exposure", "addresses", "cmdline")
HEADINGS = {"port": "Port", "proto": "Proto", "label": "What", "pid": "PID", "exposure": "Reachable from",
            "addresses": "Bound to", "cmdline": "Command line"}
WIDTHS = {"port": 70, "proto": 56, "label": 210, "pid": 70, "exposure": 120, "addresses": 120, "cmdline": 260}


# ---------------------------------------------------------------- data

def friendly_label(name, args):
    """'serve.py · python' for interpreters running a script, else the program name."""
    if name.lower() not in INTERPRETERS:
        return name
    interp = name.lower().removesuffix(".exe").removesuffix("w") if name.lower().startswith("python") else name.lower().removesuffix(".exe")
    it = iter(args)
    for a in it:
        if a == "-m":
            return f"{next(it, '?')} · {interp}"
        if a in ("-c", "-e"):
            return f"inline code · {interp}"
        if not a.startswith("-"):
            return f"{os.path.basename(a)} · {interp}"
    return name


def proc_info(pid):
    info = {"name": "", "exe": "", "cmdline": "", "label": ""}
    args = []
    try:
        p = psutil.Process(pid)
        info["name"] = p.name()
        try:
            info["exe"] = p.exe()
        except (psutil.AccessDenied, psutil.ZombieProcess):
            pass
        try:
            full = p.cmdline()
            args = full[1:]
            info["cmdline"] = subprocess.list2cmdline(full)
        except (psutil.AccessDenied, psutil.ZombieProcess):
            pass
    except psutil.NoSuchProcess:
        info["name"] = "(exited)"
    except psutil.AccessDenied:
        info["name"] = "(access denied)"
    if pid == 4:
        info["name"] = "System"
    info["label"] = friendly_label(info["name"], args)
    return info


def listeners(include_udp):
    """One row per (protocol, port, pid), with all its bound addresses merged."""
    rows = {}
    for c in psutil.net_connections(kind="inet"):
        if not c.laddr:
            continue
        is_tcp = c.type == 1  # SOCK_STREAM
        if is_tcp and c.status != psutil.CONN_LISTEN:
            continue
        if not is_tcp and not include_udp:
            continue
        key = ("TCP" if is_tcp else "UDP", c.laddr.port, c.pid or 0)
        rows.setdefault(key, set()).add(c.laddr.ip)
    cache, out = {}, []
    for (proto, port, pid), addrs in rows.items():
        if pid not in cache:
            cache[pid] = proc_info(pid)
        local = addrs <= LOCAL_ADDRS
        out.append({"key": f"{proto}:{port}:{pid}", "proto": proto, "port": port, "pid": pid,
                    "addresses": ", ".join(sorted(addrs)), "local": local,
                    "exposure": "●  This PC" if local else "●  Network", **cache[pid]})
    return out


def script_path(pid):
    """For an interpreter, the script file it runs, resolved against its working folder."""
    try:
        p = psutil.Process(pid)
        if p.name().lower() not in INTERPRETERS:
            return ""
        args, cwd = p.cmdline()[1:], p.cwd()
    except (psutil.Error, OSError):
        return ""
    for a in args:
        if a.startswith("-"):
            continue
        cand = a if os.path.isabs(a) else os.path.join(cwd, a)
        if os.path.isfile(cand):
            return os.path.normpath(cand)
    return ""


def open_in_explorer(path):
    if path and os.path.isfile(path):
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        return True
    if path and os.path.isdir(path):
        subprocess.Popen(["explorer", os.path.normpath(path)])
        return True
    return False


def ago(ts):
    s = int(time.time() - ts)
    for unit, n in (("d", 86400), ("h", 3600), ("min", 60)):
        if s >= n:
            return f"{s // n} {unit} ago"
    return f"{s} s ago"


# ---------------------------------------------------------------- UI

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Portwatch")
        self.scale = self.winfo_fpixels("1i") / 96
        self.geometry(f"{self.px(1380)}x{self.px(760)}")
        self.minsize(self.px(900), self.px(480))
        self.configure(bg=BG)
        self.data, self.detail_key, self.auto_job, self.flash_job = [], None, None, None
        self.sort_col, self.sort_rev = "port", False

        self.setup_fonts()
        self.setup_style()
        self.build()
        self.dark_titlebar()
        self.refresh()
        self.toggle_auto()

    def px(self, n):
        return int(n * self.scale)

    # ---- look
    def setup_fonts(self):
        fams = set(tkfont.families())
        ui = "Segoe UI Variable Text" if "Segoe UI Variable Text" in fams else "Segoe UI"
        mono = next((f for f in ("Cascadia Mono", "Cascadia Code", "Consolas") if f in fams), "Courier New")
        F = tkfont.Font
        self.f_ui = F(self, family=ui, size=10)
        self.f_bold = F(self, family=ui, size=10, weight="bold")
        self.f_small = F(self, family=ui, size=9)
        self.f_title = F(self, family="Segoe UI", size=18, weight="bold")
        self.f_h2 = F(self, family="Segoe UI", size=15, weight="bold")
        self.f_mono = F(self, family=mono, size=9)

    def setup_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, fieldbackground=RAISED, bordercolor=BORDER,
                    lightcolor=BG, darkcolor=BG, troughcolor=BG, focuscolor=ACCENT, font=self.f_ui)
        s.configure("TFrame", background=BG)
        s.configure("Card.TFrame", background=SURFACE)
        s.configure("TLabel", background=BG, foreground=TEXT)
        s.configure("Muted.TLabel", foreground=MUTED, font=self.f_small)
        s.configure("Title.TLabel", font=self.f_title)
        s.configure("Card.TLabel", background=SURFACE)
        s.configure("CardMuted.TLabel", background=SURFACE, foreground=MUTED, font=self.f_small)
        s.configure("CardH2.TLabel", background=SURFACE, font=self.f_h2)
        s.configure("Status.TLabel", background=SURFACE, foreground=MUTED, font=self.f_small)
        s.configure("Chip.TLabel", background=RAISED, foreground=TEXT, padding=(self.px(10), self.px(3)), font=self.f_small)
        s.configure("WarnChip.TLabel", background=NET_ROW, foreground=WARN, padding=(self.px(10), self.px(3)), font=self.f_small)
        s.configure("OkChip.TLabel", background="#1d3324", foreground=OK, padding=(self.px(10), self.px(3)), font=self.f_small)

        pad = (self.px(14), self.px(6))
        for name, bg, hover, fg in (("TButton", RAISED, HOVER, TEXT), ("Accent.TButton", ACCENT, "#6a9eff", "white"),
                                    ("Danger.TButton", DANGER, DANGER_HOVER, "white")):
            s.configure(name, background=bg, foreground=fg, borderwidth=0, padding=pad, relief="flat",
                        lightcolor=bg, darkcolor=bg, bordercolor=bg, focusthickness=0, anchor="center")
            s.map(name, background=[("disabled", SURFACE), ("pressed", hover), ("active", hover)],
                  foreground=[("disabled", MUTED)],
                  lightcolor=[("active", hover)], darkcolor=[("active", hover)], bordercolor=[("active", hover)])

        s.configure("TEntry", fieldbackground=RAISED, foreground=TEXT, insertcolor=TEXT, bordercolor=BORDER,
                    lightcolor=RAISED, darkcolor=RAISED, padding=(self.px(8), self.px(5)))
        s.map("TEntry", bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)])
        s.configure("TCheckbutton", background=BG, foreground=TEXT, indicatorbackground=RAISED,
                    indicatorforeground="white", indicatormargin=(0, 0, self.px(6), 0), focusthickness=0)
        s.map("TCheckbutton", background=[("active", BG)],
              indicatorbackground=[("selected", ACCENT), ("active", HOVER)])

        s.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=TEXT, borderwidth=0,
                    rowheight=self.px(30), font=self.f_ui)
        s.map("Treeview", background=[("selected", SELECT)], foreground=[("selected", "white")])
        s.configure("Treeview.Heading", background=RAISED, foreground=MUTED, relief="flat", borderwidth=0,
                    padding=(self.px(8), self.px(7)), font=self.f_bold, lightcolor=RAISED, darkcolor=RAISED,
                    bordercolor=BORDER)
        s.map("Treeview.Heading", background=[("active", HOVER)], foreground=[("active", TEXT)])
        s.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])

        for orient in ("Vertical", "Horizontal"):
            s.configure(f"{orient}.TScrollbar", background=RAISED, troughcolor=SURFACE, bordercolor=SURFACE,
                        lightcolor=RAISED, darkcolor=RAISED, arrowcolor=MUTED, gripcount=0, relief="flat")
            s.map(f"{orient}.TScrollbar", background=[("active", HOVER)])
        s.configure("TPanedwindow", background=BG)
        s.configure("Sash", sashthickness=self.px(8), background=BG, lightcolor=BG, bordercolor=BG)

    def dark_titlebar(self):
        try:
            self.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            on = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on))
        except Exception:
            pass

    # ---- layout
    def build(self):
        P = self.px
        top = ttk.Frame(self, padding=(P(20), P(16), P(20), P(10)))
        top.pack(fill="x")
        ttk.Label(top, text="Portwatch", style="Title.TLabel").pack(side="left")
        self.chip_total = ttk.Label(top, style="Chip.TLabel")
        self.chip_total.pack(side="left", padx=(P(16), P(6)))
        self.chip_net = ttk.Label(top, style="WarnChip.TLabel")
        self.chip_net.pack(side="left")
        ttk.Button(top, text="⟳  Refresh", command=self.refresh).pack(side="right")

        bar = ttk.Frame(self, padding=(P(20), 0, P(20), P(12)))
        bar.pack(fill="x")
        self.filter_var = tk.StringVar()
        self.filter_var.trace_add("write", lambda *_: self.render())
        self.search = ttk.Entry(bar, textvariable=self.filter_var, width=34)
        self.search.pack(side="left")
        self.search_hint = tk.Label(bar, text="Search port, program, path…   (Ctrl+F)", bg=RAISED, fg=MUTED,
                                    font=self.f_ui, cursor="xterm")
        self.search_hint.place(in_=self.search, x=P(9), rely=0.5, anchor="w")
        self.search_hint.bind("<Button-1>", lambda e: self.search.focus_set())
        self.filter_var.trace_add("write", lambda *_: self.update_hint())

        self.hide_system = tk.BooleanVar(value=True)
        self.show_udp = tk.BooleanVar(value=False)
        self.net_only = tk.BooleanVar(value=False)
        self.auto = tk.BooleanVar(value=True)
        for text, var, cmd in (("Hide Windows services", self.hide_system, self.render),
                               ("Network-reachable only", self.net_only, self.render),
                               ("Include UDP", self.show_udp, self.refresh),
                               ("Live", self.auto, self.toggle_auto)):
            ttk.Checkbutton(bar, text=text, variable=var, command=cmd).pack(side="left", padx=(P(18), 0))

        panes = ttk.Panedwindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=P(20), pady=(0, P(12)))

        table = ttk.Frame(panes, style="Card.TFrame")
        self.tree = ttk.Treeview(table, columns=COLUMNS, show="headings", selectmode="browse")
        for col in COLUMNS:
            self.tree.heading(col, text=HEADINGS[col], anchor="w", command=lambda c=col: self.sort_by(c))
            self.tree.column(col, width=P(WIDTHS[col]), minwidth=P(40), anchor="w", stretch=(col == "cmdline"))
        self.tree.tag_configure("even", background=SURFACE)
        self.tree.tag_configure("odd", background=ROW_ALT)
        self.tree.tag_configure("net_even", background=NET_ROW, foreground="#f6d7a6")
        self.tree.tag_configure("net_odd", background=NET_ROW_ALT, foreground="#f6d7a6")
        ysb = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ysb.set)
        ysb.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        panes.add(table, weight=3)

        self.detail = ttk.Frame(panes, style="Card.TFrame", padding=(P(20), P(18)))
        panes.add(self.detail, weight=2)
        self.panes = panes
        self.sash_set = False

        def place_sash(_e=None):
            w = panes.winfo_width()
            if not self.sash_set and w > self.px(900):
                panes.sashpos(0, w - self.px(520))
                self.sash_set = True
        panes.bind("<Configure>", place_sash, add="+")
        self.wrap_labels = []
        self.detail.bind("<Configure>", lambda e: self.rewrap())

        self.status = ttk.Label(self, style="Status.TLabel", padding=(P(20), P(6)), anchor="w")
        self.status.pack(fill="x", side="bottom")

        m = tk.Menu(self, tearoff=0, bg=RAISED, fg=TEXT, activebackground=ACCENT, activeforeground="white",
                    bd=0, relief="flat", font=self.f_ui)
        m.add_command(label="Open in browser", command=self.open_browser)
        m.add_command(label="Open folder", command=self.open_folder)
        m.add_command(label="Copy command line", command=self.copy_cmdline)
        m.add_command(label="Copy PID", command=lambda: self.copy(str(self.selected()["pid"]), "PID") if self.selected() else None)
        m.add_separator()
        m.add_command(label="Stop program…", command=self.kill, foreground=DANGER_HOVER)
        self.menu = m

        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_detail())
        self.tree.bind("<Double-1>", lambda e: self.open_folder())
        self.tree.bind("<Return>", lambda e: self.open_browser())
        self.tree.bind("<Button-3>", self.popup)
        self.tree.bind("<Delete>", lambda e: self.kill())
        self.bind("<F5>", lambda e: self.refresh())
        self.bind("<Control-f>", lambda e: (self.search.focus_set(), "break"))
        self.search.bind("<Escape>", lambda e: (self.filter_var.set(""), self.tree.focus_set()))
        self.show_detail()

    def rewrap(self):
        width = self.detail.winfo_width() - self.px(40)
        for lbl, offset in self.wrap_labels:
            if lbl.winfo_exists():
                lbl.configure(wraplength=max(self.px(120), width - offset))

    def update_hint(self):
        if self.filter_var.get():
            self.search_hint.place_forget()
        else:
            self.search_hint.place(in_=self.search, x=self.px(9), rely=0.5, anchor="w")

    # ---- data flow
    def refresh(self):
        try:
            self.data = listeners(self.show_udp.get())
        except psutil.Error as e:
            self.flash(f"Could not read connections: {e}")
            self.data = []
        self.render()
        if self.detail_key and not any(r["key"] == self.detail_key for r in self.data):
            self.show_detail()

    def visible_rows(self):
        needle = self.filter_var.get().lower().strip()
        rows = []
        for r in self.data:
            if self.hide_system.get() and (r["name"].lower() in SYSTEM_NAMES or r["pid"] in PROTECTED_PIDS):
                continue
            if self.net_only.get() and r["local"]:
                continue
            if needle and needle not in " ".join(str(r[c]) for c in COLUMNS + ("exe",)).lower():
                continue
            rows.append(r)
        key = (lambda r: r[self.sort_col].lower()) if isinstance(rows[0][self.sort_col] if rows else 0, str) else (lambda r: r[self.sort_col])
        rows.sort(key=lambda r: (key(r), r["port"]), reverse=self.sort_rev)
        return rows

    def render(self):
        """Update the table in place, so scroll position and selection survive a live refresh."""
        rows = self.visible_rows()
        wanted = {r["key"] for r in rows}
        for iid in self.tree.get_children():
            if iid not in wanted:
                self.tree.delete(iid)
        for i, r in enumerate(rows):
            parity = "odd" if i % 2 else "even"
            tag = parity if r["local"] else f"net_{parity}"
            vals = [r[c] for c in COLUMNS]
            if self.tree.exists(r["key"]):
                self.tree.item(r["key"], values=vals, tags=(tag,))
                self.tree.move(r["key"], "", i)
            else:
                self.tree.insert("", i, iid=r["key"], values=vals, tags=(tag,))
        for col in COLUMNS:
            arrow = ("  ▼" if self.sort_rev else "  ▲") if col == self.sort_col else ""
            self.tree.heading(col, text=HEADINGS[col] + arrow)

        net = sum(1 for r in self.data if not r["local"] and r["pid"] not in PROTECTED_PIDS and r["name"].lower() not in SYSTEM_NAMES)
        self.chip_total.config(text=f"{len(rows)} shown · {len(self.data)} listening")
        if net:
            self.chip_net.config(text=f"⚠  {net} app port{'s' if net != 1 else ''} open to your network", style="WarnChip.TLabel")
        else:
            self.chip_net.config(text="✓  no app ports open to your network", style="OkChip.TLabel")
        if not self.flash_job:
            self.set_status()

    def set_status(self):
        live = "live, every 3 s" if self.auto.get() else "paused"
        self.status.config(text=f"Updated {dt.datetime.now():%H:%M:%S} ({live})   ·   "
                                "double-click: open folder   ·   Enter: open in browser   ·   Del: stop   ·   right-click: more")

    def flash(self, msg):
        if self.flash_job:
            self.after_cancel(self.flash_job)
        self.status.config(text=msg, foreground=TEXT)

        def clear():
            self.flash_job = None
            self.status.config(foreground=MUTED)
            self.set_status()
        self.flash_job = self.after(3500, clear)

    def sort_by(self, col):
        self.sort_rev = not self.sort_rev if self.sort_col == col else False
        self.sort_col = col
        self.render()

    def toggle_auto(self):
        if self.auto_job:
            self.after_cancel(self.auto_job)
            self.auto_job = None
        if self.auto.get():
            self.auto_job = self.after(REFRESH_MS, self.tick)
        self.set_status()

    def tick(self):
        self.refresh()
        self.auto_job = self.after(REFRESH_MS, self.tick)

    def selected(self):
        sel = self.tree.selection()
        return next((r for r in self.data if r["key"] == sel[0]), None) if sel else None

    def popup(self, event):
        iid = self.tree.identify_row(event.y)
        if iid:
            self.tree.selection_set(iid)
            self.menu.tk_popup(event.x_root, event.y_root)

    # ---- detail panel
    def show_detail(self):
        r = self.selected()
        key = r["key"] if r else None
        if key == self.detail_key and key is not None:
            return
        self.detail_key = key
        for w in self.detail.winfo_children():
            w.destroy()
        self.wrap_labels = []
        P = self.px
        if not r:
            ttk.Label(self.detail, text="Nothing selected", style="CardH2.TLabel").pack(anchor="w")
            hint = ttk.Label(self.detail, style="CardMuted.TLabel", justify="left",
                             text="Pick a row to see which program holds the port, where it lives and what started it.\n\n"
                                  "Orange rows can be reached by other devices on your network; the rest only by this PC.")
            hint.pack(anchor="w", pady=(P(6), 0))
            self.wrap_labels.append((hint, 0))
            self.rewrap()
            return

        info, script = {}, script_path(r["pid"])
        try:
            p = psutil.Process(r["pid"])
            with p.oneshot():
                def get(fn, default="—"):
                    try:
                        return fn()
                    except (psutil.AccessDenied, psutil.ZombieProcess, OSError):
                        return default
                created = get(p.create_time, None)
                info["Started"] = f"{dt.datetime.fromtimestamp(created):%Y-%m-%d %H:%M}  ({ago(created)})" if created else "—"
                info["Working folder"] = get(p.cwd)
                info["User"] = get(p.username)
                info["Memory"] = get(lambda: f"{p.memory_info().rss / 2**20:,.0f} MB")
                chain, q = [], p
                for _ in range(5):
                    q = get(q.parent, None)
                    if not q:
                        break
                    chain.append(f"{get(q.name, '?')} ({q.pid})")
                info["Started by"] = "  ←  ".join(chain) or "—"
                kids = get(lambda: p.children(recursive=True), [])
                if kids:
                    info["Child processes"] = ", ".join(f"{get(k.name, '?')} ({k.pid})" for k in kids[:8]) + (" …" if len(kids) > 8 else "")
        except psutil.NoSuchProcess:
            info["Status"] = "process has exited"

        ttk.Label(self.detail, text=r["label"], style="CardH2.TLabel").pack(anchor="w")
        ttk.Label(self.detail, text=f"PID {r['pid']}   ·   {r['name']}", style="CardMuted.TLabel").pack(anchor="w", pady=(P(2), P(12)))

        ports = sorted({(x["proto"], x["port"]) for x in self.data if x["pid"] == r["pid"]}, key=lambda t: t[1])
        chips = ttk.Frame(self.detail, style="Card.TFrame")
        chips.pack(anchor="w", fill="x", pady=(0, P(16)))
        ttk.Label(chips, text="✓  This PC only" if r["local"] else "⚠  Reachable from your network",
                  style="OkChip.TLabel" if r["local"] else "WarnChip.TLabel").pack(side="left")
        port_chip = ttk.Label(chips, text="Ports  " + ", ".join(f"{pt}" + ("/udp" if pr == "UDP" else "") for pr, pt in ports),
                              style="Chip.TLabel")
        port_chip.pack(side="left", padx=(P(6), 0))

        grid = ttk.Frame(self.detail, style="Card.TFrame")
        grid.pack(fill="x", anchor="w")
        grid.columnconfigure(1, weight=1)
        fields = [("Bound to", r["addresses"])]
        if script:
            fields.append(("Script", script))
        fields.append(("Program file", r["exe"] or "—"))
        fields += list(info.items())
        for i, (k, v) in enumerate(fields):
            ttk.Label(grid, text=k, style="CardMuted.TLabel").grid(row=i, column=0, sticky="nw", padx=(0, P(14)), pady=P(4))
            val = ttk.Label(grid, text=v, style="Card.TLabel", justify="left")
            val.grid(row=i, column=1, sticky="w", pady=P(4))
            self.wrap_labels.append((val, P(130)))

        ttk.Label(self.detail, text="Command line", style="CardMuted.TLabel").pack(anchor="w", pady=(P(14), P(4)))
        txt = tk.Text(self.detail, height=4, wrap="char", font=self.f_mono, bg=BG, fg=TEXT, bd=0, relief="flat",
                      padx=P(10), pady=P(8), highlightthickness=0, insertbackground=TEXT)
        txt.insert("1.0", r["cmdline"] or "(not readable without administrator rights)")
        txt.config(state="disabled")
        txt.pack(fill="x")

        btns = ttk.Frame(self.detail, style="Card.TFrame")
        btns.pack(fill="x", pady=(P(16), 0))
        actions = [("Open folder", "TButton", self.open_folder), ("Copy command", "TButton", self.copy_cmdline)]
        if r["proto"] == "TCP":
            actions.insert(0, ("Open in browser", "Accent.TButton", self.open_browser))
        for i, (text, style, cmd) in enumerate(actions):
            btns.columnconfigure(i, weight=1, uniform="b")
            ttk.Button(btns, text=text, style=style, command=cmd).grid(row=0, column=i, sticky="ew",
                                                                        padx=(0 if i == 0 else P(8), 0))
        stop = ttk.Button(self.detail, text="Stop program", style="Danger.TButton", command=self.kill)
        stop.pack(fill="x", pady=(P(8), 0))
        if r["pid"] in PROTECTED_PIDS:
            stop.state(["disabled"])
        self.rewrap()

    # ---- actions
    def kill(self):
        r = self.selected()
        if not r or r["pid"] in PROTECTED_PIDS:
            return
        msg = (f"Stop {r['label']} (PID {r['pid']})?\n\nIt listens on {r['proto']} {r['port']}. "
               "Stopping it ends the whole program, including anything else it is doing.")
        if r["name"].lower() in SYSTEM_NAMES:
            msg += "\n\nWARNING: this is a Windows system process. Stopping it can crash or destabilise Windows."
        if not messagebox.askyesno("Stop program?", msg, icon="warning", default="no", parent=self):
            return
        try:
            p = psutil.Process(r["pid"])
            p.terminate()
            try:
                p.wait(3)
            except psutil.TimeoutExpired:
                p.kill()
                p.wait(3)
            self.flash(f"Stopped {r['label']} (PID {r['pid']})")
        except psutil.NoSuchProcess:
            self.flash("It had already exited.")
        except psutil.AccessDenied:
            messagebox.showerror("Portwatch", "Access denied. Run Portwatch as administrator to stop this one.", parent=self)
        except psutil.TimeoutExpired:
            messagebox.showerror("Portwatch", "The process did not exit.", parent=self)
        self.refresh()

    def open_folder(self):
        r = self.selected()
        if r and not open_in_explorer(script_path(r["pid"]) or r["exe"]):
            self.flash("No file path available for this process (system process or access denied).")

    def copy(self, text, what):
        self.clipboard_clear()
        self.clipboard_append(text)
        self.flash(f"Copied {what}")

    def copy_cmdline(self):
        r = self.selected()
        if r:
            self.copy(r["cmdline"] or r["exe"], "command line")

    def open_browser(self):
        r = self.selected()
        if r and r["proto"] == "TCP":
            webbrowser.open(f"http://localhost:{r['port']}/")


if __name__ == "__main__":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # crisp text on scaled displays
    except Exception:
        pass
    App().mainloop()
