"""Tk controls and display for the local facial analysis application."""
from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from pathlib import Path
from time import perf_counter
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from .calibration_capture import DEFAULT_SECONDS
from .gui_controller import ActionResult, AppActions, GuiController
from .monitor import STAGES, ResourceMonitor, WindowStats
from .playback import LiveOptions, LiveStatus, PreviewFrame, identity_status_text

# Dark palette shared by every widget.
BG = "#0d1117"
SURFACE = "#161b22"
RAISED = "#1f2630"
HOVER = "#28303c"
BORDER = "#2d3542"
TEXT = "#e6edf3"
MUTED = "#8b949e"
FAINT = "#525c69"
ACCENT = "#2f81f7"
ACCENT_ACTIVE = "#1f6feb"
SUCCESS = "#3fb950"
WARNING = "#d29922"
DANGER = "#f85149"
DANGER_BG = "#2d1619"
DISABLED = "#1a2029"
DISABLED_BORDER = "#252c36"
VIDEO_BG = "#05070a"
FONT = "Segoe UI"
# Short stage names for the compact pipeline readout.
STAGE_NAMES = {
    "read": "Read", "detection": "Detect", "alignment_embedding": "Align + embed",
    "age_gender": "Age & gender", "expression": "Expression", "draw": "Draw",
}


def enable_dpi_awareness() -> None:
    """Render at the display's native resolution instead of a blurred, scaled bitmap."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def dark_title_bar(window: tk.Misc) -> None:
    """Ask Windows 10 20H1+ for a dark title bar. Older systems keep the default."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        handle = ctypes.windll.user32.GetParent(window.winfo_id())
        enabled = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(handle, 20, ctypes.byref(enabled), ctypes.sizeof(enabled))
    except (AttributeError, OSError):
        pass


def _switch_image(scale: float, *, on: bool, enabled: bool) -> ImageTk.PhotoImage:
    width, height, factor = round(34 * scale), round(18 * scale), 4
    image = Image.new("RGBA", (width * factor, height * factor), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if enabled:
        track, knob = (ACCENT if on else "#3a4352"), "#ffffff"
    else:
        track, knob = ("#24456f" if on else "#262d37"), "#6e7681"
    big_h = height * factor
    draw.rounded_rectangle((0, 0, width * factor - 1, big_h - 1), radius=big_h // 2, fill=track)
    radius = big_h // 2 - 3 * factor
    center_x = width * factor - big_h // 2 if on else big_h // 2
    draw.ellipse((center_x - radius, big_h // 2 - radius, center_x + radius, big_h // 2 + radius), fill=knob)
    return ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.LANCZOS))


def configure_style(root: tk.Tk) -> float:
    """Apply the dark theme and return the display scale relative to 96 DPI."""
    scale = max(1.0, root.winfo_fpixels("1i") / 96)

    def px(value: float) -> int:
        return round(value * scale)

    root.configure(background=BG)
    root.option_add("*TCombobox*Listbox.background", RAISED)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        ".", background=BG, foreground=TEXT, fieldbackground=RAISED, bordercolor=BORDER, lightcolor=BORDER,
        darkcolor=BORDER, troughcolor=SURFACE, focuscolor=ACCENT, insertcolor=TEXT, font=(FONT, 10),
        selectbackground=ACCENT, selectforeground="white",
    )
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=SURFACE)
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("Card.TLabel", background=SURFACE, foreground=TEXT)
    style.configure("Muted.TLabel", background=SURFACE, foreground=MUTED, font=(FONT, 9))
    style.configure("Section.TLabel", background=SURFACE, foreground=MUTED, font=(FONT, 8, "bold"))
    style.configure("Title.TLabel", background=SURFACE, foreground=TEXT, font=(FONT, 14, "bold"))
    style.configure("Metric.TLabel", background=SURFACE, foreground=TEXT, font=(FONT, 16, "bold"))
    style.configure("Caption.TLabel", background=SURFACE, foreground=MUTED, font=(FONT, 8, "bold"))

    button = {"padding": (px(12), px(6)), "relief": "flat", "focusthickness": 0, "anchor": "center"}
    style.configure("TButton", background=RAISED, foreground=TEXT, bordercolor=BORDER,
                    lightcolor=RAISED, darkcolor=RAISED, **button)
    style.map("TButton", background=[("disabled", DISABLED), ("pressed", HOVER), ("active", HOVER)],
              foreground=[("disabled", FAINT)], bordercolor=[("disabled", DISABLED_BORDER)],
              lightcolor=[("disabled", DISABLED), ("active", HOVER)], darkcolor=[("disabled", DISABLED), ("active", HOVER)])
    style.configure("Accent.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT, font=(FONT, 10, "bold"), **button)
    style.map("Accent.TButton", background=[("disabled", "#1a2b44"), ("pressed", ACCENT_ACTIVE), ("active", ACCENT_ACTIVE)],
              foreground=[("disabled", "#5c7290")], bordercolor=[("disabled", "#1a2b44")],
              lightcolor=[("disabled", "#1a2b44"), ("active", ACCENT_ACTIVE)],
              darkcolor=[("disabled", "#1a2b44"), ("active", ACCENT_ACTIVE)])
    style.configure("Danger.TButton", background=DANGER_BG, foreground="#ff7b72", bordercolor="#5a2a2a",
                    lightcolor=DANGER_BG, darkcolor=DANGER_BG, **button)
    style.map("Danger.TButton", background=[("disabled", DISABLED), ("pressed", "#4a2024"), ("active", "#3d1c20")],
              foreground=[("disabled", FAINT)], bordercolor=[("disabled", DISABLED_BORDER)],
              lightcolor=[("disabled", DISABLED), ("active", "#3d1c20")],
              darkcolor=[("disabled", DISABLED), ("active", "#3d1c20")])

    style.configure("TEntry", fieldbackground=RAISED, foreground=TEXT, bordercolor=BORDER, lightcolor=RAISED,
                    darkcolor=RAISED, insertcolor=TEXT, padding=px(4))
    style.map("TEntry", fieldbackground=[("disabled", SURFACE)], foreground=[("disabled", FAINT)],
              bordercolor=[("focus", ACCENT)])
    style.configure("TSpinbox", fieldbackground=RAISED, foreground=TEXT, background=RAISED, bordercolor=BORDER,
                    lightcolor=RAISED, darkcolor=RAISED, arrowcolor=TEXT, insertcolor=TEXT, padding=px(3))
    style.configure("Vertical.TScrollbar", background=RAISED, troughcolor=RAISED, bordercolor=RAISED,
                    lightcolor=RAISED, darkcolor=RAISED, arrowcolor=MUTED)
    style.map("Vertical.TScrollbar", background=[("active", HOVER)])

    images = {
        (on, enabled): _switch_image(scale, on=on, enabled=enabled)
        for on in (False, True) for enabled in (False, True)
    }
    root._switch_images = images  # Tk keeps no reference of its own.
    style.element_create(
        "Switch.indicator", "image", images[False, True],
        ("disabled", "selected", images[True, False]), ("disabled", images[False, False]),
        ("selected", images[True, True]),
        border=0, sticky="w",
    )
    style.layout("Switch.TCheckbutton", [
        ("Checkbutton.padding", {"sticky": "nswe", "children": [
            ("Switch.indicator", {"side": "left", "sticky": ""}),
            ("Checkbutton.label", {"side": "left", "sticky": "nswe"}),
        ]}),
    ])
    style.configure("Switch.TCheckbutton", background=SURFACE, foreground=TEXT, padding=(0, px(3)),
                    indicatormargin=0)
    style.map("Switch.TCheckbutton", background=[("active", SURFACE)], foreground=[("disabled", FAINT)])

    style.configure("Segment.Toolbutton", background=RAISED, foreground=MUTED, bordercolor=BORDER,
                    lightcolor=RAISED, darkcolor=RAISED, padding=(px(11), px(3)), anchor="center",
                    font=(FONT, 9, "bold"))
    style.map("Segment.Toolbutton",
              background=[("disabled", SURFACE), ("selected", ACCENT), ("active", HOVER)],
              foreground=[("disabled", FAINT), ("selected", "white"), ("active", TEXT)],
              lightcolor=[("selected", ACCENT)], darkcolor=[("selected", ACCENT)])
    return scale


def _listbox(parent: tk.Misc, height: int, **options) -> tk.Listbox:
    return tk.Listbox(
        parent, height=height, exportselection=False, activestyle="none", background=RAISED, foreground=TEXT,
        selectbackground=ACCENT, selectforeground="white", relief="flat", borderwidth=0, highlightthickness=0,
        font=(FONT, 10), **options,
    )


def dialog(parent: tk.Tk, title: str) -> tuple[tk.Toplevel, ttk.Frame]:
    window = tk.Toplevel(parent, background=SURFACE)
    window.title(title)
    window.transient(parent)
    window.resizable(False, False)
    form = ttk.Frame(window, padding=20, style="Card.TFrame")
    form.pack(fill="both", expand=True)
    dark_title_bar(window)
    return window, form


def enrollment_dialog(parent: tk.Tk, gallery_path: Path, consent_path: Path) -> str | None:
    window, form = dialog(parent, "Enroll a volunteer")
    form.columnconfigure(1, weight=1)
    ttk.Label(form, text="Enroll a volunteer", style="Title.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Label(form, text="NAME OR ALIAS", style="Section.TLabel").grid(row=1, column=0, columnspan=2, sticky="w",
                                                                     pady=(14, 4))
    name = ttk.Entry(form, width=44)
    name.grid(row=2, column=0, columnspan=2, sticky="ew")
    instructions = (
        "Enrollment saves the name or alias and one mean face template locally. "
        "Remove it at any time with Delete or Clear gallery.\n\n"
        f"Gallery: {gallery_path}\nConsent details: {consent_path}"
    )
    ttk.Label(form, text=instructions, style="Muted.TLabel", wraplength=470, justify="left").grid(
        row=3, column=0, columnspan=2, sticky="w", pady=(14, 0),
    )
    agreed = tk.BooleanVar(window)
    result = None

    def accept() -> None:
        nonlocal result
        if agreed.get() and name.get().strip():
            result = name.get().strip()
            window.destroy()

    def update_button() -> None:
        enroll.configure(state="normal" if agreed.get() else "disabled")

    ttk.Checkbutton(form, text="  This person has agreed to enroll", variable=agreed, command=update_button,
                    style="Switch.TCheckbutton").grid(row=4, column=0, columnspan=2, sticky="w", pady=16)
    buttons = ttk.Frame(form, style="Card.TFrame")
    buttons.grid(row=5, column=0, columnspan=2, sticky="e")
    ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left", padx=(0, 8))
    enroll = ttk.Button(buttons, text="Enroll", command=accept, state="disabled", style="Accent.TButton")
    enroll.pack(side="left")
    window.bind("<Escape>", lambda _event: window.destroy())
    window.bind("<Return>", lambda _event: accept())
    name.focus_set()
    window.grab_set()
    parent.wait_window(window)
    return result


def calibration_dialog(parent: tk.Tk, names: tuple[str, ...], consent_path: Path):
    window, form = dialog(parent, "Calibrate identity threshold")
    form.columnconfigure(0, weight=1)
    ttk.Label(form, text="Calibrate identity threshold", style="Title.TLabel").grid(row=0, column=0, columnspan=2,
                                                                                    sticky="w")
    ttk.Label(form, text="ENROLLED VOLUNTEERS", style="Section.TLabel").grid(row=1, column=0, columnspan=2,
                                                                            sticky="w", pady=(14, 4))
    names_list = _listbox(form, min(8, max(2, len(names))), selectmode="multiple")
    names_list.insert(tk.END, *names)
    names_list.selection_set(0, tk.END)
    names_list.grid(row=2, column=0, columnspan=2, sticky="ew")
    unknowns = tk.StringVar(window, "1")
    seconds = tk.StringVar(window, f"{DEFAULT_SECONDS:g}")
    ttk.Label(form, text="Unenrolled volunteers", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=(14, 0))
    ttk.Spinbox(form, from_=1, to=99, textvariable=unknowns, width=6).grid(row=3, column=1, sticky="e", pady=(14, 0))
    ttk.Label(form, text="Seconds per clip", style="Card.TLabel").grid(row=4, column=0, sticky="w", pady=(8, 0))
    ttk.Entry(form, textvariable=seconds, width=8, justify="center").grid(row=4, column=1, sticky="e", pady=(8, 0))
    ttk.Label(
        form, text=f"Each person stands alone in front of the camera for one clip. Videos stay on this computer.\n\n"
                   f"Consent details: {consent_path}",
        style="Muted.TLabel", wraplength=440, justify="left",
    ).grid(row=5, column=0, columnspan=2, sticky="w", pady=14)
    result = None

    def accept() -> None:
        nonlocal result
        selected = tuple(names[index] for index in names_list.curselection())
        try:
            count, duration = int(unknowns.get()), float(seconds.get())
        except ValueError:
            messagebox.showerror("Calibration", "Enter a volunteer count and a duration in seconds.", parent=window)
            return
        if not selected or count < 1:
            messagebox.showerror("Calibration", "Select at least one volunteer from each group.", parent=window)
            return
        result = selected, count, duration
        window.destroy()

    buttons = ttk.Frame(form, style="Card.TFrame")
    buttons.grid(row=6, column=0, columnspan=2, sticky="e")
    ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left", padx=(0, 8))
    ttk.Button(buttons, text="Continue", command=accept, style="Accent.TButton").pack(side="left")
    window.bind("<Escape>", lambda _event: window.destroy())
    window.grab_set()
    parent.wait_window(window)
    return result


def _short_identity(text: str) -> tuple[str, str]:
    """Condense the identity status sentence for the narrow threshold card."""
    if text.startswith("Validated threshold"):
        return f"τ {text.rsplit(' ', 1)[-1]}  validated", SUCCESS
    if text.startswith("Default threshold"):
        return f"τ {text.rsplit(' ', 1)[-1]}  default", TEXT
    return {
        "Gallery is empty": ("Gallery empty", MUTED),
        "Identity off": ("Off", MUTED),
        "Identity unavailable": ("Unavailable", DANGER),
    }.get(text, (text, MUTED))


class AnalysisWindow:
    def __init__(self, root: tk.Tk, controller: GuiController, monitor: ResourceMonitor):
        self.root = root
        self.controller = controller
        self.monitor = monitor
        self.consent_path = controller.project / "docs" / "consent_form.md"
        self.stats = WindowStats()
        self.names: tuple[str, ...] = ()
        self.identity_overview = "Loading gallery"
        self.live_status: LiveStatus | None = None
        self.video_path: Path | None = None
        self.photo = None
        self.closing = False
        self.failed = False
        self.next_metrics = 0.0
        initial = controller.options()

        self.scale = configure_style(root)
        root.title("Facial Analysis")
        # Fit the window to the screen, which matters on scaled laptop displays.
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        width, height = min(self.px(1320), int(screen_w * 0.94)), min(self.px(860), int(screen_h * 0.88))
        root.geometry(f"{width}x{height}+{(screen_w - width) // 2}+{max(0, (screen_h - height) // 3)}")
        root.minsize(min(self.px(1100), width), min(self.px(620), height))
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self.message = tk.StringVar(root, "Loading gallery")
        self.camera = tk.StringVar(root, "0")
        self.source_label = tk.StringVar(root, "Camera 0")
        self.save_log = tk.BooleanVar(root)
        self.identity = tk.BooleanVar(root, initial.identity)
        self.age_gender = tk.BooleanVar(root, initial.age_gender)
        self.expression = tk.BooleanVar(root, initial.expression)
        self.mirror = tk.BooleanVar(root, initial.mirror)
        self.aligned = tk.BooleanVar(root, initial.aligned)
        self.step = tk.StringVar(root, str(initial.frame_step))
        self._header()

        body = ttk.Frame(root, padding=(self.px(16), self.px(14), self.px(16), 0))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        screen = tk.Frame(body, background=VIDEO_BG, highlightthickness=1, highlightbackground=BORDER)
        screen.grid(row=0, column=0, sticky="nsew", padx=(0, self.px(14)))
        # The image is fitted to the panel, so the panel must not grow with the image.
        screen.pack_propagate(False)
        self.video = tk.Label(screen, background=VIDEO_BG, foreground=MUTED, font=(FONT, 12),
                              text="Select a source and press Start")
        self.video.pack(fill="both", expand=True)
        sidebar = ttk.Frame(body, width=self.px(300))
        sidebar.grid(row=0, column=1, sticky="ns")
        sidebar.pack_propagate(False)
        self._module_controls(sidebar)
        self._gallery_controls(sidebar)
        self._status_panel()
        root.protocol("WM_DELETE_WINDOW", self._close)
        dark_title_bar(root)
        controller.refresh()
        self._sync_controls()
        root.after(15, self._poll)

    def px(self, value: float) -> int:
        return round(value * self.scale)

    def _card(self, parent: tk.Misc, title: str, *, expand: bool = False) -> ttk.Frame:
        outer = tk.Frame(parent, background=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        outer.pack(fill="both" if expand else "x", expand=expand, pady=(0, self.px(12)))
        inner = ttk.Frame(outer, style="Card.TFrame", padding=(self.px(14), self.px(12)))
        inner.pack(fill="both", expand=True)
        ttk.Label(inner, text=title.upper(), style="Section.TLabel").pack(anchor="w", pady=(0, self.px(6)))
        return inner

    def _header(self) -> None:
        bar = tk.Frame(self.root, background=SURFACE, highlightthickness=0)
        bar.grid(row=0, column=0, sticky="ew")
        tk.Frame(bar, background=BORDER, height=1).pack(side="bottom", fill="x")
        inner = ttk.Frame(bar, style="Card.TFrame", padding=(self.px(18), self.px(10)))
        inner.pack(fill="x")

        brand = ttk.Frame(inner, style="Card.TFrame")
        brand.pack(side="left")
        ttk.Label(brand, text="Facial Analysis", style="Title.TLabel").pack(anchor="w")
        ttk.Label(brand, text="Runs locally on this computer", style="Muted.TLabel").pack(anchor="w")

        self.stop_button = ttk.Button(inner, text="Stop", command=self._stop, style="Danger.TButton")
        self.stop_button.pack(side="right")
        self.start_button = ttk.Button(inner, text="Start", command=self._start_live, style="Accent.TButton")
        self.start_button.pack(side="right", padx=(0, self.px(8)))
        self.log_switch = ttk.Checkbutton(inner, text="  Save replay log", variable=self.save_log,
                                          style="Switch.TCheckbutton")
        self.log_switch.pack(side="right", padx=(0, self.px(18)))
        pill = tk.Frame(inner, background=RAISED, highlightthickness=1, highlightbackground=BORDER)
        pill.pack(side="right", padx=(0, self.px(18)))
        self.status_dot = tk.Label(pill, text="●", background=RAISED, foreground=MUTED, font=(FONT, 9))
        self.status_dot.pack(side="left", padx=(self.px(9), 0))
        self.message_label = tk.Label(pill, textvariable=self.message, background=RAISED, foreground=TEXT,
                                      font=(FONT, 9), width=22, anchor="w")
        self.message_label.pack(side="left", padx=(self.px(5), self.px(9)), pady=self.px(3))

        source = ttk.Frame(inner, style="Card.TFrame")
        source.pack(side="left", padx=(self.px(40), 0))
        ttk.Label(source, text="CAMERA", style="Section.TLabel").pack(side="left")
        self.camera_entry = ttk.Entry(source, textvariable=self.camera, width=3, justify="center")
        self.camera_entry.pack(side="left", padx=(self.px(6), self.px(8)))
        self.use_camera = ttk.Button(source, text="Use camera", command=self._use_camera)
        self.use_camera.pack(side="left")
        self.open_video = ttk.Button(source, text="Open video…", command=self._open_video)
        self.open_video.pack(side="left", padx=(self.px(6), 0))
        ttk.Label(source, textvariable=self.source_label, style="Muted.TLabel", width=24).pack(
            side="left", padx=(self.px(12), 0))

    def _module_controls(self, parent: ttk.Frame) -> None:
        modules = self._card(parent, "Modules")
        self.module_switches = []
        for label, var in (
            ("Identity", self.identity), ("Apparent age & gender label", self.age_gender),
            ("Facial expression", self.expression),
        ):
            self._switch(modules, label, var)
        tk.Frame(modules, background=BORDER, height=1).pack(fill="x", pady=self.px(8))
        for label, var in (("Mirror", self.mirror), ("Show aligned faces", self.aligned)):
            self._switch(modules, label, var)
        row = ttk.Frame(modules, style="Card.TFrame")
        row.pack(fill="x", pady=(self.px(6), 0))
        ttk.Label(row, text="Frame step", style="Card.TLabel").pack(side="left")
        segments = ttk.Frame(row, style="Card.TFrame")
        segments.pack(side="right")
        self.step_buttons = []
        for value in ("1", "2", "3"):
            button = ttk.Radiobutton(segments, text=value, value=value, variable=self.step,
                                     style="Segment.Toolbutton", command=self._set_options)
            button.pack(side="left", padx=(1, 0))
            self.step_buttons.append(button)

    def _switch(self, parent: ttk.Frame, label: str, var: tk.BooleanVar) -> None:
        switch = ttk.Checkbutton(parent, text=f"  {label}", variable=var, command=self._set_options,
                                 style="Switch.TCheckbutton")
        switch.pack(anchor="w", pady=self.px(2))
        self.module_switches.append(switch)

    def _gallery_controls(self, parent: ttk.Frame) -> None:
        panel = self._card(parent, "Identity gallery", expand=True)
        self.gallery_count = ttk.Label(panel, text="No one enrolled", style="Muted.TLabel")
        self.gallery_count.pack(anchor="w", pady=(0, self.px(6)))
        buttons = ttk.Frame(panel, style="Card.TFrame")
        buttons.pack(side="bottom", fill="x", pady=(self.px(10), 0))
        frame = tk.Frame(panel, background=RAISED, highlightthickness=1, highlightbackground=BORDER)
        frame.pack(fill="both", expand=True)
        self.name_list = _listbox(frame, 3)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.name_list.yview)
        self.name_list.configure(yscrollcommand=scroll.set)
        self.name_list.pack(side="left", fill="both", expand=True, padx=(self.px(8), 0), pady=self.px(4))
        scroll.pack(side="right", fill="y")
        self.name_list.bind("<<ListboxSelect>>", lambda _event: self._sync_controls())
        buttons.columnconfigure((0, 1), weight=1, uniform="gallery")
        self.enroll_button = ttk.Button(buttons, text="Enroll", command=self._enroll, style="Accent.TButton")
        self.enroll_button.grid(row=0, column=0, sticky="ew", padx=(0, self.px(4)))
        self.calibrate_button = ttk.Button(buttons, text="Calibrate", command=self._calibrate)
        self.calibrate_button.grid(row=0, column=1, sticky="ew", padx=(self.px(4), 0))
        self.delete_button = ttk.Button(buttons, text="Delete", command=self._delete, style="Danger.TButton")
        self.delete_button.grid(row=1, column=0, sticky="ew", padx=(0, self.px(4)), pady=(self.px(8), 0))
        self.clear_button = ttk.Button(buttons, text="Clear gallery", command=self._clear, style="Danger.TButton")
        self.clear_button.grid(row=1, column=1, sticky="ew", padx=(self.px(4), 0), pady=(self.px(8), 0))

    def _divider(self, parent: tk.Misc) -> None:
        tk.Frame(parent, background=BORDER, width=1).pack(side="left", fill="y", padx=self.px(18))

    def _status_panel(self) -> None:
        bar = tk.Frame(self.root, background=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        bar.grid(row=2, column=0, sticky="ew", padx=self.px(16), pady=(self.px(2), self.px(14)))
        inner = ttk.Frame(bar, style="Card.TFrame", padding=(self.px(18), self.px(10)))
        inner.pack(fill="x")

        tiles = ttk.Frame(inner, style="Card.TFrame")
        tiles.pack(side="left", fill="y")
        self.metric_values = {}
        for column, (key, caption, width) in enumerate((
            ("fps", "FPS", 5), ("latency", "LATENCY", 6), ("cpu", "CPU", 5),
            ("memory", "MEMORY", 7), ("gpu", "GPU", 4), ("vram", "VRAM", 8),
        )):
            ttk.Label(tiles, text=caption, style="Caption.TLabel").grid(row=0, column=column, sticky="w",
                                                                       padx=(0, self.px(14)))
            value = ttk.Label(tiles, text="—", style="Metric.TLabel", width=width)
            value.grid(row=1, column=column, sticky="w", padx=(0, self.px(14)))
            self.metric_values[key] = value
        self.devices = ttk.Label(tiles, text="Devices  —", style="Muted.TLabel")
        self.devices.grid(row=2, column=0, columnspan=6, sticky="w", pady=(self.px(6), 0))

        self._divider(inner)
        pipeline = ttk.Frame(inner, style="Card.TFrame")
        pipeline.pack(side="left", fill="y")
        ttk.Label(pipeline, text="PIPELINE  ·  MEDIAN / P95 MS", style="Caption.TLabel").grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, self.px(3)))
        self.stage_labels = {}
        stages = [key for key, _ in STAGES if key != "display_latency"]
        for index, key in enumerate(stages):
            row, column = 1 + index % 3, (index // 3) * 2
            ttk.Label(pipeline, text=STAGE_NAMES[key], style="Muted.TLabel").grid(row=row, column=column, sticky="w")
            value = ttk.Label(pipeline, text="—", style="Card.TLabel", width=10, anchor="e")
            value.grid(row=row, column=column + 1, sticky="e", padx=(self.px(6), self.px(16)))
            self.stage_labels[key] = value

        self._divider(inner)
        gates = ttk.Frame(inner, style="Card.TFrame")
        gates.pack(side="left", fill="both", expand=True)
        gates.columnconfigure(2, weight=1)
        ttk.Label(gates, text="DISPLAY THRESHOLDS", style="Caption.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, self.px(3)))
        self.thresholds = {}
        for row, (label, short) in enumerate((
            ("Identity", "Identity"), ("Apparent age", "Apparent age"),
            ("Gender label (dataset)", "Gender label"), ("Facial expression", "Expression"),
        ), 1):
            dot = tk.Label(gates, text="●", background=SURFACE, foreground=FAINT, font=(FONT, 7))
            dot.grid(row=row, column=0, sticky="w")
            ttk.Label(gates, text=short, style="Muted.TLabel").grid(row=row, column=1, sticky="w",
                                                                    padx=(self.px(5), self.px(10)))
            value = ttk.Label(gates, text="—", style="Card.TLabel")
            value.grid(row=row, column=2, sticky="w")
            self.thresholds[label] = dot, value

    def _camera_index(self) -> int:
        raw = self.camera.get().strip()
        if not raw.isascii() or not raw.isdigit():
            raise ValueError("Enter a non-negative camera index.")
        return int(raw)

    def _source(self) -> str:
        return str(self.video_path) if self.video_path is not None else str(self._camera_index())

    def _use_camera(self) -> None:
        self.video_path = None
        self.source_label.set(f"Camera {self.camera.get().strip()}")
        self.mirror.set(True)
        self._set_options()

    def _open_video(self) -> None:
        chosen = filedialog.askopenfilename(
            parent=self.root, title="Open video", filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All files", "*")],
        )
        if chosen:
            self.video_path = Path(chosen)
            self.source_label.set(self.video_path.name)
            self.mirror.set(False)
            self._set_options()

    def _set_options(self) -> None:
        self.controller.set_options(LiveOptions(
            self.identity.get(), self.age_gender.get(), self.expression.get(),
            self.mirror.get(), self.aligned.get(), int(self.step.get()),
        ))

    def _begin(self, callback, text: str, *, video: bool = False) -> None:
        if self.closing:
            return
        try:
            self._set_options()
            callback()
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror("Facial Analysis", str(exc), parent=self.root)
            return
        self.failed = False
        if video:
            self.stats.clear()
            self.live_status = None
            self.photo = None
            self.video.configure(image="", text="Starting…")
        self.message.set(text)
        self._sync_controls()

    def _start_live(self) -> None:
        self._begin(lambda: self.controller.start_live(self._source(), self.save_log.get()), "Running", video=True)

    def _stop(self) -> None:
        self.controller.stop()
        self.message.set("Stopping")

    def _enroll(self) -> None:
        name = enrollment_dialog(self.root, self.controller.gallery_path, self.consent_path)
        if name is None:
            return
        replace = name in self.names
        if replace and not messagebox.askyesno("Replace template", f"Replace the template for {name}?", parent=self.root):
            return
        self._begin(lambda: self.controller.enroll(self._source(), name, consent=True, replace=replace),
                    "Enrollment in progress", video=True)

    def _delete(self) -> None:
        selection = self.name_list.curselection()
        if selection:
            name = self.names[selection[0]]
            if messagebox.askyesno("Delete template", f"Delete the template for {name}?", parent=self.root):
                self._begin(lambda: self.controller.delete(name), "Deleting template")

    def _clear(self) -> None:
        if messagebox.askyesno("Clear gallery", "Delete every template in this gallery?", parent=self.root):
            self._begin(self.controller.clear, "Clearing gallery")

    def _calibrate(self) -> None:
        if self.names:
            result = calibration_dialog(self.root, self.names, self.consent_path)
            if result is not None:
                self._begin(lambda: self.controller.calibrate(self._camera_index(), *result),
                            "Calibration in progress", video=True)

    def _sync_controls(self) -> None:
        busy = self.controller.busy or self.closing
        editable = "disabled" if busy else "normal"
        for widget in (self.camera_entry, self.use_camera, self.open_video, self.log_switch, self.start_button,
                       self.enroll_button):
            widget.configure(state=editable)
        self.stop_button.configure(state="normal" if not self.closing and self.controller.action in ("live", "enroll", "calibrate")
                                   else "disabled")
        self.delete_button.configure(state="normal" if not busy and self.name_list.curselection() else "disabled")
        for widget in (self.clear_button, self.calibrate_button):
            widget.configure(state="normal" if not busy and self.names else "disabled")
        module_editable = not self.closing and (not busy or self.controller.action == "live")
        for widget in (*self.module_switches, *self.step_buttons):
            widget.configure(state="normal" if module_editable else "disabled")
        action = "" if self.closing else self.controller.action
        color = {"live": SUCCESS, "enroll": WARNING, "calibrate": WARNING}.get(action, MUTED)
        self.status_dot.configure(foreground=DANGER if self.failed and not action else color)

    def _show_frame(self, packet: PreviewFrame) -> None:
        if packet.done.is_set():
            return
        image = Image.fromarray(packet.image[:, :, ::-1])
        image.thumbnail((max(1, self.video.winfo_width()), max(1, self.video.winfo_height())), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(image, master=self.root)

        def submit() -> None:
            self.photo = photo
            self.video.configure(image=photo, text="")
            self.video.update_idletasks()

        timestamp = packet.present(submit)
        if timestamp is not None:
            if packet.status is not None:
                self.live_status = packet.status
            timing = dict(packet.timings_ms)
            if packet.display_latency_ms is not None:
                timing["display_latency"] = packet.display_latency_ms
            self.stats.add(timestamp, timing)

    def _handle_result(self, result: ActionResult) -> None:
        if result.names is not None:
            self.names = result.names
            self.name_list.delete(0, tk.END)
            self.name_list.insert(tk.END, *self.names)
            count = len(self.names)
            self.gallery_count.configure(
                text="No one enrolled" if not count else f"{count} enrolled" + ("" if count < 19 else " (full)"))
        if result.identity_status is not None:
            self.identity_overview = result.identity_status
        if result.action != "live":
            self.live_status = None
        if result.action in ("live", "enroll", "calibrate") and self.photo is None:
            self.video.configure(image="", text="Select a source and press Start")
        self.failed = result.error is not None
        self.message.set(result.message if result.error is None else "Operation failed")
        self._update_status()
        self._sync_controls()
        if result.error is not None:
            messagebox.showerror(result.action.title(), result.error, parent=self.root)

    def _update_status(self) -> None:
        report = self.stats.report(perf_counter())
        values = self.metric_values
        values["fps"].configure(text=f"{report.fps:.1f}" if report.fps else "—")
        latency = report.stages.get("display_latency")
        values["latency"].configure(text="—" if latency is None else f"{latency[0]:.0f} ms")
        for key, label in self.stage_labels.items():
            value = report.stages.get(key)
            label.configure(text="—" if value is None else f"{value[0]:.1f} / {value[1]:.1f}")

        resources = self.monitor.report()
        values["cpu"].configure(text="N/A" if resources.cpu_percent is None else f"{resources.cpu_percent:.0f}%")
        values["memory"].configure(
            text="N/A" if resources.memory_bytes is None else f"{resources.memory_bytes / 2**30:.2f} GB")
        values["gpu"].configure(text="N/A" if resources.gpu_percent is None else f"{resources.gpu_percent}%")
        used, total = resources.gpu_used, resources.gpu_total
        values["vram"].configure(text="N/A" if used is None or total is None else f"{used / 2**30:.1f}/{total / 2**30:.0f} GB")

        status = self.live_status
        identity = self.identity_overview
        if status is not None and status.identity_state != "disabled":
            identity = identity_status_text(status.identity_state, status.tau)
        text, color = _short_identity(identity)
        dot, value = self.thresholds["Identity"]
        dot.configure(foreground=color)
        value.configure(text=text)
        modules = status.attribute_modules if status is not None else {}
        for label, module, key, name in (
            ("Apparent age", "age_gender", "q", "q"), ("Gender label (dataset)", "age_gender", "tau_gender", "τ"),
            ("Facial expression", "expression", "tau_expression", "τ"),
        ):
            dot, value = self.thresholds[label]
            if status is None:
                dot.configure(foreground=FAINT)
                value.configure(text="—")
                continue
            gate = modules.get(module, {}).get(key)
            dot.configure(foreground=WARNING if gate is None else SUCCESS)
            value.configure(text="Not validated" if gate is None else f"{name} {gate:.3f}")
        if status is None:
            self.devices.configure(text="Devices  —")
        else:
            age = modules["age_gender"].get("device") or "N/A"
            expression = modules["expression"].get("device") or "N/A"
            self.devices.configure(text=(
                f"Devices  {status.detector} {status.detector_device.upper()} · "
                f"ArcFace {(status.encoder_device or 'N/A').upper()} · "
                f"Age & gender {age.upper()} · Expression {expression.upper()}"
            ))

    def _poll(self) -> None:
        if self.closing:
            if not self.controller.running and not self.monitor.running:
                self.root.destroy()
                return
        else:
            packet = self.controller.frames.take()
            if packet is not None:
                self._show_frame(packet)
            consent = self.controller.take_consent()
            if consent is not None:
                approved = messagebox.askyesno(
                    "Recording consent",
                    f"{consent.prompt}\n\nConfirm this person has agreed to the local recording.\n\n"
                    f"Consent details: {self.consent_path}",
                    parent=self.root, default=messagebox.NO,
                )
                consent.response.put_nowait(approved)
            result = self.controller.take_result()
            if result is not None:
                self._handle_result(result)
            now = perf_counter()
            if now >= self.next_metrics:
                self._update_status()
                self.next_metrics = now + 1
        self.root.after(15, self._poll)

    def _close(self) -> None:
        self.closing = True
        self.controller.stop()
        self.monitor.request_stop()
        self.message.set("Closing")
        self._sync_controls()


def run_gui(config: Path, actions: AppActions, project: Path) -> int:
    enable_dpi_awareness()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"Could not open the Tkinter window: {exc}") from exc
    controller = GuiController(config, actions, project)
    monitor = ResourceMonitor()
    monitor.start()
    try:
        AnalysisWindow(root, controller, monitor)
        root.mainloop()
    finally:
        controller.stop()
        monitor.request_stop()
        controller.join()
        monitor.join()
    return 0
