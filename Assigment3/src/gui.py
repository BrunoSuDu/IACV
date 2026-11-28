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
from .evaluation_capture import (
    SECTION_NOTICES, SECTION_TITLES, VISIBLE_SECTIONS, ClipPrompt, ClipReview, RecordingSelection, plan_test_recording,
    shot_is_recorded,
)
from .evaluation_session import EVALUATION_DIR, EvaluationSession, list_sessions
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


def enrollment_dialog(
    parent: tk.Tk, gallery_path: Path, consent_path: Path, *, camera_source: bool,
) -> tuple[str, bool] | None:
    window, form = dialog(parent, "Enroll a volunteer")
    form.columnconfigure(1, weight=1)
    ttk.Label(form, text="Enroll a volunteer", style="Title.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Label(form, text="NAME OR ALIAS", style="Section.TLabel").grid(row=1, column=0, columnspan=2, sticky="w",
                                                                     pady=(14, 4))
    name = ttk.Entry(form, width=44)
    name.grid(row=2, column=0, columnspan=2, sticky="ew")
    instructions = (
        "Enrollment saves the name or alias and one mean face template locally from 5 frames. "
        "For live camera capture, a 2 s countdown runs first, followed by 5 frames (~1 s apart) with pose prompts. "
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
            # Formal identity evaluation uses phone photos (experiments/identity_photos.py), so Enroll
            # stays the quick 5-frame enrollment and never records an S1 video.
            result = name.get().strip(), False
            window.destroy()

    def update_button() -> None:
        enroll.configure(state="normal" if agreed.get() else "disabled")

    ttk.Checkbutton(form, text="  This person has agreed to enroll", variable=agreed, command=update_button,
                    style="Switch.TCheckbutton").grid(row=6, column=0, columnspan=2, sticky="w", pady=16)
    buttons = ttk.Frame(form, style="Card.TFrame")
    buttons.grid(row=7, column=0, columnspan=2, sticky="e")
    ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left", padx=(0, 8))
    enroll = ttk.Button(buttons, text="Enroll", command=accept, state="disabled", style="Accent.TButton")
    enroll.pack(side="left")
    window.bind("<Escape>", lambda _event: window.destroy())
    window.bind("<Return>", lambda _event: accept())
    name.focus_set()
    window.grab_set()
    parent.wait_window(window)
    return result


def calibration_dialog(
    parent: tk.Tk, names: tuple[str, ...], consent_path: Path, *, evaluation_session: EvaluationSession | None = None,
):
    window, form = dialog(parent, "Calibrate identity threshold")
    form.columnconfigure(0, weight=1)
    ttk.Label(form, text="Calibrate identity threshold", style="Title.TLabel").grid(row=0, column=0, columnspan=2,
                                                                                    sticky="w")
    mode = tk.StringVar(window, "files")
    mode_row = ttk.Frame(form, style="Card.TFrame")
    mode_row.grid(row=1, column=0, columnspan=2, sticky="w", pady=(12, 0))
    for value, label in (("files", "From recorded videos"), ("camera", "Record live now")):
        ttk.Radiobutton(
            mode_row, text=label, value=value, variable=mode, style="Segment.Toolbutton",
            command=lambda: switch_mode(),
        ).pack(side="left", padx=(0, 4))

    container = ttk.Frame(form, style="Card.TFrame")
    container.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(12, 0))
    container.columnconfigure(0, weight=1)

    # --- Mode 1: Calibrate from recorded videos (can be recorded at different times) ---
    files_frame = ttk.Frame(container, style="Card.TFrame")
    files_frame.columnconfigure(0, weight=1)
    known_clips: list[tuple[str, Path]] = []
    unknown_clips: list[Path] = []
    video_types = [("Videos", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All files", "*")]

    ttk.Label(files_frame, text="ENROLLED VOLUNTEER CLIPS", style="Section.TLabel").grid(
        row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
    known_bar = ttk.Frame(files_frame, style="Card.TFrame")
    known_bar.grid(row=1, column=0, columnspan=2, sticky="ew")
    known_bar.columnconfigure(0, weight=1)
    selected_name = tk.StringVar(window, names[0])
    ttk.Combobox(known_bar, textvariable=selected_name, values=names, state="readonly", width=22).grid(
        row=0, column=0, sticky="ew", padx=(0, 6))

    known_list = _listbox(files_frame, 4)
    known_list.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))

    def add_known_clip() -> None:
        chosen = filedialog.askopenfilenames(
            parent=window, title=f"Select clip(s) for {selected_name.get()}", filetypes=video_types,
        )
        for item in chosen:
            path = Path(item).resolve()
            if path in {p for _, p in known_clips} or path in set(unknown_clips):
                messagebox.showwarning("Calibration", f"{path.name} is already added.", parent=window)
                continue
            known_clips.append((selected_name.get(), path))
            known_list.insert(tk.END, f"{selected_name.get()}  —  {path.name}")

    def remove_known_clip() -> None:
        for index in reversed(known_list.curselection()):
            known_list.delete(index)
            del known_clips[index]

    ttk.Button(known_bar, text="Add video…", command=add_known_clip).grid(row=0, column=1, padx=(0, 4))
    ttk.Button(known_bar, text="Remove", command=remove_known_clip).grid(row=0, column=2)

    ttk.Label(files_frame, text="UNENROLLED VOLUNTEER CLIPS", style="Section.TLabel").grid(
        row=3, column=0, columnspan=2, sticky="w", pady=(12, 4))
    unknown_bar = ttk.Frame(files_frame, style="Card.TFrame")
    unknown_bar.grid(row=4, column=0, columnspan=2, sticky="ew")
    unknown_list = _listbox(files_frame, 4)
    unknown_list.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(6, 0))

    def add_unknown_clip() -> None:
        chosen = filedialog.askopenfilenames(
            parent=window, title="Select unenrolled volunteer clip(s)", filetypes=video_types,
        )
        for item in chosen:
            path = Path(item).resolve()
            if path in {p for _, p in known_clips} or path in set(unknown_clips):
                messagebox.showwarning("Calibration", f"{path.name} is already added.", parent=window)
                continue
            unknown_clips.append(path)
            unknown_list.insert(tk.END, path.name)

    def remove_unknown_clip() -> None:
        for index in reversed(unknown_list.curselection()):
            unknown_list.delete(index)
            del unknown_clips[index]

    ttk.Button(unknown_bar, text="Add video(s)…", command=add_unknown_clip).pack(side="left", padx=(0, 4))
    ttk.Button(unknown_bar, text="Remove", command=remove_unknown_clip).pack(side="left")

    ttk.Label(
        files_frame,
        text="Clips can be recorded at different times (each clip should show one consenting person alone). "
             "At least one enrolled clip and one unenrolled clip are required.\n\n"
             f"Consent details: {consent_path}",
        style="Muted.TLabel", wraplength=460, justify="left",
    ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(12, 14))

    # --- Mode 2: Record live with camera ---
    camera_frame = ttk.Frame(container, style="Card.TFrame")
    camera_frame.columnconfigure(0, weight=1)
    ttk.Label(camera_frame, text="ENROLLED VOLUNTEERS", style="Section.TLabel").grid(
        row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
    names_list = _listbox(camera_frame, min(8, max(2, len(names))), selectmode="multiple")
    names_list.insert(tk.END, *names)
    names_list.selection_set(0, tk.END)
    names_list.grid(row=1, column=0, columnspan=2, sticky="ew")
    unknowns = tk.StringVar(window, "1")
    seconds = tk.StringVar(window, f"{DEFAULT_SECONDS:g}")
    ttk.Label(camera_frame, text="Unenrolled volunteers", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=(14, 0))
    ttk.Spinbox(camera_frame, from_=1, to=99, textvariable=unknowns, width=6).grid(row=2, column=1, sticky="e", pady=(14, 0))
    ttk.Label(camera_frame, text="Seconds per clip", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=(8, 0))
    ttk.Entry(camera_frame, textvariable=seconds, width=8, justify="center").grid(row=3, column=1, sticky="e", pady=(8, 0))
    session_line = (
        f"Evaluation session: {evaluation_session.ref(evaluation_session.directory)}/s2\n\n"
        if evaluation_session is not None else ""
    )
    ttk.Label(
        camera_frame, text=f"Each person stands alone in front of the camera for one clip. Videos stay on this computer.\n\n"
                           f"{session_line}Consent details: {consent_path}",
        style="Muted.TLabel", wraplength=460, justify="left",
    ).grid(row=4, column=0, columnspan=2, sticky="w", pady=14)

    def switch_mode() -> None:
        if mode.get() == "files":
            camera_frame.grid_forget()
            files_frame.grid(row=0, column=0, sticky="ew")
        else:
            files_frame.grid_forget()
            camera_frame.grid(row=0, column=0, sticky="ew")

    switch_mode()
    result = None

    def accept() -> None:
        nonlocal result
        if mode.get() == "files":
            if not known_clips or not unknown_clips:
                messagebox.showerror(
                    "Calibration", "Add at least one enrolled volunteer clip and one unenrolled clip.", parent=window,
                )
                return
            result = ("files", list(known_clips), list(unknown_clips))
            window.destroy()
            return
        selected = tuple(names[index] for index in names_list.curselection())
        try:
            count, duration = int(unknowns.get()), float(seconds.get())
        except ValueError:
            messagebox.showerror("Calibration", "Enter a volunteer count and a duration in seconds.", parent=window)
            return
        if not selected or count < 1:
            messagebox.showerror("Calibration", "Select at least one volunteer from each group.", parent=window)
            return
        result = ("camera", selected, count, duration)
        window.destroy()

    buttons = ttk.Frame(form, style="Card.TFrame")
    buttons.grid(row=3, column=0, columnspan=2, sticky="e")
    ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left", padx=(0, 8))
    ttk.Button(buttons, text="Continue", command=accept, style="Accent.TButton").pack(side="left")
    window.bind("<Escape>", lambda _event: window.destroy())
    window.grab_set()
    parent.wait_window(window)
    return result


def session_dialog(
    parent: tk.Tk, current: EvaluationSession | None, sessions: tuple[EvaluationSession, ...],
) -> Path | str | None:
    window, form = dialog(parent, "Evaluation session")
    ttk.Label(form, text="Evaluation session", style="Title.TLabel").pack(anchor="w")
    ttk.Label(
        form, text="Choose a formal session for S1, S2, and evaluation recording.", style="Muted.TLabel",
    ).pack(anchor="w", pady=(6, 12))
    choices = _listbox(form, min(8, max(2, len(sessions))), width=48)
    choices.pack(fill="x")
    result = None
    for index, session in enumerate(sessions):
        suffix = " (current)" if session == current else ""
        choices.insert(tk.END, session.ref(session.directory) + suffix)
        if session == current:
            choices.selection_set(index)
    if sessions and not choices.curselection():
        choices.selection_set(0)

    def choose(path: Path | str | None) -> None:
        nonlocal result
        result = path
        window.destroy()

    def use_selected() -> None:
        selected = choices.curselection()
        if selected:
            choose(sessions[selected[0]].directory)

    buttons = ttk.Frame(form, style="Card.TFrame")
    buttons.pack(anchor="e", pady=(14, 0))
    ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left", padx=(0, 6))
    ttk.Button(buttons, text="New session", command=lambda: choose("new")).pack(side="left", padx=(0, 6))
    ttk.Button(
        buttons, text="Use session", command=use_selected, style="Accent.TButton",
        state="normal" if sessions else "disabled",
    ).pack(side="left")
    choices.bind("<Double-1>", lambda _event: use_selected())
    window.bind("<Escape>", lambda _event: window.destroy())
    window.grab_set()
    parent.wait_window(window)
    return result


def test_recording_dialog(
    parent: tk.Tk, names: tuple[str, ...], session: EvaluationSession | None, export,
) -> RecordingSelection | None:
    window, form = dialog(parent, "Evaluation recording")
    form.columnconfigure(0, weight=1)
    ttk.Label(form, text="Evaluation recording", style="Title.TLabel").grid(row=0, column=0, sticky="w")
    # Identity is evaluated from phone photos (experiments/identity_photos.py), so only the five
    # system scenarios are recorded here. The other sections stay in evaluation_capture for reuse.
    section = tk.StringVar(window, "scene")
    blocks = ttk.Frame(form, style="Card.TFrame")
    blocks.grid(row=1, column=0, sticky="ew", pady=(12, 4))
    for key, title in ((key, SECTION_TITLES[key]) for key in VISIBLE_SECTIONS):
        ttk.Radiobutton(
            blocks, text=title, value=key, variable=section, style="Segment.Toolbutton",
        ).pack(side="left", padx=(0, 5))
    notice = ttk.Label(form, style="Card.TLabel", foreground=WARNING, wraplength=560, justify="left")
    notice.grid(row=2, column=0, sticky="w", pady=(4, 0))

    volunteers = ttk.Frame(form, style="Card.TFrame")
    volunteers.grid(row=3, column=0, sticky="ew", pady=(10, 0))
    ttk.Label(volunteers, text="ENROLLED VOLUNTEERS", style="Section.TLabel").pack(anchor="w", pady=(0, 4))
    gallery = _listbox(volunteers, min(5, max(2, len(names))), selectmode="multiple")
    gallery.pack(fill="x")
    gallery.insert(tk.END, *names)
    gallery.selection_set(0, tk.END)

    counts = ttk.Frame(form, style="Card.TFrame")
    counts.grid(row=4, column=0, sticky="ew", pady=(10, 0))
    count_caption = ttk.Label(counts, style="Card.TLabel")
    count_caption.pack(side="left")
    performance_count = tk.StringVar(window, "2")
    s3_count = tk.StringVar(window, "1")
    count_entry = ttk.Spinbox(counts, from_=1, to=99, width=5)
    count_entry.pack(side="right")

    scene_fields = ttk.Frame(form, style="Card.TFrame")
    scene_fields.grid(row=5, column=0, sticky="ew", pady=(10, 0))
    first = tk.StringVar(window)
    second = tk.StringVar(window)
    new_guest = "New volunteer"
    guest = tk.StringVar(window, new_guest)
    people_menus = []
    for column, (caption, variable) in enumerate((("P1", first), ("P2", second), ("Scene 5 volunteer", guest))):
        scene_fields.columnconfigure(column, weight=1)
        ttk.Label(scene_fields, text=caption, style="Card.TLabel").grid(row=0, column=column, sticky="w")
        menu = ttk.Combobox(scene_fields, textvariable=variable, state="readonly", width=16)
        menu.grid(row=1, column=column, sticky="ew", padx=(0, 6), pady=(3, 0))
        people_menus.append(menu)

    timing = ttk.Frame(form, style="Card.TFrame")
    timing.grid(row=6, column=0, sticky="ew", pady=(12, 0))
    ttk.Label(
        timing, text="Test duration per clip (seconds, leave blank for formal recording)", style="Muted.TLabel",
    ).pack(side="left")
    override = tk.StringVar(window)
    ttk.Entry(timing, textvariable=override, width=8).pack(side="right")
    target = ttk.Label(form, style="Muted.TLabel", wraplength=560, justify="left")
    target.grid(row=7, column=0, sticky="w", pady=(4, 0))
    ttk.Label(form, text="CLIP CHECKLIST", style="Section.TLabel").grid(row=8, column=0, sticky="w", pady=(10, 4))
    checklist_frame = ttk.Frame(form, style="Card.TFrame")
    checklist_frame.grid(row=9, column=0, sticky="ew")
    checklist = _listbox(checklist_frame, 6, width=65)
    scroll = ttk.Scrollbar(checklist_frame, orient="vertical", command=checklist.yview)
    checklist.configure(yscrollcommand=scroll.set)
    checklist.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")
    hint = ttk.Label(form, style="Muted.TLabel", wraplength=560, justify="left")
    hint.grid(row=10, column=0, sticky="w", pady=(4, 0))

    state = session.read() if session is not None else {}
    used_guests = state.get("participants", {}).get("unenrolled", {})
    s2_guests = [label for label, purpose in used_guests.items() if purpose == "s2"]
    result = None

    def selected_names() -> tuple[str, ...]:
        return tuple(names[index] for index in gallery.curselection())

    def configuration() -> RecordingSelection:
        mode = section.get()
        raw = override.get().strip()
        try:
            duration = float(raw) if raw else None
            count = int((performance_count if mode == "selection" else s3_count).get()) if mode != "scene" else 1
        except ValueError:
            raise ValueError("Enter a whole number of volunteers and a positive test duration in seconds.") from None
        return RecordingSelection(
            mode, selected_names() if mode != "selection" else (), count,
            (first.get(), second.get()) if mode == "scene" else (),
            guest.get() if mode == "scene" and guest.get() != new_guest else None, duration,
        )

    def refresh(*_args) -> None:
        mode = section.get()
        testing = bool(override.get().strip())
        available = {} if testing else state
        text = SECTION_NOTICES.get(mode, "")
        if mode != "selection":
            warning = "The Scene 5 volunteer must not be enrolled in the gallery."
            if s2_guests:
                warning += "\nS2 volunteer IDs in this session: " + ", ".join(s2_guests)
            text = "\n".join(filter(None, (text, warning)))
        notice.configure(text=text)
        if mode == "selection":
            volunteers.grid_remove()
        else:
            volunteers.grid()
        if mode == "scene":
            counts.grid_remove()
            scene_fields.grid()
            enrolled = selected_names()
            for index, variable in enumerate((first, second)):
                people_menus[index].configure(values=enrolled)
                if variable.get() not in enrolled:
                    variable.set(enrolled[index] if index < len(enrolled) else "")
            alternatives = tuple(label for label, purpose in used_guests.items()
                                 if purpose in ("s3", "scene") and not testing)
            people_menus[2].configure(values=(*alternatives, new_guest))
            if guest.get() not in alternatives and guest.get() != new_guest:
                guest.set(new_guest)
        else:
            scene_fields.grid_remove()
            counts.grid()
            count_caption.configure(text="People available" if mode == "selection" else "Unenrolled volunteers")
            count_entry.configure(
                textvariable=performance_count if mode == "selection" else s3_count,
                from_=2 if mode == "selection" else 1,
            )
        if testing:
            target.configure(text="Test mode: clips go to data/identity/eval/_test/<timestamp>/ in a separate session.")
        elif session is None:
            target.configure(text="A new formal evaluation session will be created.")
        else:
            target.configure(text=f"Evaluation session: {session.ref(session.directory)}")
        checklist.delete(0, tk.END)
        try:
            selection = configuration()
            plan = plan_test_recording(selection, available)
        except ValueError as exc:
            hint.configure(text=str(exc))
            start_button.state(("disabled",))
            return
        start_button.state(("!disabled",))
        for shot in plan.shots:
            completed = not testing and session is not None and shot_is_recorded(session, state, shot)
            status = "Completed" if completed else "Pending"
            optional = " (optional)" if shot.optional else ""
            people = ", ".join(shot.participants) if len(shot.participants) <= 4 else f"{len(shot.participants)} volunteers"
            checklist.insert(tk.END, f"[{status}] {shot.filename}  {people}  {shot.duration_s:g} s at {shot.fps} fps{optional}")
        if mode == "s3" and not testing and any(purpose == "s3" for purpose in used_guests.values()):
            hint.configure(text="Use the same people for existing S3 IDs. Increase the count to add new volunteers.")
        elif mode == "selection" and selection.count < 4:
            hint.configure(text="Four or more volunteers are needed for the optional perf_4p clip.")
        else:
            hint.configure(text="")

    def start() -> None:
        nonlocal result
        result = configuration()
        window.destroy()

    def export_files() -> None:
        try:
            files = export(test_mode=bool(override.get().strip()))
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("Export evaluation manifests", str(exc), parent=window)
            return
        messagebox.showinfo(
            "Export evaluation manifests", f"Saved in {files[0].parent}\n\n" + "\n".join(path.name for path in files),
            parent=window,
        )

    buttons = ttk.Frame(form, style="Card.TFrame")
    buttons.grid(row=11, column=0, sticky="ew", pady=(14, 0))
    ttk.Button(buttons, text="Export evaluation manifests", command=export_files).pack(side="left")
    start_button = ttk.Button(buttons, text="Start recording", command=start, style="Accent.TButton")
    start_button.pack(side="right")
    ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="right", padx=(0, 6))
    for variable in (section, performance_count, s3_count, override):
        variable.trace_add("write", refresh)
    gallery.bind("<<ListboxSelect>>", lambda _event: refresh())
    for menu in people_menus:
        menu.bind("<<ComboboxSelected>>", lambda _event: refresh())
    refresh()
    window.bind("<Escape>", lambda _event: window.destroy())
    window.grab_set()
    parent.wait_window(window)
    return result


def recording_clip_dialog(parent: tk.Tk, info: ClipPrompt) -> str:
    shot = info.shot
    total = len(info.shots)
    window, form = dialog(parent, f"Evaluation recording · {SECTION_TITLES[info.section]} ({info.index + 1}/{total})")
    form.columnconfigure(0, weight=1)

    header = ttk.Frame(form, style="Card.TFrame")
    header.grid(row=0, column=0, sticky="ew")
    ttk.Label(header, text=f"Clip {info.index + 1} of {total} · {shot.filename}", style="Title.TLabel").pack(
        side="left", anchor="w",
    )
    already_recorded = info.statuses[info.index] == "Completed"
    badge_text = "Start replaces this clip" if already_recorded else ("Optional" if shot.optional else "Pending")
    badge_color = WARNING if already_recorded else MUTED
    tk.Label(header, text=badge_text, background=SURFACE, foreground=badge_color, font=(FONT, 9, "bold")).pack(
        side="right", padx=(16, 0),
    )
    ttk.Label(form, text=SECTION_TITLES[info.section], style="Muted.TLabel").grid(
        row=1, column=0, sticky="w", pady=(2, 0),
    )

    # Compact round progress strip
    progress_frame = ttk.Frame(form, style="Card.TFrame")
    progress_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))
    progress = _listbox(progress_frame, min(total, 5))
    scroll = ttk.Scrollbar(progress_frame, orient="vertical", command=progress.yview)
    progress.configure(yscrollcommand=scroll.set)
    progress.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")
    for index, (item, status) in enumerate(zip(info.shots, info.statuses, strict=True)):
        progress.insert(tk.END, f"{index + 1}/{total}  {item.filename}  [{status}]")
    progress.selection_set(info.index)
    progress.see(info.index)

    # Clip details card
    card = tk.Frame(form, background=RAISED, highlightthickness=1, highlightbackground=BORDER)
    card.grid(row=3, column=0, sticky="ew", pady=(12, 0))
    inner = tk.Frame(card, background=RAISED, padx=14, pady=12)
    inner.pack(fill="both", expand=True)
    inner.columnconfigure(1, weight=1)

    face_rule = "Warn if multiple faces appear" if shot.face_check == "max_one" else "No face-count check"
    meta_rows = (
        ("Clip", f"{info.index + 1} / {total}"),
        ("Filename", shot.filename),
        ("Participants", ", ".join(shot.participants) if len(shot.participants) <= 4 else f"{len(shot.participants)} volunteers"),
        ("Duration / frame rate", f"{shot.duration_s:g} s · {shot.fps} fps · {face_rule}"),
    )
    for row_idx, (label_text, val_text) in enumerate(meta_rows):
        tk.Label(inner, text=label_text, background=RAISED, foreground=MUTED, font=(FONT, 9, "bold")).grid(
            row=row_idx, column=0, sticky="nw", padx=(0, 14), pady=2,
        )
        tk.Label(inner, text=val_text, background=RAISED, foreground=TEXT, font=(FONT, 10)).grid(
            row=row_idx, column=1, sticky="w", pady=2,
        )

    tk.Frame(inner, background=BORDER, height=1).grid(row=len(meta_rows), column=0, columnspan=2, sticky="ew", pady=(8, 8))
    tk.Label(inner, text="Actions and timing", background=RAISED, foreground=MUTED, font=(FONT, 9, "bold")).grid(
        row=len(meta_rows) + 1, column=0, columnspan=2, sticky="w", pady=(0, 4),
    )
    for cue_offset, cue in enumerate(shot.cues, start=len(meta_rows) + 2):
        time_range = f"{cue.start_s:g}–{cue.end_s:g} s"
        tag_part = f"[{cue.tag}] " if cue.tag else ""
        count = getattr(cue, "expected_count", None)
        count_part = f" (expected faces: {count})" if count is not None else ""
        tk.Label(inner, text=time_range, background=RAISED, foreground=ACCENT, font=(FONT, 10, "bold")).grid(
            row=cue_offset, column=0, sticky="nw", padx=(0, 14), pady=2,
        )
        tk.Label(
            inner, text=f"{tag_part}{cue.prompt}{count_part}", background=RAISED, foreground=TEXT,
            font=(FONT, 10), wraplength=410, justify="left", anchor="w",
        ).grid(row=cue_offset, column=1, sticky="w", pady=2)

    notice_parts = [part for part in (SECTION_NOTICES.get(info.section), info.note) if part]
    if notice_parts:
        tk.Label(
            form, text="\n".join(notice_parts), background=SURFACE, foreground=WARNING,
            font=(FONT, 9, "bold"), wraplength=540, justify="left", anchor="w",
        ).grid(row=4, column=0, sticky="w", pady=(10, 0))

    choice = "finish"

    def choose(value: str) -> None:
        nonlocal choice
        choice = value
        window.destroy()

    buttons = ttk.Frame(form, style="Card.TFrame")
    buttons.grid(row=5, column=0, sticky="e", pady=(14, 0))
    ttk.Button(buttons, text="End block", command=lambda: choose("finish"), style="Danger.TButton").pack(
        side="left", padx=(0, 8),
    )
    ttk.Button(buttons, text="Skip", command=lambda: choose("skip")).pack(side="left", padx=(0, 8))
    start_btn = ttk.Button(buttons, text="Start", command=lambda: choose("start"), style="Accent.TButton")
    start_btn.pack(side="left")

    window.protocol("WM_DELETE_WINDOW", lambda: choose("finish"))
    window.bind("<Escape>", lambda _event: choose("finish"))
    window.bind("<Return>", lambda _event: choose("start"))
    start_btn.focus_set()
    window.grab_set()
    parent.wait_window(window)
    return choice


def recording_review_dialog(parent: tk.Tk, info: ClipReview) -> str:
    window, form = dialog(parent, f"Recording results · {info.shot.filename} ({info.index + 1}/{info.total})")
    form.columnconfigure(0, weight=1)

    ttk.Label(form, text=f"Saved {info.shot.filename}", style="Title.TLabel").grid(row=0, column=0, sticky="w")
    participants = info.shot.participants
    people = ", ".join(participants) if len(participants) <= 4 else f"{len(participants)} volunteers"
    ttk.Label(
        form, text=f"Clip {info.index + 1} of {info.total} · {people}",
        style="Muted.TLabel",
    ).grid(row=1, column=0, sticky="w", pady=(2, 0))

    metrics = info.metrics
    single_ratio = (
        100.0 * metrics.single_face_frames / metrics.observed_frames
        if metrics.observed_frames > 0
        else 0.0
    )
    seg_summary = " | ".join(
        f"{f'[{seg.tag}] ' if seg.tag else ''}{seg.start_s:g}–{seg.end_s:g} s"
        for seg in metrics.actual_segments
    )

    card = tk.Frame(form, background=RAISED, highlightthickness=1, highlightbackground=BORDER)
    card.grid(row=2, column=0, sticky="ew", pady=(12, 0))
    inner = tk.Frame(card, background=RAISED, padx=14, pady=12)
    inner.pack(fill="both", expand=True)
    inner.columnconfigure(1, weight=1)

    rows = [
        (
            "Frames written",
            f"{info.clip.frame_count} frames ({info.clip.resolution[0]}×{info.clip.resolution[1]} at {metrics.target_fps} fps)",
            TEXT,
        ),
        ("Duration", f"{info.clip.duration_s:.2f} s", TEXT),
        (
            "Capture rate", f"About {metrics.achieved_fps:.1f} fps ({metrics.observed_frames} frames)",
            WARNING if info.fps_warning else TEXT,
        ),
        (
            "Multi-face frames", f"{metrics.multi_face_frames} frames",
            WARNING if metrics.multi_face_frames > 0 and info.shot.face_check == "max_one" else TEXT,
        ),
        ("Single-face frames", f"{single_ratio:.1f}% ({metrics.single_face_frames} / {metrics.observed_frames})", TEXT),
        ("Recorded segments", seg_summary or "—", TEXT),
    ]
    if info.shot.face_check == "none":
        rows = [row for row in rows if row[0] not in ("Multi-face frames", "Single-face frames")]
    for row_idx, (label_text, val_text, color) in enumerate(rows):
        tk.Label(inner, text=label_text, background=RAISED, foreground=MUTED, font=(FONT, 9, "bold")).grid(
            row=row_idx, column=0, sticky="nw", padx=(0, 14), pady=3,
        )
        tk.Label(
            inner, text=val_text, background=RAISED, foreground=color, font=(FONT, 10),
            wraplength=390, justify="left", anchor="w",
        ).grid(row=row_idx, column=1, sticky="w", pady=3)

    if info.fps_warning is not None:
        warn_box = tk.Frame(form, background=DANGER_BG, highlightthickness=1, highlightbackground="#5a2a2a")
        warn_box.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        tk.Label(
            warn_box, text=info.fps_warning, background=DANGER_BG, foreground="#ff7b72",
            font=(FONT, 9, "bold"), wraplength=520, justify="left", anchor="w", padx=12, pady=8,
        ).pack(fill="x")

    choice = "finish"

    def choose(value: str) -> None:
        nonlocal choice
        choice = value
        window.destroy()

    buttons = ttk.Frame(form, style="Card.TFrame")
    buttons.grid(row=4, column=0, sticky="e", pady=(14, 0))
    ttk.Button(buttons, text="Re-record", command=lambda: choose("rerecord")).pack(side="left", padx=(0, 8))
    next_btn = ttk.Button(buttons, text="Next", command=lambda: choose("next"), style="Accent.TButton")
    next_btn.pack(side="left")

    window.protocol("WM_DELETE_WINDOW", lambda: choose("finish"))
    window.bind("<Escape>", lambda _event: choose("finish"))
    window.bind("<Return>", lambda _event: choose("next"))
    next_btn.focus_set()
    window.grab_set()
    parent.wait_window(window)
    return choice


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
        session_row = ttk.Frame(panel, style="Card.TFrame")
        session_row.pack(fill="x", pady=(0, self.px(6)))
        self.session_text = tk.StringVar(self.root)
        ttk.Label(session_row, textvariable=self.session_text, style="Muted.TLabel", wraplength=self.px(163),
                  justify="left").pack(side="left", fill="x", expand=True)
        self.session_button = ttk.Button(session_row, text="Session…", command=self._choose_session)
        self.session_button.pack(side="right")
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
        self.test_recording_button = ttk.Button(buttons, text="Evaluation recording", command=self._test_recording)
        self.test_recording_button.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(self.px(8), 0))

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
        except (OSError, ValueError, RuntimeError) as exc:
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
        setup = enrollment_dialog(
            self.root, self.controller.gallery_path, self.consent_path, camera_source=self.video_path is None,
        )
        if setup is None:
            return
        name, record_s1 = setup
        replace = name in self.names
        if replace and not messagebox.askyesno("Replace template", f"Replace the template for {name}?", parent=self.root):
            return
        self._begin(lambda: self.controller.enroll(self._source(), name, consent=True, replace=replace, record_s1=record_s1),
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
            result = calibration_dialog(
                self.root, self.names, self.consent_path, evaluation_session=self.controller.evaluation_session,
            )
            if result is not None:
                mode, *payload = result
                if mode == "files":
                    known_clips, unknown_clips = payload
                    self._begin(lambda: self.controller.calibrate_files(known_clips, unknown_clips),
                                "Calibrating from videos")
                else:
                    self._begin(lambda: self.controller.calibrate(self._camera_index(), *payload),
                                "Calibration in progress", video=True)

    def _choose_session(self) -> None:
        try:
            path = session_dialog(
                self.root, self.controller.evaluation_session, list_sessions(self.controller.project),
            )
            if path is not None:
                self.controller.select_session(None if path == "new" else path)
                self._sync_controls()
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("Evaluation session", str(exc), parent=self.root)

    def _test_recording(self) -> None:
        try:
            setup = test_recording_dialog(
                self.root, self.names, self.controller.evaluation_session, self.controller.export_session,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("Evaluation recording", str(exc), parent=self.root)
            return
        if setup is None:
            return
        self._begin(
            lambda: self.controller.start_test_recording(self._camera_index(), setup),
            "Evaluation recording",
            video=True,
        )

    def _sync_controls(self) -> None:
        busy = self.controller.busy or self.closing
        editable = "disabled" if busy else "normal"
        session = self.controller.evaluation_session
        self.session_text.set(
            f"{EVALUATION_DIR.as_posix()}/{session.directory.name}" if session is not None else "No evaluation session",
        )
        for widget in (self.camera_entry, self.use_camera, self.open_video, self.log_switch, self.start_button,
                       self.enroll_button, self.test_recording_button, self.session_button):
            widget.configure(state=editable)
        self.stop_button.configure(
            state="normal" if not self.closing and self.controller.action in ("live", "enroll", "calibrate", "evaluation recording")
            else "disabled"
        )
        self.delete_button.configure(state="normal" if not busy and self.name_list.curselection() else "disabled")
        for widget in (self.clear_button, self.calibrate_button):
            widget.configure(state="normal" if not busy and self.names else "disabled")
        module_editable = not self.closing and (not busy or self.controller.action == "live")
        for widget in (*self.module_switches, *self.step_buttons):
            widget.configure(state="normal" if module_editable else "disabled")
        action = "" if self.closing else self.controller.action
        color = {"live": SUCCESS, "enroll": WARNING, "calibrate": WARNING, "evaluation recording": WARNING}.get(action, MUTED)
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
        if result.action in ("live", "enroll", "calibrate", "evaluation recording") and self.photo is None:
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
            prompt = self.controller.take_recording_prompt()
            if prompt is not None:
                choice = recording_clip_dialog(self.root, prompt.info)
                prompt.response.put_nowait(choice)
            review = self.controller.take_recording_review()
            if review is not None:
                choice = recording_review_dialog(self.root, review.info)
                review.response.put_nowait(choice)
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
    monitor = ResourceMonitor()
    monitor.start()
    controller: GuiController | None = None
    try:
        controller = GuiController(config, actions, project, resources=monitor.report)
        AnalysisWindow(root, controller, monitor)
        root.mainloop()
    finally:
        if controller is not None:
            controller.stop()
        monitor.request_stop()
        if controller is not None:
            controller.join()
        monitor.join()
    return 0
