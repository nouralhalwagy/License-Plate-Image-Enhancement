"""License plate enhancement - simple GUI.

Run from the main project folder:   python scripts/gui.py

1. Open a blurred image (it is converted to grayscale first).
2. Pick one filter, or "All filters", from the dropdown.
3. See each result, its difference from the blurred image, the histograms,
   and the text an OCR model reads (needs: pip install rapidocr-onnxruntime).

Each filter uses its best setting from results/metrics/<Name>_tune.csv.
If the image is inside a folder called "blur", the matching image in the
neighbouring "sharp" folder is found automatically (or choose it by hand).
"""
import importlib.util
import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
FILTERS = ROOT / "filters"
METRICS = ROOT / "results" / "metrics"
SKIP = {"template", "__init__"}
ALL = "All filters"


# ---------------------------------------------------------------- loading ----
def read_gray(path):
    """Read any image and convert it to grayscale (works with any file name)."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    return img


def find_sharp(path):
    """Blurred image in .../blur/ -> its pair in .../sharp/ (any extension)."""
    path = Path(path)
    if path.parent.name.lower() != "blur":
        return None
    folder = path.parent.parent / "sharp"
    names = [path.name] + [path.stem + e for e in (".png", ".jpg", ".jpeg", ".bmp")]
    for name in names:
        if (folder / name).exists():
            return folder / name
    return None


def load_filters():
    """Import every file in filters/ that has an enhance() function."""
    found, problems = {}, []
    for path in sorted(FILTERS.glob("*.py")):
        if path.stem in SKIP:
            continue
        try:
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if not callable(getattr(module, "enhance", None)):
                raise AttributeError("no enhance() function")
            found[path.stem] = module
        except Exception as error:
            problems.append(f"{path.name}: {error}")
    return found, problems


def best_setting(name, module):
    """Best setting from the tuning table (highest SSIM), else the first one."""
    settings = list(getattr(module, "SETTINGS", [])) or [{}]
    table_file = METRICS / f"{name}_tune.csv"
    if table_file.exists():
        try:
            table = pd.read_csv(table_file)
            tried = table[table["setting"].astype(str) != "no filter"]
            row = tried.loc[tried["SSIM"].idxmax()]
            index = int(row["setting"])
            if str(settings[index]) == row["values"]:
                return settings[index]
        except Exception:
            pass
    return settings[0]


# ---------------------------------------------------------------- scoring ----
def scores(result, sharp):
    mse = float(np.mean((result.astype(float) - sharp.astype(float)) ** 2))
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-10))
    ssim = float(structural_similarity(sharp, result, data_range=255))
    return mse, psnr, ssim


def run_filter(module, setting, gray):
    out = module.enhance(gray.copy(), **setting)
    out = np.asarray(out)
    if out.shape != gray.shape:
        raise ValueError(f"output size {out.shape} is not {gray.shape}")
    return np.clip(out, 0, 255).astype(np.uint8)


def read_plate(gray):
    """OCR the plate (letters and digits only). Returns None if the OCR library is missing."""
    global _ocr
    try:
        if _ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            _ocr = RapidOCR()
        result, _ = _ocr(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False, use_rec=True)
    except ImportError:
        return None
    text = result[0][0] if result else ""
    return re.sub(r"[^A-Z0-9]", "", text.upper()) or "(nothing read)"


_ocr = None


def ocr_line(label, text, reference=None):
    if text is None:
        return ""
    mark = ""
    if reference not in (None, "(nothing read)") and label != "sharp":
        mark = "  OK" if text == reference else "  differs"
    return f"OCR {label}: {text}{mark}"


# ---------------------------------------------------------------- drawing ----
def show(ax, img, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def histograms(ax, items):
    for label, img, color, style in items:
        ax.plot(np.bincount(img.ravel(), minlength=256), color=color, ls=style, lw=1.3, label=label)
    ax.set_xlim(0, 255)
    ax.set_xlabel("gray level", fontsize=8)
    ax.set_ylabel("pixels", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    ax.set_title("Histograms", fontsize=9)


def note(ax, text, color="black"):
    ax.axis("off")
    ax.text(0.02, 0.5, text, va="center", ha="left", family="monospace",
            fontsize=8.5, color=color, transform=ax.transAxes, wrap=True)


def build_figure(blur, sharp, results, texts=None):
    """results: list of (name, setting, output_or_None, error_or_None).
    texts: OCR text for 'blurred', 'sharp' and each filter name (optional)."""
    texts = texts or {}
    rows = 1 + len(results)
    fig = Figure(figsize=(13, 2.6 * rows), dpi=100, constrained_layout=True)
    axes = fig.subplots(rows, 4, squeeze=False)

    # first row: the blurred input and the sharp reference
    show(axes[0][0], blur, "Blurred (grayscale)")
    base = scores(blur, sharp) if sharp is not None else None
    if sharp is not None:
        show(axes[0][1], sharp, "Sharp (reference)")
        histograms(axes[0][2], [("blurred", blur, "tab:red", "-"), ("sharp", sharp, "tab:green", "--")])
        note(axes[0][3], "No filter vs sharp\n\nMSE  %.1f\nPSNR %.2f dB\nSSIM %.3f\n\n%s\n%s" % (
            base + (ocr_line("sharp", texts.get("sharp")), ocr_line("blurred", texts.get("blurred"), texts.get("sharp")))))
    else:
        note(axes[0][1], "No sharp image found.\nUse 'Choose sharp image'\nto see scores.")
        histograms(axes[0][2], [("blurred", blur, "tab:red", "-")])
        note(axes[0][3], ocr_line("blurred", texts.get("blurred")))

    # one row per filter
    for r, (name, setting, out, error) in enumerate(results, start=1):
        params = ", ".join(f"{k}={v}" for k, v in setting.items())
        if error:
            for ax in axes[r]:
                ax.axis("off")
            note(axes[r][0], f"{name}\nFAILED:\n{error}", "red")
            continue
        show(axes[r][0], out, f"{name}\n{params}")
        diff = cv2.absdiff(out, blur)
        axes[r][1].imshow(diff, cmap="inferno", vmin=0, vmax=max(int(diff.max()), 1))
        axes[r][1].set_title(f"Difference |result - blurred|\nmean {diff.mean():.1f}", fontsize=9)
        axes[r][1].axis("off")
        items = [("blurred", blur, "tab:red", "-"), (name, out, "tab:blue", "-")]
        if sharp is not None:
            items.append(("sharp", sharp, "tab:green", "--"))
        histograms(axes[r][2], items)
        if sharp is not None:
            mse, psnr, ssim = scores(out, sharp)
            verdict = "better" if ssim > base[2] else "worse"
            note(axes[r][3], "blurred -> result\n\nMSE  %.1f -> %.1f\nPSNR %.2f -> %.2f dB\nSSIM %.3f -> %.3f\n%s than no filter (SSIM)\n\n%s"
                 % (base[0], mse, base[1], psnr, base[2], ssim, verdict.upper(),
                    ocr_line(name, texts.get(name), texts.get("sharp"))))
        else:
            note(axes[r][3], ocr_line(name, texts.get(name)))
    return fig


# -------------------------------------------------------------------- app ----
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("License Plate Image Enhancement")
        self.geometry("1380x820")
        self.filters, problems = load_filters()
        self.blur = self.sharp = None
        self.blur_path = None

        bar = ttk.Frame(self, padding=6)
        bar.pack(fill="x")
        ttk.Button(bar, text="Open blurred image...", command=self.open_blur).pack(side="left")
        ttk.Button(bar, text="Choose sharp image...", command=self.open_sharp).pack(side="left", padx=4)
        ttk.Label(bar, text="Filter:").pack(side="left", padx=(14, 4))
        self.choice = tk.StringVar(value=ALL)
        box = ttk.Combobox(bar, textvariable=self.choice, state="readonly", width=18,
                           values=[ALL] + list(self.filters))
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda e: self.apply())
        ttk.Button(bar, text="Apply", command=self.apply).pack(side="left", padx=6)
        self.status = tk.StringVar(value="Open a blurred image to begin.")
        ttk.Label(self, textvariable=self.status, padding=(8, 0)).pack(fill="x")

        holder = ttk.Frame(self)
        holder.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(holder, highlightthickness=0)
        scroll = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.bind_all("<MouseWheel>", lambda e: self.canvas.yview_scroll(int(-e.delta / 120), "units"))
        self.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))
        self.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))

        if problems:
            messagebox.showwarning("Some filters were skipped", "\n".join(problems))
        if not self.filters:
            messagebox.showwarning("No filters", f"No filter files found in {FILTERS}")

    def open_blur(self):
        start = next((p for p in (ROOT / "data/gray/test/blur", ROOT / "data/raw/LPBlur/blur", ROOT)
                      if p.exists()), ROOT)
        path = filedialog.askopenfilename(initialdir=start, title="Choose a blurred image",
                                          filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All", "*.*")])
        if not path:
            return
        try:
            self.blur = read_gray(path)
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return
        self.blur_path = Path(path)
        sharp_path = find_sharp(path)
        self.sharp = self.load_sharp(sharp_path) if sharp_path else None
        self.apply()

    def open_sharp(self):
        path = filedialog.askopenfilename(title="Choose the sharp image",
                                          filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All", "*.*")])
        if path:
            self.sharp = self.load_sharp(path)
            self.apply()

    def load_sharp(self, path):
        try:
            sharp = read_gray(path)
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return None
        if self.blur is not None and sharp.shape != self.blur.shape:
            sharp = cv2.resize(sharp, (self.blur.shape[1], self.blur.shape[0]))
        return sharp

    def apply(self):
        if self.blur is None:
            messagebox.showinfo("No image", "Open a blurred image first.")
            return
        if self.sharp is not None and self.sharp.shape != self.blur.shape:
            self.sharp = cv2.resize(self.sharp, (self.blur.shape[1], self.blur.shape[0]))
        names = list(self.filters) if self.choice.get() == ALL else [self.choice.get()]
        results = []
        self.status.set("Working... (the first OCR run loads the model)")
        self.update_idletasks()
        for name in names:
            setting = best_setting(name, self.filters[name])
            try:
                results.append((name, setting, run_filter(self.filters[name], setting, self.blur), None))
            except Exception as error:
                results.append((name, setting, None, str(error)))
        texts = {"blurred": read_plate(self.blur)}
        if self.sharp is not None:
            texts["sharp"] = read_plate(self.sharp)
        for name, _, out, _ in results:
            if out is not None:
                texts[name] = read_plate(out)
        self.draw(build_figure(self.blur, self.sharp, results, texts))
        self.status.set(f"{self.blur_path.name}: {self.choice.get()}"
                        + ("" if self.sharp is not None else "   (no sharp reference)")
                        + ("" if texts["blurred"] is not None else "   (OCR not installed: pip install rapidocr-onnxruntime)"))

    def draw(self, fig):
        for child in self.inner.winfo_children():
            child.destroy()
        widget = FigureCanvasTkAgg(fig, master=self.inner).get_tk_widget()
        widget.pack()
        self.update_idletasks()
        self.canvas.configure(scrollregion=(0, 0, widget.winfo_reqwidth(), widget.winfo_reqheight()))
        self.canvas.yview_moveto(0)


if __name__ == "__main__":
    App().mainloop()
