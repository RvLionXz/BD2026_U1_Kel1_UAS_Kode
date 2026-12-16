import csv, os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_OUT = os.path.join(os.path.dirname(HERE), "uas_outputs")
if not os.path.isdir(_DEFAULT_OUT):
    _DEFAULT_OUT = os.path.join(HERE, "uas_outputs")
_DEFAULT_FIG = os.path.join(os.path.dirname(HERE), "uas", "figures")
if not os.path.isdir(os.path.join(os.path.dirname(HERE), "uas")):
    _DEFAULT_FIG = os.path.join(HERE, "figures")
BASE = os.environ.get("UAS_OUTPUT_DIR", _DEFAULT_OUT)
FIG = os.environ.get("UAS_FIG_DIR", _DEFAULT_FIG)
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
if not os.path.exists(FONT):
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
if not os.path.exists(FONT_B):
    FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
if not os.path.exists(FONT_B):
    FONT_B = FONT
os.makedirs(FIG, exist_ok=True)

MODELS = [("NaiveBayes", "Naive Bayes", "#E67E22"),
          ("LogisticRegression", "Logistic Regression", "#1F77B4"),
          ("RandomForest", "Random Forest", "#2CA02C"),
          ("LinearSVC", "LinearSVC", "#D62728")]

def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)

def read_rows(name):
    with open(os.path.join(BASE, name), newline="") as f:
        return list(csv.DictReader(f))

def new_canvas(w=1400, h=900):
    img = Image.new("RGB", (w, h), "white")
    return img, ImageDraw.Draw(img)

def frame(draw, box, xlabel, ylabel, xticks, yticks, xfmt="{:.1f}", yfmt="{:.2f}"):
    L, T, R, B = box
    draw.rectangle([L, T, R, B], outline="black", width=2)
    f_lab = font(30)
    f_tick = font(24)
    for xv, xp in xticks:
        draw.line([xp, B, xp, B + 8], fill="black", width=2)
        t = xfmt.format(xv)
        w = draw.textlength(t, font=f_tick)
        draw.text((xp - w / 2, B + 16), t, font=f_tick, fill="black")
    for yv, yp in yticks:
        draw.line([L - 8, yp, L, yp], fill="black", width=2)
        draw.line([L, yp, R, yp], fill=(225, 225, 225), width=1)
        t = yfmt.format(yv)
        w = draw.textlength(t, font=f_tick)
        draw.text((L - 14 - w, yp - 14), t, font=f_tick, fill="black")
    # x label
    w = draw.textlength(xlabel, font=f_lab)
    draw.text(((L + R) / 2 - w / 2, B + 52), xlabel, font=f_lab, fill="black")
    # y label rotated
    tmp = Image.new("RGBA", (400, 44), (255, 255, 255, 0))
    d2 = ImageDraw.Draw(tmp)
    d2.text((0, 0), ylabel, font=f_lab, fill="black")
    tmp = tmp.rotate(90, expand=True)
    img = draw._image
    img.paste(tmp, (18, int((T + B) / 2 - 200)), tmp)

def legend(draw, items, x, y, line=True):
    f = font(24)
    for i, (label, color) in enumerate(items):
        yy = y + i * 38
        if line:
            draw.line([x, yy + 14, x + 46, yy + 14], fill=color, width=6)
        else:
            draw.rectangle([x, yy + 2, x + 30, yy + 26], fill=color)
        draw.text((x + 58, yy), label, font=f, fill="black")

def make_curve(kind):
    img, draw = new_canvas()
    box = (130, 60, 1340, 760)
    L, T, R, B = box
    if kind == "roc":
        xt = [(i / 5, L + (R - L) * i / 5) for i in range(6)]
        yt = [(i / 5, B - (B - T) * i / 5) for i in range(6)]
        frame(draw, box, "False Positive Rate", "True Positive Rate", xt, yt)
        draw.line([L, B, R, T], fill=(130, 130, 130), width=2)
        fname = "roc_{}.csv"
        xcol, ycol = "fpr", "tpr"
        auc = {"NaiveBayes": 0.6792, "LogisticRegression": 0.9822, "RandomForest": 0.8051, "LinearSVC": 0.9765}
    else:
        xt = [(i / 5, L + (R - L) * i / 5) for i in range(6)]
        yt = [(0.4 + i * 0.12, B - (B - T) * i / 5) for i in range(6)]
        frame(draw, box, "Recall", "Precision", xt, yt, xfmt="{:.1f}", yfmt="{:.2f}")
        fname = "pr_{}.csv"
        xcol, ycol = "recall", "precision"
        auc = {"NaiveBayes": 0.9450, "LogisticRegression": 0.9964, "RandomForest": 0.9733, "LinearSVC": 0.9965}
    items = []
    for key, label, color in MODELS:
        rows = read_rows(fname.format(key))
        step = max(1, len(rows) // 350)
        pts = []
        for r in rows[::step]:
            x = float(r[xcol]); y = float(r[ycol])
            if kind == "pr":
                y = max(0.4, min(1.0, y))
            px = L + (R - L) * x
            py = B - (B - T) * y if kind == "roc" else B - (B - T) * ((y - 0.4) / 0.6)
            pts.append((px, py))
        if key == "RandomForest":
            pts.append((L + (R - L) * float(rows[-1][xcol]), B if kind == "roc" else B))
        draw.line(pts, fill=color, width=5, joint="curve")
        items.append((f"{label} (AUC {auc[key]:.4f})", color))
    legend(draw, items, 790, 540 if kind == "roc" else 470)
    img.save(os.path.join(FIG, "fig4_roc.png" if kind == "roc" else "fig4_pr.png"), dpi=(300, 300))

def make_device():
    img, draw = new_canvas()
    box = (130, 90, 1340, 780)
    L, T, R, B = box
    devices = ["androidApp", "desktop", "iosApp", "mobile", "mobile-app"]
    ymin, ymax = 0.70, 1.00
    xt = [(i, L + (R - L) * (i + 0.5) / 5) for i in range(5)]
    yt = [(ymin + i * 0.05, B - (B - T) * i / 6) for i in range(7)]
    frame(draw, box, "Jenis Perangkat", "Akurasi", xt, yt, xfmt="{:g}", yfmt="{:.2f}")
    # relabel x ticks
    f = font(24)
    for (i, xp) in xt:
        label = devices[i]
        w = draw.textlength(label, font=f)
        draw.rectangle([xp - w / 2 - 10, B + 12, xp + w / 2 + 10, B + 46], fill="white")
        draw.text((xp - w / 2, B + 16), label, font=f, fill="black")
    data = {}
    for key, _, _ in MODELS:
        data[key] = {}
        for r in read_rows(f"by_device_{key}.csv"):
            data[key][r["clientType"]] = float(r["accuracy"])
    group_w = (R - L) / 5
    bar_w = group_w * 0.19
    gap = 2
    for i, dev in enumerate(devices):
        cx = L + group_w * (i + 0.5)
        total = 4 * bar_w + 3 * gap
        x0 = cx - total / 2
        for j, (key, label, color) in enumerate(MODELS):
            val = data[key][dev]
            top = B - (B - T) * ((val - ymin) / (ymax - ymin))
            xa = x0 + j * (bar_w + gap)
            draw.rectangle([xa, top, xa + bar_w, B], fill=color, outline="white")
    items = [(label, color) for _, label, color in MODELS]
    legend(draw, items, 760, 12, line=False)
    img.save(os.path.join(FIG, "fig4_perangkat.png"), dpi=(300, 300))


def make_benchmark():
    rows = [r for r in read_rows("benchmark.csv") if r["skenario"] == "spark_scale"]
    labels = ["10%", "25%", "50%", "100%"]
    means = [float(r["mean_s"]) for r in rows]
    stds = [float(r["std_s"]) for r in rows]
    img, draw = new_canvas()
    box = (150, 90, 1310, 720)
    L, T, R, B = box
    ymax = 8.5
    yt = [(i, B - (B - T) * i / ymax) for i in range(9)]
    xt = [(i, L + (R - L) * (i + 0.5) / 4) for i in range(4)]
    frame(draw, box, "Porsi data", "Waktu (detik)", xt, yt, xfmt="", yfmt="{:.0f}")
    f = font(30)
    for i, xp in xt:
        w = draw.textlength(labels[i], font=f)
        draw.text((xp - w / 2, B + 16), labels[i], font=f, fill="black")
    group_w = (R - L) / 4
    bw = group_w * 0.42
    colors = [(201, 162, 39), (47, 122, 106), (47, 122, 106), (14, 90, 78)]
    f_val = font(26, True)
    for i, (m, sd) in enumerate(zip(means, stds)):
        cx = L + group_w * (i + 0.5)
        xa = cx - bw / 2
        top = B - (B - T) * (m / ymax)
        draw.rectangle([xa, top, xa + bw, B], fill=colors[i], outline="white")
        lo = max(0.0, m - sd); hi = min(ymax, m + sd)
        ylo = B - (B - T) * (lo / ymax); yhi = B - (B - T) * (hi / ymax)
        draw.line([cx, ylo, cx, yhi], fill="black", width=2)
        draw.line([cx - 14, ylo, cx + 14, ylo], fill="black", width=2)
        draw.line([cx - 14, yhi, cx + 14, yhi], fill="black", width=2)
        label = f"{m:.3f}".replace(".", ",")
        w = draw.textlength(label, font=f_val)
        draw.text((cx - w / 2, top - 34), label, font=f_val, fill="black")
    note = "10%: 7,074 ± 8,597"
    draw.text((L + 8, T + 12), note, font=font(26), fill=(120, 90, 20))
    img.save(os.path.join(FIG, "fig4_benchmark.png"), dpi=(300, 300))

if __name__ == "__main__":
    make_curve("roc")
    make_curve("pr")
    make_device()
    make_benchmark()
    print("figures written")
