import csv, json, math, os, re
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.environ.get("LAZADA_CSV", os.path.expanduser("~/Downloads/20191002-reviews.csv"))
_DEFAULT_OUT = os.path.join(os.path.dirname(HERE), "uas_outputs")
if not os.path.isdir(_DEFAULT_OUT):
    _DEFAULT_OUT = os.path.join(HERE, "uas_outputs")
OUT_DIR = os.environ.get("UAS_OUTPUT_DIR", _DEFAULT_OUT)
VALID_CLIENT = ["androidApp", "iosApp", "desktop", "mobile", "mobile-app"]
URL_RE = re.compile(r"https?://\S+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
WS_RE = re.compile(r"\s+")

def normalize(text):
    s = (text or "").strip().lower()
    s = URL_RE.sub(" ", s)
    s = NON_ALNUM_RE.sub(" ", s)
    s = WS_RE.sub(" ", s)
    return s.strip()

def gser(a, x):
    ap = a
    s = 1.0 / a
    d = s
    for _ in range(1000):
        ap += 1.0
        d *= x / ap
        s += d
        if abs(d) < abs(s) * 1e-15:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))

def gcf(a, x):
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny: d = tiny
        c = b + an / c
        if abs(c) < tiny: c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h

def chi2_sf(x, df):
    if x <= 0: return 1.0
    a = df / 2.0
    xx = x / 2.0
    if xx < a + 1.0:
        return max(0.0, 1.0 - gser(a, xx))
    return gcf(a, xx)

def chi_square_ci(rows, cols, table):
    n = sum(sum(r.values()) for r in table.values())
    row_tot = {r: sum(table.get(r, {}).values()) for r in rows}
    col_tot = {c: sum(table.get(r, {}).get(c, 0) for r in rows) for c in cols}
    chi2 = 0.0
    for r in rows:
        if row_tot[r] == 0: continue
        for c in cols:
            obs = table.get(r, {}).get(c, 0)
            exp = row_tot[r] * col_tot[c] / n
            if exp > 0:
                chi2 += (obs - exp) ** 2 / exp
    df = (len([r for r in rows if row_tot[r] > 0]) - 1) * (len([c for c in cols if col_tot[c] > 0]) - 1)
    p = chi2_sf(chi2, df) if df > 0 else 1.0
    v = math.sqrt(chi2 / (n * min(len(rows) - 1, len(cols) - 1))) if n and df > 0 else 0.0
    return {"n": n, "chi2": round(chi2, 2), "df": df, "p_value": p, "cramers_v": round(v, 4),
            "significant_0.05": bool(p < 0.05)}

def wilson_ci(p, n, z=1.959963984540054):
    if n == 0: return (0.0, 0.0)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))

def main():
    bronze_rating = defaultdict(Counter)
    bronze_no3 = defaultdict(Counter)
    silver = []
    seen = set()
    raw_n = 0
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_n += 1
            try:
                rating = int(float(row.get("rating", "")))
            except Exception:
                continue
            client = (row.get("clientType") or "").strip()
            if client in VALID_CLIENT:
                bronze_rating[rating][client] += 1
                if rating in (1, 2, 4, 5):
                    bronze_no3[rating][client] += 1
            if rating not in (1, 2, 4, 5):
                continue
            text_clean = normalize(row.get("reviewContent", ""))
            if len(text_clean) < 10:
                continue
            if client not in VALID_CLIENT:
                continue
            key = (text_clean, row.get("category", ""), rating)
            if key in seen:
                continue
            seen.add(key)
            silver.append((text_clean, row.get("category", ""), rating, client))

    bronze_rows = [1, 2, 3, 4, 5]
    no3_rows = [1, 2, 4, 5]

    silver_label = defaultdict(Counter)
    for _, _, rating, client in silver:
        silver_label[1 if rating >= 4 else 0][client] += 1

    res = {"bronze_n": raw_n, "silver_n": len(silver), "valid_client": VALID_CLIENT,
           "tests": {
               "rating_1_5_vs_clientType": chi_square_ci(bronze_rows, VALID_CLIENT, bronze_rating),
               "rating_1245_vs_clientType": chi_square_ci(no3_rows, VALID_CLIENT, bronze_no3),
               "label_sentiment_vs_clientType_silver": chi_square_ci([0, 1], VALID_CLIENT, silver_label),
           },
           "silver_positive_rate_by_device": {}, "silver_n_by_device": {}}
    for c in VALID_CLIENT:
        n_c = silver_label[0][c] + silver_label[1][c]
        res["silver_n_by_device"][c] = n_c
        res["silver_positive_rate_by_device"][c] = round(silver_label[1][c] / n_c, 4) if n_c else None

    # Wilson CI for accuracy per device from by_device_*.csv
    acc = {}
    for model in ["NaiveBayes", "LogisticRegression", "RandomForest", "LinearSVC"]:
        path = os.path.join(OUT_DIR, f"by_device_{model}.csv")
        if not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                dev = row["clientType"]
                n = int(float(row["n"]))
                p = float(row["accuracy"])
                lo, hi = wilson_ci(p, n)
                acc.setdefault(model, {})[dev] = {"n": n, "accuracy": round(p, 4), "ci95": [lo, hi]}
    res["accuracy_by_device_wilson95"] = acc

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "uji_asosiasi.json"), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(OUT_DIR, "uji_asosiasi.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uji", "n", "chi2", "df", "p_value", "cramers_v", "signifikan_0.05"])
        for name, t in res["tests"].items():
            w.writerow([name, t["n"], t["chi2"], t["df"], f"{t['p_value']:.6g}", t["cramers_v"], t["significant_0.05"]])

    print("bronze_n", raw_n, "silver_n", len(silver))
    for name, t in res["tests"].items():
        print(name, t)
    print("silver positive rate:", res["silver_positive_rate_by_device"])
    for model, d in acc.items():
        print(model, {k: v["ci95"] for k, v in d.items()})

if __name__ == "__main__":
    main()
