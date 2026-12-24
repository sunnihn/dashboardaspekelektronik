# ABSA Analytics Dashboard — IndoBERT + Conv1D + BiLSTM (Streamlit)
import io
import os
import re
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==============================================================
# 03 · KONFIGURASI HALAMAN, CSS KUSTOM, DATA DEFAULT
# ==============================================================
st.set_page_config(
    page_title="ABSA Analytics Dashboard — IndoBERT + CNN-BiLSTM",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLOR = {
    "fg": "#1C0770", "ink": "#12054E", "line": "#E3E1F7", "muted": "#6B64A8",
    "subtle": "#B1ADDB", "ac": "#261CC1", "sky": "#3A9AFF", "lime": "#F1FF5E",
    "indigo": "#3D45AA", "red": "#DA3D20", "orange": "#F8843F", "cream": "#FFF19B",
    "pos": "#3A9AFF", "neu": "#F1FF5E", "neg": "#DA3D20",
}
ASPECT_COLORS = [COLOR["ac"], COLOR["sky"], COLOR["orange"], COLOR["red"], COLOR["indigo"], COLOR["lime"]]
SENT_MAP = {"Positif": COLOR["pos"], "Netral": COLOR["neu"], "Negatif": COLOR["neg"]}

A = ["Kualitas", "Harga", "Daya Tahan", "Kegunaan", "Desain", "Kenyamanan"]
EN = ["Quality", "Price", "Durability", "Usability", "Design", "Comfort"]
CN = {"sm": "Smartphone", "tws": "TWS", "pb": "Power Bank"}
CAT_OPTIONS = {"Semua Produk": "all", "Smartphone": "sm", "TWS": "tws", "Power Bank": "pb"}
NAV = [
    "Beranda & Eksplorasi Data",
    "Evaluasi Kinerja Model ABSA",
    "Uji Prediksi Teks Mandiri (Live Simulator)",
    "Direktori & Penjelajah Leksikon (Kamus Explorer)",
]
# Dataset bawaan: dimuat otomatis bila file ada di folder kerja dan belum ada unggahan
DEFAULT_FILE_PATH = "dataset_absa_evaluasi.csv"
CL = [1, 0, -1]
CLN = ["Positif", "Netral", "Negatif"]
CL_IDX = {1: 0, 0: 1, -1: 2}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600;700&display=swap');

:root { color-scheme: light; }
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp td, .stApp th,
.stApp span:not([data-testid="stIconMaterial"]) {
    font-family: 'Onest', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {
    background: #F7F7FF !important; color: #1C0770 !important; }
.stApp { font-size: 16px; line-height: 1.55; }
.block-container { padding-top: 1.5rem; max-width: 1400px; }
.stApp h2 { color: #261CC1 !important; font-weight: 700; letter-spacing: -.02em; }
.stApp h3 { color: #1C0770 !important; font-size: 1.1rem; font-weight: 700; letter-spacing: -.01em; }

/* sidebar */
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
    background: linear-gradient(180deg, #ECEBFF 0%, #E4F1FF 100%) !important; }
section[data-testid="stSidebar"] .bt { font-size: 1.3rem; font-weight: 700; color: #261CC1; display: block; }
.sub { color: #5B54A0; font-size: .92rem; }
.lbl { font-size: .8rem; font-weight: 600; color: #261CC1; text-transform: uppercase; letter-spacing: .06em; margin: .6rem 0 .2rem; }

/* hero berwarna */
.hero { background: linear-gradient(120deg, #261CC1 0%, #3D45AA 55%, #3A9AFF 100%);
        border-radius: 1.5rem; padding: 2.2rem 2rem; margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(38,28,193,.18); }
.hero h1 { color: #FFFFFF !important; font-size: 2.1rem; font-weight: 700; line-height: 1.15; margin: .9rem 0 .6rem; padding: 0; }
.hero p { color: #FFFFFF !important; font-size: 1rem; margin: 0; max-width: 46rem; }
.badge { display: inline-block; padding: .3rem .85rem; font-size: .85rem; font-weight: 600; color: #1C0770 !important;
         background: #F1FF5E; border-radius: 9999px; }

/* kartu putih */
.card, .persp { background: #FFFFFF; border: 1px solid #E3E1F7; border-radius: 1.25rem; padding: 1.25rem;
                box-shadow: 0 2px 10px rgba(38,28,193,.07); }
.persp { padding: 1.75rem; margin: .6rem 0 1rem; color: #1C0770; }
.persp h3 { margin: 0 0 .8rem; }
.persp li b { color: #261CC1; }
.persp table { width: 100%; border-collapse: collapse; font-size: .92rem; }
.persp th { text-align: left; color: #5B54A0; padding: .5rem; border-bottom: 2px solid #E3E1F7; }
.persp td { padding: .5rem; border-bottom: 1px solid #E3E1F7; color: #1C0770; }

.kpi { background: #FFFFFF; border: 1px solid #E3E1F7; border-top: 6px solid var(--ac, #261CC1);
       border-radius: 1.25rem; padding: 1rem 1.25rem; height: 100%; margin-bottom: 1rem; box-shadow: 0 2px 10px rgba(38,28,193,.07); }
.kpi .sub { color: #5B54A0 !important; font-weight: 500; display: block; }
.kpi b { display: block; font-size: 1.9rem; line-height: 1.3; color: #1C0770 !important; font-weight: 700; }
.kpi.sm b { font-size: 1.3rem; line-height: 1.5; }
.step b { color: #261CC1; }
.step p { color: #5B54A0; font-size: .95rem; margin: .3rem 0 0; }

/* container Streamlit (st.container border=True) jadi kotak putih */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important; border: 1px solid #E3E1F7 !important; border-radius: 1.25rem !important;
    box-shadow: 0 2px 10px rgba(38,28,193,.07); }

/* chip, tag, badge */
.chip { display: inline-block; margin: .15rem .25rem .15rem 0; padding: .3rem .8rem; font-size: .85rem; border-radius: 9999px;
        background: #F4F3FF; border: 1px solid #D9D6F5; color: #1C0770; }
.tag { display: inline-block; margin: .2rem; padding: .3rem .8rem; border-radius: 9999px; font-weight: 500;
       background: rgba(38,28,193,.08); border: 1px solid rgba(38,28,193,.35); color: #261CC1; }
.bd { display: inline-block; padding: .1rem .7rem; border-radius: 9999px; font-size: .82rem; font-weight: 700; }
.b1 { background: #3A9AFF; color: #FFFFFF; }
.b0 { background: #F1FF5E; color: #1C0770; }
.bm { background: #DA3D20; color: #FFFFFF; }

/* hasil simulator */
.res { display: flex; justify-content: space-between; gap: 1rem; padding: .7rem 0; border-bottom: 1px solid #E3E1F7; }
.foot { color: #5B54A0; font-size: .82rem; text-align: center; padding: 1rem .5rem .5rem; }

/* kontrol: teks selalu terbaca */
.stApp [data-testid="stWidgetLabel"] *, .stApp label, .stApp [data-testid="stRadio"] *,
.stApp [data-testid="stExpander"] summary *, .stApp [data-baseweb="tab"] * { color: #1C0770 !important; opacity: 1 !important; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] *, .stApp [data-testid="stCaptionContainer"] p, .stApp small, .stApp .sub { color: #3F3890 !important; opacity: 1 !important; font-size: .92rem !important; }
.stApp [data-baseweb="tab"][aria-selected="true"] * { color: #261CC1 !important; font-weight: 700; }
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"] > div, .stApp textarea, .stApp input {
    background: #FFFFFF !important; color: #1C0770 !important; border-color: #C9C5F0 !important; }
.stApp [data-baseweb="select"] *, .stApp [data-baseweb="popover"] *, .stApp [role="listbox"] * {
    color: #1C0770 !important; background-color: #FFFFFF; }
.stApp [data-testid="stFileUploaderDropzone"] { background: #FFFFFF !important; border: 1.5px dashed #8F89D6; border-radius: 1rem; }
.stApp [data-testid="stFileUploaderDropzone"] * { color: #1C0770 !important; }
.stApp [data-testid="stAlert"] { background: #EAF3FF !important; border: 1px solid #BBD9FF; border-radius: 1rem; }
.stApp [data-testid="stAlert"] * { color: #12054E !important; }
.stApp [data-testid="stDataFrame"] { border: 1px solid #E3E1F7; border-radius: 1rem; background: #FFFFFF; }
.stApp .stButton > button, .stApp [data-testid="stDownloadButton"] button {
    border-radius: 9999px; font-weight: 600; border: 1.5px solid #261CC1; color: #261CC1 !important; background: #FFFFFF; }
.stApp .stButton > button:hover { background: #EEF0FF; }
.stApp .stButton > button[kind="primary"] { background: #261CC1 !important; border-color: #261CC1 !important; color: #FFFFFF !important; }
.stApp .stButton > button[kind="primary"] * { color: #FFFFFF !important; }
.stApp .stButton > button[kind="primary"]:hover { background: #3D45AA !important; }
/* paksa mode terang, apa pun tema browser/OS */
:root, html, body, .stApp { color-scheme: light !important; }
.stApp [data-testid="stFileUploaderDropzone"] button, .stApp [data-testid="stBaseButton-secondary"] {
    background: #261CC1 !important; border: 0 !important; border-radius: 9999px !important; }
.stApp [data-testid="stFileUploaderDropzone"] button *, .stApp [data-testid="stBaseButton-secondary"] * {
    color: #FFFFFF !important; fill: #FFFFFF !important; }
.stApp [data-testid="stFileUploaderDropzone"] small, .stApp [data-testid="stFileUploaderDropzoneInstructions"] * { color: #4B44A0 !important; }
.stApp [data-testid="stFileUploaderFile"], .stApp [data-testid="stFileUploaderFile"] * { color: #1C0770 !important; background: #FFFFFF !important; }

/* kotak catatan */
.note { padding: .85rem 1.1rem; border-radius: 1rem; margin: .6rem 0; font-size: .95rem; font-weight: 500; line-height: 1.5; }
.note.info { background: #E6F2FF; border: 1px solid #9CCBFF; color: #12054E; }
.note.ok { background: #EFFFC2; border: 1px solid #D6E86B; color: #1C0770; }

/* tabel putih */
.tbw { overflow: auto; border: 1px solid #E3E1F7; border-radius: 1rem; background: #FFFFFF; margin-bottom: .6rem; }
.tb { border-collapse: collapse; width: 100%; font-size: .92rem; color: #1C0770; }
.tb th { position: sticky; top: 0; background: #ECEBFF; color: #261CC1; text-align: left; font-weight: 700;
         padding: .6rem .8rem; border-bottom: 2px solid #C9C5F0; white-space: nowrap; }
.tb td { padding: .5rem .8rem; border-bottom: 1px solid #EEEDFB; background: #FFFFFF; color: #1C0770; vertical-align: top; }
.tb tr:nth-child(even) td { background: #F9F9FF; }
.tb td.p1 { background: #3A9AFF !important; color: #FFFFFF; font-weight: 700; }
.tb td.p0 { background: #F1FF5E !important; color: #1C0770; font-weight: 700; }
.tb td.pm { background: #DA3D20 !important; color: #FFFFFF; font-weight: 700; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------
# Data default / simulasi (dipakai bila CSV belum diunggah)
# --------------------------------------------------------------
POS = [0, 0, 0, 0, 0, 0]      # was [57, 49, 28, 40, 45, 61]
NEU = [0, 0, 0, 0, 0, 0]      # was [22, 25, 22, 27, 30, 25]

C = {
    "all": {"n": 0, "s": [0, 0, 0], "sh": [0, 0, 0, 0, 0, 0], "off": 0, "d": 0, "star": 0},
    "sm":  {"n": 0, "s": [0, 0, 0], "sh": [0, 0, 0, 0, 0, 0], "off": 0, "d": 0, "star": 0},
    "tws": {"n": 0, "s": [0, 0, 0], "sh": [0, 0, 0, 0, 0, 0], "off": 0, "d": 0, "star": 0},
    "pb":  {"n": 0, "s": [0, 0, 0], "sh": [0, 0, 0, 0, 0, 0], "off": 0, "d": 0, "star": 0},
}

R = [
    ("sm",  "", "", 0),
    ("sm",  "", "", 0),
    ("sm",  "", "", 0),
    ("sm",  "", "", 0),
    ("sm",  "", "", 0),
    ("tws", "", "", 0),
    ("tws", "", "", 0),
    ("tws", "", "", 0),
    ("tws", "", "", 0),
    ("tws", "", "", 0),
    ("pb",  "", "", 0),
    ("pb",  "", "", 0),
    ("pb",  "", "", 0),
    ("pb",  "", "", 0),
    ("pb",  "", "", 0),
]
DEFAULT_DF = pd.DataFrame(R, columns=["kat", "teks", "aspek", "aktual"])
DEFAULT_DF["rid"] = range(len(DEFAULT_DF))
DEFAULT_DF["aspek_idx"] = DEFAULT_DF["aspek"].map({a: i for i, a in enumerate(A)})
DEFAULT_DF["prediksi"] = np.nan

KW = [
    ["", "", "", "", "", ""],
    ["", "", "", "", "", ""],
    ["", "", "", "", "", ""],
    ["", "", "", "", "", ""],
    ["", "", "", "", "", ""],
    ["", "", "", "", "", ""],
]

MET = [
    ("Accuracy", 0),
    ("Precision (Weighted Avg)", 0),
    ("Recall (Weighted Avg)", 0),
    ("F1-Score (Weighted Avg)", 0),
]

CR = [
    ("Kualitas",    0, 0, 0),
    ("Harga",       0, 0, 0),
    ("Kegunaan",    0, 0, 0),
    ("Kenyamanan",  0, 0, 0),
    ("Desain",      0, 0, 0),
    ("Daya Tahan",  0, 0, 0),
]

PRE = [
    "barang awet dan kokoh, tahan lama dipakai",
    "barang cepat rusak dan tidak awet",
    "barang awet dan kokoh tapi harganya mahal banget",
]


# ==============================================================
# 04 · FUNGSI HELPER (PARSING CSV, METRIK, KUADRAN, SIMULATOR)
# ==============================================================
def norm(h):
    return re.sub(r"[^a-z0-9]", "", str(h).lower())


def jround(x):
    return int(np.floor(x + 0.5))


def idn(n):
    return f"{int(n):,}".replace(",", ".")


def pc(x):
    return f"{x * 100:.2f}%"


# ---------- Aturan parsing CSV (case-insensitive) ----------
COLS = {
    "cat": ["kategoriproduk", "kategori", "category", "produk"],
    "txt": ["teksulasanasli", "teksulasan", "ulasan", "review", "text"],
    "asp": ["aspekterprediksi", "aspek", "aspect"],
    "lab": ["labelaktual", "labelsentimen", "label", "aktual", "actual", "sentimen", "sentiment"],
    "prd": ["labelprediksi", "prediksi", "predicted", "prediction", "pred"],
}
LBL = {"cat": "Kategori Produk", "txt": "Teks Ulasan Asli", "asp": "Aspek Terprediksi", "lab": "Label_Aktual"}
CM = {
    "sm": "sm", "smartphone": "sm", "hp": "sm",
    "tws": "tws", "truewirelessstereo": "tws", "truewirelessstereotws": "tws",
    "pb": "pb", "powerbank": "pb",
}
NOASP = {"", "nan", "tidakadaaspek", "tidakcukupbukti", "tanpaaspek", "noaspect", "none"}
AM = {
    "kualitas": 0, "quality": 0, "harga": 1, "price": 1, "dayatahan": 2, "durability": 2,
    "kegunaan": 3, "usability": 3, "desain": 4, "design": 4, "kenyamanan": 5, "comfort": 5,
}
LM = {
    "1": 1, "+1": 1, "positif": 1, "positive": 1, "pos": 1,
    "0": 0, "netral": 0, "neutral": 0,
    "-1": -1, "negatif": -1, "negative": -1, "neg": -1,
}


def parse_label(x):
    s = str(x if x is not None else "").strip().lower()
    if s in LM:
        return LM[s]
    try:
        v = float(s)
        if v in (1, 0, -1):
            return int(v)
    except ValueError:
        pass
    return None


@st.cache_data(show_spinner="Mem-parsing CSV…", max_entries=3)
def parse_csv(raw: bytes):
    """Baca CSV via pd.read_csv -> (DataFrame bersih | None, info)."""
    df = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding=enc)
            if df.shape[1] == 1:
                df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False,
                                 encoding=enc, sep=None, engine="python")
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            return None, {"error": f"Gagal membaca file: {e}"}
    if df is None:
        return None, {"error": "Gagal membaca file: encoding tidak dikenali."}

    df.columns = [norm(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    col = {k: next((c for c in cands if c in df.columns), None) for k, cands in COLS.items()}

    missing = [LBL[k] for k in LBL if col[k] is None]
    if missing:
        return None, {"error": (
            "Struktur kolom tidak sesuai. Kolom hilang: " + ", ".join(missing)
            + ". Dibutuhkan: " + ", ".join(LBL.values())
            + " (+ Label_Prediksi untuk menu Evaluasi).")}

    # Multi-aspek: "Kualitas|Desain" -> satu baris per aspek (sentimen sama)
    df["_rid"] = range(len(df))
    df[col["asp"]] = df[col["asp"]].astype(str).str.split("|")
    df = df.explode(col["asp"], ignore_index=True)
    kat = df[col["cat"]].map(lambda v: CM.get(norm(v)))
    # Ulasan tanpa aspek tetap dihitung (aspek_idx = -1), bukan dibuang.
    asp = df[col["asp"]].map(lambda v: -1 if norm(v) in NOASP else AM.get(norm(v)))
    akt = df[col["lab"]].map(parse_label)
    if col["prd"]:
        prd = df[col["prd"]].map(parse_label)
    else:
        prd = pd.Series([None] * len(df), index=df.index, dtype=object)

    ok = kat.notna() & asp.notna() & akt.notna()
    bad = int((~ok).sum())
    if not ok.any():
        return None, {"error": (
            f"Tidak ada baris valid ({bad} dilewati). Periksa nilai: kategori (sm/tws/pb), "
            "aspek (6 atribut), label (1/0/-1).")}

    out = pd.DataFrame({
        "rid": df.loc[ok, "_rid"].values,
        "kat": kat[ok].values,
        "teks": df.loc[ok, col["txt"]].str.strip().str.slice(0, 500).values,
        "aspek_idx": asp[ok].astype(int).values,
        "aktual": akt[ok].astype(int).values,
        "prediksi": pd.to_numeric(prd[ok], errors="coerce").values,
    })
    out["aspek"] = out["aspek_idx"].map(lambda i: A[i] if i >= 0 else "Tanpa Aspek")
    return out, {"error": None, "bad": bad, "has_pred": col["prd"] is not None,
                 "n": int(out["rid"].nunique()), "rows": len(out)}


def filter_cat(df, cat):
    return df if cat == "all" else df[df["kat"] == cat]


# ---------- Data aktif (CSV bila ada, simulasi bila tidak) ----------
def active_data(df, cat):
    if df is not None:
        rs = filter_cat(df, cat)
        rr = rs.drop_duplicates("rid")  # sentimen = 1 label per ulasan
        n = len(rr)
        sent_r = np.where(rr["aktual"].values > 0, 0, np.where(rr["aktual"].values < 0, 2, 1))
        ra = rs[rs["aspek_idx"] >= 0]  # per aspek: hanya baris yang punya aspek
        sent = np.where(ra["aktual"].values > 0, 0, np.where(ra["aktual"].values < 0, 2, 1))
        ct = np.zeros((6, 3))
        np.add.at(ct, (ra["aspek_idx"].values, sent), 1)
        s = [int((sent_r == j).sum()) for j in range(3)]
        cnt = ct.sum(axis=1)
        safe = np.where(cnt > 0, cnt, 1)[:, None]
        pct = np.round(np.where(cnt[:, None] > 0, ct / safe * 100, 0), 1)
        return {
            "n": n, "s": s, "sh": [float(c / n * 100) if n else 0.0 for c in cnt],
            "d": 0, "star": 0,
            "pos": pct[:, 0].tolist(), "neu": pct[:, 1].tolist(), "neg": pct[:, 2].tolist(),
            "cnt": cnt.astype(int).tolist(),
            "avg": s[0] / n * 100 if n else 0.0,
        }
    c = C[cat]
    pos = [min(95, max(5, p + c["off"])) for p in POS]
    neg = [100 - p - NEU[i] for i, p in enumerate(pos)]
    cnt = [jround(c["n"] * s / 100) for s in c["sh"]]
    avg = sum(c["sh"][i] * pos[i] for i in range(6)) / 100
    return {"n": c["n"], "s": c["s"], "sh": c["sh"], "d": c["d"], "star": c["star"],
            "pos": pos, "neu": list(NEU), "neg": neg, "cnt": cnt, "avg": avg}


# ---------- Metrik klasifikasi 3 kelas ----------
def cmet(rs):
    rs = rs[rs["prediksi"].notna()].drop_duplicates("rid")  # 1 ulasan = 1 label sentimen
    n = len(rs)
    cm = np.zeros((3, 3), dtype=int)
    if n:
        ai = rs["aktual"].map(CL_IDX).values
        pi = rs["prediksi"].astype(int).map(CL_IDX).values
        np.add.at(cm, (ai, pi), 1)

    def z(num, den):
        return num / den if den else 0.0

    per = []
    for i in range(3):
        tp = int(cm[i, i])
        sup = int(cm[i].sum())
        fp = int(cm[:, i].sum()) - tp
        fn = sup - tp
        p, r = z(tp, tp + fp), z(tp, tp + fn)
        per.append({"tp": tp, "fp": fp, "fn": fn, "sup": sup, "p": p, "r": r, "f": z(2 * p * r, p + r)})

    def w(k):
        return sum(x[k] * x["sup"] for x in per) / n if n else 0.0

    def m(k):
        return sum(x[k] for x in per) / 3

    return {
        "cm": cm, "n": n, "per": per,
        "acc": int(np.trace(cm)) / n if n else 0.0,
        "p": w("p"), "r": w("r"), "f": w("f"),
        "mp": m("p"), "mr": m("r"), "mf": m("f"),
        "tp": sum(x["tp"] for x in per), "fp": sum(x["fp"] for x in per), "fn": sum(x["fn"] for x in per),
    }


# ---------- Util tampilan ----------
def badge(l):
    cls = "b1" if l > 0 else "bm" if l < 0 else "b0"
    return f'<span class="bd {cls}">{"+1" if l > 0 else l}</span>'


def sent_badge(pol):
    cls = "b1" if pol > 0 else "bm" if pol < 0 else "b0"
    return f'<span class="bd {cls}">{"Positif" if pol > 0 else "Negatif" if pol < 0 else "Netral"}</span>'


def kpi(label, value, small=False, accent=None):
    acc = accent or COLOR["ac"]
    return f'<div class="kpi{" sm" if small else ""}" style="--ac:{acc}"><span class="sub">{label}</span><b>{value}</b></div>'


def lab_str(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    v = int(v)
    return "+1" if v > 0 else str(v)


def style_labels(df_show, cols):
    paint = {
        "+1": f"background-color:{COLOR['pos']};color:{COLOR['ink']};font-weight:600",
        "0": f"background-color:{COLOR['neu']};color:{COLOR['ink']};font-weight:600",
        "-1": f"background-color:{COLOR['neg']};color:#ffffff;font-weight:600",
    }
    sty = df_show.style
    apply_fn = sty.map if hasattr(sty, "map") else sty.applymap
    return apply_fn(lambda v: paint.get(v, ""), subset=cols)


def html_table(df, height=360, paint_cols=()):
    """Tabel HTML putih (tidak ikut tema gelap Streamlit)."""
    import html as _h
    paint = {"+1": "p1", "0": "p0", "-1": "pm"}
    head = "".join(f"<th>{_h.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            cls = f' class="{paint[v]}"' if c in paint_cols and v in paint else ""
            tds.append(f"<td{cls}>{_h.escape(str(v))}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    st.markdown(f'<div class="tbw" style="max-height:{height}px"><table class="tb"><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div>', unsafe_allow_html=True)


def note(msg, kind="info"):
    import html as _h
    st.markdown(f'<div class="note {kind}">{_h.escape(msg)}</div>', unsafe_allow_html=True)



def style_fig(fig, height=320):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Onest, Segoe UI, system-ui, sans-serif", color="#1C0770", size=13),
    )
    ax = dict(gridcolor=COLOR["line"], zerolinecolor=COLOR["line"], linecolor="#9C97D8",
              tickfont=dict(color="#1C0770", size=13), title_font=dict(color="#1C0770", size=14))
    fig.update_xaxes(**ax)
    fig.update_yaxes(**ax)
    fig.update_layout(legend=dict(font=dict(color="#1C0770", size=13)),
                      title_font=dict(color="#1C0770"), template="plotly_white")
    return fig


def cm_fig(cm, key_h=300):
    cm = np.asarray(cm)
    mx = max(int(cm.max()), 1)
    fig = go.Figure(go.Heatmap(
        z=cm, x=CLN, y=CLN, showscale=False,
        colorscale=[[0, "#E9E8FB"], [1, COLOR["ac"]]],
        hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
    ))
    for i in range(3):
        for j in range(3):
            fig.add_annotation(
                x=CLN[j], y=CLN[i], text=idn(cm[i][j]), showarrow=False,
                font=dict(size=15, color="#ffffff" if cm[i][j] / mx > .5 else COLOR["fg"]),
            )
    fig.update_xaxes(title="Prediksi", side="bottom")
    fig.update_yaxes(title="Aktual", autorange="reversed")
    return style_fig(fig, key_h)


def choose(kind, label, options, key, default=None):
    """pills / segmented_control bila tersedia, radio horizontal sebagai cadangan."""
    default = options[0] if default is None else default
    if kind == "pills" and hasattr(st, "pills"):
        v = st.pills(label, options, selection_mode="single", default=default,
                     key=key, label_visibility="collapsed")
    elif kind == "seg" and hasattr(st, "segmented_control"):
        v = st.segmented_control(label, options, selection_mode="single", default=default,
                                 key=key, label_visibility="collapsed")
    else:
        v = st.radio(label, options, index=options.index(default), key=key,
                     horizontal=True, label_visibility="collapsed")
    return default if v is None else v


# ==============================================================
# 03b · LEKSIKON KUSTOM (SLANG · ASPEK · SENTIMEN) + ENGINE 4-TAHAP
# Data sudah dibersihkan: slang ganjil dibuang (mis. kak→kaku), Value for Money→Harga,
# Layanan Pelanggan dibuang, 3 kategori produk, frasa ber-negasi berlabel Positif dibuang.
# ==============================================================
import base64
import gzip
import html
import json

LEX_B64 = """
H4sIAEXt2moC/6R9WZarOLTlf40i1vuvCdRY8kcEAtE3AmOoyRcC25xW+EblWnlh7306HQmMHTb8r5/jv//7v35e//2Pr//n//z8TzLm/02JGU
2b/9cmuQ8gn/1/7W8//Tf92t5M/7XdWPw37f/kRWvqA1YH9ieulv+m3tR+3iXbQOXXeNPuom3znfpJzWp20gqk6/+bnGnT3nWt3WH232TN+EYe
ol837pU5M+Z2DCgHKN2l1OzltutOr8eo0nzPlu7Z9qztPO2lz+00V/+1055zMv1uXKb/TaVJ972k3geQ2Hpuwn53gTl1/01+To0LfZpCn9rc7s
1JWoj8ulsdIwrppsrseXzhX3vJ2L33QmkfeXrtNsXuY9KwaX93p3qP1Jr2p7f1bn8MYLR+n4y2a7rx59hvf7s05F/N+JMWP5Ntzjlr86rYuxG2
nf/Z94t9FH2ImsxhEP3v3onKNscUtekcauymo6AwoJ3NQ5ym8vvAJ7u7m5/K+GJ3bcy5Q+jJPRlVeUrZZh94s+cNc3NuPrAaj56Ntt0bWIZ5K8
05b/le7FSkobzcgN2LDv25kA3wg9IpD+tiOpJ40/Q2DHBv1N6+dsW4t35PfyxQH5q/Z+n7V6Qf05v/vf8fMvdhS+nVHCtkn46iqo+lYvL1OqgS
HzYftG+264Czvb0Oud80bN4oMdNog+XeylBjQuAu71tE7DsrZSy08fPej7Ck94P/v9Ycmzc6Ni2Gzw/cRxnGNh3bfTUcmw8y7WT3foWt6U9sEo
IfF/41ld3lsAnqPLo91r45lmhbHsujN+fOTqS2Ok4dYduORRvWSNiEeSrt2O4jPDah9fMxhrBpzrxzDeo4Dn9YlQVV7k7hHLdv5uNg7ecLLd24
z/rejX1u0pA3EJYSDjH7AMLB2JtjXAjsJ930Ayr7az8rYj+jjMUH5V1V7PXX+xz8JMV+1O7HeHUtJl/0n/2pu/bLznsIrnjmtxs/KCx+/xnicS
y4D9y6tgoH6V7Qr132g38fUR/O2JjKTWnfR0S5n7GOIexZ3py3+wIqDrJJ7HH2Cb57C+xkL1TtB2B9wf1otGERHEflvgbCbIYTRnhR2s+GAORF
OOTDv0kxhWM0QcgmFuImDLDaj1q/Qx9ORTYsPcBUdj8oQ+rXURhCzNdBWe9pp3CObpIDduEoeKPdtjY5xmHIb5yO3dm/vcPtIRPmN0xHg14jQ6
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
X/xaqFbP6/u1Kw/b6+Pl/D0a2o4wlUXJwnYl1XahX5Rcfi5KWy0tyi6DRRkSuyg7XCzK2cjlohx1rBZl16kX5exNtSi7QlqUs426KEeNq0W5mK
jForSlykUpg1guSpwKuyiTAi3Kji4W5WiIX5RpFg8XJQ/DWJSyIPKiXI25WZTr1eMX5WV7/f7y/Hr+JOsyyadA6g+5X6CpItyDrm5BKzXEsFhJ
aNdraBRLFlu+XLVQ02rhhlq9drGL1fINnbSCscm6iKHq1To+nNjFal6ULdd0HuVyWcuM2ZXtdGhxh8JifUOj/BJ3U364ytPwjIWeF1le68fzYl
b8PYvSr/v9UxSy5km2X0i1TebXORcea9xUSWu7iWBdT4Fd0w0t1vNo3XIt9xpW67ip1Gt4dKNavw1Pa3c0T9dtr261ZsuJWaxVU6Zcozxy5fqE
0bdrU3Falw1crMneCL8eddoO1yJ1f6xDNvq8ButxNmtvtUD8mrsO6vWWH77C/PaVZxAQyU0Q8WvRVDdX5MGtaHUi8Oz1q5WKOsV65X4sVy3Vtl
q7qFivYO5wtY5RK61mbryuabrBamXfNfGLVX5QvlzxbuzLdZ/m0q5+r0UcgCoLJqDGeT7wBnHICma4Bje4xZkZ4r75Mmxx73L2zPG4XXWi9zOz
gKT9UqofUs8UUgVs3tqqiR2GEJgBRJYVBl4wQrR1yQazlhUTDKWaBaJTFQMMjbT6o6G68melq1W/nLjFai/Klatcx7Nc4TQvdnVnDVrZA16s6t
kYv6LzpB6uZhmOsZJ1seRVvB5/s3qPlpZftW2rVRatCPcrqbcL/Yrl8nPB2mppuXYZrNaQ2MXa4WKtzkYul+qoY7VSu069UGdvqnXaFdIynW3U
VTpqXC3SxUQtlqgtVS5QGcRyfeJU2OWZFGh1dnSxOEdD/NpMs3i4NHkYxsqUwckLczXmZlmuV49flPsHZmVNkmy/kDqbzC9IKjzXo6mSVmMTwW
KcArsWG1osxdG65UrsNawWYlOp1+HoRrUMG55W4WieLsJe3WoNlhOzWIGmTLn+eOTK5Qejb1ef4rT4GrhYe70RfunptB2uPOr+WHhs9Hnd1eNs
Vt1qgfg1t3/gSBcdC9uV1NqFft1xef6+mNZAS6/LYO2FxC6+DherbzZyufxGHav113XqBTh7U63ArpCW4GyjrsFR42oRLiZqsQxtqXIhyiCWKx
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
"""
PK = ["smartphone", "earphone", "power bank"]
PNM = ["Smartphone", "TWS / Earphone", "Power Bank"]
LV = {"P": 1, "0": 0, "N": -1}
LN = {1: "Positif", 0: "Netral", -1: "Negatif"}
NEGW = {"tidak", "gak", "nggak", "ngga", "enggak", "tak", "bukan", "belum", "kurang", "jangan", "ga", "gk", "nggk"}
HARD = re.compile(r"^(?:tapi|namun|tetapi|sayang|sayangnya|padahal|[.!?;\n]+)$")
SPLIT_RX = re.compile(r"([,.;!?\n]+|\b(?:tapi|namun|tetapi|sayang|sayangnya|padahal|dan|serta|lalu|plus|juga)\b)")
TOK_RX = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# Kata dasar umum: cadangan terakhir bila kamus kategori tidak memuat indikator
SEED = {}
for _g, _v in zip(
    [["original", "mulus", "awet", "murah", "worth it", "sepadan", "lancar", "nyaman", "bagus", "elegan", "puas",
      "kokoh", "empuk", "tahan lama", "jernih", "ngebut", "mantap", "keren", "recommended"],
     ["cacat", "kw", "bocor", "panas", "drop", "lemot", "delay", "mahal", "kemahalan", "rusak", "kecewa", "jelek",
      "berat", "pegal", "boros", "lambat", "retak", "palsu", "nge-lag"],
     ["standar", "biasa saja", "biasa aja", "lumayan", "cukup", "sedang"]], [1, -1, 0]):
    SEED.update({w: _v for w in _g})

EXTRA_CSS = """<style>
.stp { display: flex; gap: .8rem; padding: 1rem 0; border-bottom: 1px solid #E3E1F7; }
.stp:last-child { border: 0; padding-bottom: 0; }
.stp > i { flex: none; width: 1.9rem; height: 1.9rem; border-radius: 9999px; background: #261CC1; color: #fff;
  display: grid; place-items: center; font-style: normal; font-weight: 600; font-size: .85rem; }
.stp > div { min-width: 0; flex: 1; overflow-wrap: anywhere; }
.stp h4 { font-size: 1rem; font-weight: 600; margin: 0 0 .4rem; color: #1C0770; }
mark { background: rgba(38,28,193,.14); color: #261CC1; border-radius: .4rem; padding: 0 .3rem; font-weight: 600; }
.ev { font-size: .82rem; color: #6B64A8; margin-top: .2rem; }
.stApp [data-testid="stTextInput"] label, .stApp [data-testid="stTextInput"] label *,
.stApp [data-testid="stMultiSelect"] label, .stApp [data-testid="stMultiSelect"] label *,
.stApp [data-testid="stSelectbox"] label, .stApp [data-testid="stSelectbox"] label *,
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stTabs"] [role="tab"], .stApp [data-testid="stTabs"] [role="tab"] *,
.stApp button[data-baseweb="tab"], .stApp button[data-baseweb="tab"] * {
  color: #261CC1 !important; -webkit-text-fill-color: #261CC1 !important; font-weight: 700 !important; }
.stApp [data-testid="stTabs"] [role="tab"][aria-selected="true"], .stApp [data-testid="stTabs"] [role="tab"][aria-selected="true"] *,
.stApp button[data-baseweb="tab"][aria-selected="true"], .stApp button[data-baseweb="tab"][aria-selected="true"] * {
  color: #DA3D20 !important; -webkit-text-fill-color: #DA3D20 !important; }
</style>"""


@st.cache_resource(show_spinner=False)
def load_lex():
    raw = json.loads(gzip.decompress(base64.b64decode("".join(LEX_B64.split()))))
    slang = [tuple(l.split("\t")) for l in raw["sl"].split("\n") if l]
    asp = [(k, int(i)) for k, i in (l.split("\t") for l in raw["as"].split("\n") if l)]
    sen = [(k, int(p), lb) for k, p, lb in (l.split("\t") for l in raw["se"].split("\n") if l)]
    sm = dict(slang)
    rx = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(sm, key=len, reverse=True))) + r")\b")
    nz = lambda k: " ".join(sm.get(w, w) for w in k.split(" "))
    am, sn, sa, mx = {}, [{}, {}, {}], {}, 1
    for k, i in asp + [(a.lower(), j) for j, a in enumerate(A)]:
        mx = max(mx, len(k.split()))
        for x in {k, nz(k)}:
            am.setdefault(x, [])
            if i not in am[x]:
                am[x].append(i)
    for k, p, lb in sen:
        mx = max(mx, len(k.split()))
        for x in {k, nz(k)}:
            sn[p].setdefault(x, LV[lb])
            sa.setdefault(x, LV[lb])
    return dict(slang=slang, asp=asp, sen=sen, sm=sm, rx=rx, am=am, sn=sn, sa=sa, mx=mx)


def scan(tk, mp, mx):
    hits, i = [], 0
    while i < len(tk):
        for n in range(min(mx, len(tk) - i), 0, -1):
            p = " ".join(tk[i:i + n])
            if p in mp:
                hits.append((i, p, mp[p]))
                i += n
                break
        else:
            i += 1
    return hits


def evidence(tk, pi, LX):
    fb, sc = "", scan(tk, LX["sn"][pi], LX["mx"])
    if not sc:
        sc, fb = scan(tk, LX["sa"], LX["mx"]), "*"      # cadangan 1: leksikon kategori lain
    if not sc:
        sc, fb = scan(tk, SEED, LX["mx"]), "†"          # cadangan 2: kata dasar umum
    out = []
    for i, p, v in sc:
        neg = p.split(" ")[0] not in NEGW and ((i > 0 and tk[i - 1] in NEGW) or (i > 1 and tk[i - 2] in NEGW))
        out.append({"p": p + fb, "i": i, "neg": neg, "v": -v if neg else v})
    return out


def predict4(raw, pi, use_slang=True, use_rule=True):
    """Pipeline 4 tahap: input → normalisasi slang → aspek → sentimen hibrida (negasi 1–2 kata)."""
    LX = load_lex()
    changes, out = [], raw.lower()
    if use_slang:
        def rep(m):
            b = LX["sm"].get(m.group(0))
            if b and b != m.group(0):
                changes.append((m.group(0), b))
                return "\x01" + b + "\x02"
            return m.group(0)
        out = LX["rx"].sub(rep, out)
    clean = out.replace("\x01", "").replace("\x02", "")
    parts, R, carry = SPLIT_RX.split(clean), {}, []
    for k in range(0, len(parts), 2):
        sep = (parts[k + 1] if k + 1 < len(parts) else "").strip()
        soft = bool(sep) and not HARD.match(sep)
        tk = TOK_RX.findall(parts[k])
        if not tk:
            carry = carry if soft else []
            continue
        kw = {}
        for _, p, idx in scan(tk, LX["am"], LX["mx"]):
            for i in idx:
                kw.setdefault(i, []).append(p)
        sh = evidence(tk, pi, LX) if use_rule else []
        asp = list(kw)
        if not asp and carry and any(s["i"] == 0 for s in sh):   # klausa diawali kata sentimen mewarisi aspek sebelumnya
            asp = carry
        for i in asp:
            r = R.setdefault(i, {"kw": [], "ev": []})
            r["kw"] += [x for x in kw.get(i, []) if x not in r["kw"]]
            r["ev"] += sh
        carry = asp if soft else []
    # Multi-aspek: setiap aspek yang terdeteksi diberi polaritas dari bukti sentimen klausanya sendiri
    rs = []
    for i in sorted(R, key=lambda k: min([e["i"] for e in R[k]["ev"]] or [999])):
        net = sum(e["v"] for e in R[i]["ev"])
        rs.append({"a": A[i], "pol": 1 if net > 0 else -1 if net < 0 else 0,
                   "kw": R[i]["kw"], "ev": R[i]["ev"]})
    return {"raw": raw, "out": out, "changes": changes, "rs": rs, "pi": pi, "rule": use_rule, "slang": use_slang}


def sim_html(r):
    """Render kartu 4 tahap sebagai satu string HTML (tanpa indentasi agar tidak jadi code-block markdown)."""
    esc = html.escape
    hl = esc(r["out"]).replace("\x01", "<mark>").replace("\x02", "</mark>")
    st_ = lambda n, t, c: f'<div class="stp"><i>{n}</i><div><h4>{t}</h4>{c}</div></div>'
    chg = " ".join(f'<span class="chip">{esc(a)} → {esc(b)}</span>' for a, b in r["changes"]) or (
        "Tidak ada kata slang yang diubah." if r["slang"] else "Normalisasi slang dinonaktifkan.")
    tags = "".join(f'<span class="tag">{x["a"]}: {esc(k)}</span>' for x in r["rs"] for k in x["kw"]) or \
        '<span class="sub">Tidak ada aspek terdeteksi.</span>'
    if len(r["rs"]) > 1:
        tags += f'<div class="ev">{len(r["rs"])} aspek terdeteksi dalam satu ulasan</div>'
    rows = "".join(
        f'<div class="res"><span><b>{x["a"]}</b><div class="ev">'
        + (" · ".join(("¬ " if e["neg"] else "") + esc(e["p"]) for e in x["ev"]) or
           ("tidak ada indikator sentimen" if r["rule"] else "Hybrid Rule dinonaktifkan"))
        + f'</div></span><span style="white-space:nowrap">{sent_badge(x["pol"])}</span></div>'
        for x in r["rs"])
    s4 = (f'{rows}'
          '<div class="ev">¬ = negasi membalik polaritas · * = cadangan leksikon kategori lain · † = kata dasar umum</div>'
          if r["rs"] else '<span class="sub">Tidak ada aspek terdeteksi.</span>')
    return (st_(1, "Teks Ulasan Input Konsumen", f"<p>{esc(r['raw']) or '—'}</p>")
            + st_(2, "Hasil Normalisasi Teks <span class='sub'>(kamus_slang)</span>", f"<p>{hl or '—'}</p><div class='ev'>{chg}</div>")
            + st_(3, "Deteksi Kata Kunci Aspek <span class='sub'>(kamus_aspek)</span>", tags)
            + st_(4, f"Klasifikasi Aspek dan Sentimen <span class='sub'>(Multi-Aspek · Hybrid Rules · {PNM[r['pi']]})</span>", s4))


def view_lexicon():
    """Tab 5 — Direktori & Penjelajah Leksikon."""
    LX = load_lex()
    c = st.columns(3)
    for col, (lb, n) in zip(c, [("Total Kata Slang Terdaftar", len(LX["slang"])),
                                ("Total Leksikon Aspek", len(LX["asp"])), ("Total Leksikon Sentimen", len(LX["sen"]))]):
        col.markdown(kpi(lb, idn(n)), unsafe_allow_html=True)
    q = st.text_input("Cari kata / frasa", key="kx_q", placeholder="Cari kata / frasa…").strip().lower()
    t1, t2, t3 = st.tabs(["Kamus Slang", "Kamus Aspek", "Kamus Sentimen"])
    with t1:
        d = pd.DataFrame(LX["slang"], columns=["Kata_Asli", "Kata_Baku"])
        if q:
            d = d[d.Kata_Asli.str.contains(q, regex=False) | d.Kata_Baku.str.contains(q, regex=False)]
        show(d, "kamus_slang_bersih.csv", "dl1")
    with t2:
        sel = st.multiselect("Aspek", A, key="kx_a2", placeholder="Semua 6 aspek")
        d = pd.DataFrame([(k, A[i]) for k, i in LX["asp"]], columns=["Kata_Kunci", "Kategori_Aspek"])
        if sel:
            d = d[d.Kategori_Aspek.isin(sel)]
        if q:
            d = d[d.Kata_Kunci.str.contains(q, regex=False)]
        show(d, "kamus_aspek_bersih.csv", "dl2")
    with t3:
        f1, f2, f3 = st.columns(3)
        prod = f1.multiselect("Kategori Produk", PNM, key="kx_p", placeholder="Semua")
        pol = f2.multiselect("Polaritas Sentimen", ["Positif", "Netral", "Negatif"], key="kx_l", placeholder="Semua")
        asp = f3.multiselect("Aspek terkait", A, key="kx_a3", placeholder="Semua")
        rows = []
        for k, p, lb in LX["sen"]:
            ai = sorted({i for _, _, idx in scan(TOK_RX.findall(k), LX["am"], LX["mx"]) for i in idx})
            rows.append((PNM[p], k, ", ".join(A[i] for i in ai), LN[LV[lb]], LV[lb] + 2))
        d = pd.DataFrame(rows, columns=["Kategori_Produk", "Kata_Kunci", "Aspek_Terkait", "Label", "Skor_Sentimen"])
        if prod:
            d = d[d.Kategori_Produk.isin(prod)]
        if pol:
            d = d[d.Label.isin(pol)]
        if asp:
            d = d[d.Aspek_Terkait.apply(lambda s: any(a in s.split(", ") for a in asp))]
        if q:
            d = d[d.Kata_Kunci.str.contains(q, regex=False)]
        show(d, "kamus_sentimen_bersih.csv", "dl3")


def show(d, fname, key):
    st.caption(f"{idn(len(d))} entri")
    html_table(d, 420)
    st.download_button("Unduh CSV (bersih)", d.to_csv(index=False).encode("utf-8-sig"), fname, "text/csv", key=key)


def view_simulator():
    """Tab 4 — Live Simulator 4 tahap."""
    with st.container(border=True):
        st.markdown("### Simulator Prediksi Ulasan — Pipeline 4 Tahap")
        pi = PNM.index(st.radio("Kategori Produk (leksikon sentimen)", PNM, horizontal=True, key="sim_prod"))
        presets = ["Ulasan Daya Tahan", "Ulasan Daya Tahan Negatif", "Ulasan Multi-Aspek"]
        for i, col in enumerate(st.columns(3)):
            col.button(presets[i], key=f"pre_{i}", on_click=set_preset, args=(i,))
        st.text_area("Teks ulasan", key="txt", height=140, label_visibility="collapsed",
                     placeholder="Ketik ulasan e-commerce berbahasa Indonesia...")
        if st.button("Prediksi Aspek & Sentimen", type="primary"):
            ss.out = predict4(ss.txt, pi, USE_SLANG, USE_RULE)
    with st.container(border=True):
        if ss.out is None:
            st.markdown('<span class="sub">Hasil 4 tahap akan muncul di sini.</span>', unsafe_allow_html=True)
        else:
            st.markdown(sim_html(ss.out), unsafe_allow_html=True)


# ==============================================================
# 05 · STATE, CALLBACK, SIDEBAR, TIGA MENU UTAMA, ROUTER
# (bagian ini sebelumnya HILANG sehingga halaman hanya berisi CSS = blank)
# ==============================================================
import inspect

st.markdown(EXTRA_CSS, unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("txt", PRE[0])
ss.setdefault("out", None)

USE_SLANG = True
USE_RULE = True
_PLOT_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def set_preset(i):
    ss.txt = PRE[i]


def pplot(fig, key=None):
    """st.plotly_chart yang kompatibel dengan versi Streamlit lama maupun baru."""
    if _PLOT_WIDTH:
        st.plotly_chart(fig, width="stretch", key=key, theme=None)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key, theme=None)


def page_head(title, sub):
    st.markdown(f"## {title}")
    st.markdown(f'<p class="sub">{sub}</p>', unsafe_allow_html=True)


def cname(cat):
    return "Semua Produk" if cat == "all" else CN[cat]


def get_data():
    """Prioritas: CSV unggahan -> dataset_absa_evaluasi.csv di folder kerja -> data simulasi (None)."""
    up = st.file_uploader("Unggah CSV evaluasi", type=["csv"], key="upl",
                          help="Kolom: Kategori Produk, Teks Ulasan Asli, Aspek Terprediksi, "
                               "Label_Aktual (+ Label_Prediksi untuk menu Evaluasi).")
    if up is not None:
        df, info = parse_csv(up.getvalue())
        if df is None:
            st.error(info["error"])
            return None, "sim"
        msg = f"{idn(info['n'])} ulasan dimuat"
        if info["bad"]:
            msg += f" ({idn(info['bad'])} baris dilewati)"
        note(msg, "ok")
        return df, "upload"
    if os.path.exists(DEFAULT_FILE_PATH):
        with open(DEFAULT_FILE_PATH, "rb") as f:
            df, info = parse_csv(f.read())
        if df is not None:
            note(f"Memakai {DEFAULT_FILE_PATH} ({idn(info['n'])} ulasan).")
            return df, "file"
    st.caption("Belum ada CSV: tampil data simulasi.")
    return None, "sim"


# ---------- MENU 1 · BERANDA & EKSPLORASI DATA ----------
def view_home(df, cat, d, src):
    st.markdown(
        '<div class="hero"><span class="badge">IndoBERT · Conv1D · BiLSTM</span>'
        "<h1>Analitik Sentimen Berbasis Aspek<br>Ulasan Produk Elektronik</h1>"
        "<p>Dasbor ini merangkum distribusi sentimen, kinerja model, prioritas kepuasan, "
        "dan simulator prediksi untuk ulasan Smartphone, TWS, dan Power Bank.</p></div>",
        unsafe_allow_html=True)
    if src == "sim":
        note("Menampilkan data simulasi. Unggah CSV di sidebar untuk memakai data Anda.")

    n = d["n"]
    k = st.columns(4)
    k[0].markdown(kpi("Total Ulasan", idn(n)), unsafe_allow_html=True)
    for col, nm, v, ac in zip(k[1:], CLN, d["s"], [COLOR["pos"], COLOR["orange"], COLOR["neg"]]):
        share = f" · {v / n * 100:.1f}%" if n else ""
        col.markdown(kpi(f"Sentimen {nm}", idn(v) + share, small=True, accent=ac), unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.4])
    with c1:
        with st.container(border=True):
            st.markdown(f"### Distribusi Sentimen · {cname(cat)}")
            fig = go.Figure(go.Pie(labels=CLN, values=d["s"], hole=.62, sort=False,
                                   marker=dict(colors=[COLOR["pos"], COLOR["neu"], COLOR["neg"]]),
                                   textinfo="percent"))
            pplot(style_fig(fig, 320), key="home_pie")
    with c2:
        with st.container(border=True):
            st.markdown("### Sentimen per Aspek (%)")
            fig = go.Figure()
            for nm, key, colr in [("Positif", "pos", COLOR["pos"]), ("Netral", "neu", COLOR["neu"]),
                                  ("Negatif", "neg", COLOR["neg"])]:
                fig.add_bar(y=A, x=d[key], name=nm, orientation="h", marker_color=colr)
            fig.update_layout(barmode="stack", legend=dict(orientation="h", y=1.12))
            fig.update_yaxes(autorange="reversed")
            pplot(style_fig(fig, 320), key="home_stack")

    with st.container(border=True):
        st.markdown("### Proporsi Pembahasan Aspek")
        fig = go.Figure(go.Bar(x=A, y=d["sh"], marker_color=ASPECT_COLORS,
                               text=[f"{v:.1f}%" for v in d["sh"]], textposition="outside"))
        fig.update_yaxes(title="% ulasan")
        pplot(style_fig(fig, 300), key="home_share")

    st.markdown("### Cuplikan Data")
    base = df if df is not None else DEFAULT_DF
    rs = filter_cat(base, cat)
    rs = rs.groupby("rid", sort=True, as_index=False).agg(
        {"kat": "first", "teks": "first", "aktual": "first", "prediksi": "first",
         "aspek": lambda x: " | ".join(x)}).head(100)
    show_df = pd.DataFrame({
        "Kategori": rs["kat"].map(CN).values,
        "Teks Ulasan": rs["teks"].values,
        "Aspek": rs["aspek"].values,
        "Aktual": [lab_str(v) for v in rs["aktual"]],
        "Prediksi": [lab_str(v) for v in rs["prediksi"]],
    })
    html_table(show_df, 360, ("Aktual", "Prediksi"))
    st.caption("Maksimum 100 baris ditampilkan.")


# ---------- MENU 2 · EVALUASI KINERJA MODEL ----------
def view_eval(df, cat):
    page_head("Evaluasi Kinerja Model ABSA",
              "Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix 3 kelas sentimen.")
    m = cmet(filter_cat(df, cat)) if df is not None else None

    if m is None or m["n"] == 0:
        note("Kolom Label_Prediksi tidak ditemukan pada CSV (atau CSV belum diunggah). "
             "Menampilkan nilai referensi hasil pelatihan model.")
        k = st.columns(4)
        for col, (nm, v) in zip(k, MET):
            col.markdown(kpi(nm, f"{v:.2f}%", small=True), unsafe_allow_html=True)
        cr = pd.DataFrame(CR, columns=["Aspek", "Precision", "Recall", "F1-Score"])
        with st.container(border=True):
            st.markdown("### Kinerja per Aspek")
            fig = go.Figure()
            for nm, colr in [("Precision", COLOR["ac"]), ("Recall", COLOR["sky"]), ("F1-Score", COLOR["orange"])]:
                fig.add_bar(x=cr["Aspek"], y=cr[nm], name=nm, marker_color=colr)
            fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12))
            fig.update_yaxes(range=[80, 100], title="%")
            pplot(style_fig(fig, 340), key="eval_ref")
        html_table(cr, 300)
        return

    k = st.columns(4)
    for col, (nm, v) in zip(k, [("Accuracy", m["acc"]), ("Precision (Weighted)", m["p"]),
                                ("Recall (Weighted)", m["r"]), ("F1-Score (Weighted)", m["f"])]):
        col.markdown(kpi(nm, pc(v), small=True), unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.2])
    with c1:
        with st.container(border=True):
            st.markdown(f"### Confusion Matrix · {cname(cat)}")
            pplot(cm_fig(m["cm"]), key="eval_cm")
    with c2:
        with st.container(border=True):
            st.markdown("### Metrik per Kelas")
            tbl = pd.DataFrame([{
                "Kelas": CLN[i], "Precision": pc(x["p"]), "Recall": pc(x["r"]), "F1-Score": pc(x["f"]),
                "Support": idn(x["sup"]), "TP": idn(x["tp"]), "FP": idn(x["fp"]), "FN": idn(x["fn"]),
            } for i, x in enumerate(m["per"])])
            html_table(tbl, 300)
            st.caption(f"Macro: P {pc(m['mp'])} · R {pc(m['mr'])} · F1 {pc(m['mf'])} · n = {idn(m['n'])}")

    rs = filter_cat(df, cat)
    rs = rs[rs["prediksi"].notna()]
    acc_a = [float((g["aktual"] == g["prediksi"]).mean() * 100) if len(g) else 0.0
             for g in (rs[rs["aspek_idx"] == i] for i in range(6))]
    with st.container(border=True):
        st.markdown("### Akurasi per Aspek")
        fig = go.Figure(go.Bar(x=A, y=acc_a, marker_color=ASPECT_COLORS,
                               text=[f"{v:.1f}%" for v in acc_a], textposition="outside"))
        fig.update_yaxes(range=[0, 105], title="%")
        pplot(style_fig(fig, 300), key="eval_acc")



# ==============================================================
# 06 · SIDEBAR + ROUTER (4 MENU)
# ==============================================================
with st.sidebar:
    st.markdown('<span class="bt">✦ ABSA Dashboard</span>'
                '<span class="sub">IndoBERT + Conv1D + BiLSTM</span>', unsafe_allow_html=True)
    nav = st.radio("Navigasi", NAV, key="nav")
    st.markdown('<div class="lbl">Kategori Produk</div>', unsafe_allow_html=True)
    cat_label = st.selectbox("Kategori Produk", list(CAT_OPTIONS), key="cat", label_visibility="collapsed")
    st.markdown('<div class="lbl">Data</div>', unsafe_allow_html=True)
    df_active, data_src = get_data()
    with st.expander("Opsi Simulator"):
        USE_SLANG = st.toggle("Normalisasi slang", value=True, key="opt_slang")
        USE_RULE = st.toggle("Hybrid Rule sentimen", value=True, key="opt_rule")

cat_key = CAT_OPTIONS[cat_label]
data_now = active_data(df_active, cat_key)

if nav == NAV[0]:
    view_home(df_active, cat_key, data_now, data_src)
elif nav == NAV[1]:
    view_eval(df_active, cat_key)
elif nav == NAV[2]:
    page_head("Uji Prediksi Teks Mandiri", "Ketik ulasan lalu lihat hasil pipeline 4 tahap secara langsung.")
    view_simulator()
else:
    page_head("Direktori & Penjelajah Leksikon", "Telusuri kamus slang, aspek, dan sentimen yang dipakai engine.")
    view_lexicon()

st.markdown('<div class="foot">ABSA Analytics Dashboard · IndoBERT + Conv1D + BiLSTM</div>', unsafe_allow_html=True)
