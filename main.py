import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import font as tkfont
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.ticker import FuncFormatter

from xu_ly_anh import (
    THAM_SO_MAC_DINH,
    DANH_SACH_PHUONG_PHAP_BIEN,
    doc_anh,
    thu_nho,
    xu_ly_toan_bo,
    tinh_histogram,
    tinh_histogram_mau,
    phat_hien_bien,
    tinh_thong_tin,
    luu_anh,
    xoay_lat,
    chuan_hoa_kich_thuoc,
    tinh_chi_so_anh,
    tinh_do_tuong_dong,
    so_sanh_histogram,
    tao_anh_hieu_khac,
    tao_anh_chong_lop,
    tao_anh_chia_doi,
    tao_anh_song_song,
    chay_thuat_toan_bien,
    danh_gia_chinh_sua,
    ghep_anh_truoc_sau,
    do_trung_bien,
    ghep_anh_thuat_toan,
)


# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==========================================

THU_MUC_GOC = os.path.dirname(os.path.abspath(__file__))

THU_MUC_DAU_VAO = os.path.join(THU_MUC_GOC, "anh_dau_vao")
THU_MUC_KET_QUA = os.path.join(THU_MUC_GOC, "anh_ket_qua")

os.makedirs(THU_MUC_DAU_VAO, exist_ok=True)
os.makedirs(THU_MUC_KET_QUA, exist_ok=True)


# ==========================================
# BẢNG MÀU (GIAO DIỆN TỐI KIỂU STUDIO)
# ==========================================

BG = "#080d18"
PANEL = "#0d1424"
CARD = "#121b30"
CARD2 = "#1a2640"
CARD3 = "#243358"
BORDER = "#1f2c47"
BORDER2 = "#2e3f63"
VIEWER = "#0a101d"

ACCENT = "#38bdf8"
ACCENT_DAM = "#0ea5e9"
ACCENT2 = "#818cf8"
CHON = "#0c3b5c"          # nền mục đang chọn
CHON_HOVER = "#0f4a74"

TEXT = "#e8eef9"
MUTED = "#8294b3"
DIM = "#4a5a7a"
OK = "#34d399"
WARN = "#fbbf24"
ERR = "#f87171"

GRAD1 = "#0c2347"
GRAD2 = "#1c1a4a"

FONT = "Segoe UI"
KICH_THUOC_XEM_TRUOC = 1200   # ảnh xem trước thu nhỏ để kéo thanh trượt mượt hơn

PRESET = {
    "Mặc định": {},
    "Sáng & rõ nét": {"do_sang": 15, "do_tuong_phan": 115, "lam_net": 30, "bao_hoa": 115},
    "Tương phản cao": {"do_tuong_phan": 150, "gamma": 0.9, "bao_hoa": 120},
    "Cân bằng sáng tối": {"can_bang": True, "lam_net": 15},
    "Đen trắng": {"xam": True, "do_tuong_phan": 120},
    "Âm bản": {"am_ban": True},
    "Làm mịn": {"khu_nhieu": 5, "lam_net": 10, "do_sang": 5},
}

BIEU_TUONG_PRESET = {
    "Mặc định": "↺",
    "Sáng & rõ nét": "☀",
    "Tương phản cao": "◐",
    "Cân bằng sáng tối": "⚖",
    "Đen trắng": "◑",
    "Âm bản": "◩",
    "Làm mịn": "✦",
}

CAC_CHI_SO = (
    ("tb", "Trung bình"),
    ("tv", "Trung vị"),
    ("toi", "Vùng tối (<64)"),
    ("sang", "Vùng sáng (≥192)"),
    ("cat", "Cắt xén 0 / 255"),
)

CAC_DANG_ANH = [
    ("Tất cả ảnh", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
    ("JPEG", "*.jpg *.jpeg"),
    ("PNG", "*.png"),
    ("Bitmap", "*.bmp"),
    ("TIFF", "*.tif *.tiff"),
    ("WebP", "*.webp"),
]

# Các dòng của bảng "Chỉ số ảnh" và "Độ giống nhau" trong tab So sánh: (khóa, tên, định dạng)
CAC_CHI_SO_ANH = (
    ("do_sang", "Độ sáng TB", "{:.1f}"),
    ("do_tuong_phan", "Tương phản", "{:.1f}"),
    ("do_lech_chuan", "Độ lệch chuẩn", "{:.1f}"),
    ("bao_hoa", "Độ bão hòa", "{:.1f}"),
    ("do_net", "Độ nét", "{:,.0f}"),
    ("entropy", "Entropy (bit)", "{:.2f}"),
)

CAC_SO_DO_GIONG = (
    ("giong", "Độ giống nhau", "{:.1f}%"),
    ("ssim", "SSIM", "{:.3f}"),
    ("psnr", "PSNR", "{:.1f} dB"),
    ("mae", "MAE", "{:.2f}"),
    ("rmse", "RMSE", "{:.2f}"),
    ("khac", "Điểm ảnh khác nhau", "{:.2f}%"),
)

CAO_THANH_SS = 48                # chiều cao hàng chọn cách xem (chứa thanh trượt) của tab So sánh
MAU_SS_A = "#818cf8"             # màu đại diện ảnh trước chỉnh (biểu đồ, tiêu đề cột)
MAU_SS_B = "#fbbf24"             # màu đại diện ảnh sau chỉnh

# Tab đánh giá & so sánh thuật toán phát hiện biên
CAO_THANH_TT = 48                # chiều cao hàng chọn ngưỡng (chứa thanh trượt)
# (bảng số liệu tự cao theo nội dung — không dùng chiều cao cố định nữa)
# 12 tham số hiển thị đầy đủ trong thẻ "Thông số đang dùng", mỗi hàng hai cặp (khóa, tên)
CAC_THAM_SO_HANG_TS = (
    ("do_sang", "Độ sáng", "tuong_phan", "Tương phản"),
    ("gamma", "Gamma", "bao_hoa", "Bão hòa"),
    ("lam_net", "Làm nét", "lam_mo", "Làm mờ"),
    ("khu_nhieu", "Khử nhiễu", "clahe", "CLAHE"),
    ("xam", "Xám", "am_ban", "Âm bản"),
    ("xoay", "Xoay", "lat", "Lật"),
)


# ==========================================
# TIỆN ÍCH
# ==========================================

def hex_rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def tron_mau(c1, c2, t):
    """Pha trộn hai màu hex, t = 0 → c1, t = 1 → c2."""
    a, b = hex_rgb(c1), hex_rgb(c2)
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def chon_font(root):
    global FONT
    co = set(tkfont.families(root))
    for ten in ("Segoe UI Variable Text", "Segoe UI", "SF Pro Text", "Helvetica Neue",
                "Inter", "Ubuntu", "Noto Sans", "DejaVu Sans"):
        if ten in co:
            FONT = ten
            return


def hinh_bo(cv, x1, y1, x2, y2, r, **kw):
    """Vẽ hình chữ nhật bo góc trên Canvas."""
    r = max(0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
    pts = [x1 + r, y1, x1 + r, y1, x2 - r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
           x2, y1 + r, x2, y2 - r, x2, y2 - r, x2, y2, x2 - r, y2, x2 - r, y2,
           x1 + r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y2 - r, x1, y1 + r,
           x1, y1 + r, x1, y1]
    return cv.create_polygon(pts, smooth=True, **kw)


# ==========================================
# WIDGET: NÚT BO TRÒN CÓ HIỆU ỨNG HOVER
# ==========================================

class NutBo(tk.Canvas):
    KIEU = {
        "chinh": {"nen": ACCENT_DAM, "hover": ACCENT, "chu": "#04121f"},
        "phu": {"nen": CARD2, "hover": CARD3, "chu": TEXT},
        "ghost": {"nen": None, "hover": CARD2, "chu": MUTED},
        "chip": {"nen": CARD2, "hover": CARD3, "chu": TEXT},
        "chip_chon": {"nen": CHON, "hover": CHON_HOVER, "chu": ACCENT},
    }

    def __init__(self, master, text, command=None, kieu="phu", bg=BG, cao=34,
                 rong=None, co_chu=10, dam=True, padx=16):
        self.font = tkfont.Font(family=FONT, size=co_chu, weight="bold" if dam else "normal")
        w = rong or (self.font.measure(text) + 2 * padx)
        super().__init__(master, width=w, height=cao, bg=bg,
                         highlightthickness=0, bd=0, cursor="hand2")
        self.text = text
        self.kieu = kieu
        self.command = command
        self.bat = True
        self._hover = False
        self._nhan = False

        self.bind("<Configure>", lambda e: self._ve(e.width, e.height))
        self.bind("<Enter>", self._vao)
        self.bind("<Leave>", self._ra)
        self.bind("<ButtonPress-1>", self._bam)
        self.bind("<ButtonRelease-1>", self._nha)
        self._lam_moi()

    def _lam_moi(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w <= 1:
            w, h = int(self.cget("width")), int(self.cget("height"))
        self._ve(w, h)

    def _ve(self, w, h):
        self.delete("all")
        k = self.KIEU[self.kieu]
        goc = self.cget("bg")
        nen = k["nen"] or goc
        chu = k["chu"]
        if not self.bat:
            nen = CARD if k["nen"] else goc
            chu = DIM
        elif self._nhan:
            nen = tron_mau(nen, "#000000", 0.25)
        elif self._hover:
            nen = k["hover"]
        hinh_bo(self, 1, 1, w - 1, h - 1, min(10, h // 2), fill=nen, outline="")
        self.create_text(w / 2, h / 2, text=self.text, fill=chu, font=self.font)

    def _vao(self, _e):
        self._hover = True
        self._lam_moi()

    def _ra(self, _e):
        self._hover = False
        self._nhan = False
        self._lam_moi()

    def _bam(self, _e):
        self._nhan = True
        self._lam_moi()

    def _nha(self, e):
        self._nhan = False
        self._lam_moi()
        trong = 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height()
        if self.bat and self.command and trong:
            self.command()

    def dat_kieu(self, kieu):
        if kieu != self.kieu:
            self.kieu = kieu
            self._lam_moi()

    def dat_bat(self, bat):
        self.bat = bool(bat)
        self.config(cursor="hand2" if self.bat else "")
        self._lam_moi()

    def dat_chu(self, text):
        self.text = text
        self._lam_moi()


# ==========================================
# WIDGET: THANH TRƯỢT TÙY BIẾN (VẼ BẰNG CANVAS)
# ==========================================

class ThanhTruot(tk.Frame):
    def __init__(self, master, nhan, tu, den, mac_dinh, buoc=1,
                 dinh_dang="{:.0f}", khi_doi=None, khi_tha=None, bg=CARD):
        super().__init__(master, bg=bg)
        self.tu, self.den, self.mac_dinh, self.buoc = tu, den, mac_dinh, buoc
        self.dinh_dang = dinh_dang
        self.khi_doi, self.khi_tha = khi_doi, khi_tha
        self.bg = bg
        self.gia_tri = mac_dinh
        self.hieu_luc = True
        self._hover = False
        self._keo = False

        dong = tk.Frame(self, bg=bg)
        dong.pack(fill="x")
        self.lbl = tk.Label(dong, text=nhan, bg=bg, fg=TEXT, font=(FONT, 10))
        self.lbl.pack(side="left")
        self.lbl_gt = tk.Label(dong, text=dinh_dang.format(mac_dinh), bg=bg,
                               fg=ACCENT, font=(FONT, 10, "bold"))
        self.lbl_gt.pack(side="right")

        # kích thước ngầm định nhỏ: thanh luôn giãn theo chỗ phân phối, không đòi hỏi chỗ quá cần
        self.cv = tk.Canvas(self, width=180, height=26, bg=bg, highlightthickness=0, cursor="hand2")
        self.cv.pack(fill="x")

        self.cv.bind("<Configure>", lambda e: self._ve())
        self.cv.bind("<ButtonPress-1>", self._bam)
        self.cv.bind("<B1-Motion>", self._keo_chuot)
        self.cv.bind("<ButtonRelease-1>", self._nha)
        self.cv.bind("<Enter>", lambda e: self._dat_hover(True))
        self.cv.bind("<Leave>", lambda e: self._dat_hover(False))
        self.cv.bind("<Double-Button-1>", lambda e: self.dat_lai())
        for w in (self.lbl, self.lbl_gt):
            w.bind("<Double-Button-1>", lambda e: self.dat_lai())

    # ---- vẽ
    def _toa_do(self):
        w = self.cv.winfo_width()
        return 10, max(11, w - 10)

    def _x_cua(self, v):
        x0, x1 = self._toa_do()
        return x0 + (v - self.tu) / (self.den - self.tu) * (x1 - x0)

    def _ve(self):
        c = self.cv
        c.delete("all")
        if c.winfo_width() < 24:
            return
        x0, x1 = self._toa_do()
        y = 13
        mau = ACCENT if self.hieu_luc else DIM
        c.create_line(x0, y, x1, y, width=4, fill=BORDER2, capstyle="round")

        xo = self._x_cua(self.mac_dinh)
        xk = self._x_cua(self.gia_tri)
        if abs(xk - xo) > 0.5:
            c.create_line(xo, y, xk, y, width=4, fill=mau, capstyle="round")
        if self.mac_dinh > self.tu:
            c.create_line(xo, y - 6, xo, y + 6, width=1, fill=DIM)

        if (self._hover or self._keo) and self.hieu_luc:
            c.create_oval(xk - 12, y - 12, xk + 12, y + 12, fill=tron_mau(self.bg, ACCENT, 0.22),
                          outline="")
        c.create_oval(xk - 7, y - 7, xk + 7, y + 7, fill="#ffffff", outline=mau, width=2)

    def _dat_hover(self, v):
        self._hover = v
        self._ve()

    # ---- sự kiện
    def _dat_tu_x(self, x):
        if not self.hieu_luc:
            return
        x0, x1 = self._toa_do()
        t = min(1.0, max(0.0, (x - x0) / (x1 - x0)))
        v = self.tu + t * (self.den - self.tu)
        v = round(v / self.buoc) * self.buoc
        v = round(min(self.den, max(self.tu, v)), 4)
        if v == self.gia_tri:
            return
        self.gia_tri = v
        self.lbl_gt.config(text=self.dinh_dang.format(v))
        self._ve()
        if self.khi_doi:
            self.khi_doi()

    def _bam(self, e):
        if not self.hieu_luc:
            return
        self._keo = True
        self._dat_tu_x(e.x)
        self._ve()

    def _keo_chuot(self, e):
        self._dat_tu_x(e.x)

    def _nha(self, _e):
        self._keo = False
        self._ve()
        if self.hieu_luc and self.khi_tha:
            self.khi_tha()

    # ---- API
    def lay(self):
        return self.gia_tri

    def dat(self, gia_tri):
        self.gia_tri = min(self.den, max(self.tu, gia_tri))
        self.lbl_gt.config(text=self.dinh_dang.format(self.gia_tri))
        self._ve()

    def dat_lai(self):
        if not self.hieu_luc:
            return
        self.dat(self.mac_dinh)
        if self.khi_doi:
            self.khi_doi()
        if self.khi_tha:
            self.khi_tha()

    def dat_nhan(self, text):
        self.lbl.config(text=text)

    def dat_hieu_luc(self, bat):
        self.hieu_luc = bool(bat)
        self.lbl.config(fg=TEXT if bat else DIM)
        self.lbl_gt.config(fg=ACCENT if bat else DIM)
        self.cv.config(cursor="hand2" if bat else "")
        self._ve()


# ==========================================
# WIDGET: CÔNG TẮC (TOGGLE SWITCH)
# ==========================================

class CongTac(tk.Frame):
    def __init__(self, master, nhan, bien, command=None, bg=CARD, co_chu=10):
        super().__init__(master, bg=bg, cursor="hand2")
        self.bien = bien
        self.command = command
        self.bg = bg
        self._x = 31.0 if bien.get() else 11.0

        self.lbl = tk.Label(self, text=nhan, bg=bg, fg=TEXT, font=(FONT, co_chu),
                            anchor="w", cursor="hand2")
        self.lbl.pack(side="left", fill="x", expand=True)
        self.cv = tk.Canvas(self, width=44, height=24, bg=bg, highlightthickness=0,
                            cursor="hand2")
        self.cv.pack(side="right")

        for w in (self, self.lbl, self.cv):
            w.bind("<Button-1>", self._bam)
        bien.trace_add("write", lambda *a: self._chay())
        self._ve()

    def _ve(self):
        c = self.cv
        c.delete("all")
        t = (self._x - 11) / 20.0
        mau = tron_mau(BORDER2, ACCENT_DAM, max(0.0, min(1.0, t)))
        c.create_line(12, 12, 32, 12, width=20, fill=mau, capstyle="round")
        c.create_oval(self._x - 8, 4, self._x + 8, 20, fill="#ffffff", outline="")

    def _chay(self):
        dich = 31.0 if self.bien.get() else 11.0
        self._x += (dich - self._x) * 0.5
        if abs(dich - self._x) < 0.6:
            self._x = dich
            self._ve()
            return
        self._ve()
        self.after(16, self._chay)

    def _bam(self, _e):
        self.bien.set(not self.bien.get())
        if self.command:
            self.command()


# ==========================================
# WIDGET: THẺ CÓ THỂ THU GỌN
# ==========================================

class TheGap(tk.Frame):
    def __init__(self, master, tieu_de, bieu_tuong="", mo=True):
        super().__init__(master, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        self.mo = mo

        self.dau = tk.Frame(self, bg=CARD, cursor="hand2")
        self.dau.pack(fill="x", padx=14, pady=(10, 6))
        l1 = tk.Label(self.dau, text=bieu_tuong, bg=CARD, fg=ACCENT, font=(FONT, 11), cursor="hand2")
        l1.pack(side="left", padx=(0, 8))
        l2 = tk.Label(self.dau, text=tieu_de, bg=CARD, fg=TEXT,
                      font=(FONT, 10, "bold"), cursor="hand2")
        l2.pack(side="left")
        self.mui_ten = tk.Label(self.dau, text="▾" if mo else "▸", bg=CARD, fg=MUTED,
                                font=(FONT, 10), cursor="hand2")
        self.mui_ten.pack(side="right")

        self.than = tk.Frame(self, bg=CARD)
        if mo:
            self.than.pack(fill="x", padx=14, pady=(0, 12))

        for w in (self.dau, l1, l2, self.mui_ten):
            w.bind("<Button-1>", lambda e: self.chuyen())

    def chuyen(self):
        self.mo = not self.mo
        if self.mo:
            self.than.pack(fill="x", padx=14, pady=(0, 12))
        else:
            self.than.pack_forget()
        self.mui_ten.config(text="▾" if self.mo else "▸")


# ==========================================
# WIDGET: THANH CHỌN PHÂN ĐOẠN (SEGMENTED)
# ==========================================

class PhanDoan(tk.Frame):
    def __init__(self, master, muc, bien, command=None, co_chu=10, padx=14):
        super().__init__(master, bg=CARD2, highlightthickness=1, highlightbackground=BORDER)
        self.bien = bien
        self.command = command
        self.nut = {}
        for gia_tri, nhan in muc:
            lb = tk.Label(self, text=nhan, font=(FONT, co_chu, "bold"),
                          padx=padx, pady=6, cursor="hand2")
            lb.pack(side="left", padx=2, pady=2)
            lb.bind("<Button-1>", lambda e, g=gia_tri: self._chon(g))
            lb.bind("<Enter>", lambda e, g=gia_tri: self._vao(g))
            lb.bind("<Leave>", lambda e: self._lam_moi())
            self.nut[gia_tri] = lb
        bien.trace_add("write", lambda *a: self._lam_moi())
        self._lam_moi()

    def _lam_moi(self):
        hien = self.bien.get()
        for g, lb in self.nut.items():
            if g == hien:
                lb.config(bg=CHON, fg=ACCENT)
            else:
                lb.config(bg=CARD2, fg=MUTED)

    def _vao(self, g):
        if g != self.bien.get():
            self.nut[g].config(bg=CARD3, fg=TEXT)

    def _chon(self, g):
        if g == self.bien.get():
            return
        self.bien.set(g)
        if self.command:
            self.command()


# ==========================================
# WIDGET: THÔNG BÁO NỔI (TOAST)
# ==========================================

class Toast:
    MAU = {"ok": OK, "warn": WARN, "loi": ERR, "info": ACCENT}
    ICON = {"ok": "✓", "warn": "!", "loi": "✕", "info": "i"}

    def __init__(self, root):
        self.root = root
        self.job = None
        self.khung = tk.Frame(root, bg=CARD2, highlightthickness=1, highlightbackground=BORDER2)
        self.bar = tk.Frame(self.khung, width=4, bg=OK)
        self.bar.pack(side="left", fill="y")
        self.icon = tk.Label(self.khung, bg=CARD2, font=(FONT, 12, "bold"))
        self.icon.pack(side="left", padx=(12, 6))
        self.lbl = tk.Label(self.khung, bg=CARD2, fg=TEXT, font=(FONT, 10), justify="left")
        self.lbl.pack(side="left", padx=(0, 16), pady=11)

    def hien(self, text, loai="ok", ms=2800):
        mau = self.MAU.get(loai, ACCENT)
        self.bar.config(bg=mau)
        self.icon.config(text=self.ICON.get(loai, "i"), fg=mau)
        self.lbl.config(text=text)
        self.khung.place(relx=0.5, rely=1.0, y=-48, anchor="s")
        self.khung.lift()
        if self.job:
            self.root.after_cancel(self.job)
        self.job = self.root.after(ms, self.an)

    def an(self):
        self.khung.place_forget()
        self.job = None


# ==========================================
# WIDGET: HEADER GRADIENT
# ==========================================

class TieuDe(tk.Canvas):
    CAO = 66

    def __init__(self, master):
        super().__init__(master, height=self.CAO, bg=GRAD1, highlightthickness=0)
        self.bind("<Configure>", lambda e: self.ve())

    def ve(self):
        self.delete("all")
        w, h = self.winfo_width(), self.CAO
        if w < 50:
            return

        buoc = 6
        for x in range(0, w, buoc):
            self.create_rectangle(x, 0, x + buoc, h - 2, fill=tron_mau(GRAD1, GRAD2, x / w), outline="")
            self.create_rectangle(x, h - 2, x + buoc, h, fill=tron_mau(ACCENT_DAM, ACCENT2, x / w), outline="")

        hinh_bo(self, 20, 14, 58, 52, 11, fill=ACCENT, outline="")
        self.create_text(39, 33, text="◩", fill="#04121f", font=(FONT, 17, "bold"))

        t = self.create_text(72, 28, anchor="w", text="XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH", fill=TEXT, font=(FONT, 17, "bold"))
        x1, y1, x2, y2 = self.bbox(t)
        hinh_bo(self, x2 + 10, 20, x2 + 46, 38, 8, fill=ACCENT2, outline="")
        self.create_text(x2 + 28, 29, text="^_^", fill="white", font=(FONT, 8, "bold"))

        self.create_text(72, 49, anchor="w",
                         text="Độ sáng · Tương phản · Gamma · Histogram · Phát hiện biên · So sánh ảnh",
                         fill=tron_mau(MUTED, "#ffffff", 0.25), font=(FONT, 9))


# ==========================================
# WIDGET: TRÌNH XEM ẢNH (ZOOM · KÉO · CHIA ĐÔI)
# ==========================================

class TrinhXem(tk.Canvas):
    """
    che_do:
      "a"    - chỉ hiện ảnh a
      "b"    - chỉ hiện ảnh b
      "chia" - a bên trái, b bên phải, có thanh chia kéo được
    """

    def __init__(self, master, nhan_a="ẢNH GỐC", nhan_b="SAU CHỈNH",
                 goi_y="Chưa có ảnh", khi_nhap_trong=None, **kw):
        super().__init__(master, bg=VIEWER, highlightthickness=1,
                         highlightbackground=BORDER, **kw)
        self.nhan_a, self.nhan_b, self.goi_y = nhan_a, nhan_b, goi_y
        self.khi_nhap_trong = khi_nhap_trong
        self.khi_doi_view = None
        self.a = None
        self.b = None
        self.che_do = "b"
        self.zoom = 1.0
        self.px = 0.0
        self.py = 0.0
        self.chia = 0.5
        self.lien_ket = []
        self.photo = None
        self._keo = None
        self._goc = None
        self._con = ""

        self.bind("<Configure>", lambda e: self.ve())
        self.bind("<Map>", lambda e: self.ve())
        self.bind("<MouseWheel>", self._cuon)
        self.bind("<Button-4>", self._cuon)
        self.bind("<Button-5>", self._cuon)
        self.bind("<ButtonPress-1>", self._nhan)
        self.bind("<B1-Motion>", self._di)
        self.bind("<ButtonRelease-1>", self._tha)
        for n in (2, 3):
            self.bind(f"<ButtonPress-{n}>", self._nhan_pan)
            self.bind(f"<B{n}-Motion>", self._di)
            self.bind(f"<ButtonRelease-{n}>", self._tha)
        self.bind("<Motion>", self._ro)
        self.bind("<Double-Button-1>", lambda e: self.dat_lai_view())

    # ---------- API
    def dat_anh(self, a=None, b=None):
        self.a, self.b = a, b
        self.ve()

    def dat_view(self, zoom, px, py):
        self.zoom, self.px, self.py = zoom, px, py
        self.ve()

    def dat_lai_view(self):
        self.dat_view(1.0, 0.0, 0.0)
        self._phat_tan()

    def phong(self, he_so, ex=None, ey=None):
        hh = self._hinh_hoc()
        if hh is None:
            return
        w, h, aw, ah, fit = hh
        s = fit * self.zoom
        zn = max(0.5, min(24.0, self.zoom * he_so))
        f = zn / self.zoom
        if ex is None:
            ex, ey = w / 2, h / 2
        x0 = (w - aw * s) / 2 + self.px
        y0 = (h - ah * s) / 2 + self.py
        x0n = ex - (ex - x0) * f
        y0n = ey - (ey - y0) * f
        sn = fit * zn
        self.px = x0n - (w - aw * sn) / 2
        self.py = y0n - (h - ah * sn) / 2
        self.zoom = zn
        self._kep()
        self._phat_tan()

    # ---------- hình học
    def _tham_chieu(self):
        return self.b if self.b is not None else self.a

    def _hinh_hoc(self):
        ref = self._tham_chieu()
        w, h = self.winfo_width(), self.winfo_height()
        if ref is None or w < 30 or h < 30:
            return None
        ah, aw = ref.shape[:2]
        fit = min((w - 28) / aw, (h - 28) / ah)
        return w, h, aw, ah, max(fit, 1e-6)

    def _kep(self):
        hh = self._hinh_hoc()
        if hh is None:
            return
        w, h, aw, ah, fit = hh
        s = fit * self.zoom
        gx = max(10, (aw * s + w) / 2 - 40)
        gy = max(10, (ah * s + h) / 2 - 40)
        self.px = max(-gx, min(gx, self.px))
        self.py = max(-gy, min(gy, self.py))

    def _phat_tan(self):
        self.ve()
        for v in self.lien_ket:
            v.dat_view(self.zoom, self.px, self.py)
        if self.khi_doi_view:
            self.khi_doi_view(self.zoom)

    # ---------- vẽ
    def _cat(self, img, ix1, ix2, iy1, iy2, dw, dh, s):
        crop = img[iy1:iy2, ix1:ix2]
        if s < 1:
            kieu = cv2.INTER_AREA
        elif s >= 4:
            kieu = cv2.INTER_NEAREST
        else:
            kieu = cv2.INTER_LINEAR
        nho = cv2.resize(crop, (dw, dh), interpolation=kieu)
        if nho.ndim == 2:
            return cv2.cvtColor(nho, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(nho, cv2.COLOR_BGR2RGB)

    def _chip(self, x, y, text, anchor="w", fg=ACCENT):
        t = self.create_text(x, y, anchor=anchor, text=text, fill=fg, font=(FONT, 9, "bold"))
        x1, y1, x2, y2 = self.bbox(t)
        r = hinh_bo(self, x1 - 9, y1 - 5, x2 + 9, y2 + 5, 9, fill=BG, outline=BORDER2)
        self.tag_lower(r, t)

    def _ve_trong(self, w, h):
        hinh_bo(self, 14, 14, w - 14, h - 14, 16, fill="", outline=BORDER2, dash=(5, 4))
        self.create_text(w // 2, h // 2 - 26, text="🖼", fill=DIM, font=(FONT, 34))
        self.create_text(w // 2, h // 2 + 22, text=self.goi_y, fill=MUTED,
                         font=(FONT, 11), justify="center")

    def ve(self):
        self.delete("all")
        if not self.winfo_ismapped():
            return
        w, h = self.winfo_width(), self.winfo_height()
        if w < 30 or h < 30:
            return

        hh = self._hinh_hoc()
        if hh is None:
            self._ve_trong(w, h)
            return

        _, _, aw, ah, fit = hh
        s = fit * self.zoom
        x0 = (w - aw * s) / 2 + self.px
        y0 = (h - ah * s) / 2 + self.py

        ix1 = max(0, int(math.floor(-x0 / s)))
        ix2 = min(aw, int(math.ceil((w - x0) / s)))
        iy1 = max(0, int(math.floor(-y0 / s)))
        iy2 = min(ah, int(math.ceil((h - y0) / s)))

        if ix2 > ix1 and iy2 > iy1:
            dx1 = int(round(x0 + ix1 * s))
            dx2 = int(round(x0 + ix2 * s))
            dy1 = int(round(y0 + iy1 * s))
            dy2 = int(round(y0 + iy2 * s))
            dw, dh = max(1, dx2 - dx1), max(1, dy2 - dy1)

            a, b = self.a, self.b
            if self.che_do == "chia" and a is not None and b is not None:
                if a.shape[:2] != b.shape[:2]:
                    a = cv2.resize(a, (b.shape[1], b.shape[0]))
                ra = self._cat(a, ix1, ix2, iy1, iy2, dw, dh, s)
                rb = self._cat(b, ix1, ix2, iy1, iy2, dw, dh, s)
                k = max(0, min(dw, int(self.chia * w) - dx1))
                out = rb.copy()
                out[:, :k] = ra[:, :k]
            else:
                if self.che_do == "a":
                    img = a if a is not None else b
                else:
                    img = b if b is not None else a
                out = self._cat(img, ix1, ix2, iy1, iy2, dw, dh, s)

            self.photo = ImageTk.PhotoImage(Image.fromarray(out))
            self.create_image(dx1, dy1, image=self.photo, anchor="nw")

        # viền mảnh quanh ảnh
        self.create_rectangle(x0, y0, x0 + aw * s, y0 + ah * s, outline=BORDER2)

        # nhãn
        if self.che_do == "chia" and self.a is not None and self.b is not None:
            self._chip(18, 22, self.nhan_a, "w", MUTED)
            self._chip(w - 18, 22, self.nhan_b, "e", ACCENT)
            xd = int(self.chia * w)
            self.create_line(xd, 0, xd, h, fill="#ffffff", width=2)
            self.create_oval(xd - 16, h / 2 - 16, xd + 16, h / 2 + 16,
                             fill=BG, outline=ACCENT, width=2)
            self.create_text(xd, h / 2, text="◂▸", fill=ACCENT, font=(FONT, 10, "bold"))
        else:
            nhan = self.nhan_a if self.che_do == "a" else self.nhan_b
            self._chip(18, 22, nhan, "w", ACCENT)

        if abs(self.zoom - 1.0) > 0.01:
            self._chip(w - 18, h - 22, f"×{self.zoom:.2f}", "e", TEXT)

    # ---------- sự kiện
    def _cuon(self, e):
        n = getattr(e, "num", 0)
        if n == 4:
            f = 1.15
        elif n == 5:
            f = 1 / 1.15
        else:
            f = 1.15 if e.delta > 0 else 1 / 1.15
        self.phong(f, e.x, e.y)

    def _gan_con_tro(self, ten):
        if ten != self._con:
            self._con = ten
            self.config(cursor=ten)

    def _nhan(self, e):
        self._keo = None
        hh = self._hinh_hoc()
        if hh is None:
            if self._tham_chieu() is None and self.khi_nhap_trong:
                self.khi_nhap_trong()
            return
        if self.che_do == "chia" and abs(e.x - self.chia * hh[0]) < 20:
            self._keo = "chia"
        else:
            self._keo = "pan"
            self._goc = (e.x, e.y, self.px, self.py)
            self._gan_con_tro("fleur")

    def _nhan_pan(self, e):
        self._keo = "pan"
        self._goc = (e.x, e.y, self.px, self.py)
        self._gan_con_tro("fleur")

    def _di(self, e):
        if self._keo == "chia":
            w = max(1, self.winfo_width())
            self.chia = max(0.02, min(0.98, e.x / w))
            self.ve()
        elif self._keo == "pan" and self._goc:
            x, y, px, py = self._goc
            self.px = px + (e.x - x)
            self.py = py + (e.y - y)
            self._kep()
            self._phat_tan()

    def _tha(self, e):
        self._keo = None
        self._ro(e)

    def _ro(self, e):
        if self._keo:
            return
        if self.che_do == "chia" and abs(e.x - self.chia * self.winfo_width()) < 20 \
                and self.a is not None and self.b is not None:
            self._gan_con_tro("sb_h_double_arrow")
        elif self._tham_chieu() is None:
            self._gan_con_tro("hand2" if self.khi_nhap_trong else "")
        else:
            self._gan_con_tro("")


# ==========================================
# HỘP THOẠI PHÍM TẮT
# ==========================================

def hien_phim_tat(root):
    top = tk.Toplevel(root)
    top.title("Phím tắt & thao tác")
    top.configure(bg=BG)
    top.resizable(False, False)
    top.transient(root)

    tk.Label(top, text="⌨  Phím tắt & thao tác", bg=BG, fg=TEXT,
             font=(FONT, 14, "bold")).pack(anchor="w", padx=24, pady=(20, 10))

    khung = tk.Frame(top, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
    khung.pack(fill="both", padx=24, pady=(0, 20))

    danh_sach = (
        ("Ctrl + O", "Mở ảnh"),
        ("Ctrl + S", "Lưu ảnh kết quả"),
        ("Ctrl + Z", "Hoàn tác"),
        ("Ctrl + Y  /  Ctrl + Shift + Z", "Làm lại"),
        ("Ctrl + R", "Đặt lại tất cả"),
        ("Ctrl + E", "Tự động chỉnh ảnh đẹp"),
        ("Ctrl + 1 / 2 / 3", "Chế độ xem: song song / chia đôi / kết quả"),
        ("Ctrl + 4", "Mở tab So sánh"),
        ("Ctrl + 5", "Mở tab Đánh giá: so sánh trước/sau chỉnh sửa và giữa các thuật toán"),
        ("Giữ phím Space", "Xem tạm ảnh gốc (chế độ Kết quả)"),
        ("Cuộn chuột trên ảnh", "Phóng to / thu nhỏ"),
        ("Kéo chuột trên ảnh", "Di chuyển ảnh (hoặc kéo thanh chia đôi)"),
        ("Nhấp đúp lên ảnh", "Về vừa khung"),
        ("Nhấp đúp lên thanh trượt", "Đặt về giá trị mặc định"),
    )
    for i, (phim, mo_ta) in enumerate(danh_sach):
        tk.Label(khung, text=phim, bg=CARD, fg=ACCENT, font=(FONT, 10, "bold"),
                 anchor="w").grid(row=i, column=0, sticky="w", padx=(18, 24), pady=5)
        tk.Label(khung, text=mo_ta, bg=CARD, fg=TEXT, font=(FONT, 10),
                 anchor="w").grid(row=i, column=1, sticky="w", padx=(0, 18), pady=5)

    top.bind("<Escape>", lambda e: top.destroy())
    top.update_idletasks()
    x = root.winfo_x() + (root.winfo_width() - top.winfo_width()) // 2
    y = root.winfo_y() + (root.winfo_height() - top.winfo_height()) // 3
    top.geometry(f"+{max(0, x)}+{max(0, y)}")
    top.focus_set()


# ==========================================
# TỰ ĐỘNG CHỈNH ẢNH ĐẸP (CÔNG THỨC CHUNG CHO MỌI LOẠI ẢNH)
# ==========================================

def _uoc_luong_nhieu(xam):
    """Ước lượng độ lệch chuẩn nhiễu (Immerkaer). Ảnh càng nhiễu giá trị càng lớn."""
    h, w = xam.shape[:2]
    if h < 8 or w < 8:
        return 0.0
    nhan = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    d = cv2.filter2D(xam.astype(np.float64), -1, nhan)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2.0) / 6.0 * np.mean(np.abs(d)))


def tu_dong_chinh_anh(anh):
    """
    Phân tích ảnh rồi tự tính bộ tham số chỉnh đẹp, dùng được cho mọi loại ảnh
    (ảnh tối, ảnh cháy sáng, ảnh mờ, ảnh xám, ảnh đã đẹp sẵn...).

    Công thức (mỗi bước chỉ chỉnh vừa đủ, ảnh cân đối thì gần như giữ nguyên):
      1. Tương phản: giãn dải sáng (p1..p99) về gần 0..239 với cường độ 60%
         quanh trung vị, giới hạn để không bết đen / cháy sáng.
      2. Gamma: đưa độ sáng trung vị về gần 118 với cường độ 45%
         (ảnh tối tự sáng lên, ảnh quá sáng tự dịu lại, ảnh đêm vẫn giữ không khí).
      3. Độ bão hòa: đưa độ bão hòa trung bình về gần 105 với cường độ 50%
         (ảnh đen trắng được giữ nguyên, không bị nhuộm màu).
      4. Làm nét theo độ mờ (phương sai Laplacian), nhẹ lại nếu ảnh nhiễu.
      5. Khử nhiễu nếu ước lượng nhiễu cao.
      6. CLAHE chỉ bật khi ảnh ngược sáng / chênh sáng tối gắt.

    Trả về (tham_so, ghi_chu): dict tham số cho xu_ly_toan_bo và danh sách mô tả
    những gì đã chỉnh.
    """
    tp = dict(THAM_SO_MAC_DINH)
    ghi_chu = []
    if anh is None:
        return tp, ghi_chu

    # Phân tích trên bản thu nhỏ để nhanh và ổn định giữa các kích thước ảnh
    h, w = anh.shape[:2]
    lon = max(h, w)
    nho = anh
    if lon > 800:
        k = 800.0 / lon
        nho = cv2.resize(anh, (max(1, int(w * k)), max(1, int(h * k))),
                         interpolation=cv2.INTER_AREA)
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)

    p1, p50, p99 = [float(v) for v in np.percentile(xam, [1, 50, 99])]
    dai = max(p99 - p1, 1.0)

    # ---- 1. Tương phản: giãn dải sáng quanh trung vị (trung vị đứng yên nên ảnh
    #         không bị tối/sáng lên đột ngột), dừng trước khi bết đen hoặc cháy sáng
    c_muon = 1.0 + (239.0 / dai - 1.0) * 0.6
    gioi_han = 1.6
    if p50 - p1 > 1:
        gioi_han = min(gioi_han, (p50 - 4.0) / (p50 - p1))
    if p99 - p50 > 1:
        gioi_han = min(gioi_han, (248.0 - p50) / (p99 - p50))
    if dai < 8:                          # ảnh gần như một màu phẳng: không giãn
        gioi_han = 1.0
    c = min(c_muon, gioi_han)
    c = 1.0 if c < 1.04 else min(1.6, c)
    b = (p50 - 127.5) * (1.0 - c)       # giữ nguyên trung vị sau khi đổi tương phản
    if abs(b) < 3:
        b = 0.0

    tp["do_tuong_phan"] = int(round(c * 100))
    tp["do_sang"] = int(round(b))
    if c > 1.0:
        ghi_chu.append("tăng tương phản")

    # ---- 2. Gamma: kéo độ sáng trung vị về vùng dễ nhìn
    m2 = min(254.0, max(1.0, (p50 - 127.5) * c + 127.5 + b))
    dich = m2 + (118.0 - m2) * 0.45
    g = np.log(m2 / 255.0) / np.log(dich / 255.0) if abs(dich - m2) > 1e-6 else 1.0
    g = min(1.7, max(0.7, float(g)))
    if abs(g - 1.0) < 0.04:
        g = 1.0
    tp["gamma"] = round(g, 2)
    if g > 1.0:
        ghi_chu.append("làm sáng vùng tối")
    elif g < 1.0:
        ghi_chu.append("giảm quá sáng")

    # ---- 3. Độ bão hòa
    hsv = cv2.cvtColor(nho, cv2.COLOR_BGR2HSV)
    mat_na = hsv[..., 2] > 40
    s_tb = float(hsv[..., 1][mat_na].mean()) if mat_na.any() else 0.0
    if s_tb >= 15:
        bh = 100.0 * (1 + (105.0 / s_tb - 1) * 0.5)
        bh = int(round(min(130, max(90, bh))))
        if abs(bh - 100) >= 3:
            tp["bao_hoa"] = bh
            ghi_chu.append("tăng độ rực màu" if bh > 100 else "giảm độ gắt màu")

    # ---- 4/5. Độ nét & nhiễu
    do_net = float(cv2.Laplacian(xam, cv2.CV_64F).var())
    nhieu = _uoc_luong_nhieu(xam)

    lam_net = int(round(min(36, max(8, 36 - 0.12 * (do_net - 20)))))
    if nhieu > 7:
        tp["khu_nhieu"] = int(min(4, max(1, round((nhieu - 5) / 2.0))))
        lam_net = min(lam_net, 10)
        ghi_chu.append("khử nhiễu")
    tp["lam_net"] = lam_net
    ghi_chu.append("làm nét")

    # ---- 6. Ngược sáng / chênh sáng tối gắt
    toi = float(np.mean(xam < 40))
    sang = float(np.mean(xam > 215))
    if toi > 0.22 and sang > 0.06:
        tp["can_bang"] = True
        ghi_chu.append("cân bằng vùng sáng/tối")

    return tp, ghi_chu


# ==========================================
# ỨNG DỤNG CHÍNH
# ==========================================

class UngDungDieuChinhAnh:

    def __init__(self, root):
        self.root = root
        chon_font(root)
        self.root.title("PHOTO LAB PRO — Điều chỉnh · Phân tích · So sánh ảnh")
        self.root.geometry("1480x900")
        self.root.minsize(1180, 740)
        self.root.configure(bg=BG)

        # Dữ liệu ảnh
        self.anh_goc = None
        self.anh_xem_truoc = None
        self.goc_view = None           # ảnh gốc đã xoay/lật để so sánh đúng khung
        self.ket_qua_xem = None
        self.duong_dan_anh = None

        # Điều khiển
        self.thanh_truot = {}
        self.bien_bool = {}
        self.goc_xoay = 0
        self.dang_nap = False
        self.cac_chip = {}
        self.preset_hien_tai = None

        # Tab So sánh: luôn so sánh ảnh gốc ↔ ảnh sau chỉnh của MỘT ảnh vừa mở (không dùng ảnh B)
        self.thong_ke_ss_mo = True
        self.so_do_giai_thich = None

        # Tab đánh giá & so sánh thuật toán phát hiện biên
        self.bien_che_do_tt = None      # (tạo trong tao_tab_thuat_toan) chế độ: truoc_sau / giua_tt
        self.ket_qua_tt = None          # {tên thuật toán: {"anh", "so_diem", "mat_do", "thoi_gian"}}
        self.tt_cache = None            # (ảnh đã chạy, ngưỡng cắt, ngưỡng Canny) của kết quả hiện có
        self.tt_tham_chieu = "Sobel"    # thuật toán dùng làm mốc cho cột/biểu đồ trùng khớp
        self.ket_qua_ts = None          # kết quả đánh giá trước/sau của chế độ "Trước ↔ Sau"
        self.ts_cache = None            # (goc_view, ket_qua_xem, ngưỡng cắt, ngưỡng Canny) đã chạy
        self.bien_ts_thuat = None       # thuật toán đang xem ở chế độ "Trước ↔ Sau"
        self.thong_ke_tt_mo = True
        self.o_tt = []                  # danh sách ô xem nhỏ (ảnh gốc + 5 thuật toán)
        self.o_dang_xem_tt = 0          # ô đang được hiện lên khung xem lớn (mặc định: ảnh gốc)
        self._photo_tt = {}             # giữ tham chiếu PhotoImage cho từng ô nhỏ

        # Lịch sử hoàn tác
        self.lich_su = [dict(THAM_SO_MAC_DINH)]
        self.vi_tri_ls = 0

        self._jobs = {}
        self._space = False
        self._job_space = None

        self.tao_style()
        self.tao_giao_dien()
        self.toast = Toast(self.root)
        self.gan_phim_tat()

        self.root.protocol("WM_DELETE_WINDOW", self.thoat)

    # ======================================
    # STYLE (chỉ còn thanh cuộn dùng ttk)
    # ======================================

    def tao_style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.layout("Thin.Vertical.TScrollbar", [
            ("Vertical.Scrollbar.trough", {
                "sticky": "ns",
                "children": [("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})],
            })
        ])
        s.configure("Thin.Vertical.TScrollbar", background=BORDER2, troughcolor=PANEL,
                    bordercolor=PANEL, lightcolor=BORDER2, darkcolor=BORDER2,
                    gripcount=0, width=8)
        s.map("Thin.Vertical.TScrollbar", background=[("active", DIM), ("pressed", ACCENT_DAM)])

    # ======================================
    # BỐ CỤC CHÍNH
    # ======================================

    def tao_giao_dien(self):
        self.tieu_de = TieuDe(self.root)
        self.tieu_de.pack(fill="x")
        NutBo(self.tieu_de, "⌨  Phím tắt", command=lambda: hien_phim_tat(self.root),
              kieu="ghost", bg=GRAD2, cao=32, co_chu=9).place(relx=1.0, x=-18, rely=0.5,
                                                              anchor="e")

        self.tao_thanh_cong_cu()

        # Thanh trạng thái (pack trước để luôn nằm đáy)
        tt = tk.Frame(self.root, bg=PANEL)
        tt.pack(side="bottom", fill="x")
        tk.Frame(tt, bg=BORDER, height=1).pack(fill="x")
        self.lbl_trang_thai = tk.Label(
            tt, text="Sẵn sàng — hãy mở một ảnh để bắt đầu (Ctrl+O)",
            bg=PANEL, fg=MUTED, font=(FONT, 9), anchor="w", padx=16, pady=6
        )
        self.lbl_trang_thai.pack(side="left")
        tk.Label(tt, text="Cuộn: zoom  ·  Kéo: di chuyển  ·  Nhấp đúp: vừa khung  ·  Space: xem ảnh gốc",
                 bg=PANEL, fg=DIM, font=(FONT, 9), padx=16).pack(side="right")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        self.tao_panel_phai(body)

        trung_tam = tk.Frame(body, bg=BG)
        trung_tam.pack(side="left", fill="both", expand=True, padx=(0, 12))

        # Thanh tab
        self.bien_tab = tk.StringVar(value="dieu_chinh")
        hang_tab = tk.Frame(trung_tam, bg=BG)
        hang_tab.pack(fill="x", pady=(0, 10))
        PhanDoan(hang_tab, (("dieu_chinh", "☀  Điều chỉnh"),
                            ("histogram", "▥  Histogram"),
                            ("bien", "◈  Phát hiện biên"),
                            ("so_sanh", "⚖  So sánh"),
                            ("thuat_toan", "≡  Đánh giá")),
                 self.bien_tab, command=self.doi_tab, padx=14).pack(side="left")

        khung_tab = tk.Frame(trung_tam, bg=BG)
        khung_tab.pack(fill="both", expand=True)

        self.tab_dieu_chinh = tk.Frame(khung_tab, bg=BG)
        self.tab_histogram = tk.Frame(khung_tab, bg=BG)
        self.tab_bien = tk.Frame(khung_tab, bg=BG)
        self.tab_so_sanh = tk.Frame(khung_tab, bg=BG)
        self.tab_thuat_toan = tk.Frame(khung_tab, bg=BG)
        self.cac_tab = {
            "dieu_chinh": self.tab_dieu_chinh,
            "histogram": self.tab_histogram,
            "bien": self.tab_bien,
            "so_sanh": self.tab_so_sanh,
            "thuat_toan": self.tab_thuat_toan,
        }

        self.tao_tab_dieu_chinh()
        self.tao_tab_histogram()
        self.tao_tab_bien()
        self.tao_tab_so_sanh()
        self.tao_tab_thuat_toan()

        self.tab_dieu_chinh.pack(fill="both", expand=True)

    def doi_tab(self):
        for f in self.cac_tab.values():
            f.pack_forget()
        self.cac_tab[self.bien_tab.get()].pack(fill="both", expand=True)
        self.cap_nhat_tab()

    def tao_thanh_cong_cu(self):
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=14, pady=12)

        NutBo(bar, "📂  Mở ảnh", self.mo_anh, "chinh", BG).pack(side="left", padx=(0, 6))
        NutBo(bar, "💾  Lưu ảnh", self.luu_anh_ket_qua, "phu", BG).pack(side="left", padx=3)
        NutBo(bar, "⚖  So sánh ảnh", self.chuyen_tab_so_sanh, "phu", BG).pack(side="left", padx=3)

        tk.Frame(bar, bg=BORDER2, width=1, height=24).pack(side="left", padx=12)

        self.btn_hoan_tac = NutBo(bar, "↶  Hoàn tác", self.hoan_tac, "phu", BG)
        self.btn_hoan_tac.pack(side="left", padx=3)
        self.btn_lam_lai = NutBo(bar, "↷  Làm lại", self.lam_lai, "phu", BG)
        self.btn_lam_lai.pack(side="left", padx=3)
        NutBo(bar, "⟲  Đặt lại tất cả", self.dat_lai, "ghost", BG).pack(side="left", padx=3)

        self.lbl_kich_thuoc = tk.Label(bar, text="", bg=BG, fg=MUTED, font=(FONT, 9))
        self.lbl_kich_thuoc.pack(side="right", padx=(0, 4))
        self.lbl_ten_anh = tk.Label(bar, text="Chưa mở ảnh", bg=BG, fg=MUTED,
                                    font=(FONT, 10, "bold"))
        self.lbl_ten_anh.pack(side="right", padx=10)

        self.cap_nhat_nut_ls()

    # ======================================
    # PANEL ĐIỀU KHIỂN BÊN PHẢI (CUỘN ĐƯỢC)
    # ======================================

    def tao_panel_phai(self, parent):
        khung = tk.Frame(parent, bg=PANEL, width=352, highlightthickness=1,
                         highlightbackground=BORDER)
        khung.pack(side="right", fill="y")
        khung.pack_propagate(False)

        canvas = tk.Canvas(khung, bg=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(khung, orient="vertical", command=canvas.yview,
                           style="Thin.Vertical.TScrollbar")
        inner = tk.Frame(canvas, bg=PANEL)

        cua_so = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(cua_so, width=e.width))
        canvas.configure(yscrollcommand=sb.set)

        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        def cuon(e):
            if e.num == 4:
                canvas.yview_scroll(-2, "units")
            elif e.num == 5:
                canvas.yview_scroll(2, "units")
            else:
                canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")

        def vao(_):
            canvas.bind_all("<MouseWheel>", cuon)
            canvas.bind_all("<Button-4>", cuon)
            canvas.bind_all("<Button-5>", cuon)

        def ra(_):
            canvas.unbind_all("<MouseWheel>")
            canvas.unbind_all("<Button-4>")
            canvas.unbind_all("<Button-5>")

        khung.bind("<Enter>", vao)
        khung.bind("<Leave>", ra)

        pad = tk.Frame(inner, bg=PANEL)
        pad.pack(fill="both", expand=True, padx=(10, 6), pady=10)

        # ---- Preset
        m = self.tao_the(pad, "PRESET NHANH", "✨")
        NutBo(m, "✨  Tự động chỉnh đẹp", self.tu_dong, "chinh", CARD, cao=38,
              rong=10).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        for i, ten in enumerate(PRESET):
            chip = NutBo(m, f"{BIEU_TUONG_PRESET[ten]}  {ten}",
                         lambda t=ten: self.ap_dung_preset(t), "chip", CARD,
                         cao=34, rong=10, co_chu=9, dam=False, padx=6)
            chip.grid(row=1 + i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
            self.cac_chip[ten] = chip
        m.columnconfigure((0, 1), weight=1, uniform="chip")
        self.bien_tu_dong_mo = tk.BooleanVar(value=False)
        CongTac(m, "Tự động chỉnh khi mở ảnh", self.bien_tu_dong_mo, bg=CARD,
                co_chu=9).grid(row=20, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        # ---- Cơ bản
        m = self.tao_the(pad, "CƠ BẢN", "☀")
        self.them_thanh_truot(m, "do_sang", "☀  Độ sáng", -100, 100, 0)
        self.them_thanh_truot(m, "do_tuong_phan", "◐  Độ tương phản", 0, 200, 100)
        self.them_thanh_truot(m, "gamma", "γ  Gamma", 0.1, 3.0, 1.0, 0.01, "{:.2f}")
        self.them_thanh_truot(m, "bao_hoa", "🎨  Độ bão hòa", 0, 200, 100)

        # ---- Chi tiết
        m = self.tao_the(pad, "CHI TIẾT", "◇")
        self.them_thanh_truot(m, "lam_net", "◇  Làm nét", 0, 100, 0)
        self.them_thanh_truot(m, "lam_mo", "◌  Làm mờ", 0, 10, 0)
        self.them_thanh_truot(m, "khu_nhieu", "✦  Khử nhiễu", 0, 10, 0)

        # ---- Hiệu ứng
        m = self.tao_the(pad, "HIỆU ỨNG", "◑")
        self.them_cong_tac(m, "can_bang", "Cân bằng sáng tối (CLAHE)")
        self.them_cong_tac(m, "xam", "Ảnh đen trắng")
        self.them_cong_tac(m, "am_ban", "Âm bản (đảo màu)")

        # ---- Hình học
        m = self.tao_the(pad, "HÌNH HỌC", "⟳")
        hang = tk.Frame(m, bg=CARD)
        hang.pack(fill="x", pady=(0, 6))
        hang.columnconfigure((0, 1), weight=1, uniform="x")
        NutBo(hang, "⟲  Xoay trái 90°", lambda: self.xoay(-90), "phu", CARD, rong=10,
              co_chu=9).grid(row=0, column=0, sticky="ew", padx=(0, 3))
        NutBo(hang, "⟳  Xoay phải 90°", lambda: self.xoay(90), "phu", CARD, rong=10,
              co_chu=9).grid(row=0, column=1, sticky="ew", padx=(3, 0))
        self.them_cong_tac(m, "lat_ngang", "Lật ngang")
        self.them_cong_tac(m, "lat_doc", "Lật dọc")

        # ---- Thông tin
        m = self.tao_the(pad, "THÔNG TIN ẢNH", "ⓘ")
        self.tao_khung_thong_tin(m)

        tk.Label(pad, text="Mẹo: nhấp đúp vào thanh trượt hoặc nhãn của nó để đặt lại.",
                 bg=PANEL, fg=DIM, font=(FONT, 8, "italic"), wraplength=300,
                 justify="left").pack(anchor="w", pady=(4, 0))

    def tao_the(self, parent, tieu_de, bieu_tuong):
        the = TheGap(parent, tieu_de, bieu_tuong)
        the.pack(fill="x", pady=(0, 10))
        return the.than

    def them_thanh_truot(self, parent, khoa, nhan, tu, den, mac_dinh, buoc=1, dinh_dang="{:.0f}"):
        t = ThanhTruot(parent, nhan, tu, den, mac_dinh, buoc, dinh_dang,
                       khi_doi=self.khi_doi_thanh_truot,
                       khi_tha=self.day_lich_su, bg=CARD)
        t.pack(fill="x", pady=(0, 8))
        self.thanh_truot[khoa] = t

    def them_cong_tac(self, parent, khoa, nhan):
        var = tk.BooleanVar(value=False)
        self.bien_bool[khoa] = var
        CongTac(parent, nhan, var, command=self.khi_doi_nhi_phan, bg=CARD).pack(fill="x", pady=5)

    def tao_khung_thong_tin(self, m):
        self.lbl_kt = tk.Label(m, text="Chưa có ảnh", bg=CARD, fg=MUTED,
                               font=(FONT, 9), anchor="w")
        self.lbl_kt.pack(fill="x", pady=(0, 6))

        self.hang_tt = {}
        for khoa, ten in (("do_sang", "Độ sáng TB"),
                          ("do_tuong_phan", "Tương phản"),
                          ("do_lech_chuan", "Độ lệch chuẩn")):
            f = tk.Frame(m, bg=CARD)
            f.pack(fill="x", pady=2)
            tk.Label(f, text=ten, bg=CARD, fg=MUTED, font=(FONT, 9)).pack(side="left")
            xh = tk.Label(f, text="", bg=CARD, fg=MUTED, font=(FONT, 9, "bold"), width=2)
            xh.pack(side="right")
            gt = tk.Label(f, text="—", bg=CARD, fg=TEXT, font=("Consolas", 9))
            gt.pack(side="right", padx=6)
            self.hang_tt[khoa] = (gt, xh)

        tk.Frame(m, bg=BORDER, height=1).pack(fill="x", pady=(8, 6))
        self.lbl_nhan_xet = tk.Label(m, text="", bg=CARD, fg=TEXT, justify="left",
                                     anchor="w", font=(FONT, 9), wraplength=290)
        self.lbl_nhan_xet.pack(fill="x")

    # ======================================
    # TAB ĐIỀU CHỈNH
    # ======================================

    def tao_tab_dieu_chinh(self):
        thanh = tk.Frame(self.tab_dieu_chinh, bg=BG)
        thanh.pack(fill="x", pady=(0, 8))

        self.bien_che_do_xem = tk.StringVar(value="song_song")
        PhanDoan(thanh, (("song_song", "▥  Song song"),
                         ("chia", "◧  Chia đôi"),
                         ("kq", "▣  Kết quả")),
                 self.bien_che_do_xem, command=self.ap_che_do_xem, co_chu=9).pack(side="left")

        # Điều khiển zoom
        NutBo(thanh, "Vừa khung", lambda: self.dat_lai_zoom(), "ghost", BG, cao=30,
              co_chu=9).pack(side="right")
        NutBo(thanh, "+", lambda: self.zoom_them(1.25), "phu", BG, cao=30, rong=34).pack(side="right", padx=2)
        self.lbl_zoom = tk.Label(thanh, text="×1.00", bg=BG, fg=TEXT, font=(FONT, 9, "bold"),
                                 width=6)
        self.lbl_zoom.pack(side="right")
        NutBo(thanh, "−", lambda: self.zoom_them(1 / 1.25), "phu", BG, cao=30, rong=34).pack(side="right", padx=2)

        self.vung_xem = tk.Frame(self.tab_dieu_chinh, bg=BG)
        self.vung_xem.pack(fill="both", expand=True)
        self.vung_xem.columnconfigure((0, 1), weight=1, uniform="v")
        self.vung_xem.rowconfigure(0, weight=1)

        goi_y = "Nhấn  📂 Mở ảnh  hoặc Ctrl+O\nđể bắt đầu"
        self.v1 = TrinhXem(self.vung_xem, "ẢNH GỐC", "SAU CHỈNH", goi_y,
                           khi_nhap_trong=self.mo_anh)
        self.v2 = TrinhXem(self.vung_xem, "ẢNH GỐC", "SAU CHỈNH", goi_y,
                           khi_nhap_trong=self.mo_anh)
        self.v1.lien_ket = [self.v2]
        self.v2.lien_ket = [self.v1]
        self.v1.khi_doi_view = self.hien_zoom
        self.v2.khi_doi_view = self.hien_zoom

        self.ap_che_do_xem()

    def ap_che_do_xem(self):
        che_do = self.bien_che_do_xem.get()
        self.v1.grid_forget()
        self.v2.grid_forget()
        if che_do == "song_song":
            self.v1.che_do, self.v2.che_do = "a", "b"
            self.v1.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
            self.v2.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        elif che_do == "chia":
            self.v1.che_do = "chia"
            self.v1.grid(row=0, column=0, columnspan=2, sticky="nsew")
        else:
            self.v2.che_do = "b"
            self.v2.grid(row=0, column=0, columnspan=2, sticky="nsew")
        self.v1.ve()
        self.v2.ve()

    def v_chinh(self):
        return self.v1 if self.bien_che_do_xem.get() == "chia" else self.v2

    def zoom_them(self, he_so):
        self.v_chinh().phong(he_so)

    def dat_lai_zoom(self):
        self.v_chinh().dat_lai_view()

    def hien_zoom(self, z):
        self.lbl_zoom.config(text=f"×{z:.2f}")

    def chuyen_che_do(self, ten):
        self.bien_che_do_xem.set(ten)
        self.bien_tab.set("dieu_chinh")
        self.doi_tab()
        self.ap_che_do_xem()

    # --- giữ Space để xem ảnh gốc (chế độ "Kết quả")
    def _space_xuong(self, _e):
        if self._job_space:
            self.root.after_cancel(self._job_space)
            self._job_space = None
        if self._space or self.anh_goc is None:
            return
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        if self.bien_tab.get() == "dieu_chinh" and self.bien_che_do_xem.get() == "kq":
            self._space = True
            self.v2.che_do = "a"
            self.v2.ve()

    def _space_nha(self, _e):
        if self._space:
            self._job_space = self.root.after(40, self._khoi_phuc_space)

    def _khoi_phuc_space(self):
        self._job_space = None
        self._space = False
        self.v2.che_do = "b"
        self.v2.ve()

    # ======================================
    # TAB HISTOGRAM
    # ======================================

    def tao_tab_histogram(self):
        thanh = tk.Frame(self.tab_histogram, bg=BG)
        thanh.pack(fill="x", pady=(0, 8))

        self.che_do_hist = tk.StringVar(value="xam")
        PhanDoan(thanh, (("xam", "Mức xám"), ("rgb", "Kênh màu RGB")),
                 self.che_do_hist, command=self.cap_nhat_histogram, co_chu=9).pack(side="left")

        self.bien_log = tk.BooleanVar(value=False)
        o = tk.Frame(thanh, bg=BG)
        o.pack(side="right")
        CongTac(o, "Thang log", self.bien_log, command=self.cap_nhat_histogram, bg=BG,
                co_chu=9).pack()

        self.fig_hist = Figure(figsize=(9, 4.5), dpi=100, facecolor=CARD)
        self.ax_goc = self.fig_hist.add_subplot(121)
        self.ax_kq = self.fig_hist.add_subplot(122)
        self.dinh_dang_truc(self.ax_goc, "ẢNH GỐC")
        self.dinh_dang_truc(self.ax_kq, "SAU CHỈNH")

        self.canvas_hist = FigureCanvasTkAgg(self.fig_hist, master=self.tab_histogram)
        self.canvas_hist.get_tk_widget().configure(bg=CARD, highlightthickness=1,
                                                   highlightbackground=BORDER)
        self.canvas_hist.get_tk_widget().pack(fill="both", expand=True, pady=(0, 8))

        # Thẻ thống kê
        luoi = tk.Frame(self.tab_histogram, bg=BG)
        luoi.pack(fill="x", pady=(0, 4))
        self.the_tk = {"goc": {}, "kq": {}}
        for r, (khoa, tieu) in enumerate((("goc", "ẢNH GỐC"), ("kq", "SAU CHỈNH"))):
            tk.Label(luoi, text=tieu, bg=BG, fg=ACCENT, font=(FONT, 9, "bold"),
                     width=11, anchor="w").grid(row=r, column=0, padx=(2, 8), pady=3)
            for c, (k, ten) in enumerate(CAC_CHI_SO):
                ô = tk.Frame(luoi, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
                ô.grid(row=r, column=c + 1, sticky="ew", padx=3, pady=3)
                luoi.columnconfigure(c + 1, weight=1, uniform="tk")
                v = tk.Label(ô, text="—", bg=CARD, fg=TEXT, font=(FONT, 13, "bold"))
                v.pack(anchor="w", padx=12, pady=(8, 0))
                tk.Label(ô, text=ten, bg=CARD, fg=MUTED, font=(FONT, 8)).pack(
                    anchor="w", padx=12, pady=(0, 8))
                self.the_tk[khoa][k] = v

    @staticmethod
    def _dinh_dang_so(v, _pos=None):
        if v >= 1e6:
            return f"{v / 1e6:.1f}M"
        if v >= 1e3:
            return f"{v / 1e3:.0f}k"
        return f"{v:.0f}"

    def dinh_dang_truc(self, ax, tieu_de, nhan_x="Mức xám"):
        ax.set_facecolor(CARD)
        ax.set_title(tieu_de, color=ACCENT, fontsize=10, fontweight="bold")
        ax.set_xlabel(nhan_x, color=MUTED, fontsize=9)
        ax.set_ylabel("Số điểm ảnh", color=MUTED, fontsize=9)
        ax.set_xlim(0, 255)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.yaxis.set_major_formatter(FuncFormatter(self._dinh_dang_so))
        ax.grid(True, alpha=0.15, color=MUTED)
        for sp in ax.spines.values():
            sp.set_color(BORDER2)

    def cap_nhat_histogram(self):
        if self.anh_xem_truoc is None or self.ket_qua_xem is None:
            return

        cap = ((self.ax_goc, self.anh_xem_truoc, "ẢNH GỐC"),
               (self.ax_kq, self.ket_qua_xem, "SAU CHỈNH"))
        x = np.arange(256)
        mau_xam = self.che_do_hist.get() == "xam"
        dung_log = self.bien_log.get()

        for ax, anh, tieu_de in cap:
            ax.clear()
            if mau_xam:
                h = tinh_histogram(anh)
                ax.fill_between(x, h, color=ACCENT, alpha=0.30)
                ax.plot(x, h, color=ACCENT, linewidth=1.3)
            else:
                for h, mau in zip(tinh_histogram_mau(anh), ("#3b82f6", "#22c55e", "#ef4444")):
                    ax.fill_between(x, h, color=mau, alpha=0.18)
                    ax.plot(x, h, color=mau, linewidth=1.2)
            if dung_log:
                try:
                    ax.set_yscale("log", nonpositive="clip")
                except Exception:
                    ax.set_yscale("symlog")
            self.dinh_dang_truc(ax, tieu_de, "Mức xám" if mau_xam else "Cường độ kênh màu")

        try:
            self.fig_hist.tight_layout()
        except Exception:
            pass
        self.canvas_hist.draw_idle()
        self.cap_nhat_the_thong_ke()

    def cap_nhat_the_thong_ke(self):
        for khoa, anh in (("goc", self.anh_xem_truoc), ("kq", self.ket_qua_xem)):
            h = tinh_histogram(anh)
            tong = float(h.sum())
            if tong <= 0:
                continue
            x = np.arange(256)
            tb = float((x * h).sum() / tong)
            tv = int(np.searchsorted(np.cumsum(h) / tong, 0.5))
            toi = float(h[:64].sum() / tong * 100)
            sang = float(h[192:].sum() / tong * 100)
            cat = float((h[0] + h[255]) / tong * 100)
            gia_tri = {"tb": f"{tb:.1f}", "tv": f"{tv}", "toi": f"{toi:.1f}%",
                       "sang": f"{sang:.1f}%", "cat": f"{cat:.1f}%"}
            for k, v in gia_tri.items():
                self.the_tk[khoa][k].config(text=v, fg=WARN if (k == "cat" and cat > 5) else TEXT)

    # ======================================
    # TAB PHÁT HIỆN BIÊN
    # ======================================

    def tao_tab_bien(self):
        the = tk.Frame(self.tab_bien, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        the.pack(fill="x", pady=(0, 10))

        hang1 = tk.Frame(the, bg=CARD)
        hang1.pack(fill="x", padx=16, pady=(14, 8))

        tk.Label(hang1, text="THUẬT TOÁN", bg=CARD, fg=MUTED,
                 font=(FONT, 9, "bold")).pack(side="left", padx=(0, 12))
        self.bien_thuat = tk.StringVar(value="Sobel")
        PhanDoan(hang1, [(p, p) for p in DANH_SACH_PHUONG_PHAP_BIEN],
                 self.bien_thuat, command=self.khi_doi_thuat_toan, co_chu=9, padx=12).pack(side="left")

        NutBo(hang1, "💾  Lưu biên", self.luu_anh_bien, "phu", CARD, cao=32,
              co_chu=9).pack(side="right")
        self.dao_bien = tk.BooleanVar(value=False)
        o = tk.Frame(hang1, bg=CARD)
        o.pack(side="right", padx=18)
        CongTac(o, "Nền trắng", self.dao_bien, command=self.cap_nhat_bien, bg=CARD, co_chu=9).pack()

        hang2 = tk.Frame(the, bg=CARD)
        hang2.pack(fill="x", padx=16, pady=(0, 14))
        self.sl_bien_thap = ThanhTruot(hang2, "Ngưỡng cắt", 0, 255, 50,
                                       khi_doi=lambda: self.tre("bien", self.cap_nhat_bien), bg=CARD)
        self.sl_bien_thap.pack(side="left", fill="x", expand=True, padx=(0, 14))
        self.sl_bien_cao = ThanhTruot(hang2, "Ngưỡng cao (Canny)", 0, 255, 150,
                                      khi_doi=lambda: self.tre("bien", self.cap_nhat_bien), bg=CARD)
        self.sl_bien_cao.pack(side="left", fill="x", expand=True, padx=(14, 0))
        self.sl_bien_cao.dat_hieu_luc(False)

        # Hiển thị kết quả phát hiện biên của ảnh gốc và ảnh sau điều chỉnh
        # cạnh nhau để có thể so sánh trực quan.
        khung_so_sanh = tk.Frame(self.tab_bien, bg=BG)
        khung_so_sanh.pack(fill="both", expand=True)

        khung_so_sanh.columnconfigure((0, 1), weight=1, uniform="bien")
        khung_so_sanh.rowconfigure(0, weight=1)

        self.v_bien_goc = TrinhXem(
            khung_so_sanh, "BIÊN ẢNH GỐC", "BIÊN ẢNH GỐC",
            "Mở ảnh để xem biên của ảnh gốc"
        )
        self.v_bien_goc.che_do = "a"
        self.v_bien_goc.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        self.v_bien_sau = TrinhXem(
            khung_so_sanh, "BIÊN SAU ĐIỀU CHỈNH", "BIÊN SAU ĐIỀU CHỈNH",
            "Mở ảnh để xem biên sau điều chỉnh"
        )
        self.v_bien_sau.che_do = "a"
        self.v_bien_sau.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        self.lbl_thong_ke_bien = tk.Label(
            self.tab_bien,
            text="Mật độ biên: chưa có dữ liệu",
            bg=CARD, fg=TEXT, font=(FONT, 10, "bold"),
            anchor="w", justify="left", padx=14, pady=9
        )
        self.lbl_thong_ke_bien.pack(fill="x", pady=(8, 0))

        tk.Label(
            self.tab_bien,
            text="So sánh biên ảnh gốc với ảnh sau điều chỉnh. Mật độ biên = tỷ lệ điểm ảnh được "
                 "đánh dấu là biên trên tổng số điểm ảnh. Cuộn chuột để zoom, kéo để di chuyển.",
            bg=BG, fg=MUTED, font=(FONT, 9), wraplength=1000, justify="left"
        ).pack(pady=7)

    def khi_doi_thuat_toan(self):
        canny = self.bien_thuat.get() == "Canny"
        self.sl_bien_thap.dat_nhan("Ngưỡng thấp" if canny else "Ngưỡng cắt")
        self.sl_bien_cao.dat_hieu_luc(canny)
        self.cap_nhat_bien()

    def tinh_bien(self, anh, dao_mau=None):
        if anh is None:
            return None
        if dao_mau is None:
            dao_mau = self.dao_bien.get()
        return phat_hien_bien(
            anh, self.bien_thuat.get(),
            int(self.sl_bien_thap.lay()), int(self.sl_bien_cao.lay()),
            bool(dao_mau)
        )

    @staticmethod
    def thong_ke_mat_do_bien(anh_bien):
        """Trả về số điểm biên, tổng điểm ảnh và mật độ biên (%)."""
        if anh_bien is None or anh_bien.size == 0:
            return 0, 0, 0.0
        # Ảnh biên chuẩn của các thuật toán dùng nền đen, điểm biên > 0.
        so_diem_bien = int(np.count_nonzero(anh_bien))
        tong_diem = int(anh_bien.size)
        mat_do = so_diem_bien * 100.0 / tong_diem if tong_diem else 0.0
        return so_diem_bien, tong_diem, mat_do

    def cap_nhat_bien(self):
        if self.ket_qua_xem is None or self.goc_view is None:
            return

        # Luôn thống kê trên ảnh biên nền đen trước khi đảo màu,
        # để công tắc "Nền trắng" không làm sai mật độ biên.
        bien_goc_raw = self.tinh_bien(self.goc_view, dao_mau=False)
        bien_sau_raw = self.tinh_bien(self.ket_qua_xem, dao_mau=False)

        dem_goc, tong_goc, tile_goc = self.thong_ke_mat_do_bien(bien_goc_raw)
        dem_sau, tong_sau, tile_sau = self.thong_ke_mat_do_bien(bien_sau_raw)

        if self.dao_bien.get():
            bien_goc_hien = 255 - bien_goc_raw
            bien_sau_hien = 255 - bien_sau_raw
        else:
            bien_goc_hien = bien_goc_raw
            bien_sau_hien = bien_sau_raw

        ten_thuat_toan = self.bien_thuat.get().upper()
        self.v_bien_goc.nhan_a = "BIÊN ẢNH GỐC · " + ten_thuat_toan
        self.v_bien_sau.nhan_a = "BIÊN SAU ĐIỀU CHỈNH · " + ten_thuat_toan
        self.v_bien_goc.dat_anh(a=bien_goc_hien, b=None)
        self.v_bien_sau.dat_anh(a=bien_sau_hien, b=None)

        thay_doi = tile_sau - tile_goc
        if thay_doi > 0.01:
            nhan_xet = f"Tăng {thay_doi:.2f} điểm phần trăm"
        elif thay_doi < -0.01:
            nhan_xet = f"Giảm {abs(thay_doi):.2f} điểm phần trăm"
        else:
            nhan_xet = "Gần như không thay đổi"

        self.lbl_thong_ke_bien.config(
            text=(
                f"{ten_thuat_toan}  |  "
                f"Ảnh gốc: {dem_goc:,}/{tong_goc:,} điểm biên ({tile_goc:.2f}%)    |    "
                f"Sau điều chỉnh: {dem_sau:,}/{tong_sau:,} điểm biên ({tile_sau:.2f}%)\n"
                f"Chênh lệch mật độ biên: {nhan_xet}"
            )
        )

    # ======================================
    # TAB SO SÁNH
    # ======================================

    def tao_tab_so_sanh(self):
        khung_tren = tk.Frame(self.tab_so_sanh, bg=BG)
        khung_tren.pack(side="top", fill="x")

        # ---- Hàng 1: thao tác chung của tab. Tab luôn so sánh ảnh gốc ↔ ảnh sau chỉnh của
        #      cùng một ảnh vừa mở (Ctrl+O), không cần mở thêm ảnh khác
        thanh1 = tk.Frame(khung_tren, bg=BG)
        thanh1.pack(fill="x", pady=(0, 8))

        tk.Label(thanh1, text="Gốc ↔ Sau chỉnh của ảnh đang mở", bg=BG, fg=DIM,
                 font=(FONT, 9)).pack(side="left")

        NutBo(thanh1, "💾  Lưu ảnh so sánh", self.luu_anh_so_sanh, "phu", BG, cao=32,
              co_chu=9).pack(side="right")
        self.btn_thong_ke_ss = NutBo(thanh1, "▾  Thống kê", self.an_thong_ke_ss, "ghost", BG,
                                     cao=32, co_chu=9)
        self.btn_thong_ke_ss.pack(side="right", padx=(0, 4))

        # ---- Hàng 2: cách trình bày hai ảnh. Thanh trượt riêng của từng chế độ xem giãn ra
        #      hết chỗ trống, nên cả ở kích thước cửa sổ nhỏ nhất vẫn đủ chỗ
        thanh2 = tk.Frame(khung_tren, bg=BG, height=CAO_THANH_SS)
        thanh2.pack(fill="x", pady=(0, 8))
        thanh2.pack_propagate(False)

        self.bien_xem_ss = tk.StringVar(value="song_song")
        PhanDoan(thanh2, (("song_song", "▥  Song song"),
                          ("chia", "◧  Chia đôi"),
                          ("hieu", "◑  Hiệu khác"),
                          ("chong", "◈  Chồng lớp")),
                 self.bien_xem_ss, command=self.ap_xem_so_sanh, co_chu=9,
                 padx=12).pack(side="left")

        def tre_ss():
            self.tre("so_sanh", self.cap_nhat_so_sanh)

        # Điều khiển riêng của từng chế độ xem, chỉ hiện khi cần
        self.bien_kieu_hieu = tk.StringVar(value="xam")
        self.pd_kieu_hieu = PhanDoan(thanh2, (("xam", "Xám"), ("nhiet", "Bản đồ nhiệt")),
                                     self.bien_kieu_hieu, command=self.cap_nhat_so_sanh,
                                     co_chu=9, padx=10)
        self.khung_phong_dai = tk.Frame(thanh2, bg=BG, height=CAO_THANH_SS)
        self.khung_phong_dai.pack_propagate(False)
        self.sl_phong_dai = ThanhTruot(self.khung_phong_dai, "Phóng đại hiệu khác", 1, 16, 4,
                                       khi_doi=tre_ss, khi_tha=self.cap_nhat_so_sanh, bg=BG)
        self.sl_phong_dai.pack(fill="both", expand=True)
        self.khung_alpha = tk.Frame(thanh2, bg=BG, height=CAO_THANH_SS)
        self.khung_alpha.pack_propagate(False)
        self.sl_alpha = ThanhTruot(self.khung_alpha, "Tỷ lệ ảnh gốc", 0, 100, 50,
                                   dinh_dang="{:.0f}%", khi_doi=tre_ss,
                                   khi_tha=self.cap_nhat_so_sanh, bg=BG)
        self.sl_alpha.pack(fill="both", expand=True)

        # ---- Bảng số liệu: chỉ số từng ảnh, độ giống nhau, so sánh histogram.
        #      Chiều cao TỰ THEO NỘI DUNG (không cố định) để không bao giờ bị cắt dòng,
        #      kể cả khi Windows phóng to chữ (DPI scaling 125%/150%)
        self.khung_thong_ke_ss = tk.Frame(khung_tren, bg=BG)
        self.khung_thong_ke_ss.pack(fill="x")

        # Dải dưới: nhận xét ngắn về hai ảnh, dòng chú thích và nút giải thích chi tiết
        hang_chu_thich = tk.Frame(self.khung_thong_ke_ss, bg=BG)
        hang_chu_thich.pack(side="bottom", fill="x", padx=(12, 10), pady=(0, 4))
        NutBo(hang_chu_thich, "?", self.hien_giai_thich_ss, "phu", BG, cao=20, co_chu=9,
              padx=10).pack(side="right")
        tk.Label(hang_chu_thich,
                 text="MAE, RMSE, Bhattacharyya: càng nhỏ càng giống  ·  PSNR, SSIM, Tương quan, "
                      "Giao: càng cao càng giống",
                 bg=BG, fg=DIM, font=(FONT, 8, "italic"), anchor="w").pack(
            side="left", fill="x", expand=True)

        self.lbl_nhan_xet_ss = tk.Label(self.khung_thong_ke_ss, bg=BG, fg=TEXT, font=(FONT, 9),
                                        justify="left", anchor="nw")
        self.lbl_nhan_xet_ss.pack(side="bottom", fill="x", padx=12, pady=(2, 0))
        self.lbl_nhan_xet_ss.bind(
            "<Configure>", lambda e: self.lbl_nhan_xet_ss.config(wraplength=max(e.width, 120)))

        luoi = tk.Frame(self.khung_thong_ke_ss, bg=BG)
        luoi.pack(fill="both", expand=True)
        # Mỗi thẻ giữ đủ chỗ cho nội dung của chính nó, phần chỗ trống còn lại chia theo tỷ lệ
        # (không buộc các cột cùng tỷ lệ, nếu không cửa sổ hẹp sẽ không đủ chỗ)
        for cot, trong_so in enumerate((38, 27, 35)):
            luoi.columnconfigure(cot, weight=trong_so)

        _, luoi_cs, self.bang_cs_ss, _td_cs = self.tao_bang_ss(
            luoi, 0, "CHỈ SỐ ẢNH",
            (("Trước", MAU_SS_A, 7), ("Sau", MAU_SS_B, 7), ("Chênh", MUTED, 7)),
            [(k, t) for k, t, _f in CAC_CHI_SO_ANH])
        luoi_cs.pack(fill="both", expand=True, padx=(12, 10), pady=(0, 2))

        _, luoi_dd, self.bang_dd_ss, _td_dd = self.tao_bang_ss(
            luoi, 1, "ĐỘ GIỐNG NHAU", (), [(k, t) for k, t, _f in CAC_SO_DO_GIONG])
        luoi_dd.pack(fill="x", padx=(12, 10), pady=(0, 6))

        the_h = tk.Frame(luoi, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        the_h.grid(row=0, column=2, sticky="nsew", padx=(2, 2))
        tk.Label(the_h, text="SO SÁNH HISTOGRAM", bg=CARD, fg=ACCENT, font=(FONT, 9, "bold"),
                 anchor="w").pack(fill="x", padx=12, pady=(6, 2))
        self.fig_ss = Figure(figsize=(3.6, 0.9), dpi=100, facecolor=CARD)
        self.ax_ss = self.fig_ss.add_subplot(111)
        # Biểu đồ vẽ theo kích thước thật của khung chứa nó, nên khung này có chiều cao cố định
        # thay vì để figure quyết định chiều cao yêu cầu
        khung_bd = tk.Frame(the_h, bg=CARD, height=76)
        khung_bd.pack(fill="both", expand=True, padx=(4, 4))
        khung_bd.pack_propagate(False)
        self.canvas_ss = FigureCanvasTkAgg(self.fig_ss, master=khung_bd)
        self.canvas_ss.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        self.canvas_ss.get_tk_widget().pack(fill="both", expand=True)
        hang_o = tk.Frame(the_h, bg=CARD)
        hang_o.pack(side="bottom", fill="x", padx=(8, 6), pady=(0, 6))
        self.o_hist_ss = {}
        for khoa, ten in (("tuong_quan", "Tương quan"), ("giao", "Giao"),
                          ("bhattacharyya", "Bhattacharyya")):
            o = tk.Frame(hang_o, bg=CARD2)
            o.pack(side="left", fill="x", expand=True, padx=2)
            v = tk.Label(o, text="—", bg=CARD2, fg=TEXT, font=("Consolas", 9), anchor="w")
            v.pack(anchor="w", padx=8, pady=(3, 0))
            tk.Label(o, text=ten, bg=CARD2, fg=MUTED, font=(FONT, 7)).pack(
                anchor="w", padx=8, pady=(0, 3))
            self.o_hist_ss[khoa] = v

        # ---- Khung xem ảnh: A bên trái, B bên phải, cuộn / kéo đồng bộ trên cả hai khung
        self.vung_xem_ss = tk.Frame(self.tab_so_sanh, bg=BG)
        self.vung_xem_ss.pack(fill="both", expand=True)
        self.vung_xem_ss.columnconfigure((0, 1), weight=1, uniform="v")
        self.vung_xem_ss.rowconfigure(0, weight=1)

        self.vc_a = TrinhXem(self.vung_xem_ss, khi_nhap_trong=lambda: self.nhap_trong_ss("a"))
        self.vc_b = TrinhXem(self.vung_xem_ss, khi_nhap_trong=lambda: self.nhap_trong_ss("b"))
        self.vc_a.lien_ket = [self.vc_b]
        self.vc_b.lien_ket = [self.vc_a]

        self.ve_histogram_ss(None, None)
        self.ap_xem_so_sanh()

    def hien_giai_thich_ss(self):
        """Mở cửa sổ giải thích ý nghĩa các chỉ số trong bảng số liệu của tab So sánh."""
        cu = self.so_do_giai_thich
        if cu is not None and cu.winfo_exists():
            cu.lift()
            cu.focus_force()
            return

        top = tk.Toplevel(self.root)
        self.so_do_giai_thich = top
        top.title("Giải thích các chỉ số so sánh")
        top.configure(bg=BG)
        top.resizable(False, False)
        top.transient(self.root)

        tk.Label(top, text="?  Ý nghĩa các chỉ số trong bảng số liệu", bg=BG, fg=TEXT,
                 font=(FONT, 14, "bold")).pack(anchor="w", padx=24, pady=(20, 10))

        khung = tk.Frame(top, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        khung.pack(fill="both", padx=24, pady=(0, 20))
        dong = (
            ("Độ sáng TB", "Mức xám trung bình của ảnh: 0 là đen, 255 là trắng."),
            ("Tương phản", "Khoảng cách giữa vùng sáng và vùng tối của ảnh (mức xám ở vị trí "
                           "95% trừ vị trí 5%); càng lớn ảnh càng có dải sáng tối rộng."),
            ("Độ lệch chuẩn", "Độ phân tán của mức xám quanh giá trị trung bình."),
            ("Độ bão hòa", "Mức rực rỡ của màu; bằng 0 nếu ảnh đen trắng."),
            ("Độ nét", "Phương sai của bộ lọc Laplacian; ảnh càng nhiều chi tiết nhỏ giá trị "
                       "càng lớn."),
            ("Entropy", "Lượng thông tin trung bình chứa trong mức xám, tính bằng bit; ảnh một "
                        "màu có giá trị rất thấp."),
            ("Chênh", "Chênh lệch giữa ảnh sau chỉnh và ảnh gốc: ▲ nghĩa là sau chỉnh lớn hơn, "
                      "▼ nghĩa là nhỏ hơn, đúng bằng số ghi bên cạnh."),
            ("Độ giống nhau", "100% − MAE/255: phần trăm giống nhau tính theo sai số trung bình "
                              "giữa hai ảnh."),
            ("SSIM", "Chỉ số tương đồng cấu trúc, từ 0 đến 1; từ 0.95 trở lên là rất giống, "
                     "dưới 0.5 là khác nhiều."),
            ("PSNR", "Tỷ lệ giữa tín hiệu và nhiễu (dB); càng cao hai ảnh càng giống, hiện ∞ "
                     "khi hai ảnh trùng khớp."),
            ("MAE / RMSE", "Sai số trung bình giữa hai ảnh trên thang 0–255; càng nhỏ càng giống."),
            ("Điểm ảnh khác nhau", "Phần trăm điểm ảnh bị lệch quá 10 mức ở ít nhất một kênh màu; "
                                   "phát hiện chỗ bị sửa ở một vùng nhỏ."),
            ("Tương quan, Giao", "So sánh phân bố sáng tối (histogram) của hai ảnh; càng gần 1 "
                                 "càng giống, âm nghĩa là một ảnh sáng ở vùng ảnh kia tối."),
            ("Bhattacharyya", "Khoảng cách giữa hai histogram; càng gần 0 càng giống."),
        )
        for i, (ten, giai_thich) in enumerate(dong):
            tk.Label(khung, text=ten, bg=CARD, fg=ACCENT, font=(FONT, 10, "bold"),
                     justify="left", anchor="w").grid(row=i, column=0, sticky="nw",
                                                      padx=(18, 18), pady=5)
            tk.Label(khung, text=giai_thich, bg=CARD, fg=TEXT, font=(FONT, 10), justify="left",
                     anchor="w", wraplength=520).grid(row=i, column=1, sticky="w",
                                                      padx=(0, 18), pady=5)

        top.bind("<Escape>", lambda e: top.destroy())
        top.update_idletasks()
        x = self.root.winfo_x() + (self.root.winfo_width() - top.winfo_width()) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - top.winfo_height()) // 3
        top.geometry(f"+{max(0, x)}+{max(0, y)}")
        top.focus_set()

    def tao_bang_ss(self, cha, cot, tieu_de, cot_tieu, hang):
        """
        Tạo một thẻ số liệu của tab So sánh gồm dòng tiêu đề, dòng tên cột và các dòng giá trị.
        cot_tieu: (tên cột, màu chữ, độ rộng) của các cột giá trị; để trống nếu không cần tên cột.
        Trả về (thẻ, khung chứa bảng, {khóa: [nhãn giá trị từng cột]}, [nhãn tên cột]).
        """
        the = tk.Frame(cha, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        the.grid(row=0, column=cot, sticky="nsew", padx=(2, 6) if cot < 2 else (2, 2))
        tk.Label(the, text=tieu_de, bg=CARD, fg=ACCENT, font=(FONT, 9, "bold"),
                 anchor="w").pack(fill="x", padx=12, pady=(6, 2))

        luoi = tk.Frame(the, bg=CARD)
        luoi.columnconfigure(0, weight=1)
        cot_tieu = cot_tieu or (("", TEXT, 8),)        # bảng một cột: không có dòng tên cột
        nhan_cot = []
        for c, (ten, mau, do_rong) in enumerate(cot_tieu):
            if ten:
                nhan_cot.append(tk.Label(luoi, text=ten, bg=CARD, fg=mau, font=(FONT, 8),
                                         anchor="e", width=do_rong))
                nhan_cot[-1].grid(row=0, column=c + 1, sticky="e", padx=(4, 0), pady=(0, 2))
            else:
                nhan_cot.append(None)

        nhan = {}
        for r, (khoa, ten) in enumerate(hang):
            tk.Label(luoi, text=ten, bg=CARD, fg=MUTED, font=(FONT, 9),
                     anchor="w").grid(row=r + 1, column=0, sticky="w")
            nhan[khoa] = []
            for c, (_t, _m, _do_rong) in enumerate(cot_tieu):
                # không cố định độ rộng ký tự: nhãn tự giãn theo nội dung để số dài không bị cắt mất đầu
                lb = tk.Label(luoi, text="—", bg=CARD, fg=TEXT, font=("Consolas", 9), anchor="e")
                lb.grid(row=r + 1, column=c + 1, sticky="e", padx=(4, 0))
                nhan[khoa].append(lb)
        return the, luoi, nhan, nhan_cot

    # --- hai ảnh đang so sánh (luôn là gốc ↔ sau chỉnh của cùng một ảnh vừa mở)
    def anh_so_sanh_ab(self):
        """Hai ảnh xem trước đang được so sánh, theo thứ tự (trước, sau)."""
        return self.goc_view, self.ket_qua_xem

    def anh_so_sanh_ab_day_du(self):
        """Như anh_so_sanh_ab() nhưng ở độ phân giải đầy đủ, dùng khi lưu file."""
        tp = self.lay_tham_so()
        goc = xoay_lat(self.anh_goc, int(tp["xoay"]), tp["lat_ngang"], tp["lat_doc"])
        kq = xu_ly_toan_bo(self.anh_goc, tp)
        return goc, kq

    def ten_ab(self):
        """Tên hiển thị của hai ảnh đang so sánh, kèm kích thước để biết độ phân giải đang xem."""
        a, b = self.anh_so_sanh_ab()

        def day_du(ten, anh):
            return ten if anh is None else f"{ten} · {anh.shape[1]}×{anh.shape[0]}"

        return day_du("Ảnh gốc", a), day_du("Ảnh sau chỉnh", b)

    # --- sự kiện
    def ap_xem_so_sanh(self):
        che_do = self.bien_xem_ss.get()
        self.vc_a.grid_forget()
        self.vc_b.grid_forget()
        if che_do == "song_song":
            self.vc_a.che_do, self.vc_b.che_do = "a", "b"
            self.vc_a.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
            self.vc_b.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        else:
            self.vc_a.che_do = "chia" if che_do == "chia" else "a"
            self.vc_a.grid(row=0, column=0, columnspan=2, sticky="nsew")

        for w in (self.pd_kieu_hieu, self.khung_phong_dai, self.khung_alpha):
            w.pack_forget()
        if che_do == "hieu":
            self.pd_kieu_hieu.pack(side="left", padx=(12, 0))
            self.khung_phong_dai.pack(side="left", fill="x", expand=True, padx=(12, 10))
        elif che_do == "chong":
            self.khung_alpha.pack(side="left", fill="x", expand=True, padx=(12, 10))
        self.cap_nhat_so_sanh()

    def an_thong_ke_ss(self):
        """Thu gọn / mở lại bảng số liệu để nhường chỗ xem ảnh."""
        self.thong_ke_ss_mo = not self.thong_ke_ss_mo
        if self.thong_ke_ss_mo:
            self.khung_thong_ke_ss.pack(fill="x")
        else:
            self.khung_thong_ke_ss.pack_forget()
        self.btn_thong_ke_ss.dat_chu("▾  Thống kê" if self.thong_ke_ss_mo else "▲  Thống kê")

    def nhap_trong_ss(self, vung):
        """Nhấp vào khung còn trống của tab So sánh: mở ảnh cần so sánh (Ctrl+O)."""
        if self.goc_view is None or self.ket_qua_xem is None:
            self.mo_anh()

    def dat_lai_xem_ss(self):
        self.vc_a.chia = 0.5
        self.vc_a.dat_view(1.0, 0.0, 0.0)
        self.vc_b.dat_view(1.0, 0.0, 0.0)

    def chuyen_tab_so_sanh(self):
        if self.bien_tab.get() == "so_sanh":
            self.cap_nhat_so_sanh()
        else:
            self.bien_tab.set("so_sanh")
            self.doi_tab()

    # --- vẽ lại tab
    def cap_nhat_so_sanh(self):
        """Vẽ lại toàn bộ tab So sánh theo ảnh gốc ↔ ảnh sau chỉnh và chế độ xem hiện tại."""
        a, b = self.anh_so_sanh_ab()
        che_do = self.bien_xem_ss.get()
        ten_a, ten_b = self.ten_ab()
        goi = "Chưa có ảnh\nNhấn để mở ảnh (Ctrl+O)"

        self.vc_a.goi_y = goi if a is None else ""
        self.vc_b.goi_y = goi if b is None else ""
        self.vc_a.nhan_a, self.vc_a.nhan_b = "TRƯỚC · " + ten_a, "SAU · " + ten_b
        self.vc_b.nhan_a, self.vc_b.nhan_b = "TRƯỚC · " + ten_a, "SAU · " + ten_b

        if che_do == "song_song":
            self.vc_a.dat_anh(a=a, b=None)
            self.vc_b.dat_anh(a=b, b=None)
        elif che_do == "chia":
            self.vc_a.dat_anh(a=a, b=b)
            self.vc_b.dat_anh(a=None, b=None)
        else:
            anh = None
            if a is not None and b is not None:
                if che_do == "hieu":
                    phong_dai = self.sl_phong_dai.lay()
                    anh = tao_anh_hieu_khac(a, b, phong_dai, self.bien_kieu_hieu.get())
                    self.vc_a.nhan_a = f"HIỆU KHÁC |GỐC − SAU|  ×{phong_dai:.0f}"
                else:
                    ty_le = self.sl_alpha.lay() / 100.0
                    anh = tao_anh_chong_lop(a, b, ty_le)
                    self.vc_a.nhan_a = f"CHỒNG LỚP  GỐC {ty_le:.0%} + SAU {1 - ty_le:.0%}"
            self.vc_a.dat_anh(a=anh, b=None)
            self.vc_b.dat_anh(a=None, b=None)

        self.cap_nhat_bang_so_sanh()

    def cap_nhat_bang_so_sanh(self):
        a, b = self.anh_so_sanh_ab()
        truoc, sau = a, b          # bản gốc của từng ảnh để nhận xét trước khi chuẩn hóa kích thước
        du = None
        if a is not None and b is not None:
            # So sánh trên hai ảnh cùng kích thước để các chỉ số không lệch vì độ phân giải
            a, b = chuan_hoa_kich_thuoc(a, b)
            du = tinh_do_tuong_dong(a, b)
        cs_a = tinh_chi_so_anh(a) if a is not None else None
        cs_b = tinh_chi_so_anh(b) if b is not None else None

        for khoa, _ten, dinh_dang in CAC_CHI_SO_ANH:
            la, lb, lx = self.bang_cs_ss[khoa]
            va = cs_a[khoa] if cs_a else None
            vb = cs_b[khoa] if cs_b else None
            la.config(text=dinh_dang.format(va) if va is not None else "—")
            lb.config(text=dinh_dang.format(vb) if vb is not None else "—")
            if va is None or vb is None:
                lx.config(text="—", fg=MUTED)
                continue
            chenh = vb - va
            if abs(chenh) < 0.05:
                lx.config(text="＝", fg=MUTED)
            elif chenh > 0:
                lx.config(text="▲" + dinh_dang.format(abs(chenh)), fg=ACCENT)
            else:
                lx.config(text="▼" + dinh_dang.format(abs(chenh)), fg=WARN)

        for khoa, _ten, dinh_dang in CAC_SO_DO_GIONG:
            lb = self.bang_dd_ss[khoa][0]
            if du is None:
                lb.config(text="—", fg=TEXT)
            elif khoa == "psnr" and math.isinf(du["psnr"]):
                lb.config(text="∞ dB", fg=OK)
            else:
                mau = TEXT
                if khoa in ("giong", "ssim"):
                    mau = OK if du[khoa] >= (95 if khoa == "giong" else 0.95) else \
                        (WARN if du[khoa] < (50 if khoa == "giong" else 0.5) else TEXT)
                lb.config(text=dinh_dang.format(du[khoa]), fg=mau)

        self.lbl_nhan_xet_ss.config(
            text="\n".join(self.nhan_xet_so_sanh(truoc, sau, cs_a, cs_b, du)))

        sh = so_sanh_histogram(a, b) if a is not None and b is not None else None
        for khoa, lb in self.o_hist_ss.items():
            lb.config(text=f"{sh[khoa]:.3f}" if sh else "—")
        self.ve_histogram_ss(a, b)

    @staticmethod
    def nhan_xet_so_sanh(anh_a, anh_b, cs_a, cs_b, du):
        """Các nhận xét ngắn về mức độ giống nhau và khác biệt giữa ảnh sau chỉnh và ảnh gốc."""
        if cs_a is None or cs_b is None:
            return ["• Chưa có ảnh để so sánh — mở ảnh (Ctrl+O) rồi chỉnh thông số."]

        dong = []
        if du["mae"] == 0:
            dong.append("• Chưa chỉnh gì: ảnh sau trùng khớp ảnh gốc.")
        else:
            if du["ssim"] >= 0.99:
                muc = "Gần như trùng khớp"
            elif du["ssim"] >= 0.95:
                muc = "Rất giống nhau"
            elif du["ssim"] >= 0.80:
                muc = "Khá giống nhau"
            elif du["ssim"] >= 0.50:
                muc = "Có nhiều khác biệt"
            else:
                muc = "Khác biệt rất lớn"
            dong.append(f"• {muc} (SSIM {du['ssim']:.2f}).")

        chenh = cs_b["do_sang"] - cs_a["do_sang"]
        if abs(chenh) > 0.5:
            dong.append(f"• Ảnh sau {'sáng' if chenh > 0 else 'tối'} hơn ảnh gốc {abs(chenh):.1f} mức.")
        else:
            dong.append("• Độ sáng gần như bằng nhau.")

        chenh = cs_b["do_tuong_phan"] - cs_a["do_tuong_phan"]
        if abs(chenh) > 1:
            dong.append(f"• Tương phản {'tăng' if chenh > 0 else 'giảm'} {abs(chenh):.1f} (sau so với trước).")

        if cs_a["do_net"] > 1 and cs_b["do_net"] > 1:
            ti_le = cs_b["do_net"] / cs_a["do_net"]
            if ti_le >= 1.5:
                dong.append(f"• Ảnh sau sắc nét hơn (độ nét ×{ti_le:.1f}).")
            elif ti_le <= 1 / 1.5:
                dong.append(f"• Ảnh sau mềm hơn ảnh gốc (độ nét ×{ti_le:.2f}).")
        return dong

    def ve_histogram_ss(self, a, b):
        """Vẽ chồng histogram mức xám (tính theo % điểm ảnh) của ảnh trước và sau chỉnh sửa."""
        ax = self.ax_ss
        ax.clear()
        x = np.arange(256)
        for anh, mau, nhan in ((a, MAU_SS_A, "Trước"), (b, MAU_SS_B, "Sau")):
            if anh is None:
                continue
            h = tinh_histogram(anh).astype(np.float64)
            h = h / max(1.0, h.sum()) * 100.0
            ax.fill_between(x, h, color=mau, alpha=0.25)
            ax.plot(x, h, color=mau, linewidth=1.2, label=nhan)

        ax.set_xlim(0, 255)
        ax.set_ylim(bottom=0)
        ax.tick_params(colors=MUTED, labelsize=6, length=2, pad=1)
        ax.yaxis.set_major_formatter(FuncFormatter(self._dinh_dang_so))
        ax.grid(True, alpha=0.15, color=MUTED)
        for sp in ax.spines.values():
            sp.set_color(BORDER2)
        if a is not None and b is not None:
            chung = ax.legend(loc="upper right", fontsize=6, frameon=False, handlelength=1.2)
            for chu, mau in zip(chung.get_texts(), (MAU_SS_A, MAU_SS_B)):
                chu.set_color(mau)
        self.fig_ss.subplots_adjust(left=0.075, right=0.99, top=0.97, bottom=0.2)
        self.canvas_ss.draw_idle()

    # --- lưu
    def luu_anh_so_sanh(self):
        a, b = self.anh_so_sanh_ab()
        if a is None or b is None:
            self.toast.hien("Cần mở ảnh trước khi lưu ảnh so sánh", "warn")
            return

        che_do = self.bien_xem_ss.get()
        duong_dan = self.hoi_noi_luu("Lưu ảnh so sánh", self.ten_goi_y("so_sanh_" + che_do))
        if not duong_dan:
            return

        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            a, b = self.anh_so_sanh_ab_day_du()
            if che_do == "song_song":
                anh = tao_anh_song_song(a, b)
            elif che_do == "chia":
                anh = tao_anh_chia_doi(a, b, self.vc_a.chia)
            elif che_do == "hieu":
                anh = tao_anh_hieu_khac(a, b, self.sl_phong_dai.lay(),
                                        self.bien_kieu_hieu.get())
            else:
                anh = tao_anh_chong_lop(a, b, self.sl_alpha.lay() / 100.0)
        finally:
            self.root.config(cursor="")
        self.luu_file(duong_dan, anh)

    # ======================================
    # TAB SO SÁNH THUẬT TOÁN
    # ======================================

    def tao_tab_thuat_toan(self):
        khung_tren = tk.Frame(self.tab_thuat_toan, bg=BG)
        khung_tren.pack(side="top", fill="x")

        # ---- Hàng 1: chọn chế độ so sánh và các thao tác chung của tab
        thanh1 = tk.Frame(khung_tren, bg=BG)
        thanh1.pack(fill="x", pady=(0, 8))
        self.bien_che_do_tt = tk.StringVar(value="truoc_sau")
        PhanDoan(thanh1, (("truoc_sau", "⇄  Trước ↔ Sau"), ("giua_tt", "≡  Giữa thuật toán")),
                 self.bien_che_do_tt, command=self.chon_che_do_tt, co_chu=9, padx=12).pack(side="left")
        NutBo(thanh1, "↻  Chạy lại", self.chay_che_do_tt, "phu", BG, cao=32,
              co_chu=9).pack(side="left", padx=(10, 0))
        NutBo(thanh1, "💾  Lưu ảnh so sánh", self.luu_anh_thuat_toan, "phu", BG, cao=32,
              co_chu=9).pack(side="right")
        self.btn_thong_ke_tt = NutBo(thanh1, "▾  Thống kê", self.an_thong_ke_tt, "ghost", BG,
                                     cao=32, co_chu=9)
        self.btn_thong_ke_tt.pack(side="right", padx=(0, 4))

        # ---- Hàng 2: điều khiển riêng của từng chế độ, dùng chung một bộ ngưỡng. Chiều cao cố
        #      định, cửa sổ hẹp thì thanh trượt co giãn bớt chứ không tràn khung
        thanh2 = tk.Frame(khung_tren, bg=BG, height=CAO_THANH_TT)
        thanh2.pack(fill="x", pady=(0, 8))
        thanh2.pack_propagate(False)

        # Chế độ Trước ↔ Sau: chọn thuật toán để xem khung chia đôi biên trước|sau
        self.bien_ts_thuat = tk.StringVar(value="Sobel")
        self.pd_ts = PhanDoan(thanh2, [(p, p) for p in DANH_SACH_PHUONG_PHAP_BIEN],
                              self.bien_ts_thuat, command=self.cap_nhat_danh_gia, co_chu=9, padx=7)
        self.pd_ts.pack(side="left", padx=(0, 12))

        # Chế độ Giữa thuật toán: chọn ảnh chạy cả 5 thuật toán (gốc hoặc sau chỉnh)
        self.bien_nguon_tt = tk.StringVar(value="goc")
        self.pd_nguon_tt = PhanDoan(thanh2, (("goc", "Ảnh gốc"), ("sau", "Sau chỉnh")),
                                    self.bien_nguon_tt, command=self.chay_thuat_toan, co_chu=9,
                                    padx=12)

        # Bộ ngưỡng dùng chung cho mọi thuật toán và cho cả hai ảnh của chế độ Trước ↔ Sau,
        # nên chênh lệch giữa các thuật toán / giữa trước-sau là công bằng
        self.sl_tt_thap = ThanhTruot(thanh2, "Ngưỡng cắt", 0, 255, 50,
                                     khi_doi=lambda: self.tre("tt", self.chay_che_do_tt),
                                     khi_tha=self.chay_che_do_tt, bg=BG)
        self.sl_tt_thap.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.sl_tt_cao = ThanhTruot(thanh2, "Ngưỡng cao (Canny)", 0, 255, 150,
                                    khi_doi=lambda: self.tre("tt", self.chay_che_do_tt),
                                    khi_tha=self.chay_che_do_tt, bg=BG)
        self.sl_tt_cao.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.dao_tt = tk.BooleanVar(value=False)
        CongTac(thanh2, "Nền trắng", self.dao_tt, command=self.cap_nhat_che_do_tt, bg=BG,
                co_chu=9).pack(side="left", padx=(2, 0))

        self.lbl_goi_y_tt = tk.Label(khung_tren, text="", bg=BG, fg=DIM, font=(FONT, 9),
                                     justify="left", anchor="w")
        self.lbl_goi_y_tt.pack(fill="x", pady=(0, 8))
        self.lbl_goi_y_tt.bind(
            "<Configure>", lambda e: self.lbl_goi_y_tt.config(wraplength=max(e.width - 6, 120)))
        self.cap_nhat_goi_y_tt()

        # ---- Bảng số liệu chế độ Trước ↔ Sau: thông số đang dùng, phân bố mức xám, chi tiết biên
        #      (không có dòng chú thích riêng; chiều cao tự theo nội dung nên không cắt dòng ở DPI cao)
        self.khung_thong_ke_ts = tk.Frame(self.tab_thuat_toan, bg=BG)
        self.khung_thong_ke_ts.pack(fill="x")

        self.lbl_nhan_xet_ts = tk.Label(self.khung_thong_ke_ts, bg=BG, fg=TEXT, font=(FONT, 9),
                                        justify="left", anchor="nw", wraplength=220)
        self.lbl_nhan_xet_ts.pack(side="bottom", fill="x", padx=12, pady=(2, 0))
        self.lbl_nhan_xet_ts.bind(
            "<Configure>", lambda e: self.lbl_nhan_xet_ts.config(wraplength=max(e.width - 6, 120)))

        luoi_ts = tk.Frame(self.khung_thong_ke_ts, bg=BG)
        luoi_ts.pack(fill="both", expand=True)
        # Mỗi thẻ giữ đủ chỗ cho nội dung của chính nó, phần chỗ trống chia theo tỷ lệ
        for cot, trong_so in enumerate((28, 34, 38)):
            luoi_ts.columnconfigure(cot, weight=trong_so)

        # Thẻ thông số: liệt kê ĐỦ 12 tham số đang áp dụng cho ảnh sau chỉnh, mỗi hàng
        # hai cặp (tên, giá trị) để gọn chiều cao mà vẫn hiện hết
        the_ts0 = tk.Frame(luoi_ts, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        the_ts0.grid(row=0, column=0, sticky="nsew", padx=(12, 10), pady=(0, 2))
        tk.Label(the_ts0, text="THÔNG SỐ ĐANG DÙNG", bg=CARD, fg=ACCENT, font=(FONT, 9, "bold"),
                 anchor="w").pack(fill="x", padx=12, pady=(6, 2))
        luoi_ts_0 = tk.Frame(the_ts0, bg=CARD)
        luoi_ts_0.pack(fill="both", expand=True, padx=12, pady=(0, 4))
        luoi_ts_0.columnconfigure((0, 2), weight=1)     # cột tên giãn, giá trị neo phải
        self.bang_ts_ts = {}
        for r, (k1, t1, k2, t2) in enumerate(CAC_THAM_SO_HANG_TS):
            for c, (k, t) in enumerate(((k1, t1), (k2, t2))):
                tk.Label(luoi_ts_0, text=t, bg=CARD, fg=MUTED, font=(FONT, 9),
                         anchor="w").grid(row=r, column=c * 2, sticky="w")
                lb = tk.Label(luoi_ts_0, text="—", bg=CARD, fg=TEXT, font=("Consolas", 9),
                              anchor="e")
                lb.grid(row=r, column=c * 2 + 1, sticky="e", padx=(4, 0))
                self.bang_ts_ts[k] = [lb]

        _, luoi_ts_1, self.bang_ts_hist, _td_ts_1 = self.tao_bang_ss(
            luoi_ts, 1, "PHÂN BỐ MỨC XÁM (HISTOGRAM)", (),
            [("sang", "Độ sáng TB"), ("tuong_phan", "Tương phản"), ("tuong_quan", "Tương quan"),
             ("giao", "Giao chung"), ("bha", "Bhattacharyya")])
        luoi_ts_1.pack(fill="both", expand=True, padx=(2, 10), pady=(0, 2))

        _, luoi_ts_2, self.bang_ts_bien, _td_ts_2 = self.tao_bang_ss(
            luoi_ts, 2, "CHI TIẾT ẢNH — MẬT ĐỘ BIÊN",
            (("Trước", MUTED, 6), ("Sau", MUTED, 6), ("Chênh", MUTED, 6)),
            [(t, t) for t in DANH_SACH_PHUONG_PHAP_BIEN])
        luoi_ts_2.pack(fill="both", expand=True, padx=(2, 2), pady=(0, 2))

        # ---- Bảng số liệu chế độ Giữa thuật toán: kết quả từng thuật toán, nhận xét tự động,
        #      biểu đồ trùng khớp. Chiều cao tự theo nội dung (không cố định) nên không cắt dòng
        #      ở DPI cao. Chỉ hiện khi chuyển sang chế độ này (chon_che_do_tt), mặc định tab mở
        #      ở chế độ Trước ↔ Sau
        self.khung_thong_ke_tt = tk.Frame(self.tab_thuat_toan, bg=BG)

        hang_chu_thich = tk.Frame(self.khung_thong_ke_tt, bg=BG)
        hang_chu_thich.pack(side="bottom", fill="x", padx=(12, 10), pady=(0, 4))
        tk.Label(hang_chu_thich,
                 text="Mật độ biên cao = biên dày/nhiễu  ·  Trùng (Dice): 1 là giống hệt nhau  ·  "
                      "Canny cho biên mảnh, Sobel/Scharr/Prewitt cho dải biên dày",
                 bg=BG, fg=DIM, font=(FONT, 8, "italic"), anchor="w").pack(fill="x")

        luoi = tk.Frame(self.khung_thong_ke_tt, bg=BG)
        luoi.pack(fill="both", expand=True)
        # Mỗi thẻ giữ đủ chỗ cho nội dung của chính nó, phần chỗ trống chia theo tỷ lệ
        for cot, trong_so in enumerate((36, 27, 37)):
            luoi.columnconfigure(cot, weight=trong_so)

        _, luoi_kq, self.bang_tt, self.td_tt = self.tao_bang_ss(
            luoi, 0, "KẾT QUẢ THEO THUẬT TOÁN",
            (("Điểm biên", MUTED, 9), ("Mật độ", MUTED, 7), ("Thời gian", MUTED, 9),
             ("Trùng", MUTED, 7)),
            [(t, t) for t in DANH_SACH_PHUONG_PHAP_BIEN])
        luoi_kq.pack(fill="both", expand=True, padx=(12, 10), pady=(0, 2))

        the_nx = tk.Frame(luoi, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        the_nx.grid(row=0, column=1, sticky="nsew", padx=(2, 6))
        tk.Label(the_nx, text="NHẬN XÉT", bg=CARD, fg=ACCENT, font=(FONT, 9, "bold"),
                 anchor="w").pack(fill="x", padx=12, pady=(6, 2))
        self.lbl_nhan_xet_tt = tk.Label(the_nx, bg=CARD, fg=TEXT, font=(FONT, 9),
                                        justify="left", anchor="nw", wraplength=220)
        self.lbl_nhan_xet_tt.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        self.lbl_nhan_xet_tt.bind(
            "<Configure>", lambda e: self.lbl_nhan_xet_tt.config(wraplength=max(e.width - 6, 120)))

        the_bd = tk.Frame(luoi, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        the_bd.grid(row=0, column=2, sticky="nsew", padx=(2, 2))
        tk.Label(the_bd, text="ĐỘ TRÙNG KHỚP (DICE)", bg=CARD, fg=ACCENT,
                 font=(FONT, 9, "bold"), anchor="w").pack(fill="x", padx=12, pady=(6, 2))
        self.fig_tt = Figure(figsize=(3.5, 1.5), dpi=100, facecolor=CARD)
        self.ax_tt = self.fig_tt.add_subplot(111)
        # Biểu đồ vẽ theo kích thước thật của khung chứa nó, nên khung có chiều cao cố định
        khung_bd_tt = tk.Frame(the_bd, bg=CARD, height=150)
        khung_bd_tt.pack(fill="both", expand=True, padx=(4, 4))
        khung_bd_tt.pack_propagate(False)
        self.canvas_tt = FigureCanvasTkAgg(self.fig_tt, master=khung_bd_tt)
        self.canvas_tt.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        self.canvas_tt.get_tk_widget().pack(fill="both", expand=True)

        # ---- Vùng xem chế độ Giữa thuật toán: khung lớn bên trái hiện ảnh của ô đang chọn,
        #      bên phải là 6 ô nhỏ (ảnh gốc + 5 thuật toán), bấm ô nhỏ để đổi ảnh và thuật toán mốc.
        #      Chỉ hiện khi chuyển sang chế độ này (chon_che_do_tt)
        self.vung_xem_tt = tk.Frame(self.tab_thuat_toan, bg=BG)
        self.vung_xem_tt.columnconfigure(0, weight=3, uniform="tt")
        self.vung_xem_tt.columnconfigure(1, weight=2, uniform="tt")
        self.vung_xem_tt.rowconfigure(0, weight=1)

        self.v_tt = TrinhXem(self.vung_xem_tt, "THUẬT TOÁN", "",
                             "Mở ảnh để so sánh các thuật toán phát hiện biên (Ctrl+O)")
        self.v_tt.che_do = "a"
        self.v_tt.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        khung_o = tk.Frame(self.vung_xem_tt, bg=BG)
        khung_o.grid(row=0, column=1, sticky="nsew")
        khung_o.columnconfigure((0, 1), weight=1, uniform="o")
        khung_o.rowconfigure((0, 1, 2), weight=1, uniform="or")

        for stt, (loai, ten) in enumerate([("goc", None)] + [("tt", t) for t in DANH_SACH_PHUONG_PHAP_BIEN]):
            # kích thước ngầm định nhỏ: ô luôn giãn theo chỗ grid cấp, không đòi hỏi chỗ quá cần
            cv = tk.Canvas(khung_o, bg=VIEWER, highlightthickness=1, highlightbackground=BORDER,
                           width=60, height=40)
            cv.grid(row=stt // 2, column=stt % 2, sticky="nsew")
            cv.bind("<Button-1>", lambda _e, k=stt: self.chon_o_tt(k))
            cv.bind("<Configure>", lambda _e, k=stt: self.ve_o_tt(k))
            self.o_tt.append({"cv": cv, "loai": loai, "ten": ten, "stt": stt})

        # ---- Vùng xem chế độ Trước ↔ Sau: khung chia đôi kéo được (biên trước|sau của thuật toán
        #      đang chọn) bên trái, biểu đồ phân bố mức xám trước/sau bên phải
        self.vung_xem_ts = tk.Frame(self.tab_thuat_toan, bg=BG)
        self.vung_xem_ts.pack(fill="both", expand=True)
        self.vung_xem_ts.columnconfigure(0, weight=3, uniform="ts")
        self.vung_xem_ts.columnconfigure(1, weight=2, uniform="ts")
        self.vung_xem_ts.rowconfigure(0, weight=1)

        self.v_ts = TrinhXem(self.vung_xem_ts, "TRƯỚC", "SAU CHỈNH",
                             "Mở ảnh để đánh giá thay đổi trước/sau chỉnh sửa (Ctrl+O)")
        self.v_ts.che_do = "chia"
        self.v_ts.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        the_hist_ts = tk.Frame(self.vung_xem_ts, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        the_hist_ts.grid(row=0, column=1, sticky="nsew")
        tk.Label(the_hist_ts, text="PHÂN BỐ MỨC XÁM (TRƯỚC/SAU)", bg=CARD, fg=ACCENT,
                 font=(FONT, 9, "bold"), anchor="w").pack(fill="x", padx=12, pady=(6, 2))
        self.fig_ts = Figure(figsize=(3.2, 1.0), dpi=100, facecolor=CARD)
        self.ax_ts = self.fig_ts.add_subplot(111)
        # Biểu đồ vẽ theo kích thước thật của khung chứa nó, nên khung này có chiều cao cố định
        khung_hist_ts = tk.Frame(the_hist_ts, bg=CARD, height=76)
        khung_hist_ts.pack(fill="both", expand=True, padx=(4, 4))
        khung_hist_ts.pack_propagate(False)
        self.canvas_ts = FigureCanvasTkAgg(self.fig_ts, master=khung_hist_ts)
        self.canvas_ts.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        self.canvas_ts.get_tk_widget().pack(fill="both", expand=True)

    def cap_nhat_goi_y_tt(self):
        """Dòng gợi ý phía trên nội dung tab, theo chế độ đang mở."""
        if self.bien_che_do_tt.get() == "truoc_sau":
            self.lbl_goi_y_tt.config(
                text="Đánh giá thay đổi giữa ảnh TRƯỚC và SAU chỉnh sửa thông số: cả hai ảnh chạy cùng "
                     "bộ ngưỡng. Độ sáng/tương phản đo trên phân bố mức xám (histogram); mật độ biên của "
                     "5 thuật toán cho biết chi tiết ảnh tăng hay giảm. Kéo thanh chia đôi trên khung xem "
                     "để so sánh trực tiếp, bấm tên thuật toán để đổi cặp ảnh biên đang xem.")
        else:
            self.lbl_goi_y_tt.config(
                text="Cùng một ảnh, cùng một bộ ngưỡng, chạy lần lượt 5 thuật toán phát hiện biên. "
                     "“Trùng” là phần điểm biên hai thuật toán cùng đánh dấu (hệ số Dice, tính so với "
                     "thuật toán mốc). Bấm vào ô nhỏ để xem ảnh đó to hơn và đổi thuật toán mốc.")

    def chon_che_do_tt(self):
        """Đổi chế độ của tab: đánh giá trước/sau chỉnh sửa hoặc so sánh giữa các thuật toán."""
        truoc_sau = self.bien_che_do_tt.get() == "truoc_sau"
        # Hàng điều khiển: chỉ đổi PhanDoan đầu hàng, giữ nguyên bộ ngưỡng và công tắc nền trắng
        self.pd_ts.pack_forget()
        self.pd_nguon_tt.pack_forget()
        (self.pd_ts if truoc_sau else self.pd_nguon_tt).pack(
            side="left", padx=(0, 12), before=self.sl_tt_thap)
        # Chỉ hiện bảng số liệu và vùng xem của chế độ đang mở; bảng đóng gói trước vùng xem
        # để khi cửa sổ hẹp, vùng xem (co giãn được) mới là phần bị thu nhỏ
        for khung, vung in ((self.khung_thong_ke_ts, self.vung_xem_ts),
                            (self.khung_thong_ke_tt, self.vung_xem_tt)):
            khung.pack_forget()
            vung.pack_forget()
        if truoc_sau:
            self.vung_xem_ts.pack(fill="both", expand=True)
            self.khung_thong_ke_ts.pack(fill="x", before=self.vung_xem_ts)
        else:
            self.vung_xem_tt.pack(fill="both", expand=True)
            self.khung_thong_ke_tt.pack(fill="x", before=self.vung_xem_tt)
        self.cap_nhat_goi_y_tt()
        self.chay_che_do_tt()

    def chay_che_do_tt(self):
        """Chạy lại nội dung của chế độ đang mở (đánh giá trước/sau hoặc giữa các thuật toán)."""
        if self.bien_che_do_tt.get() == "truoc_sau":
            self.chay_danh_gia()
        else:
            self.chay_thuat_toan()

    def cap_nhat_che_do_tt(self):
        """Vẽ lại phần hiển thị của chế độ đang mở (dùng cho công tắc nền trắng)."""
        if self.bien_che_do_tt.get() == "truoc_sau":
            self.cap_nhat_danh_gia()
        else:
            self.cap_nhat_tt()

    def chay_danh_gia(self):
        """Chạy lại đánh giá trước/sau nếu ảnh hoặc ngưỡng đã đổi, rồi vẽ lại phần hiển thị."""
        if self.goc_view is None or self.ket_qua_xem is None:
            self.ket_qua_ts = None
            self.ts_cache = None
            self.cap_nhat_danh_gia()
            return
        thap, cao = int(self.sl_tt_thap.lay()), int(self.sl_tt_cao.lay())
        if (self.ts_cache is None or self.ts_cache[0] is not self.goc_view
                or self.ts_cache[1] is not self.ket_qua_xem or self.ts_cache[2:] != (thap, cao)):
            self.root.config(cursor="watch")
            self.root.update_idletasks()
            try:
                self.ket_qua_ts = danh_gia_chinh_sua(self.goc_view, self.ket_qua_xem, thap, cao)
            finally:
                self.root.config(cursor="")
            anh_cu = self.ts_cache[0] if self.ts_cache else None
            self.ts_cache = (self.goc_view, self.ket_qua_xem, thap, cao)
            if anh_cu is not self.goc_view:
                self.v_ts.dat_lai_view()       # ảnh nguồn mới: về vừa khung
        self.cap_nhat_danh_gia()

    def cap_nhat_danh_gia(self):
        """Vẽ lại chế độ Trước ↔ Sau theo kết quả đánh giá sẵn có (không chạy lại thuật toán)."""
        kq = self.ket_qua_ts
        dao = self.dao_tt.get()

        # Thẻ thông số đang dùng cho ảnh sau chỉnh: đủ 12 tham số
        tp = self.lay_tham_so()
        if tp["lat_ngang"] and tp["lat_doc"]:
            chu_lat = "Ngang·Dọc"
        elif tp["lat_ngang"]:
            chu_lat = "Ngang"
        elif tp["lat_doc"]:
            chu_lat = "Dọc"
        else:
            chu_lat = "Không"
        gia_tri_ts = {"do_sang": f"{tp['do_sang']:+.0f}",
                      "tuong_phan": f"{tp['do_tuong_phan']:.0f}/200",
                      "gamma": f"{tp['gamma']:.2f}",
                      "bao_hoa": f"{tp['bao_hoa']:.0f}/200",
                      "lam_net": f"{tp['lam_net']:.0f}",
                      "lam_mo": f"{tp['lam_mo']:.0f}",
                      "khu_nhieu": f"{tp['khu_nhieu']:.0f}",
                      "clahe": "Bật" if tp["can_bang"] else "Tắt",
                      "xam": "Bật" if tp["xam"] else "Tắt",
                      "am_ban": "Bật" if tp["am_ban"] else "Tắt",
                      "xoay": f"{self.goc_xoay:.0f}°",
                      "lat": chu_lat}
        for khoa, gt in gia_tri_ts.items():
            self.bang_ts_ts[khoa][0].config(text=gt)

        # Thẻ phân bố mức xám và thẻ chi tiết biên trước/sau
        if kq:
            sang, tuong = kq["do_sang"], kq["tuong_phan"]
            h = kq["histogram"]
            gia_tri_hist = {"sang": f"{sang[0]:.1f} → {sang[1]:.1f}",
                            "tuong_phan": f"{tuong[0]:.1f} → {tuong[1]:.1f}",
                            "tuong_quan": f"{h['tuong_quan']:.3f}",
                            "giao": f"{h['giao']:.3f}",
                            "bha": f"{h['bhattacharyya']:.3f}"}
            for ten in DANH_SACH_PHUONG_PHAP_BIEN:
                tt = kq["thuat_toan"][ten]
                mt, ms = tt["mat_do_truoc"], tt["mat_do_sau"]
                if mt > 0.01:
                    chenh = f"{(ms / mt - 1):+.0%}"
                else:
                    chenh = f"+{ms:.1f}" if ms > 0 else "—"
                for lb, gt in zip(self.bang_ts_bien[ten], (f"{mt:.1f}%", f"{ms:.1f}%", chenh)):
                    lb.config(text=gt)
        else:
            gia_tri_hist = {k: "—" for k in ("sang", "tuong_phan", "tuong_quan", "giao", "bha")}
            for ten in DANH_SACH_PHUONG_PHAP_BIEN:
                for lb in self.bang_ts_bien[ten]:
                    lb.config(text="—")
        for khoa, gt in gia_tri_hist.items():
            self.bang_ts_hist[khoa][0].config(text=gt)

        self.nhan_xet_danh_gia()
        self.ve_histogram_ts()

        # Khung xem chia đôi: biên trước | biên sau của thuật toán đang chọn
        ten = self.bien_ts_thuat.get()
        anh_t = anh_s = None
        if kq and ten in kq["thuat_toan"]:
            tt = kq["thuat_toan"][ten]
            anh_t = 255 - tt["bien_truoc"] if dao else tt["bien_truoc"]
            anh_s = 255 - tt["bien_sau"] if dao else tt["bien_sau"]
        self.v_ts.nhan_a = f"TRƯỚC · {ten}"
        self.v_ts.nhan_b = f"SAU · {ten}"
        self.v_ts.dat_anh(a=anh_t, b=anh_s)

    def ve_histogram_ts(self):
        """Histogram mức xám (% điểm ảnh) chồng của ảnh trước và sau chỉnh sửa."""
        ax = self.ax_ts
        ax.clear()
        x = np.arange(256)
        for anh, mau, nhan in ((self.goc_view, MAU_SS_A, "Trước"), (self.ket_qua_xem, MAU_SS_B, "Sau")):
            if anh is None:
                continue
            h = tinh_histogram(anh).astype(np.float64)
            h = h / max(1.0, h.sum()) * 100.0
            ax.fill_between(x, h, color=mau, alpha=0.25)
            ax.plot(x, h, color=mau, linewidth=1.2, label=nhan)
        ax.set_xlim(0, 255)
        ax.set_ylim(bottom=0)
        ax.tick_params(colors=MUTED, labelsize=6, length=2, pad=1)
        ax.yaxis.set_major_formatter(FuncFormatter(self._dinh_dang_so))
        ax.grid(True, alpha=0.15, color=MUTED)
        if ax.get_legend_handles_labels()[0]:
            chung = ax.legend(loc="upper right", fontsize=6, frameon=False, handlelength=1.2)
            for chu, mau in zip(chung.get_texts(), (MAU_SS_A, MAU_SS_B)):
                chu.set_color(mau)
        for sp in ax.spines.values():
            sp.set_color(BORDER2)
        self.fig_ts.subplots_adjust(left=0.075, right=0.99, top=0.97, bottom=0.2)
        self.canvas_ts.draw_idle()

    def nhan_xet_danh_gia(self):
        """Nhận xét tự động: phân bố mức xám đổi thế nào và chi tiết ảnh tăng hay giảm."""
        kq = self.ket_qua_ts
        if not kq:
            self.lbl_nhan_xet_ts.config(
                text="• Chưa có ảnh để đánh giá.\n"
                     "• Mở ảnh ở tab Điều chỉnh (Ctrl+O), chỉnh thông số rồi quay lại đây.")
            return
        sang, tuong = kq["do_sang"], kq["tuong_phan"]
        h = kq["histogram"]
        if h["bhattacharyya"] < 0.05 and h["tuong_quan"] > 0.98:
            nhan_phan_bo = "phân bố gần như không đổi"
        elif h["tuong_quan"] > 0.9:
            nhan_phan_bo = "phân bố thay đổi nhẹ"
        elif h["tuong_quan"] > 0.6:
            nhan_phan_bo = "phân bố thay đổi khá nhiều"
        else:
            nhan_phan_bo = "phân bố thay đổi nhiều"
        tt = kq["thuat_toan"]
        truoc_tb = float(np.mean([tt[t]["mat_do_truoc"] for t in tt]))
        sau_tb = float(np.mean([tt[t]["mat_do_sau"] for t in tt]))
        if truoc_tb > 0.01:
            doi_chi_tiet = f"{(sau_tb / truoc_tb - 1):+.0%}"
        else:
            doi_chi_tiet = f"{sau_tb - truoc_tb:+.1f} điểm %"
        cac_tang = [(t, (tt[t]["mat_do_sau"] / tt[t]["mat_do_truoc"] - 1))
                    for t in tt if tt[t]["mat_do_truoc"] > 0.01]
        if cac_tang:
            tang_nhat = max(cac_tang, key=lambda c: c[1])
            giam_nhat = min(cac_tang, key=lambda c: c[1])
            dong_chi_tiet = (f"• Chi tiết lộ rõ nhất: {tang_nhat[0]} ({tang_nhat[1]:+.0%}) · "
                             f"ít đổi nhất: {giam_nhat[0]} ({giam_nhat[1]:+.0%})")
        else:
            dong_chi_tiet = "• Mọi thuật toán cho 0 điểm biên trước chỉnh — thử giảm ngưỡng cắt."
        self.lbl_nhan_xet_ts.config(text="\n".join((
            f"• Phân bố mức xám: độ sáng TB {sang[0]:.1f} → {sang[1]:.1f}, tương phản "
            f"{tuong[0]:.1f} → {tuong[1]:.1f} — {nhan_phan_bo}",
            f"• Histogram: tương quan {h['tuong_quan']:.2f}, giao {h['giao']:.2f}, "
            f"Bhattacharyya {h['bhattacharyya']:.2f}",
            f"• Chi tiết ảnh: mật độ biên TB {truoc_tb:.1f}% → {sau_tb:.1f}% ({doi_chi_tiet})",
            dong_chi_tiet,
            "• Biên tăng = chi tiết lộ rõ hơn; nếu biên giảm và histogram dồn đống, nên chỉnh lại thông số.",
        )))

    def anh_tt_hien_tai(self):
        """Ảnh đang dùng để chạy các thuật toán: ảnh gốc hoặc ảnh sau chỉnh."""
        return self.ket_qua_xem if self.bien_nguon_tt.get() == "sau" else self.goc_view

    def chay_thuat_toan(self):
        """Chạy lại cả 5 thuật toán nếu ảnh hoặc ngưỡng đã đổi, rồi vẽ lại toàn bộ tab."""
        anh = self.anh_tt_hien_tai()
        if anh is None:
            self.ket_qua_tt = None
            self.tt_cache = None
            self.cap_nhat_tt()
            return
        thap, cao = int(self.sl_tt_thap.lay()), int(self.sl_tt_cao.lay())
        if self.tt_cache is None or self.tt_cache[0] is not anh or self.tt_cache[1:] != (thap, cao):
            anh_cu = self.tt_cache[0] if self.tt_cache else None
            self.root.config(cursor="watch")
            self.root.update_idletasks()
            try:
                self.ket_qua_tt = chay_thuat_toan_bien(anh, thap, cao)
            finally:
                self.root.config(cursor="")
            self.tt_cache = (anh, thap, cao)
            if anh_cu is not anh:
                self.v_tt.dat_lai_view()       # ảnh nguồn mới: về vừa khung
        self.cap_nhat_tt()

    def cap_nhat_tt(self):
        """Vẽ lại toàn bộ tab Thuật toán theo kết quả sẵn có (không chạy lại thuật toán)."""
        kq = self.ket_qua_tt
        for stt in range(len(self.o_tt)):
            self.ve_o_tt(stt)

        # Khung xem lớn: ảnh của ô đang chọn
        o_xem = self.o_tt[self.o_dang_xem_tt]
        anh_xem, nhan_xem = None, "THUẬT TOÁN"
        if o_xem["loai"] == "goc":
            anh_xem = self.anh_tt_hien_tai()
            if anh_xem is not None:
                nhan_xem = "ẢNH GỐC" if self.bien_nguon_tt.get() == "goc" else "ẢNH SAU CHỈNH"
        elif kq and o_xem["ten"] in kq:
            tt = kq[o_xem["ten"]]
            anh_xem = 255 - tt["anh"] if self.dao_tt.get() else tt["anh"]
            nhan_xem = "{} · {:.1f}% · {:.1f} ms".format(o_xem["ten"], tt["mat_do"], tt["thoi_gian"])
        self.v_tt.nhan_a = nhan_xem
        self.v_tt.dat_anh(a=anh_xem, b=None)

        # Bảng kết quả từng thuật toán
        for ten in DANH_SACH_PHUONG_PHAP_BIEN:
            if kq:
                tt = kq[ten]
                moc = kq.get(self.tt_tham_chieu) or tt
                gia_tri = (f"{tt['so_diem']:,}", f"{tt['mat_do']:.2f}%",
                           f"{tt['thoi_gian']:.1f} ms", f"{do_trung_bien(tt['anh'], moc['anh']):.0%}")
            else:
                gia_tri = ("—", "—", "—", "—")
            for lb, gt in zip(self.bang_tt[ten], gia_tri):
                lb.config(text=gt)
        self.ve_bieu_do_tt()
        self.nhan_xet_thuat_toan()

    def ve_o_tt(self, stt):
        """Vẽ một ô xem nhỏ: ảnh thu nhỏ vừa ô, dòng tên phía dưới, viền ô đang xem to nổi bật."""
        o = self.o_tt[stt]
        cv = o["cv"]
        cv.delete("all")
        w, h = cv.winfo_width(), cv.winfo_height()
        if w < 30 or h < 30:
            return
        kq = self.ket_qua_tt
        anh, nhan = None, "Ảnh gốc"
        if o["loai"] == "goc":
            anh = self.anh_tt_hien_tai()
        else:
            tt = (kq or {}).get(o["ten"])
            if tt:
                anh = 255 - tt["anh"] if self.dao_tt.get() else tt["anh"]
                nhan = "{} · {:.1f}%".format(o["ten"], tt["mat_do"])
            else:
                nhan = o["ten"]
        if anh is None:
            cv.create_text(w // 2, h // 2 - 9, text="Chưa có ảnh", fill=DIM, font=(FONT, 9))
            cv.create_text(w // 2, h // 2 + 9, text=nhan, fill=MUTED, font=(FONT, 8))
        else:
            cao_anh = max(1, h - 20)                     # chừa dải dòng tên dưới cùng
            ty_le = min(w / anh.shape[1], cao_anh / anh.shape[0])
            dw = max(1, int(round(anh.shape[1] * ty_le)))
            dh = max(1, int(round(anh.shape[0] * ty_le)))
            nho = cv2.resize(anh, (dw, dh),
                             interpolation=cv2.INTER_AREA if ty_le < 1 else cv2.INTER_LINEAR)
            nho = (cv2.cvtColor(nho, cv2.COLOR_GRAY2RGB) if nho.ndim == 2
                   else cv2.cvtColor(nho, cv2.COLOR_BGR2RGB))
            self._photo_tt[stt] = ImageTk.PhotoImage(Image.fromarray(nho))
            cv.create_image(w // 2, 10 + (h - 20) // 2, image=self._photo_tt[stt])
            cv.create_text(w // 2, h - 10, text=nhan, fill=TEXT, font=(FONT, 8))
        dang_chon = stt == self.o_dang_xem_tt
        cv.configure(highlightthickness=2 if dang_chon else 1,
                     highlightbackground=ACCENT if dang_chon else BORDER)

    def chon_o_tt(self, stt):
        """Bấm ô nhỏ: hiện ảnh của ô lên khung lớn; ô thuật toán đồng thời làm mốc so sánh."""
        o = self.o_tt[stt]
        if o["loai"] != "goc":
            self.tt_tham_chieu = o["ten"]
        if self.o_dang_xem_tt != stt:
            self.o_dang_xem_tt = stt
            self.v_tt.dat_lai_view()
        self.cap_nhat_tt()

    def ve_bieu_do_tt(self):
        """Biểu đồ cột ngang: độ trùng khớp của từng thuật toán với thuật toán mốc."""
        ax = self.ax_tt
        ax.clear()
        kq = self.ket_qua_tt
        if kq:
            ten = list(kq)
            ten_moc = self.tt_tham_chieu if self.tt_tham_chieu in kq else ten[0]
            gia_tri = [do_trung_bien(kq[t]["anh"], kq[ten_moc]["anh"]) for t in ten]
            y = np.arange(len(ten))
            ax.barh(y, gia_tri, height=0.62,
                    color=[ACCENT if t == ten_moc else "#31415f" for t in ten])
            ax.set_yticks(y)
            ax.set_yticklabels(ten, fontsize=7, color=TEXT)
            ax.invert_yaxis()
            ax.set_xlim(0, 1.14)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0%}"))
            ax.tick_params(colors=MUTED, labelsize=6, length=2, pad=1)
            for vy, v in zip(y, gia_tri):
                ax.text(min(v + 0.02, 1.13), vy, f"{v:.2f}", va="center", fontsize=6, color=MUTED)
            ax.grid(True, axis="x", alpha=0.15, color=MUTED)
            ax.set_axisbelow(True)
        else:
            ax.text(0.5, 0.5, "Chưa có kết quả", ha="center", va="center",
                    fontsize=8, color=MUTED, transform=ax.transAxes)
            ax.set_axis_off()
        for sp in ax.spines.values():
            sp.set_color(BORDER2)
        self.fig_tt.subplots_adjust(left=0.20, right=0.99, top=0.97, bottom=0.18)
        self.canvas_tt.draw_idle()

    def nhan_xet_thuat_toan(self):
        """Dòng nhận xét tự động: thuật toán nào tìm biên nhiều nhất, nhanh nhất, cặp nào giống nhau nhất."""
        kq = self.ket_qua_tt
        if not kq:
            self.lbl_nhan_xet_tt.config(
                text="• Chưa có ảnh để chạy thuật toán.\n"
                     "• Mở ảnh ở tab Điều chỉnh (Ctrl+O) rồi quay lại đây.")
            return
        ten = list(kq)
        nhieu = max(ten, key=lambda t: kq[t]["mat_do"])
        it = min(ten, key=lambda t: kq[t]["mat_do"])
        nhanh = min(ten, key=lambda t: kq[t]["thoi_gian"])
        cham = max(ten, key=lambda t: kq[t]["thoi_gian"])
        cac_cap = [(a, b, do_trung_bien(kq[a]["anh"], kq[b]["anh"]))
                   for i, a in enumerate(ten) for b in ten[i + 1:]]
        giong = max(cac_cap, key=lambda c: c[2])
        khac = min(cac_cap, key=lambda c: c[2])
        self.lbl_nhan_xet_tt.config(text="\n".join((
            f"• Biên nhiều nhất: {nhieu} ({kq[nhieu]['mat_do']:.1f}%) · "
            f"ít nhất: {it} ({kq[it]['mat_do']:.1f}%)",
            f"• Nhanh nhất: {nhanh} ({kq[nhanh]['thoi_gian']:.1f} ms) · "
            f"chậm nhất: {cham} ({kq[cham]['thoi_gian']:.1f} ms)",
            f"• Giống nhau nhất: {giong[0]} ↔ {giong[1]} (trùng {giong[2]:.0%})",
            f"• Khác biệt nhất: {khac[0]} ↔ {khac[1]} (trùng {khac[2]:.0%})",
            f"• Mốc so sánh: {self.tt_tham_chieu} — bấm ô nhỏ để đổi mốc",
        )))

    def an_thong_ke_tt(self):
        """Thu gọn / mở lại bảng số liệu của chế độ đang mở để nhường chỗ xem ảnh."""
        self.thong_ke_tt_mo = not self.thong_ke_tt_mo
        khung, vung = ((self.khung_thong_ke_ts, self.vung_xem_ts)
                       if self.bien_che_do_tt.get() == "truoc_sau"
                       else (self.khung_thong_ke_tt, self.vung_xem_tt))
        if self.thong_ke_tt_mo:
            # trước=vùng xem: giữ đúng thứ tự đóng gói ban đầu, nếu không sau khi thu gọn rồi
            # mở lại, bảng sẽ xếp SAU vùng xem và bị vùng xem giành mất chỗ khi cửa sổ hẹp
            khung.pack(fill="x", before=vung)
        else:
            khung.pack_forget()
        self.btn_thong_ke_tt.dat_chu("▾  Thống kê" if self.thong_ke_tt_mo else "▲  Thống kê")

    def luu_anh_thuat_toan(self):
        """Lưu ảnh so sánh của chế độ đang mở: bảng trước/sau 6×2 hoặc lưới 2×3 các thuật toán."""
        if self.bien_che_do_tt.get() == "truoc_sau":
            if self.goc_view is None or self.ket_qua_xem is None:
                self.toast.hien("Cần mở ảnh trước khi lưu ảnh đánh giá", "warn")
                return
            duong_dan = self.hoi_noi_luu("Lưu ảnh đánh giá trước/sau", self.ten_goi_y("danh_gia"))
            if not duong_dan:
                return
            self.root.config(cursor="watch")
            self.root.update_idletasks()
            try:
                thap, cao = int(self.sl_tt_thap.lay()), int(self.sl_tt_cao.lay())
                kq_t = chay_thuat_toan_bien(self.goc_view, thap, cao)
                kq_s = chay_thuat_toan_bien(self.ket_qua_xem, thap, cao)
                anh_gh = ghep_anh_truoc_sau(self.goc_view, self.ket_qua_xem, kq_t, kq_s,
                                            self.dao_tt.get())
            finally:
                self.root.config(cursor="")
        else:
            anh = self.anh_tt_hien_tai()
            if anh is None:
                self.toast.hien("Cần mở ảnh trước khi lưu ảnh so sánh thuật toán", "warn")
                return
            duong_dan = self.hoi_noi_luu("Lưu ảnh so sánh thuật toán", self.ten_goi_y("thuat_toan"))
            if not duong_dan:
                return
            self.root.config(cursor="watch")
            self.root.update_idletasks()
            try:
                kq = chay_thuat_toan_bien(anh, int(self.sl_tt_thap.lay()), int(self.sl_tt_cao.lay()))
                anh_gh = ghep_anh_thuat_toan(anh, kq, self.dao_tt.get())
            finally:
                self.root.config(cursor="")
        self.luu_file(duong_dan, anh_gh)

    def chuyen_tab_thuat_toan(self):
        if self.bien_tab.get() == "thuat_toan":
            self.chay_che_do_tt()
        else:
            self.bien_tab.set("thuat_toan")
            self.doi_tab()

    # ======================================
    # THAM SỐ, XỬ LÝ & CẬP NHẬT
    # ======================================

    def lay_tham_so(self):
        tp = {k: t.lay() for k, t in self.thanh_truot.items()}
        for k in ("do_sang", "do_tuong_phan", "bao_hoa", "lam_net", "lam_mo", "khu_nhieu"):
            tp[k] = int(tp[k])
        tp.update({k: v.get() for k, v in self.bien_bool.items()})
        tp["xoay"] = self.goc_xoay
        return tp

    def nap_tham_so(self, tp):
        self.dang_nap = True
        try:
            for k, t in self.thanh_truot.items():
                t.dat(tp.get(k, THAM_SO_MAC_DINH[k]))
            for k, v in self.bien_bool.items():
                v.set(bool(tp.get(k, False)))
            self.goc_xoay = int(tp.get("xoay", 0))
        finally:
            self.dang_nap = False
        self.cap_nhat()

    def tre(self, ten, ham, ms=40):
        """Debounce: gom nhiều lần kéo thanh trượt thành một lần xử lý."""
        job = self._jobs.get(ten)
        if job:
            self.root.after_cancel(job)
        self._jobs[ten] = self.root.after(ms, ham)

    def khi_doi_thanh_truot(self):
        if not self.dang_nap:
            self.chon_preset(None)
            self.tre("cap_nhat", self.cap_nhat)

    def khi_doi_nhi_phan(self):
        if self.dang_nap:
            return
        self.chon_preset(None)
        self.cap_nhat()
        self.day_lich_su()

    def cap_nhat(self):
        if self.anh_xem_truoc is None:
            return
        tp = self.lay_tham_so()
        self.ket_qua_xem = xu_ly_toan_bo(self.anh_xem_truoc, tp)
        self.goc_view = xoay_lat(self.anh_xem_truoc, int(tp["xoay"]),
                                 tp["lat_ngang"], tp["lat_doc"])
        self.v1.dat_anh(a=self.goc_view, b=self.ket_qua_xem)
        self.v2.dat_anh(a=self.goc_view, b=self.ket_qua_xem)
        self.cap_nhat_thong_tin()
        self.cap_nhat_tab()

    def cap_nhat_tab(self):
        """Chỉ vẽ lại tab đang mở để thao tác luôn mượt."""
        ten = self.bien_tab.get()
        if ten == "so_sanh":
            self.cap_nhat_so_sanh()      # tab So sánh vẫn dùng được khi chưa mở ảnh A
            return
        if ten == "thuat_toan":
            self.chay_che_do_tt()        # tab Đánh giá chạy đúng nội dung của chế độ đang mở
            return
        if self.ket_qua_xem is None:
            return
        if ten == "histogram":
            self.cap_nhat_histogram()
        elif ten == "bien":
            self.cap_nhat_bien()

    def cap_nhat_thong_tin(self):
        goc = tinh_thong_tin(self.anh_goc)
        tg = tinh_thong_tin(self.anh_xem_truoc)
        moi = tinh_thong_tin(self.ket_qua_xem)

        self.lbl_kt.config(text=f"Kích thước gốc:  {goc['chieu_rong']} × {goc['chieu_cao']} px", fg=TEXT)

        for khoa in ("do_sang", "do_tuong_phan", "do_lech_chuan"):
            a, b = tg[khoa], moi[khoa]
            gt, xh = self.hang_tt[khoa]
            gt.config(text=f"{a:6.1f} → {b:6.1f}")
            if b > a + 0.01:
                xh.config(text="▲", fg=ACCENT)
            elif b < a - 0.01:
                xh.config(text="▼", fg=WARN)
            else:
                xh.config(text="＝", fg=MUTED)

        nhan_xet = []
        if moi["do_sang"] > tg["do_sang"] + 0.5:
            nhan_xet.append("• Ảnh sáng hơn ảnh gốc.")
        elif moi["do_sang"] < tg["do_sang"] - 0.5:
            nhan_xet.append("• Ảnh tối hơn ảnh gốc.")
        else:
            nhan_xet.append("• Độ sáng gần như không đổi.")

        if moi["do_tuong_phan"] > tg["do_tuong_phan"] + 0.5:
            nhan_xet.append("• Độ tương phản tăng.")
        elif moi["do_tuong_phan"] < tg["do_tuong_phan"] - 0.5:
            nhan_xet.append("• Độ tương phản giảm.")

        self.lbl_nhan_xet.config(text="\n".join(nhan_xet))

    # ======================================
    # PRESET / TỰ ĐỘNG / XOAY / LỊCH SỬ
    # ======================================

    def _giu_hinh_hoc(self, tp):
        hien_tai = self.lay_tham_so()
        for k in ("xoay", "lat_ngang", "lat_doc"):
            tp[k] = hien_tai[k]
        return tp

    def chon_preset(self, ten):
        self.preset_hien_tai = ten
        for t, chip in self.cac_chip.items():
            chip.dat_kieu("chip_chon" if t == ten else "chip")

    def ap_dung_preset(self, ten):
        if self.anh_goc is None:
            self.toast.hien("Hãy mở ảnh trước khi áp dụng preset", "warn")
            return
        tp = self._giu_hinh_hoc({**THAM_SO_MAC_DINH, **PRESET[ten]})
        self.nap_tham_so(tp)
        self.chon_preset(ten)
        self.day_lich_su()
        self.toast.hien(f"Đã áp dụng preset “{ten}”", "info", 1800)

    def tu_dong(self):
        """Chỉnh ảnh đẹp tự động: công thức tu_dong_chinh_anh() trong xu_ly_anh.py."""
        if self.anh_xem_truoc is None:
            self.toast.hien("Hãy mở ảnh trước khi tự động chỉnh", "warn")
            return
        tp, ghi_chu = tu_dong_chinh_anh(self.anh_xem_truoc)
        tp = self._giu_hinh_hoc(tp)

        self.nap_tham_so(tp)
        self.chon_preset(None)
        self.day_lich_su()
        self.toast.hien("✨ Đã tự động chỉnh ảnh đẹp: " + ", ".join(ghi_chu), "ok", 4500)

    def xoay(self, do):
        if self.anh_goc is None:
            return
        self.goc_xoay = (self.goc_xoay + do) % 360
        self.chon_preset(None)
        self.cap_nhat()
        self.day_lich_su()

    def day_lich_su(self):
        tp = self.lay_tham_so()
        if tp == self.lich_su[self.vi_tri_ls]:
            return
        del self.lich_su[self.vi_tri_ls + 1:]
        self.lich_su.append(tp)
        if len(self.lich_su) > 60:
            self.lich_su.pop(0)
        self.vi_tri_ls = len(self.lich_su) - 1
        self.cap_nhat_nut_ls()

    def hoan_tac(self):
        if self.anh_goc is None or self.vi_tri_ls == 0:
            return
        self.vi_tri_ls -= 1
        self.chon_preset(None)
        self.nap_tham_so(self.lich_su[self.vi_tri_ls])
        self.cap_nhat_nut_ls()

    def lam_lai(self):
        if self.anh_goc is None or self.vi_tri_ls >= len(self.lich_su) - 1:
            return
        self.vi_tri_ls += 1
        self.chon_preset(None)
        self.nap_tham_so(self.lich_su[self.vi_tri_ls])
        self.cap_nhat_nut_ls()

    def cap_nhat_nut_ls(self):
        self.btn_hoan_tac.dat_bat(self.vi_tri_ls > 0)
        self.btn_lam_lai.dat_bat(self.vi_tri_ls < len(self.lich_su) - 1)

    def dat_lai(self):
        if self.anh_goc is None:
            return
        self.chon_preset(None)
        self.nap_tham_so(dict(THAM_SO_MAC_DINH))
        self.day_lich_su()
        self.toast.hien("Đã đặt lại tất cả điều chỉnh", "info", 1800)

    # ======================================
    # MỞ / LƯU ẢNH
    # ======================================

    def mo_anh(self):
        duong_dan = filedialog.askopenfilename(
            title="Chọn ảnh cần xử lý",
            initialdir=THU_MUC_DAU_VAO,
            filetypes=CAC_DANG_ANH,
        )

        if not duong_dan:
            return

        anh = doc_anh(duong_dan)

        if anh is None:
            messagebox.showerror("Lỗi", "Không thể đọc ảnh. Vui lòng chọn ảnh khác.")
            return

        self.anh_goc = anh
        self.anh_xem_truoc = thu_nho(anh, KICH_THUOC_XEM_TRUOC)
        self.duong_dan_anh = duong_dan

        self.lich_su = [dict(THAM_SO_MAC_DINH)]
        self.vi_tri_ls = 0
        self.chon_preset(None)
        self.v1.chia = 0.5
        self.v1.dat_view(1.0, 0.0, 0.0)
        self.v2.dat_view(1.0, 0.0, 0.0)
        self.hien_zoom(1.0)
        self.dat_lai_xem_ss()
        self.nap_tham_so(dict(THAM_SO_MAC_DINH))
        self.cap_nhat_nut_ls()

        h, w = anh.shape[:2]
        ten = os.path.basename(duong_dan)
        self.lbl_ten_anh.config(text=ten, fg=TEXT)
        self.lbl_kich_thuoc.config(text=f"{w} × {h} px")
        self.lbl_trang_thai.config(
            text=f"Đang mở: {ten}  |  {w} × {h} px  |  "
                 f"xem trước ở {self.anh_xem_truoc.shape[1]} × {self.anh_xem_truoc.shape[0]} px, "
                 f"khi lưu sẽ xử lý ở độ phân giải gốc"
        )
        self.toast.hien(f"Đã mở “{ten}”", "ok", 2000)
        if self.bien_tu_dong_mo.get():
            self.tu_dong()

    def ten_goi_y(self, hau_to):
        goc = "anh"
        if self.duong_dan_anh:
            goc = os.path.splitext(os.path.basename(self.duong_dan_anh))[0]
        return f"{goc}_{hau_to}.png"

    def hoi_noi_luu(self, tieu_de, ten_mac_dinh):
        return filedialog.asksaveasfilename(
            title=tieu_de,
            initialdir=THU_MUC_KET_QUA,
            initialfile=ten_mac_dinh,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("Bitmap", "*.bmp")]
        )

    def luu_file(self, duong_dan, anh):
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            thanh_cong = luu_anh(duong_dan, anh)
        finally:
            self.root.config(cursor="")

        if thanh_cong:
            self.lbl_trang_thai.config(text="Đã lưu: " + duong_dan)
            self.toast.hien("Đã lưu ảnh: " + os.path.basename(duong_dan), "ok", 3500)
        else:
            messagebox.showerror("Lỗi", "Không thể lưu ảnh.")

    def luu_anh_ket_qua(self):
        if self.anh_goc is None:
            self.toast.hien("Vui lòng mở ảnh trước khi lưu", "warn")
            return

        duong_dan = self.hoi_noi_luu("Lưu ảnh kết quả", self.ten_goi_y("da_chinh"))
        if not duong_dan:
            return

        # Xử lý lại trên ảnh gốc độ phân giải đầy đủ
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            anh_day_du = xu_ly_toan_bo(self.anh_goc, self.lay_tham_so())
        finally:
            self.root.config(cursor="")
        self.luu_file(duong_dan, anh_day_du)

    def luu_anh_bien(self):
        if self.anh_goc is None:
            self.toast.hien("Vui lòng mở ảnh trước khi lưu", "warn")
            return

        duong_dan = self.hoi_noi_luu("Lưu ảnh biên",
                                     self.ten_goi_y("bien_" + self.bien_thuat.get().lower()))
        if not duong_dan:
            return

        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            anh_day_du = xu_ly_toan_bo(self.anh_goc, self.lay_tham_so())
            bien = self.tinh_bien(anh_day_du)
        finally:
            self.root.config(cursor="")
        self.luu_file(duong_dan, bien)

    # ======================================
    # PHÍM TẮT & THOÁT
    # ======================================

    def gan_phim_tat(self):
        r = self.root
        r.bind("<Control-o>", lambda e: self.mo_anh())
        r.bind("<Control-s>", lambda e: self.luu_anh_ket_qua())
        r.bind("<Control-z>", lambda e: self.hoan_tac())
        r.bind("<Control-y>", lambda e: self.lam_lai())
        r.bind("<Control-Z>", lambda e: self.lam_lai())
        r.bind("<Control-r>", lambda e: self.dat_lai())
        r.bind("<Control-e>", lambda e: self.tu_dong())
        r.bind("<Control-Key-1>", lambda e: self.chuyen_che_do("song_song"))
        r.bind("<Control-Key-2>", lambda e: self.chuyen_che_do("chia"))
        r.bind("<Control-Key-3>", lambda e: self.chuyen_che_do("kq"))
        r.bind("<Control-Key-4>", lambda e: self.chuyen_tab_so_sanh())
        r.bind("<Control-Key-5>", lambda e: self.chuyen_tab_thuat_toan())
        r.bind("<F1>", lambda e: hien_phim_tat(self.root))
        r.bind("<KeyPress-space>", self._space_xuong)
        r.bind("<KeyRelease-space>", self._space_nha)

    def thoat(self):
        self.root.quit()
        self.root.destroy()


# ==========================================
# CHẠY CHƯƠNG TRÌNH
# ==========================================

if __name__ == "__main__":
    root = tk.Tk()
    ung_dung = UngDungDieuChinhAnh(root)
    root.mainloop()