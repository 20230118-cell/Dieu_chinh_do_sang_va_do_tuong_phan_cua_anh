import os
import time

import cv2
import numpy as np


# ==========================================
# THAM SỐ MẶC ĐỊNH
# ==========================================

THAM_SO_MAC_DINH = {
    "do_sang": 0,          # -100 .. 100
    "do_tuong_phan": 100,  # 0 .. 200
    "gamma": 1.0,          # 0.1 .. 3.0
    "bao_hoa": 100,        # 0 .. 200
    "lam_net": 0,          # 0 .. 100
    "lam_mo": 0,           # 0 .. 10
    "khu_nhieu": 0,        # 0 .. 10
    "can_bang": False,     # CLAHE
    "xam": False,          # ảnh xám
    "am_ban": False,       # ảnh âm bản
    "xoay": 0,             # 0, 90, 180, 270
    "lat_ngang": False,
    "lat_doc": False,
}


# ==========================================
# ĐỌC / LƯU ẢNH
# ==========================================

def doc_anh(duong_dan):
    """Đọc ảnh, hỗ trợ cả đường dẫn có dấu tiếng Việt."""
    try:
        du_lieu = np.fromfile(duong_dan, dtype=np.uint8)
        anh = cv2.imdecode(du_lieu, cv2.IMREAD_COLOR)
        return anh
    except Exception:
        return None


def luu_anh(duong_dan, anh, chat_luong=95):
    """Lưu ảnh, hỗ trợ đường dẫn có dấu tiếng Việt."""
    try:
        goc, duoi = os.path.splitext(duong_dan)
        if not duoi:
            duoi = ".png"
            duong_dan = goc + duoi

        tham_so = []
        if duoi.lower() in (".jpg", ".jpeg"):
            tham_so = [cv2.IMWRITE_JPEG_QUALITY, int(chat_luong)]

        thanh_cong, du_lieu = cv2.imencode(duoi, anh, tham_so)

        if thanh_cong:
            du_lieu.tofile(duong_dan)
            return True

        return False
    except Exception:
        return False


def thu_nho(anh, canh_toi_da=1200):
    """Thu nhỏ ảnh (giữ tỉ lệ) để xem trước nhanh. Ảnh nhỏ hơn thì giữ nguyên."""
    if anh is None:
        return None

    h, w = anh.shape[:2]
    lon_nhat = max(h, w)

    if lon_nhat <= canh_toi_da:
        return anh.copy()

    ti_le = canh_toi_da / lon_nhat
    return cv2.resize(
        anh,
        (max(1, int(w * ti_le)), max(1, int(h * ti_le))),
        interpolation=cv2.INTER_AREA
    )


# ==========================================
# ĐIỀU CHỈNH CƠ BẢN
# ==========================================

def dieu_chinh_anh(anh_goc, do_sang=0, do_tuong_phan=100, gamma=1.0):
    """
    Điều chỉnh độ sáng, độ tương phản và Gamma.

    do_sang: -100 đến 100
    do_tuong_phan: 0 đến 200 (100 là mặc định)
    gamma: 0.1 đến 3.0 (1.0 là mặc định)
    """
    if anh_goc is None:
        return None

    anh = anh_goc.astype(np.float32)

    # 1. Độ tương phản
    he_so_tuong_phan = do_tuong_phan / 100.0
    anh = (anh - 127.5) * he_so_tuong_phan + 127.5

    # 2. Độ sáng
    anh = anh + do_sang

    anh = np.clip(anh, 0, 255).astype(np.uint8)

    # 3. Gamma bằng bảng tra LUT
    gamma = max(float(gamma), 0.01)

    bang_gamma = (
        (np.arange(256) / 255.0) ** (1.0 / gamma) * 255
    ).astype(np.uint8)

    return cv2.LUT(anh, bang_gamma)


def chinh_bao_hoa(anh, phan_tram=100):
    """Điều chỉnh độ bão hòa màu (100 = giữ nguyên)."""
    hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * (phan_tram / 100.0), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def can_bang_histogram(anh, gioi_han=2.0):
    """Cân bằng histogram thích nghi (CLAHE) trên kênh sáng L."""
    lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=gioi_han, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def lam_net_anh(anh, muc=0):
    """Làm nét bằng Unsharp Mask. muc: 0..100."""
    he_so = muc / 50.0
    lam_mo = cv2.GaussianBlur(anh, (0, 0), sigmaX=2)
    return cv2.addWeighted(anh, 1 + he_so, lam_mo, -he_so, 0)


def lam_mo_anh(anh, muc=0):
    """Làm mờ Gaussian. muc: 0..10."""
    k = 2 * int(muc) + 1
    return cv2.GaussianBlur(anh, (k, k), 0)


def khu_nhieu_anh(anh, muc=0):
    """Khử nhiễu giữ biên bằng bilateral filter. muc: 0..10."""
    sigma = 10 * int(muc)
    return cv2.bilateralFilter(anh, 7, sigma, sigma)


def xoay_lat(anh, xoay=0, lat_ngang=False, lat_doc=False):
    """Xoay bội số 90° và lật ảnh."""
    if xoay == 90:
        anh = cv2.rotate(anh, cv2.ROTATE_90_CLOCKWISE)
    elif xoay == 180:
        anh = cv2.rotate(anh, cv2.ROTATE_180)
    elif xoay == 270:
        anh = cv2.rotate(anh, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if lat_ngang:
        anh = cv2.flip(anh, 1)
    if lat_doc:
        anh = cv2.flip(anh, 0)

    return anh


def xu_ly_toan_bo(anh, tham_so):
    """Áp dụng toàn bộ chuỗi xử lý theo dict tham số. Luôn trả về ảnh BGR."""
    if anh is None:
        return None

    tp = {**THAM_SO_MAC_DINH, **tham_so}

    kq = xoay_lat(anh, int(tp["xoay"]), tp["lat_ngang"], tp["lat_doc"])
    kq = dieu_chinh_anh(kq, tp["do_sang"], tp["do_tuong_phan"], tp["gamma"])

    if int(tp["bao_hoa"]) != 100:
        kq = chinh_bao_hoa(kq, tp["bao_hoa"])
    if tp["can_bang"]:
        kq = can_bang_histogram(kq)
    if int(tp["khu_nhieu"]) > 0:
        kq = khu_nhieu_anh(kq, tp["khu_nhieu"])
    if int(tp["lam_mo"]) > 0:
        kq = lam_mo_anh(kq, tp["lam_mo"])
    if int(tp["lam_net"]) > 0:
        kq = lam_net_anh(kq, tp["lam_net"])
    if tp["xam"]:
        kq = cv2.cvtColor(cv2.cvtColor(kq, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if tp["am_ban"]:
        kq = 255 - kq

    return kq


# ==========================================
# HISTOGRAM
# ==========================================

def tinh_histogram(anh):
    """Histogram mức xám của ảnh."""
    anh_xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    histogram = cv2.calcHist([anh_xam], [0], None, [256], [0, 256])
    return histogram.flatten()


def tinh_histogram_mau(anh):
    """Histogram 3 kênh màu, trả về [B, G, R]."""
    return [
        cv2.calcHist([anh], [k], None, [256], [0, 256]).flatten()
        for k in range(3)
    ]


# ==========================================
# PHÁT HIỆN BIÊN
# ==========================================

DANH_SACH_PHUONG_PHAP_BIEN = ["Sobel", "Scharr", "Prewitt", "Laplacian", "Canny"]


def phat_hien_bien_sobel(anh):
    """Phát hiện biên ảnh bằng thuật toán Sobel (giữ lại để tương thích)."""
    anh_xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(anh_xam, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(anh_xam, cv2.CV_64F, 0, 1, ksize=3)
    bien = cv2.magnitude(sobel_x, sobel_y)
    return cv2.convertScaleAbs(bien)


def phat_hien_bien(anh, phuong_phap="Sobel", nguong_thap=0, nguong_cao=150, dao_mau=False):
    """
    Phát hiện biên theo nhiều phương pháp.

    - Sobel / Scharr / Prewitt / Laplacian: nguong_thap là ngưỡng cắt (bỏ biên yếu).
    - Canny: dùng cả nguong_thap và nguong_cao.
    """
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    xam = cv2.GaussianBlur(xam, (3, 3), 0)

    if phuong_phap == "Canny":
        bien = cv2.Canny(xam, nguong_thap, max(nguong_cao, nguong_thap + 1))
    else:
        if phuong_phap == "Sobel":
            gx = cv2.Sobel(xam, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(xam, cv2.CV_64F, 0, 1, ksize=3)
            bien = cv2.magnitude(gx, gy)
        elif phuong_phap == "Scharr":
            gx = cv2.Scharr(xam, cv2.CV_64F, 1, 0)
            gy = cv2.Scharr(xam, cv2.CV_64F, 0, 1)
            bien = cv2.magnitude(gx, gy)
        elif phuong_phap == "Prewitt":
            kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
            gx = cv2.filter2D(xam, cv2.CV_64F, kx)
            gy = cv2.filter2D(xam, cv2.CV_64F, kx.T)
            bien = cv2.magnitude(gx, gy)
        else:  # Laplacian
            bien = np.abs(cv2.Laplacian(xam, cv2.CV_64F, ksize=3))

        bien = cv2.convertScaleAbs(bien)
        # Chuẩn hóa để thấy rõ biên
        if bien.max() > 0:
            bien = cv2.normalize(bien, None, 0, 255, cv2.NORM_MINMAX)
        bien[bien < nguong_thap] = 0

    if dao_mau:
        bien = 255 - bien

    return bien


# ==========================================
# THÔNG TIN ẢNH
# ==========================================

def tinh_thong_tin(anh):
    """Tính các thông số đánh giá ảnh."""
    anh_xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)

    do_sang_tb = float(np.mean(anh_xam))
    do_lech_chuan = float(np.std(anh_xam))

    do_tuong_phan = float(
        np.percentile(anh_xam, 95) - np.percentile(anh_xam, 5)
    )

    chieu_cao, chieu_rong = anh.shape[:2]

    return {
        "chieu_rong": chieu_rong,
        "chieu_cao": chieu_cao,
        "do_sang": do_sang_tb,
        "do_tuong_phan": do_tuong_phan,
        "do_lech_chuan": do_lech_chuan
    }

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
# SO SÁNH HAI ẢNH
# ==========================================

def _chuan_bgr(anh):
    """Đưa ảnh về 3 kênh BGR kiểu uint8 (ảnh xám 2 chiều được mở rộng thành 3 kênh)."""
    if anh.ndim == 2:
        return cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR)
    if anh.shape[2] == 4:
        return cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR)
    if anh.dtype != np.uint8:
        return np.clip(anh, 0, 255).astype(np.uint8)
    return anh


def chuan_hoa_kich_thuoc(anh_a, anh_b):
    """
    Trả về (a, b) là hai ảnh BGR cùng kích thước để so sánh.
    Nếu hai ảnh khác kích thước, ảnh thứ hai được co giãn về kích thước ảnh thứ nhất.
    """
    a, b = _chuan_bgr(anh_a), _chuan_bgr(anh_b)
    if a.shape[:2] != b.shape[:2]:
        co_lai = b.shape[0] > a.shape[0] and b.shape[1] > a.shape[1]
        b = cv2.resize(b, (a.shape[1], a.shape[0]),
                       interpolation=cv2.INTER_AREA if co_lai else cv2.INTER_LINEAR)
    return a, b


def tinh_chi_so_anh(anh):
    """Các chỉ số mô tả một ảnh, dùng để đối chiếu hai ảnh với nhau."""
    bgr = _chuan_bgr(anh)
    xam = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Entropy: lượng thông tin trung bình của mức xám (bit / điểm ảnh)
    h = tinh_histogram(bgr).astype(np.float64)
    p = h / max(1.0, h.sum())
    p = p[p > 0]

    return {
        **tinh_thong_tin(bgr),
        "bao_hoa": float(np.mean(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1])),
        "do_net": float(cv2.Laplacian(xam, cv2.CV_64F).var()),
        "entropy": float(-(p * np.log2(p)).sum()),
    }


def ssim(xam_a, xam_b, cua_so=11, sigma=1.5):
    """
    SSIM (Structural Similarity, Wang và cộng sự - 2004) của hai ảnh mức xám.

    So sánh từng vùng bằng cửa sổ Gaussian 11 x 11, sigma 1,5 như bài báo gốc.
    Giá trị 1 nghĩa là giống hệt, càng gần 0 hai ảnh càng khác biệt.
    Nên gọi trên ảnh xem trước (đã thu nhỏ) để nhanh và đỡ tốn bộ nhớ.
    """
    a = xam_a.astype(np.float64)
    b = xam_b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    def lam_mu(x):
        return cv2.GaussianBlur(x, (cua_so, cua_so), sigma)

    mu_a, mu_b = lam_mu(a), lam_mu(b)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sa = lam_mu(a * a) - mu_a2
    sb = lam_mu(b * b) - mu_b2
    sab = lam_mu(a * b) - mu_ab

    ban_do = ((2.0 * mu_ab + c1) * (2.0 * sab + c2)) / \
             ((mu_a2 + mu_b2 + c1) * (sa + sb + c2))

    # Bỏ viền: vùng rìa phụ thuộc cách xử lý mép ảnh, bài báo gốc cũng không tính
    vien = cua_so // 2
    if ban_do.shape[0] > 2 * vien and ban_do.shape[1] > 2 * vien:
        ban_do = ban_do[vien:-vien, vien:-vien]
    return float(np.mean(ban_do))


def tinh_do_tuong_dong(anh_a, anh_b, nguong_khac=10):
    """
    Các số đo mức độ giống nhau của hai ảnh (nên gọi trên ảnh xem trước).
    Nếu hai ảnh khác kích thước, ảnh thứ hai được co giãn theo ảnh thứ nhất.

    - mae, mse, rmse: sai số trung bình giữa hai ảnh trên cả 3 kênh màu (thang 0..255).
    - psnr: PSNR (dB), càng cao càng giống; trả về inf khi hai ảnh trùng khớp.
    - ssim: độ tương đồng cấu trúc của mức xám, 1 là giống hệt.
    - khac: phần trăm điểm ảnh chênh lệch quá nguong_khac ở ít nhất một kênh màu.
    - giong: độ giống nhau tính theo MAE, 100% là trùng khớp.
    """
    a, b = chuan_hoa_kich_thuoc(anh_a, anh_b)
    lech = cv2.absdiff(a, b)
    mae = float(lech.mean())
    mse = float(cv2.norm(a, b, cv2.NORM_L2) ** 2 / a.size)

    return {
        "mae": mae,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "psnr": float("inf") if mse == 0 else float(10.0 * np.log10(255.0 ** 2 / mse)),
        "ssim": ssim(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY),
                     cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)),
        "khac": float(np.mean(lech.max(axis=2) > nguong_khac) * 100.0),
        "giong": float(100.0 * (1.0 - mae / 255.0)),
    }


def so_sanh_histogram(anh_a, anh_b):
    """
    So sánh histogram mức xám của hai ảnh bằng 3 thước đo của OpenCV.
    Histogram được chuẩn hóa theo số điểm ảnh nên không phụ thuộc kích thước ảnh.

    - tuong_quan: hệ số tương quan, 1 là giống hệt, âm là phân bố sáng tối ngược nhau.
    - giao: phần histogram trùng nhau, 1 là giống hệt.
    - bhattacharyya: khoảng cách, 0 là giống hệt.
    """
    ha, hb = tinh_histogram(_chuan_bgr(anh_a)), tinh_histogram(_chuan_bgr(anh_b))
    ha = (ha / max(1.0, float(ha.sum()))).astype(np.float32)
    hb = (hb / max(1.0, float(hb.sum()))).astype(np.float32)

    kq = {
        "tuong_quan": cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL),
        "giao": cv2.compareHist(ha, hb, cv2.HISTCMP_INTERSECT),
        "bhattacharyya": cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA),
    }
    # Histogram phẳng tuyệt đối làm hệ số tương quan chia cho 0
    if not np.isfinite(kq["tuong_quan"]):
        kq["tuong_quan"] = 1.0 if np.array_equal(ha, hb) else 0.0
    # Làm tròn của số thực có thể đẩy giá trị ra khỏi miền hợp lệ một chút
    kq["tuong_quan"] = float(min(1.0, max(-1.0, kq["tuong_quan"])))
    for k in ("giao", "bhattacharyya"):
        kq[k] = float(min(1.0, max(0.0, kq[k])))
    return kq


def tao_anh_hieu_khac(anh_a, anh_b, phong_dai=4.0, kieu="xam"):
    """
    Ảnh hiệu khác |A - B|, nhân với hệ số phong_dai để thấy rõ chỗ khác biệt.
    kieu = "xam" (nền đen, chỗ khác biệt trắng) hoặc "nhiet" (bản đồ nhiệt: xanh -> đỏ).
    """
    a, b = chuan_hoa_kich_thuoc(anh_a, anh_b)
    nang = cv2.absdiff(a, b).max(axis=2).astype(np.float32) * max(0.0, float(phong_dai))
    nang = np.clip(nang, 0, 255).astype(np.uint8)
    if kieu == "nhiet":
        return cv2.applyColorMap(nang, cv2.COLORMAP_JET)
    return cv2.cvtColor(nang, cv2.COLOR_GRAY2BGR)


def tao_anh_chong_lop(anh_a, anh_b, ty_le_a=0.5):
    """Chồng hai ảnh lên nhau: ty_le_a là tỷ lệ của ảnh A (1.0 = chỉ còn ảnh A)."""
    a, b = chuan_hoa_kich_thuoc(anh_a, anh_b)
    t = min(1.0, max(0.0, float(ty_le_a)))
    return cv2.addWeighted(a, t, b, 1.0 - t, 0)


def tao_anh_chia_doi(anh_a, anh_b, vi_tri=0.5):
    """Ảnh chia đôi: phần trái (đến cột vi_tri, tính từ 0 đến 1) của ảnh A, phần còn lại của ảnh B."""
    a, b = chuan_hoa_kich_thuoc(anh_a, anh_b)
    cot = int(round(min(1.0, max(0.0, float(vi_tri))) * a.shape[1]))
    kq = b.copy()
    kq[:, :cot] = a[:, :cot]
    return kq


def tao_anh_song_song(anh_a, anh_b, khoang=16):
    """Ghép hai ảnh cạnh nhau (A bên trái, B bên phải) cùng chiều cao, cách nhau một dải trắng."""
    a, b = _chuan_bgr(anh_a), _chuan_bgr(anh_b)
    cao = min(a.shape[0], b.shape[0])

    def co_ve(anh):
        if anh.shape[0] == cao:
            return anh
        rong = max(1, int(round(anh.shape[1] * cao / anh.shape[0])))
        return cv2.resize(anh, (rong, cao), interpolation=cv2.INTER_AREA)

    a, b = co_ve(a), co_ve(b)
    dai = np.full((cao, khoang, 3), 255, dtype=np.uint8)
    return np.hstack([a, dai, b])


# ==========================================
# SO SÁNH KẾT QUẢ CÁC THUẬT TOÁN
# ==========================================

def chay_thuat_toan_bien(anh, nguong_thap=50, nguong_cao=150):
    """
    Chạy lần lượt mọi thuật toán phát hiện biên trên cùng một ảnh, cùng một bộ ngưỡng,
    để so sánh kết quả của từng thuật toán với nhau.

    Trả về dict {tên thuật toán: thông số}, mỗi thuật toán gồm:
    - anh: ảnh biên nền đen (điểm biên sáng, chưa đảo màu)
    - so_diem: số điểm ảnh được đánh dấu là biên
    - mat_do: mật độ biên, phần trăm điểm biên trên tổng số điểm ảnh
    - thoi_gian: thời gian chạy tính bằng miligiây. Mỗi thuật toán chạy thử một lần
      để làm ấm bộ đệm rồi mới đo, nên thời gian giữa các thuật toán cùng điều kiện.
    """
    kq = {}
    for ten in DANH_SACH_PHUONG_PHAP_BIEN:
        phat_hien_bien(anh, ten, nguong_thap, nguong_cao)      # lần chạy làm ấm, không đo
        dem = time.perf_counter()
        bien = phat_hien_bien(anh, ten, nguong_thap, nguong_cao)
        thoi_gian = (time.perf_counter() - dem) * 1000.0
        so_diem = int(np.count_nonzero(bien))
        kq[ten] = {
            "anh": bien,
            "so_diem": so_diem,
            "mat_do": so_diem * 100.0 / bien.size,
            "thoi_gian": thoi_gian,
        }
    return kq


def do_trung_bien(bien_a, bien_b):
    """
    Độ trùng khớp giữa hai bản đồ biên: tỷ lệ điểm biên chung của hai ảnh
    (hệ số Dice = 2|A∩B| / (|A|+|B|)), từ 0 (không trùng điểm nào) đến 1 (trùng hoàn toàn).
    Hai bản đồ đều không có điểm biên nào thì coi như trùng khớp hoàn toàn.
    """
    if bien_a is None or bien_b is None or bien_a.shape != bien_b.shape:
        return 0.0
    da, db = bien_a > 0, bien_b > 0
    chung = int(np.count_nonzero(da & db))
    tong = int(np.count_nonzero(da)) + int(np.count_nonzero(db))
    return chung * 2.0 / tong if tong else 1.0


def ghep_anh_thuat_toan(anh_goc, ket_qua, dao_mau=False, rong_o=380):
    """
    Ghép ảnh gốc và kết quả từng thuật toán thành lưới 2 hàng × 3 cột để lưu ra file.
    Mỗi ô có dải nhãn phía trên ghi tên ô, mật độ biên và thời gian chạy (nhãn bằng
    chữ không dấu vì thư viện vẽ chữ trên ảnh không hỗ trợ tiếng Việt).
    dao_mau=True cho ảnh biên nền trắng, như chế độ xem "Nền trắng".
    """
    cao_o = int(round(rong_o * 0.78))
    dai_nhan = 26
    khoang = 10

    cac_o = [("GOC", anh_goc, True)]
    for ten, tt in ket_qua.items():
        nhan = "{}  {:.1f}%  {}ms".format(ten.upper(), tt["mat_do"], max(1, round(tt["thoi_gian"])))
        cac_o.append((nhan, tt["anh"], False))

    def lap_o(nhan, anh, la_goc):
        if not la_goc and dao_mau:
            anh = 255 - anh
        anh = _chuan_bgr(anh)
        ty_le = min(rong_o / anh.shape[1], cao_o / anh.shape[0])
        rong_m = max(1, int(round(anh.shape[1] * ty_le)))
        cao_m = max(1, int(round(anh.shape[0] * ty_le)))
        anh_nho = cv2.resize(anh, (rong_m, cao_m),
                             interpolation=cv2.INTER_AREA if ty_le < 1 else cv2.INTER_LINEAR)
        o = np.full((cao_o, rong_o, 3), 255, dtype=np.uint8)
        y0, x0 = (cao_o - cao_m) // 2, (rong_o - rong_m) // 2
        o[y0:y0 + cao_m, x0:x0 + rong_m] = anh_nho
        dai = np.full((dai_nhan, rong_o, 3), 255, dtype=np.uint8)
        cv2.putText(dai, nhan, (10, dai_nhan - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (40, 40, 40), 1, cv2.LINE_AA)
        return np.vstack([dai, o])

    cac_hang = [lap_o(*o) for o in cac_o]
    dai_ngang = np.full((cao_o + dai_nhan, khoang, 3), 255, dtype=np.uint8)
    hang1 = np.hstack([cac_hang[0], dai_ngang, cac_hang[1], dai_ngang, cac_hang[2]])
    hang2 = np.hstack([cac_hang[3], dai_ngang, cac_hang[4], dai_ngang, cac_hang[5]])
    dai_doc = np.full((khoang, hang1.shape[1], 3), 255, dtype=np.uint8)
    return np.vstack([hang1, dai_doc, hang2])


def danh_gia_chinh_sua(anh_truoc, anh_sau, nguong_thap=50, nguong_cao=150):
    """
    Đánh giá thay đổi giữa ảnh TRƯỚC và SAU chỉnh sửa thông số, dùng bộ tiêu chí của đồ án:
    phân tích histogram (phân bố mức xám) kết hợp phát hiện biên (chi tiết ảnh).

    Cả hai ảnh chạy cùng bộ ngưỡng cho từng thuật toán nên chênh lệch mật độ biên phản ánh
    đúng sự thay đổi chi tiết, không phải do ngưỡng khác nhau.

    Trả về dict:
    - thuat_toan: {tên thuật toán: {bien_truoc, bien_sau, mat_do_truoc, mat_do_sau,
      so_diem_truoc, so_diem_sau, thoi_gian_truoc, thoi_gian_sau}}
    - histogram: {tuong_quan, giao, bhattacharyya} của hai ảnh (mức xám, chuẩn hóa theo số điểm ảnh)
    - do_sang, tuong_phan, do_lech_chuan: (trước, sau) tính từ tinh_thong_tin
    """
    truoc = chay_thuat_toan_bien(anh_truoc, nguong_thap, nguong_cao)
    sau = chay_thuat_toan_bien(anh_sau, nguong_thap, nguong_cao)
    tt_truoc, tt_sau = tinh_thong_tin(anh_truoc), tinh_thong_tin(anh_sau)

    thuat_toan = {}
    for ten in DANH_SACH_PHUONG_PHAP_BIEN:
        thuat_toan[ten] = {
            "bien_truoc": truoc[ten]["anh"], "bien_sau": sau[ten]["anh"],
            "mat_do_truoc": truoc[ten]["mat_do"], "mat_do_sau": sau[ten]["mat_do"],
            "so_diem_truoc": truoc[ten]["so_diem"], "so_diem_sau": sau[ten]["so_diem"],
            "thoi_gian_truoc": truoc[ten]["thoi_gian"], "thoi_gian_sau": sau[ten]["thoi_gian"],
        }
    return {
        "thuat_toan": thuat_toan,
        "histogram": so_sanh_histogram(anh_truoc, anh_sau),
        "do_sang": (tt_truoc["do_sang"], tt_sau["do_sang"]),
        "tuong_phan": (tt_truoc["do_tuong_phan"], tt_sau["do_tuong_phan"]),
        "do_lech_chuan": (tt_truoc["do_lech_chuan"], tt_sau["do_lech_chuan"]),
    }


def ghep_anh_truoc_sau(anh_truoc, anh_sau, ket_qua_truoc, ket_qua_sau, dao_mau=False, rong_o=340):
    """
    Ghép bảng so sánh TRƯỚC/SAU thành 6 hàng × 2 cột để lưu ra file: mỗi hàng một nội dung
    (hàng đầu là ảnh gốc, sau đó là từng thuật toán phát hiện biên), cột trái là ảnh trước
    chỉnh sửa, cột phải là ảnh sau chỉnh sửa.

    ket_qua_truoc/ket_qua_sau là kết quả của chay_thuat_toan_bien trên từng ảnh (cùng bộ ngưỡng).
    Nhãn bằng chữ không dấu vì thư viện vẽ chữ trên ảnh không hỗ trợ tiếng Việt.
    dao_mau=True cho các ô ảnh biên nền trắng (các ô ảnh gốc không bị đảo).
    """
    cao_o = int(round(rong_o * 0.78))
    dai_nhan = 26
    khoang = 10

    cac_hang = [("GOC", anh_truoc, anh_sau, "TRUOC · GOC", "SAU · GOC", True)]
    for ten in DANH_SACH_PHUONG_PHAP_BIEN:
        nhan_t = "TRUOC · {}  {:.1f}%  {}ms".format(
            ten.upper(), ket_qua_truoc[ten]["mat_do"], max(1, round(ket_qua_truoc[ten]["thoi_gian"])))
        nhan_s = "SAU · {}  {:.1f}%  {}ms".format(
            ten.upper(), ket_qua_sau[ten]["mat_do"], max(1, round(ket_qua_sau[ten]["thoi_gian"])))
        cac_hang.append((ten, ket_qua_truoc[ten]["anh"], ket_qua_sau[ten]["anh"], nhan_t, nhan_s, False))

    def lap_o(nhan, anh, la_goc):
        if not la_goc and dao_mau:
            anh = 255 - anh
        anh = _chuan_bgr(anh)
        ty_le = min(rong_o / anh.shape[1], cao_o / anh.shape[0])
        rong_m = max(1, int(round(anh.shape[1] * ty_le)))
        cao_m = max(1, int(round(anh.shape[0] * ty_le)))
        anh_nho = cv2.resize(anh, (rong_m, cao_m),
                             interpolation=cv2.INTER_AREA if ty_le < 1 else cv2.INTER_LINEAR)
        o = np.full((cao_o, rong_o, 3), 255, dtype=np.uint8)
        y0, x0 = (cao_o - cao_m) // 2, (rong_o - rong_m) // 2
        o[y0:y0 + cao_m, x0:x0 + rong_m] = anh_nho
        dai = np.full((dai_nhan, rong_o, 3), 255, dtype=np.uint8)
        cv2.putText(dai, nhan, (10, dai_nhan - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (40, 40, 40), 1, cv2.LINE_AA)
        return np.vstack([dai, o])

    dai_giua = np.full((cao_o + dai_nhan, khoang, 3), 255, dtype=np.uint8)
    cac_o = [np.hstack([lap_o(nhan_t, anh_t, la_goc), dai_giua, lap_o(nhan_s, anh_s, la_goc)])
             for _ten, anh_t, anh_s, nhan_t, nhan_s, la_goc in cac_hang]
    dai_doc = np.full((khoang, cac_o[0].shape[1], 3), 255, dtype=np.uint8)
    ket_qua = cac_o[0]
    for o in cac_o[1:]:
        ket_qua = np.vstack([ket_qua, dai_doc, o])
    return ket_qua