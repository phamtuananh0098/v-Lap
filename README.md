# 🎬 v-Lap V1.1 — Local AI Video & Photo Culling, Color Grading & NLE Round-Trip Studio

> Mã nguồn mở (Open-Source, MIT License) chạy **100% Local AI trên máy tính Windows (GPU NVIDIA CUDA / CPU)** — lấy cảm hứng từ [PickLab](https://github.com/ngocvu13120/PickLab), mở rộng chuyên sâu cho **Editor, Colorist & Photographer**.

---

## ✨ Tính năng nổi bật

### 1. Lọc Source Video thông minh bằng Local AI & Nhận diện Camera Profile
- **Nhận diện toàn bộ Camera Color Profile**: `S-Log3 / S-Log2`, `C-Log3 / C-Log2 / C-Log`, `D-Log / D-Log M`, `V-Log`, `N-Log`, `F-Log2 / F-Log`, `Apple Log`, `ARRI LogC`, `REDLog3G10`, `BMD Film`, `GP-Log`, `HLG`, `PQ/HDR10`, `Rec.709`, hỗ trợ đọc sidecar `*M01.XML` của Sony & phân tích biểu đồ màu tự động.
- **Đánh giá kỹ thuật & Thẩm mỹ Local AI**: OpenCLIP + LAION Aesthetic v2, tìm kiếm ngữ nghĩa Tiếng Việt/Anh, MediaPipe Face & biểu cảm, Optical Flow đo rung tay (tách pan mượt vs rung), phát hiện out nét / cháy sáng / tối / khung đen / khung đứng, tùy chọn chấm lại bằng **Ollama VLM**.
- **Nhận diện Âm thanh & Convert Mono → Stereo ngay trong app**: tự đo `L dB / R dB`, phát hiện clip **Mono (1ch)**, **Lệch Trái (L-Only)**, **Lệch Phải (R-Only)**, hỗ trợ chuyển sang **Balanced Stereo** hoặc **Spatial Stereo** (tùy chọn chuẩn hóa `-16 LUFS`) với **`-c:v copy` giữ nguyên 100% chất lượng video gốc**.

### 2. Sắp xếp, Cắt sửa trực tiếp, Chấm sao & Feedback + Đồng bộ NLE 2 chiều
- Đặt điểm cắt **`In / Out`**, bàn **Sắp xếp & Dựng cắt (Storyboard Timeline)** kéo thả đổi thứ tự, render trực tiếp hoặc cắt Lossless bằng FFmpeg.
- Chấm điểm **1–5 sao**, **Ghi chú** và **Feedback gắn mốc thời gian** (click nhảy tới đúng giây).
- **Đồng bộ 2 chiều Premiere Pro 2022+ ↔ DaVinci Resolve 19+**: xuất FCP7 XML (linked V1 + Stereo A1/A2, Profile Bins, Color Markers), FCPXML 1.11, Resolve RCM v2 Input Color Space CSV, cài Utility Script 1-click và tự Relink file đã chỉnh màu.

### 3. Chỉnh màu Capture One Pro, 19 Màu Film Máy Ảnh, Fake Màu AI & Bộ Sưu Tập LUT
- **Khoa học màu chuẩn Linear Light + Perceptual OKLab/OKLCH**: giữ màu đen sâu & sạch (chống bệt/loang màu vùng tối), không lệch sắc tố khi tăng bão hòa/độ sáng.
- **Đầy đủ 10 nhóm thông số Capture One Pro**: White Balance, Exposure, HDR, Levels, Curve, Color Editor (8 màu + Skin Tone), 3-Way Color Balance Wheels, Black & White 6 kênh, Clarity/Structure/Dehaze/Vignette, Refine (Sharpening, NR, Film Grain).
- **19 công thức giả lập màu Film máy ảnh**: `XT4`, `XT30`, `DSCT1`, `C5050ZOOM`, `F30`, `SD1200IS`, `M MONOCHROM`, `X100V`, `XPRO3`, `ONESTEP2`, `XA2`, `T3`, `MJUI1`, `SQ6`, `MINI8`, `SLR690`, `FUNSAVER`, `AE1`, `PENEE3`.
- **Fake Màu AI** (MKL 3D, Hybrid, Deep 3D IDT, Reinhard) theo ảnh/video mẫu đẹp & **Bộ sưu tập LUT/Preset cá nhân** phân loại theo thư mục (`.cube`, `.3dl`, `.xmp`, `.costyle`, `.json`).
- **Xuất & Cài 1-Click** sang **Lightroom / Camera Raw (`.xmp`)**, **Capture One (`.costyle`)**, **Photoshop (`.cube + .jsx`)**, **Premiere Pro** và **DaVinci Resolve**.

### 4. Studio Ảnh Hàng Loạt (37 định dạng RAW/HEIC), Zoom 800%, Xoay 90° & AI Upscale 2x/4x
- Mở hàng loạt ảnh điện thoại (`.heic`, `.heif`, `.avif`, `.jpg`, `.png`, `.webp`) và toàn bộ **Camera RAW** (`.arw`, `.cr2`, `.cr3`, `.nef`, `.raf`, `.dng`, `.rw2`, `.orf`, `.iiq`, `.3fr`...).
- 3 chế độ xem **Lưới / Ngang / Dọc**, **Zoom In/Out tới 800% + Pan** soi chi tiết trước & sau chỉnh màu, **Xoay 90° / 180°**.
- **Local AI Upscaler 2x / 4x (Real-ESRGAN CUDA FP16 + Tiling)**: phóng đại siêu nét 2× / 4× trực tiếp trên GPU mà không tràn VRAM.
- **Kéo thả trực tiếp (Drag & Drop)** file Video / Ảnh / LUT / Thư mục từ Windows Explorer vào app — nạp tăng cường tức thì, không phải quét lại thư mục.

### 5. Tự động kiểm tra & Cập nhật bản mới qua GitHub Releases
- App tự động kiểm tra phiên bản mới từ **GitHub Releases** (hoặc nhấn nút **`🔄 Cập nhật`** trên thanh tiêu đề).
- Khi có bản cập nhật mới, app hiển thị thông báo, Release Notes chi tiết, tải bộ cài đặt kèm kiểm tra toàn vẹn `SHA-256`, và cho phép **cài đặt nâng cấp trực tiếp chỉ với 1 nút bấm**.

---

## 💻 Cài đặt nhanh (Windows x64)

### Cách 1: Dùng bộ cài `.exe` (Khuyên dùng)
1. Tải toàn bộ các file trong trang **GitHub Releases** mới nhất (`v-Lap_V1.1_Setup_Windows_x64.exe` và các file `*.bin` đi kèm vào cùng một thư mục).
2. Chạy `v-Lap_V1.1_Setup_Windows_x64.exe` và làm theo hướng dẫn.

### Cách 2: Chạy từ mã nguồn Python (3.11)
```powershell
git clone https://github.com/phamtuananh0098/v-Lap.git
cd v-Lap
py -3.11 -m venv .venv
.\.venv\Scripts\activate
# Cài PyTorch CUDA 12.1 (nếu có GPU NVIDIA) hoặc bản CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python main.py
```

---

## 🚀 Hướng dẫn chia sẻ lên GitHub & Phát hành bản cập nhật (Auto-Update)

1. **Cấu hình tên kho GitHub của bạn**:
   - Mở [core/version.py](core/version.py) — mặc định đã trỏ sẵn `DEFAULT_GITHUB_REPO = "phamtuananh0098/v-Lap"` (hoặc nhập trực tiếp trong app tại **`🔄 Cập nhật`** / **`⚙ Cài đặt`**).
2. **Đẩy mã nguồn lên GitHub**:
   ```powershell
   git init
   git add .
   git commit -m "Initial open-source release v-Lap V1.1.0"
   git branch -M main
   git remote add origin https://github.com/phamtuananh0098/v-Lap.git
   git push -u origin main
   ```
3. **Khi phát hành phiên bản mới (VD: `1.2.0`)**:
   - Cập nhật `APP_VERSION = "1.2.0"` trong `core/version.py` và `MyAppVersion "1.2.0"` trong `packaging/installer_windows.iss`.
   - Chạy `powershell -ExecutionPolicy Bypass -File packaging\build_vlap_v1_1.ps1` để đóng gói bản `.exe` mới + file `.sha256` trong thư mục `release/`.
   - Tạo **GitHub Release** mới với tag `v1.2.0`, ghi chú tính năng mới, và **đính kèm toàn bộ các file trong `release/`** (`*.exe`, `*.bin`, `*.sha256`).
   - Tất cả người dùng đang cài `v-Lap` sẽ tự động nhận thông báo có bản mới `v1.2.0`, tải về và cài đặt cập nhật ngay trong app!

---

## 📜 Giấy phép
Phát hành theo giấy phép **MIT License** — tự do sử dụng, chỉnh sửa và đóng góp cộng đồng.
