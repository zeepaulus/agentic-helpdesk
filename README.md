# Vietjet Air — Helpdesk AI Agent (Lab Buổi 1)

**Agentic Engineering · Buổi 1: Nền tảng LLM và Agent**

> **Lưu ý dữ liệu:** Toàn bộ lịch bay, giá vé, mã đặt chỗ (PNR), họ tên hành khách và số điện thoại trong repository này đều là **dữ liệu giả lập** phục vụ học tập. Mã đơn đặt vé (PNR) có định dạng `VJ` + 4 ký tự chữ/số (ví dụ: `VJ8A2K`).

---

## 1. Giới thiệu bài toán nghiệp vụ: Vietjet Air Helpdesk

- **Tên hệ thống:** Vietjet Air Helpdesk AI Agent (Mô phỏng)
- **Lĩnh vực:** Hỗ trợ hành khách hàng không tự tra cứu lịch bay, đặt vé mới, kiểm tra mã đặt chỗ PNR, đổi chuyến bay và giải đáp quy định hành lý/thủ tục.
- **Định dạng mã đơn đặt vé (`order_id` / PNR):** `VJ[A-Z0-9]{4}` (6 ký tự, ví dụ: `VJ8A2K`, `VJ5M9P`).

---

## 2. Năm loại yêu cầu khách hàng hay gửi

| # | Mã ý định (`intent`) | Mô tả yêu cầu khách hàng | Ví dụ câu hỏi |
|---|---|---|---|
| 1 | `flight_search` | Tìm chuyến bay, tra giờ khởi hành, giá vé và số ghế trống theo chặng/ngày/hạng vé | *"Tìm giúp mình chuyến bay TP.HCM đi Đà Nẵng ngày 2026-12-19."* |
| 2 | `book_ticket` | Đặt vé máy bay mới trên chuyến còn chỗ và cấp mã đặt chỗ PNR | *"Đặt giúp mình vé TP.HCM đi Đà Nẵng ngày 2026-12-19 hạng Eco cho Phạm Gia Huy, SĐT 0909112233."* |
| 3 | `booking_lookup` | Tra cứu thông tin đơn đặt vé, trạng thái check-in theo mã PNR hoặc SĐT | *"Kiểm tra giúp mình mã đặt chỗ VJ8A2K, SĐT 0901234567."* |
| 4 | `change_ticket` | Đổi vé / đổi chuyến bay cho mã PNR hiện có, tính phí đổi và chênh lệch giá vé | *"Đổi mã đặt chỗ VJ8A2K sang chuyến TP.HCM đi Hà Nội ngày 2026-12-19 hạng Eco."* |
| 5 | `policy_inquiry` | Hỏi chính sách hành lý xách tay/ký gửi, phí đổi/hoàn vé, thủ tục check-in | *"Hạng Deluxe có được miễn phí đổi chuyến và kèm 20kg hành lý không?"* |

*(Ngoài 5 loại trên, hệ thống hỗ trợ nhãn `out_of_scope` cho các câu hỏi nằm ngoài phạm vi hỗ trợ của Vietjet Air.)*

---

## 3. Cấu trúc dự án & Kiến trúc

```text
.
├── data/
│   ├── flights.json         # Dữ liệu chuyến bay & ghế trống giả lập
│   └── bookings.json        # Dữ liệu đơn đặt vé (PNR) giả lập
├── src/
│   ├── __init__.py
│   ├── schemas.py           # Pydantic IntentClassification (intent, order_id, phone) + retry
│   ├── tools.py             # 4 Tool JSON có allowlist (TOOLS) & structured error/hint
│   ├── llm_client.py        # Wrapper cho Mock LLM (offline) và FIT-AI/OpenRouter/OpenAI (--real)
│   └── agent.py             # Agent loop với step budget (s1_03) & loop detector (s1_04)
├── runs/
│   └── buoi1.txt            # Trace kết quả chạy 3 câu hỏi mẫu
├── main.py                  # Entrypoint chuẩn (tương đương run_buoi1.py)
├── run_buoi1.py             # Script CLI chạy 3 kịch bản mẫu hoặc câu hỏi tuỳ chỉnh
├── requirements.txt
├── .env.example
└── .gitignore
```

### Luồng xử lý chính
1. **Phân loại ý định (`classify_intent`):** Dùng Pydantic `IntentClassification` để trích xuất `intent`, `order_id` (mã PNR), `phone` (sử dụng `response_format={"type": "json_schema", ...}` khi gọi API thật kèm fallback tự động). Nếu JSON sai schema, gửi thông báo lỗi Pydantic để retry tối đa 2 lần.
2. **Vòng lặp Agent (`run_helpdesk_agent`):**
   - Kiểm tra tên tool qua allowlist `TOOLS` trước khi thực thi.
   - Giới hạn số bước qua `budget` (mặc định `6`, dừng với `budget_exceeded`).
   - Phát hiện lặp vô hạn qua `max_repeat` (mặc định `2`) trên cặp `(tool_name, sorted_args_json)` (dừng với `loop_detected` và chuyển tổng đài viên Vietjet Air `1900 1886`).

---

## 4. Hướng dẫn cài đặt & chạy

### Cài đặt thư viện
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Chạy chế độ Offline (Mock LLM mặc định — không cần API key)
```powershell
python main.py
# hoặc: python run_buoi1.py
```
Kết quả trace và câu trả lời được in ra terminal và lưu tại `runs/buoi1.txt`.

### Chạy chế độ Real LLM (`--real` với FIT-AI HCMUS `Qwen-27B`)
1. Sao chép `.env.example` thành `.env` và dán `FITAI_API_KEY` của bạn:
   ```env
   FITAI_API_KEY=sk-...
   FITAI_BASE_URL=https://api-fit.hcmus.edu.vn/v1
   VIETJET_MODEL=Qwen-27B
   ```
   *(Hỗ trợ cả `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, hoặc `LLM_API_KEY` / `LLM_BASE_URL` nếu dùng server khác.)*
2. Chạy với cờ `--real`:
   ```powershell
   python main.py --real
   ```
3. Tuỳ chọn chạy câu hỏi bất kỳ hoặc lưu thay đổi đặt/đổi vé xuống file JSON:
   ```powershell
   python main.py --real --question "Tìm chuyến bay SGN đi DAD ngày 2026-12-19"
   python main.py --real --persist
   ```
