# NovaGear Outdoor — Helpdesk AI Agent (Lab Buổi 1)

**Agentic Engineering · Buổi 1: Nền tảng LLM và Agent**

## 1. Doanh nghiệp hư cấu: NovaGear Outdoor

**NovaGear Outdoor** là cửa hàng thương mại điện tử chuyên cung cấp trang bị dã ngoại, trekking và áo khoác ngoài trời (áo khoác chống nước, balo leo núi, giày trekking, lều cắm trại).

Ý tưởng quy trình Helpdesk AI Agent tham khảo kiến trúc thực tế từ **Sierra** (case study *Fanatics* — tra đơn hàng, đổi size, giải thích chính sách, chuyển nhân viên khi đơn gặp sự cố) và **Gorgias AI Agent 3.0** (phân tách rõ *Intent → Tool/Action → Knowledge → Human Handoff*).

## 2. Năm loại yêu cầu khách hàng hay gửi

| # | Mã ý định (`intent`) | Mô tả yêu cầu khách hàng | Ví dụ câu hỏi |
|---|---|---|---|
| 1 | `order_tracking` | Tra cứu trạng thái đơn hàng, mã vận đơn và ngày giao dự kiến theo mã đơn hoặc SĐT | *"Kiểm tra giúp mình đơn NG-1001 đang ở đâu rồi?"* |
| 2 | `inventory_check` | Kiểm tra tình trạng tồn kho theo tên sản phẩm, size, màu sắc và giá bán | *"Balo TrekLite 35L màu Đen còn hàng không shop?"* |
| 3 | `return_exchange` | Yêu cầu đổi size/màu, đổi hàng lỗi kỹ thuật hoặc hoàn tiền | *"Áo khoác Alpine Pro size M hơi chật, mình muốn đổi sang size L."* |
| 4 | `policy_inquiry` | Hỏi về chính sách bảo hành chống nước, phí vận chuyển, thời hạn đổi trả | *"Shop bảo hành đường ép seam áo khoác trong bao lâu?"* |
| 5 | `complaint_ticket` | Khiếu nại giao hàng chậm, thiếu phụ kiện, hàng hư hại cần nhân viên xử lý | *"Đơn giao thiếu cọc lều, mở phiếu hỗ trợ giúp mình ngay."* |

*(Ngoài 5 nhóm trên, schema còn có nhãn `out_of_scope` cho các yêu cầu ngoài phạm vi chăm sóc khách hàng.)*

## 3. Các thành phần đã xây dựng ở Lab 1

- **Tính năng 1 — Phân loại ý định có cấu trúc (`src/schemas.py`)**: Schema Pydantic `IntentClassification` trích xuất `intent`, `order_id`, `phone`, `product_query`, `reason`; kèm cơ chế `validate + retry` gửi ngược lỗi schema cho model sửa.
- **Tính năng 2 — Hai Tool đọc trên dữ liệu giả JSON (`src/tools.py`)**:
  - `lookup_order(order_id, phone)` đọc từ `data/orders.json`.
  - `check_inventory(product_name, size, color)` đọc từ `data/inventory.json`.
  - Observation trả về dạng JSON gọn, rõ kiểu dữ liệu, kèm gợi ý (`hint`) khi không tìm thấy dữ liệu.
- **Vòng lặp Agent + Ngân sách bước + Bộ phát hiện lặp (`src/agent.py`)**:
  - Xây dựng dựa trên `s1_03` (vòng lặp `for step in range(1, budget + 1)`) và `s1_04` (phát hiện trùng `(tool, args)` hoặc trùng `observation` liên tiếp để dừng sớm và chuyển cho nhân viên thật).
  - Kiểm tra danh sách Tool cho phép (*allowlist*) và validate tham số trước khi thực thi để chặn ảo giác tool.

## 4. Cài đặt và chạy thử

### Cài đặt phụ thuộc
```bash
pip install -r requirements.txt
```

### Chạy mặc định (Offline Mock Model — không cần API key)
```bash
python run_buoi1.py
```
Kết quả trace đầy đủ của 3 câu hỏi mẫu sẽ được in ra màn hình và lưu vào `runs/buoi1.txt`.

### Chạy với Model thật (Local Qwen27B / OpenAI-compatible API)
1. Sao chép `.env.example` thành `.env` và điền thông tin server local Qwen27B của bạn:
   ```env
   LLM_BASE_URL=http://localhost:8000/v1
   LLM_API_KEY=your-local-api-key
   LLM_MODEL=Qwen27B
   ```
2. Chạy kèm cờ `--real`:
   ```bash
   python run_buoi1.py --real --budget 6
   ```

## 5. Cấu trúc thư mục

```text
.
├── README.md
├── .env.example
├── requirements.txt
├── run_buoi1.py
├── data/
│   ├── orders.json
│   └── inventory.json
├── src/
│   ├── schemas.py      # Pydantic schema IntentClassification & bộ phân loại có retry
│   ├── tools.py        # 2 Tool đọc dữ liệu giả JSON + schema OpenAI function calling
│   ├── llm_client.py   # Client thống nhất cho Mock LLM và Local Qwen27B / OpenRouter
│   └── agent.py        # Agent loop, step budget, loop detector & tool allowlist
└── runs/
    └── buoi1.txt       # Output chạy 3 câu hỏi mẫu
```
