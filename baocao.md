# Báo Cáo Trình Bày: Phân Tích và Tái Hiện Mô Hình MTGCL


---

## 1. Dữ liệu (Dataset)

### Mô tả chung
- **Số lượng mẫu:** Bài toán được thử nghiệm trên 3 mạng lưới tương tác gen/protein diện rộng (Pan-cancer) gồm CPDB, PathNet, STRING và 5 bộ dữ liệu đặc thù cho từng loại ung thư (BRCA, COAD, LIHC, PRAD, UCEC). Số lượng gen (node) lên tới hàng chục nghìn cho mỗi mạng.
- **Cách thu thập:** 
  - **Cấu trúc mạng (Edges):** Trích xuất từ các cơ sở dữ liệu tương tác Protein-Protein (PPI).
  - **Đặc trưng nút (Node Features):** Tích hợp từ dữ liệu đa omics (Multi-omics) bao gồm: đột biến soma (somatic mutation), thay đổi số lượng bản sao (copy number variation - CNV), và dữ liệu biểu hiện gen (gene expression).
- **Ý nghĩa:** Việc kết hợp giữa cấu trúc liên kết mạng (ai tương tác với ai) và đặc trưng nội tại của gen (bị đột biến thế nào) giúp mô hình có cái nhìn toàn diện để xác định Gen gây ung thư (Cancer Driver Genes - CDG).

### Format file & Cấu trúc dữ liệu
- **Format:** Dữ liệu được lưu dưới dạng file Python Pickle (`.pkl`), ví dụ `CPDB_pan_cancer.pkl`.
- **Thành phần bên trong:** (Theo định dạng chuẩn của thư viện PyTorch Geometric)
  - `x`: Ma trận đặc trưng của các nút (Kích thước $N \times D$, với $N$ là số gen, $D$ là số đặc trưng).
  - `edge_index`: Ma trận cạnh ($2 \times E$), lưu trữ các cặp gen có tương tác với nhau.
  - `y`: Nhãn của gen ($1$ = Gen ung thư, $0$ = Gen không phải ung thư hoặc chưa biết).
  - `train_mask`, `test_mask`: Mặt nạ boolean chỉ định gen nào dùng để huấn luyện, gen nào để kiểm thử.

---

## 2. Kiến trúc bài báo gốc (MTGCL)

### Sơ đồ kiến trúc tổng quát
*(Lưu ý: Các em chụp và chèn hình ảnh Fig 1 trong bài báo gốc vào slide tại đây)*

Kiến trúc gồm 3 khối module chính:
1. **Module trích xuất đặc trưng song song (Parallel Feature Extraction):** Sử dụng GCN-MLP Residual Block để tránh hiện tượng over-smoothing.
2. **Học đối lập đồ thị bán giám sát (Semi-supervised Graph Contrastive Learning - SGCL):** Kéo các đặc trưng của CDG lại gần nhau trong không gian vector.
3. **Học đa tác vụ (Multi-task Learning Module):** Vừa phân loại CDG, vừa tái tạo lại các cạnh mạng PPI.

### Giải thích & Mã nguồn từng khối

**Khối 1: GCN-MLP Residual Block**
- **Giải thích:** Khối này sử dụng song quyết một lớp GCN (Graph Convolution) để học đặc trưng từ các node hàng xóm và một lớp MLP (Multi-Layer Perceptron) để giữ lại đặc trưng cốt lõi của chính node đó. Kết quả của 2 nhánh được cộng lại với nhau (Residual).
- **Mã nguồn (`model_SGL.py`):**
```python
# Trích xuất từ hàm gcn_mlp của Class SGL
def gcn_mlp(self, x, edge_index):
    # Nhánh GCN: Học từ cấu trúc đồ thị (hàng xóm)
    x1 = F.relu(self.gcn1(x, edge_index))
    x1 = F.dropout(x1, p=self.dropout, training=self.training)
    x1 = self.gcn2(x1, edge_index)
    
    # Nhánh MLP: Học từ đặc trưng bản thân (cá nhân)
    x2 = F.relu(self.mlp1(x))
    x2 = F.dropout(x2, p=self.dropout, training=self.training)
    x2 = self.mlp2(x2)
    
    # Kết hợp (Residual Connection)
    return x1 + x2
```

**Khối 2: SGCL (Semi-supervised Graph Contrastive Learning)**
- **Giải thích:** Module này tính toán ma trận tương đồng (similarity matrix). Mục tiêu của nó là tính Loss sao cho các nút dương tính (gen ung thư có trong nhãn) có vector gần nhau nhất có thể, đồng thời đẩy xa các mẫu âm tính.
- **Mã nguồn (`model_SGL.py`):**
```python
def semi_loss_sgcl(self, z1, z2, p_train, f_train, rall_train):
    # ... (tính toán ma trận tương đồng pos_sim và neg_sim) ...
    # Tính Loss đối lập InfoNCE có giám sát bán phần
    loss = -torch.log(torch.exp(pos_sim) / (
        torch.exp(pos_sim) + torch.exp(neg_sim).sum(dim=-1, keepdim=True)
    ))
    return loss.mean()
```

---

## 3. Thử nghiệm và Đánh giá kết quả

### Thiết lập thử nghiệm
- **Tập dữ liệu:** `CPDB` (Pan-cancer)
- **Thông số:** Do giới hạn thời gian trên thiết bị, nhóm tiến hành chạy thu gọn với số `epoch = 50` (thay vì 1900 như bài báo) và Cross Validation `cv = 2`.

### Kết quả chạy mô hình (Trực tiếp từ Terminal)
- **Lần 1 (Fold 1):** `Test AUC = 0.764` (76.4%), `Test AUPR = 0.554` (55.4%)
- **Lần 2 (Fold 2):** `Test AUC = 0.714` (71.4%), `Test AUPR = 0.583` (58.3%)

**Ghi nhận lỗi trong quá trình thực nghiệm:** Sau khi đánh giá Fold 2, phần mềm văng lỗi `UnicodeEncodeError: 'charmap' codec can't encode character '\u03bb'` khi cố lưu file cấu hình. Nguyên nhân do môi trường Windows không mã hóa được ký tự Hy Lạp $\lambda$ (`lamuta`). 

### Đánh giá & Phân tích Ý nghĩa
- **Về chỉ số AUC (~74% trung bình):** Mô hình có khả năng phân biệt tương đối ổn định giữa gen ung thư và gen thường. Việc chỉ dùng 50 epoch mà đạt AUC > 70% chứng tỏ cấu trúc GCN-MLP học rất nhanh.
- **Về chỉ số AUPR (~57% trung bình):** Đây là thước đo **quan trọng nhất** do dữ liệu vô cùng mất cân bằng (chỉ có ~2% gen là gây ung thư). Mức AUPR xấp xỉ 60% ở các epoch đầu cho thấy mô hình có độ Precision (sự tin cậy) cực cao — tức là khi mô hình báo "đây là gen ung thư", thì độ chính xác là rất lớn.

---

## 4. Đóng góp chính của bài báo gốc

1. **Giải quyết triệt để vấn đề Over-smoothing của GCN:** Các mạng GCN truyền thống khi xếp chồng nhiều lớp sẽ làm các node bị "hoà tan", đặc trưng trở nên giống hệt nhau. MTGCL giải quyết bằng việc tích hợp nhánh MLP song song.
2. **Sáng tạo hàm mất mát SGCL:** Là một trong những công trình tiên phong đưa Graph Contrastive Learning (Học đối lập đồ thị) kết hợp với nhãn (Semi-supervised) vào y sinh. Nó kéo giãn khoảng cách của các lớp bị mất cân bằng.
3. **Kiến trúc đa tác vụ (Multi-task):** Việc ép mô hình vừa phân loại gen, vừa tái tạo các liên kết cạnh (PPI) giúp nó học được cấu trúc topo sâu sắc hơn.

---

## 5. Hạn chế còn tồn tại và Đề xuất cải tiến (Của nhóm)

### Các hạn chế hiện tại trong mã nguồn gốc
1. **Huấn luyện không linh hoạt:** Code sử dụng vòng lặp `epoch` cứng nhắc. Việc chạy đủ 1900 epochs mà không kiểm tra độ dốc hàm loss dễ gây ra tình trạng Overfitting (Học vẹt).
2. **Chưa chuẩn hóa đặc trưng Omics:** Đặc trưng y sinh (như số lần đột biến, biểu hiện gen) có thang đo (scale) rất chênh lệch. Việc đưa thẳng vào MLP mà không có bước Normalization làm gradient dễ bị nhiễu.
3. **Lưu trữ I/O kém tương thích:** Bị crash hệ thống ở môi trường Windows do lỗi Encoding khi log file.

### Đề xuất giải pháp cải tiến (Solution)
1. **Áp dụng kỹ thuật Early Stopping:** Nhóm đề xuất cắt một phần tập Train ra làm tập Validation (10%). Viết thêm logic tính Validation Loss mỗi 10 epoch. Nếu sau `patience = 50` epoch mà loss không cải thiện thì dừng lại sớm.
2. **Tích hợp Batch Normalization (BN):** Bổ sung hàm `nn.BatchNorm1d` vào giữa các lớp Convolution và MLP. Việc chuẩn hóa sẽ giúp mô hình hội tụ nhanh hơn và giảm thiểu sự chênh lệch của các bộ tính năng omics.
3. **Khắc phục lỗi Code:** Chỉnh sửa file `utils.py`, bổ sung tham số `encoding='utf-8'` vào ngữ cảnh `open()` file text để fix dứt điểm lỗi crash hệ thống do ký tự $\lambda$.
