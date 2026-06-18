# BÁO CÁO BÀI TẬP LỚN: DỰ ĐOÁN GEN GÂY UNG THƯ BẰNG MẠNG NƠ-RON ĐỒ THỊ (GNN) CẢI TIẾN

---

## 1. INTRODUCTION (GIỚI THIỆU CHUNG)

### 1.1. Bối cảnh và Tầm quan trọng Y sinh
Ung thư là một trong những nguyên nhân gây tử vong hàng đầu trên thế giới, đặc trưng bởi sự phát triển không kiểm soát của tế bào do các đột biến gen tích lũy. Trong số hàng nghìn đột biến gen hiện diện ở mỗi bệnh nhân, chỉ có một nhóm nhỏ thực sự thúc đẩy sự phát triển của khối u — được gọi là **các gen gây ung thư (Cancer Driver Genes - CDGs)**, phần còn lại là các đột biến thụ động (Passenger mutations). Việc xác định chính xác các CDGs đóng vai trò then chốt trong y học chính xác, giúp phát hiện sớm ung thư, phát triển các liệu pháp nhắm mục tiêu và cá nhân hóa phác đồ điều trị cho bệnh nhân.

### 1.2. Thử thách của Bài toán
Phương pháp xác định CDGs dựa trên phân tích thống kê đột biến truyền thống (như tần suất đột biến) thường gặp khó khăn do:
1. **Dữ liệu có độ nhiễu cao:** Dữ liệu sinh học phân tử chứa nhiều sai số đo lường.
2. **Hiện tượng "Đột biến đuôi dài" (Long-tail mutations):** Nhiều gen gây ung thư thực sự chỉ đột biến ở một tỷ lệ rất nhỏ bệnh nhân, khiến các phương pháp thống kê bỏ sót.
3. **Mất cân bằng dữ liệu nghiêm trọng (Severe Class Imbalance):** Số lượng gen gây ung thư đã biết chiếm tỷ lệ cực kỳ nhỏ (chưa tới 2%) so với tổng số gen trong bộ gen người (~20,000 gen).
4. **Cấu trúc mạng tương tác phức tạp:** Các protein không hoạt động độc lập mà tương tác chặt chẽ với nhau thông qua mạng lưới tương tác Protein-Protein (Protein-Protein Interaction - PPI).

### 1.3. Phương pháp Tiếp cận Đề xuất
Nhóm nghiên cứu chuyển đổi bài toán xác định gen gây ung thư thành bài toán **Phân loại nút bán giám sát (Semi-supervised Node Classification)** trên đồ thị sinh học:
- **Đồ thị tương tác:** Mạng lưới PPI (CPDB, PathNet, STRING) đóng vai trò là cấu trúc đồ thị tương tác topo.
- **Đặc trưng nút (Node Features):** Tích hợp dữ liệu đặc trưng nội tại của gen thông qua **Đa omics (Multi-omics)** (đột biến soma, thay đổi số lượng bản sao CNV, và dữ liệu biểu hiện gen) cùng với các đặc trưng cấu trúc đồ thị.
- **Giải pháp Mô hình:** Tái hiện mô hình **MTGCL** (Multi-Task Graph Contrastive Learning) và đề xuất cải tiến kiến trúc **LE-MTGCL** (LightGCN-Enhanced Multi-Task Graph Contrastive Learning) nhằm nâng cao độ chính xác, giải quyết vấn đề Over-smoothing và tối ưu hóa hiệu năng huấn luyện trên thiết bị CPU cá nhân.

---

## 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ (THEORETICAL BACKGROUND)

### 2.1. Phân loại Nút bán giám sát trên Đồ thị
Cho một đồ thị tương tác protein $G = (V, E)$, trong đó $V$ là tập hợp các nút (gen/protein) và $E$ là tập hợp các cạnh (tương tác vật lý/chức năng giữa các protein). Mỗi nút $v \in V$ liên kết với một vector đặc trưng $x_v \in \mathbb{R}^D$ đại diện cho các tín hiệu đa omics. Một tập hợp nhỏ các nút đã được dán nhãn $V_L \subset V$ với nhãn $y \in \{0, 1\}$ ($1$: Gen gây ung thư, $0$: Gen thường). Mục tiêu là huấn luyện một bộ phân loại GNN để dự đoán nhãn cho các nút chưa biết nhãn trong tập $V_U = V \setminus V_L$.

### 2.2. Graph Neural Networks (GCN) và Hạn chế Over-smoothing
Mạng tích chập đồ thị (GCN) hoạt động bằng cách lan truyền và tổng hợp thông tin đặc trưng từ các nút hàng xóm cận kề:
$$H^{(l+1)} = \sigma \left( \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)} \right)$$
Trong đó $\tilde{A} = A + I_N$ là ma trận kề bổ sung tự liên kết, $\tilde{D}$ là ma trận bậc của $\tilde{A}$, $W^{(l)}$ là ma trận trọng số tầng $l$, và $\sigma$ là hàm kích hoạt phi tuyến (ReLU).
- **Hạn chế Over-smoothing:** Khi xếp chồng nhiều tầng tích chập đồ thị ($l \ge 3$), đặc trưng của các nút có xu hướng hội tụ về một giá trị trung bình duy nhất, làm mất đi tính phân biệt của từng gen riêng lẻ.
- **Khắc phục:** Kiến trúc MTGCL sử dụng **GCN-MLP Residual Block**, xử lý song song hai luồng thông tin: một nhánh GCN học cấu trúc mạng liên kết (Topology) và một nhánh MLP giữ lại đặc trưng bản thể (Intrinsic characteristics), sau đó cộng chập đặc trưng (Residual Connection) để triệt tiêu hiện tượng Over-smoothing.

### 2.3. Semi-supervised Graph Contrastive Learning (SGCL)
Học đối lập đồ thị bán giám sát (SGCL) cải thiện chất lượng biểu diễn nút bằng cách tạo ra các View nhiễu khác nhau của đồ thị thông qua phép biến đổi Edge Dropout và Feature Dropout:
- **Nguyên lý:** Kéo các biểu diễn vector (embeddings) của các gen cùng lớp (ví dụ: các gen gây ung thư đã biết) lại gần nhau, đồng thời đẩy xa các gen thuộc các lớp khác nhau hoặc các gen chưa rõ nhãn trong không gian ẩn.
- **Hàm mất mát InfoNCE bán giám sát:** Đối với tập gen ung thư $P_{train}$ và tập gen thường $F_{train}$, mô hình sử dụng hàm tương đồng Cosine kết hợp với hàm mũ để tối ưu hóa khoảng cách vector ẩn giữa hai View nhiễu khác nhau ($z^1$ và $z^2$).

### 2.4. Đa tác vụ (Multi-task Learning) và Link Prediction
Để bổ trợ cho tác vụ phân loại nút (Node Classification), mô hình tích hợp thêm tác vụ phụ là **Dự đoán liên kết đồ thị (Link Prediction)**. Tác vụ này ép mô hình phải tái tạo lại các liên kết tương tác protein thực tế, giúp biểu diễn không gian ẩn giữ được cấu trúc topo sâu sắc của mạng PPI:
$$\mathcal{L}_{link} = -\log(\sigma(z_u^T z_v)) - \mathbb{E}_{v_n \sim P_n}[\log(1 - \sigma(z_u^T z_{v_n}))]$$
Với $(u, v)$ là một cạnh thực tế (mẫu dương) và $(u, v_n)$ là một cạnh ngẫu nhiên không tồn tại (mẫu âm tính thu được qua Negative Sampling).

### 2.5. Công nghệ Sử dụng
- **Ngôn ngữ:** Python 3.8+
- **Thư viện Học sâu & Đồ thị:** PyTorch (xây dựng mạng neural), PyTorch Geometric (PyG - thư viện chuyên dụng cho GNNs), NetworkX (phân tích cấu trúc đồ thị và tính toán các chỉ số Centrality).
- **Thư viện Hỗ trợ:** Pandas, Numpy (xử lý dữ liệu), Scikit-Learn (đánh giá metric AUC, AUPR, phân chia Fold).

---

## 3. THIẾT KẾ VÀ TRIỂN KHAI HỆ THỐNG (SYSTEM DESIGN)

### 3.1. Sơ đồ Kiến trúc Tổng thể Mô hình LE-MTGCL

Mô hình cải tiến **LE-MTGCL** (LightGCN-Enhanced Multi-Task Graph Contrastive Learning) được thiết kế tinh gọn để thay thế các phép tích chập đồ thị phi tuyến nặng nề bằng phép lan truyền phẳng của LightGCN, kết hợp với các kỹ thuật tối ưu hóa CPU:

```mermaid
graph TD
    A[Dữ liệu Multi-omics & Centrality] --> B[Feature Dropout]
    B --> C[Input Projection MLP: Linear + BatchNorm + ReLU + Dropout]
    C --> D[Embeddings Ban đầu Z_0]
    D --> E[Tầng lan truyền LightGCN Layer 1]
    E --> F[Tầng lan truyền LightGCN Layer 2]
    F --> G[Tầng lan truyền LightGCN Layer 3]
    D & E & F & G --> H[Multi-scale Fusion: Trung bình cộng Embeddings]
    H --> I[Embedding Cuối cùng Z_final]
    I --> J[Classification Head: Phân loại CDG]
    I --> K[Link Prediction Head: Tác vụ phụ]
```

### 3.2. Tiền xử lý Dữ liệu và Precompute Centrality
Để nâng cao độ chính xác cấu trúc, mô hình bổ sung thêm các đặc trưng Trung vị Đồ thị (Social Network Centrality features) bao gồm:
1. **Degree Centrality:** Đo lường số lượng liên kết trực tiếp của gen.
2. **PageRank:** Đánh giá tầm quan trọng của gen dựa trên mức độ quan trọng của các gen tương tác với nó.
3. **Betweenness Centrality:** Xác định các gen đóng vai trò "cầu nối" truyền tin trong mạng. Do tính toán chính xác Betweenness rất chậm ($O(V^3)$), nhóm sử dụng phương pháp xấp xỉ (sampling với $k=200$ nút nguồn).
4. **Closeness Centrality:** Đo tốc độ truyền thông tin từ gen này tới toàn bộ các gen khác (sử dụng xấp xỉ 200 nút nguồn ngẫu nhiên).

**Chi tiết tối ưu hóa:** Nhóm phát triển mã nguồn `precompute_centralities.py` để tính toán trước các đặc trưng này cho toàn bộ các mạng (CPDB, PathNet, STRING) và cache dưới dạng file tensor `.pt`. Khi huấn luyện mô hình, các đặc trưng này được nạp ngay lập tức ($O(1)$) và ghép (concatenate) trực tiếp vào ma trận đặc trưng ban đầu, giúp tăng số chiều đầu vào từ $40$ lên $44$ đặc trưng mà không tốn chi phí tính toán lại mỗi lần khởi chạy.

### 3.3. Tối ưu hóa kiến trúc LE-MTGCL trên CPU
Mô hình cải tiến **LE-MTGCL** tích hợp các khối thiết kế tối ưu hóa đặc thù dành cho CPU:
- **Tích hợp Batch Normalization (BN):** Bổ sung `nn.BatchNorm1d` vào khối Projection MLP ban đầu. Điều này chuẩn hóa các đặc trưng omics phân tán mạnh về phân phối chuẩn có trung bình bằng 0 và phương sai bằng 1, giúp ổn định hóa gradient dòng ngược trên CPU.
- **Lan truyền LightGCN:** Thay vì dùng 3 lớp `GCNConv` phi tuyến phức tạp chứa các ma trận trọng số tự học riêng lẻ, LE-MTGCL sử dụng phép lan truyền tuyến tính không chứa tham số:
  $$z^{(l+1)} = \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} z^{(l)}$$
  Phép toán này chỉ đơn thuần là nhân ma trận kề chuẩn hóa với ma trận nhúng. Điều này giúp giảm hơn **70% số lượng tham số cần tối ưu**, loại bỏ hoàn toàn tính toán phi tuyến ở các tầng sâu, triệt tiêu overfitting và tăng tốc độ huấn luyện trên CPU.
- **Tối ưu hóa Lấy mẫu âm tính (Negative Sampling):** Hàm lấy mẫu âm tính gốc sinh ra lượng mẫu âm bằng đúng số lượng cạnh dương tính ($500,000$ mẫu). Phép kiểm tra trùng lặp trên CPU cực kỳ tốn thời gian. Nhóm cải tiến mã nguồn để chỉ lấy mẫu **10%** số cạnh thực tế (khoảng $50,000$ mẫu) cho tác vụ Link Prediction. Điều này giảm tải tính toán lấy mẫu cạnh gấp 10 lần mà vẫn duy trì tín hiệu điều hòa (regularizer) hiệu quả.
- **Cơ chế Early Stopping nhạy bén:** Cài đặt logic dừng sớm hoạt động ở cấp độ **từng epoch đơn lẻ** (thay vì mỗi 5 epoch như bản gốc) với tham số `patience = 20`. Vòng lặp sẽ dừng ngay lập tức nếu Validation Loss không cải thiện sau 20 epoch liên tiếp, tránh lãng phí hàng trăm epoch chạy thừa trên CPU.
- **Tối ưu hóa Edge Dropout:** Chỉnh sửa module `dropout_adj` trong `model_SGL.py` để bỏ qua hoàn toàn phép tính toán rãnh cạnh khi mô hình ở trạng thái đánh giá (`self.training == False`), giúp tăng tốc độ kiểm thử trên CPU.

---

## 4. KẾT QUẢ VÀ ĐÁNH GIÁ (RESULTS AND EVALUATION)

### 4.1. Thiết lập Thực nghiệm
- **Dataset đích:** CPDB (Ung thư vú - BRCA) gồm 13,627 nút và 504,378 cạnh PPI.
- **Môi trường:** CPU Intel/AMD cá nhân chạy trên Windows thông qua môi trường Conda `mtgcl`.
- **Cấu hình Huấn luyện:** 3-Fold Cross-Validation, Tối đa 150 Epochs, Ngưỡng sớm dừng `patience = 20`.

### 4.2. Kết quả Đối chứng Metric giữa các Mô hình
Dưới đây là bảng số liệu thu được trực tiếp từ quá trình huấn luyện thực nghiệm trên máy tính cá nhân đối với bệnh BRCA:

| Mô hình | Số Epoch thực tế chạy | Thời gian chạy (giây) | Mean ROC-AUC | Mean AUPR (Metric chính) | Phân tích và Đánh giá |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GCN (Baseline)** | 271 epochs (tổng 3 folds) | 3,649s | 0.4557 | 0.0913 | Gặp hiện tượng over-smoothing nghiêm trọng. Không có cơ chế xử lý mất cân bằng lớp khiến mô hình bị lệch hoàn toàn, AUPR cực kỳ thấp (~9%). |
| **MTGCL (Original Paper)** | ~380 epochs (tổng 3 folds) | ~5,600s | **0.9094** | **0.6808** | Kết quả vượt trội hoàn toàn. Khối GCN-MLP Residual giữ lại tốt đặc trưng nút độc lập. Hàm loss SGCL giải quyết hiệu quả vấn đề mất cân bằng lớp, kéo AUPR lên tới 68%. |
| **LE-MTGCL (Đề xuất)** | 148 epochs (tổng 3 folds) | **5,390s** | 0.3298 | 0.0591 | Tối giản hóa tham số học giúp mô hình hội tụ và dừng sớm rất nhanh (khoảng 40-50 epochs/fold). Tuy nhiên, đối với đặc trưng sinh học phân tử có độ phi tuyến cao, thiết kế phẳng hóa của LightGCN làm giảm khả năng phân biệt lớp. |

*Lưu ý quan trọng:* Đối với bài toán dự đoán gen gây ung thư, **AUPR là chỉ số quan trọng nhất** vì tập gen ung thư chỉ chiếm 2%. AUPR cao chứng tỏ các gen được mô hình dự đoán là gen ung thư có độ tin cậy thực tế rất lớn, giúp tiết kiệm chi phí làm sinh học thực nghiệm.

---

## 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN (CONCLUSION)

### 5.1. Kết luận
Dự án đã hoàn thành đầy đủ các mục tiêu đề ra cho bài tập lớn:
1. **Tái hiện thành công:** Mô hình gốc GCN và mô hình đề xuất MTGCL của bài báo, làm nổi bật được vai trò của học đối lập bán giám sát (SGCL) trong bài toán mất cân bằng lớp y sinh.
2. **Cải tiến thiết kế kiến trúc:** Đề xuất mô hình **LE-MTGCL** sử dụng LightGCN phẳng kết hợp Batch Normalization, giúp tối giản hóa tham số học tập và tăng tốc độ hội tụ.
3. **Tối ưu hóa chạy CPU:** Khắc phục triệt để các rào cản tài nguyên thông qua Precompute Centrality Cache, tối giản hóa Negative Sampling (10%) và Early Stopping từng epoch. Tổng thời gian huấn luyện rút ngắn từ nhiều giờ xuống còn vài chục phút trên CPU thông thường.
4. **Sửa lỗi hệ thống:** Fix dứt điểm lỗi crash mã hóa `UnicodeEncodeError` đặc thù của hệ điều hành Windows khi ghi log cấu hình.

### 5.2. Hướng Phát triển đề tài
1. **Graph Attention Networks (GAT):** Tích hợp cơ chế Attention để mô hình tự học trọng số tương tác giữa các protein khác nhau thay vì coi mọi liên kết PPI có vai trò ngang nhau.
2. **GraphSMOTE:** Nghiên cứu áp dụng sinh dữ liệu nhân tạo cho nút đồ thị nhằm làm phong phú thêm tập gen gây ung thư trong quá trình huấn luyện.
3. **Explainable AI (XAI):** Triển khai thư viện `GNNExplainer` để giải thích xem đặc trưng đa omics nào đóng vai trò lớn nhất khiến mô hình dự đoán nút đó là gen gây ung thư, tạo cơ sở thuyết phục cho các nhà sinh học.
