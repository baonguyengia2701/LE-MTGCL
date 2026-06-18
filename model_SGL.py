import numpy as np
import pandas as pd
from torch.nn.parameter import Parameter
import torch
import torch.nn.functional as F
import networkx as nx
from torch_geometric.nn import GCNConv, ChebConv, GATConv
from torch_geometric.utils import dropout_adj, negative_sampling, remove_self_loops, add_self_loops
import torch.nn as nn
import math
from torch_geometric.typing import Adj, OptTensor, PairTensor
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_remaining_self_loops, degree

class LightGCNConv(MessagePassing):
    def __init__(self):
        super(LightGCNConv, self).__init__(aggr='add')

    def forward(self, x, edge_index):
        # 1. Add self-loops to the adjacency matrix.
        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.size(0))
        
        # 2. Compute symmetric normalization coefficients.
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        
        # 3. Start propagation.
        return self.propagate(edge_index, x=x, norm=norm)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


# ==============================================================================
# LỚP MÔ HÌNH CHÍNH (MAIN MODEL CLASS) - SGL
# Tích hợp Graph Neural Networks và Semi-supervised Graph Contrastive Learning
# ==============================================================================
class SGL(torch.nn.Module):
    def __init__(self, data, model_used, input_dim: int, hidden_dim: int, output_dim: int, drop_p: float = 0.5, drop_edge_p: float = 0.5, tau: float = 0.5, pe1: float = 0.5, pe2: float = 0.5,
                 pf1: float = 0., pf2: float = 0.):
        """
        Khởi tạo mô hình SGL với các cấu hình kiến trúc khác nhau.
        Tham số:
          - model_used: Chuỗi tên mô hình lựa chọn (ví dụ: 'MTGCL').
          - input_dim: Số lượng đặc trưng đầu vào (kích thước ma trận đặc trưng nút X).
          - hidden_dim: Số kênh ẩn cho lớp thứ nhất.
          - output_dim: Kích thước biểu diễn nhúng đầu ra trước khi phân loại.
          - drop_p: Tỷ lệ dropout cho các đặc trưng.
          - drop_edge_p: Tỷ lệ loại bỏ cạnh ngẫu nhiên trong đồ thị mạng PPI.
          - tau: Siêu tham số nhiệt độ (temperature parameter) trong hàm loss đối lập.
          - pe1, pe2: Tỷ lệ dropout cạnh cho View 1 và View 2 của học đối lập.
          - pf1, pf2: Tỷ lệ dropout đặc trưng cho View 1 và View 2 của học đối lập.
        """
        super(SGL, self).__init__()

        self.drop_p = drop_p
        self.drop_edge_p = drop_edge_p
        self.tau = tau
        self.pe1 = pe1
        self.pe2 = pe2
        self.pf1 = pf1
        self.pf2 = pf2
        self.model = model_used

        # ----------------------------------------------------------------------
        # KHỞI TẠO CÁC LỚP MẠNG THEO TỪNG BASELINE LỰA CHỌN
        # ----------------------------------------------------------------------
        if self.model=='ChebConv' or self.model == 'EMOGI':
            # Kiến trúc sử dụng Tích chập Chebyshev (Chebyshev Spectral Graph Convolution)
            self.conv1 = ChebConv(input_dim, hidden_dim, K=2, normalization='sym')
            self.conv2 = ChebConv(hidden_dim, output_dim, K=2, normalization='sym')
            self.conv3 = ChebConv(output_dim, 1, K=2, normalization='sym')

        elif self.model=='GAT':
            # Kiến trúc Mạng cơ chế chú ý đồ thị (Graph Attention Networks)
            self.add_self_loops = True
            # Sử dụng 3 heads attention để song song chú ý đến các thông tin hàng xóm khác nhau
            self.conv1 = GATConv(input_dim, hidden_dim, heads=3, concat=False, negative_slope=0.01, dropout=0.2, add_self_loops = self.add_self_loops)
            self.conv2 = GATConv(hidden_dim, output_dim, heads=3, concat=False, negative_slope=0.01, dropout=0.2,
                                add_self_loops= self.add_self_loops)
            self.conv3 = GATConv(output_dim, 1, heads=3, concat=False, negative_slope=0.01, dropout=0.2,
                                 add_self_loops= self.add_self_loops)

        elif self.model == 'GCN':
            # Kiến trúc mạng tích chập đồ thị cơ bản (Graph Convolutional Networks)
            self.add_self_loops = True
            self.conv1 = GCNConv(input_dim, hidden_dim, add_self_loops=self.add_self_loops)
            self.conv2 = GCNConv(hidden_dim, output_dim, add_self_loops=self.add_self_loops)
            self.conv3 = GCNConv(output_dim, 1, add_self_loops=self.add_self_loops)

        elif self.model == 'MTGCL':
            # KIẾN TRÚC ĐỀ XUẤT CHÍNH CỦA BÀI BÁO (Multi-Task Graph Contrastive Learning)
            self.add_self_loops = False
            # Khởi tạo các lớp tích chập đồ thị (GCN) để học đặc trưng topo mạng PPI
            self.conv1 = GCNConv(input_dim, hidden_dim, add_self_loops=self.add_self_loops)
            self.conv2 = GCNConv(2*hidden_dim, output_dim, add_self_loops=self.add_self_loops)
            self.conv3 = GCNConv(output_dim, 1, add_self_loops=self.add_self_loops)

            # Khởi tạo các lớp MLP song song (Linear layers) để học đặc trưng bản thể của gen
            self.fc = torch.nn.Linear(input_dim, hidden_dim)
            self.fc1 = torch.nn.Linear(2 * hidden_dim, output_dim)
            self.fc2 = torch.nn.Linear(output_dim, 1)

            # Các lớp ánh xạ đặc trưng dùng riêng cho học đối lập đồ thị (Projection Heads)
            # Giúp chuyển đổi không gian nhúng của gen trước khi tính toán độ tương tương đồng đối lập
            self.fc3 = torch.nn.Linear(output_dim, 2 * output_dim)
            self.fc4 = torch.nn.Linear(2 * output_dim, output_dim)

        elif self.model == 'MTGCL_GAT':
            # Kiến trúc cải tiến của MTGCL thay thế các lớp GCN bằng các lớp Graph Attention (GAT)
            # Giúp đánh trọng số mức độ quan trọng khác nhau giữa các tương tác protein hàng xóm
            self.add_self_loops = False
            self.conv1 = GATConv(input_dim, hidden_dim, heads=2, concat=False, add_self_loops=self.add_self_loops)
            self.conv2 = GATConv(2*hidden_dim, output_dim, heads=2, concat=False, add_self_loops=self.add_self_loops)
            self.conv3 = GATConv(output_dim, 1, heads=2, concat=False, add_self_loops=self.add_self_loops)

            self.fc = torch.nn.Linear(input_dim, hidden_dim)
            self.fc1 = torch.nn.Linear(2 * hidden_dim, output_dim)
            self.fc2 = torch.nn.Linear(output_dim, 1)

            self.fc3 = torch.nn.Linear(output_dim, 2 * output_dim)
            self.fc4 = torch.nn.Linear(2 * output_dim, output_dim)

        elif self.model == 'MLP':
            # Baseline Mạng Perceptron đa tầng thông thường (Bỏ qua hoàn toàn cấu trúc đồ thị PPI)
            self.fc = torch.nn.Linear(input_dim, hidden_dim)
            self.fc1 = torch.nn.Linear(hidden_dim, output_dim)
            self.fc2 = torch.nn.Linear(output_dim, 1)

        elif self.model == 'MTGCN':
            # Baseline mạng GCN đa tác vụ sử dụng tích chập Chebyshev
            self.conv1 = ChebConv(input_dim, hidden_dim, K=2, normalization='sym')
            self.conv2 = ChebConv(hidden_dim, output_dim, K=2, normalization='sym')
            self.conv3 = ChebConv(output_dim, 1, K=2, normalization='sym')

            self.lin1 = torch.nn.Linear(input_dim, output_dim)
            self.lin2 = torch.nn.Linear(input_dim, output_dim)

            # Hai trọng số tự học để điều hòa cân bằng giữa hàm loss phân loại nút và loss dự đoán liên kết đồ thị
            self.c1 = torch.nn.Parameter(torch.Tensor([0.5]))
            self.c2 = torch.nn.Parameter(torch.Tensor([0.5]))

        elif self.model == 'LE_MTGCL':
            # Kiến trúc cải tiến đề xuất LE-MTGCL (LightGCN-Enhanced Multi-Task Graph Contrastive Learning)
            # Khối Projection Head đầu vào kết hợp Batch Normalization & Dropout
            self.input_proj = torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.BatchNorm1d(hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(drop_p)
            )
            # Tầng tích chập LightGCN không chứa tham số học tập phi tuyến
            self.light_gcn = LightGCNConv()
            
            # Tầng tuyến tính dự đoán đầu ra (Classification Head)
            self.cls_head = torch.nn.Linear(hidden_dim, 1)

            # Các tầng chiếu dùng riêng cho học đối lập đồ thị (Projection Heads cho SGCL)
            self.fc3 = torch.nn.Linear(hidden_dim, 2 * output_dim)
            self.fc4 = torch.nn.Linear(2 * output_dim, output_dim)

    # ==============================================================================
    # LAN TRUYỀN TIẾN (FORWARD PASS)
    # ==============================================================================
    def forward(self, data):
        """
        Thực hiện lan truyền tiến qua mạng nơ-ron để lấy dự đoán phân loại gen ung thư.
        """
        if self.model in ['MTGCL', 'MTGCL_GAT']:
            # Lan truyền qua khối GCN-MLP Residual đề xuất
            pre, _ = self.gcn_mlp(data, self.drop_edge_p, self.drop_p)

        elif self.model == 'LE_MTGCL':
            # Lan truyền qua mô hình đề xuất LE-MTGCL
            pre, _ = self.propagate_le_mtgcl(data, self.drop_edge_p, self.drop_p)

        elif self.model == 'MLP':
            # Lan truyền qua mạng MLP thông thường
            pre, _ = self.mlp(data, self.drop_edge_p, self.drop_p)
        else:
            # Lan truyền qua mạng GCN hoặc GAT thông thường
            pre, _ = self.gcn(data, self.drop_edge_p, self.drop_p)

        return pre

    def propagate_le_mtgcl(self, data, p_edge, p_features):
        # 1. Feature Dropout
        x = F.dropout(data.x, p=p_features, training=self.training)
        
        # 2. Input Projection MLP (Batch Norm + Relu + Dropout)
        z = self.input_proj(x)
        
        # 3. Edge Dropout
        if self.training and p_edge > 0:
            edge_index, _ = dropout_adj(data.edge_list, p=p_edge,
                                        force_undirected=True,
                                        num_nodes=data.x.shape[0],
                                        training=True)
        else:
            edge_index = data.edge_list
        
        # 4. LightGCN Propagation (3 layers)
        all_embeddings = [z]
        for _ in range(3):
            z = self.light_gcn(z, edge_index)
            all_embeddings.append(z)
            
        # 5. Layer combination (Multi-scale Fusion)
        z_final = torch.mean(torch.stack(all_embeddings, dim=0), dim=0)
        
        # 6. Classification logits (Output shape [N, 1])
        pre = self.cls_head(z_final)
        
        return pre, z_final

    def LE_MTGCL(self, data, p_edge, p_features):
        pre, z = self.propagate_le_mtgcl(data, p_edge, p_features)
        
        # Tác vụ phụ: Dự đoán liên kết đồ thị (Link Prediction)
        E = data.edge_list
        pos_loss = -torch.log(torch.sigmoid((z[E[0]] * z[E[1]]).sum(dim=1)) + 1e-15).mean()
        
        # Lấy mẫu âm tính ngẫu nhiên (Negative links) - Chỉ lấy 10% số cạnh để tối ưu CPU
        pb, _ = remove_self_loops(data.edge_list)
        pb, _ = add_self_loops(pb)
        num_neg_samples = int(0.1 * data.edge_list.shape[1])
        neg_edge_index = negative_sampling(pb, data.x.shape[0], num_neg_samples)
        
        neg_loss = -torch.log(
            1 - torch.sigmoid((z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=1)) + 1e-15).mean()
            
        r_loss = pos_loss + neg_loss
        return pre, r_loss

    # ==============================================================================
    # HÀM LOSS HỌC ĐỐI LẬP ĐỒ THỊ (GRAPH CONTRASTIVE LOSS CALCULATOR)
    # ==============================================================================
    def sgcl_loss(self, data, train_mask, p_train):
        """
        Tính toán Loss Đối lập Bán giám sát giữa hai View nhiễu của đồ thị.
        """
        # Tạo View 1 & 2 tùy theo loại mô hình đang chạy
        if self.model == 'LE_MTGCL':
            _, z1 = self.propagate_le_mtgcl(data, self.pe1, self.pf1)
            _, z2 = self.propagate_le_mtgcl(data, self.pe2, self.pf2)
        else:
            _, z1 = self.gcn_mlp(data, self.pe1, self.pf1)
            _, z2 = self.gcn_mlp(data, self.pe2, self.pf2)
        
        # Đưa các vector nhúng trung gian z1, z2 qua khối Projection Head (fc3 -> relu -> fc4)
        # để chiếu chúng sang một không gian ẩn tối ưu hơn cho việc đo khoảng cách tương đồng đối lập
        z1 = torch.relu(self.fc3(z1))
        z1 = self.fc4(z1)

        z2 = torch.relu(self.fc3(z2))
        z2 = self.fc4(z2)

        # Tính Loss đối lập InfoNCE bán giám sát hai chiều (Từ View 1 sang View 2 và ngược lại)
        l1 = self.semi_loss_sgcl(z1, z2, data, train_mask, p_train)
        l2 = self.semi_loss_sgcl(z2, z1, data, train_mask, p_train)

        # Lấy trung bình cộng của 2 chiều loss
        l = (l1 + l2) * 0.5
        l = l.mean()
        return l

    # ==============================================================================
    # KHỐI GCN-MLP RESIDUAL BLOCK (Kiến trúc cốt lõi đề xuất)
    # ==============================================================================
    def gcn_mlp(self, data, p_edge, p_features):
        """
        Giải thích cho Thầy:
        Khối này xử lý song song hai nguồn thông tin:
        1. Cấu trúc liên kết mạng sinh học (Topology) được xử lý bởi GCNConv (conv1, conv2, conv3).
        2. Đặc trưng gen nội tại (Intrinsic attributes) được xử lý bởi Linear Layers (fc, fc1, fc2).
        Đầu ra của 2 nhánh được cộng lại với nhau (Residual Connection) để chống hiện tượng Over-smoothing.
        """
        # Áp dụng Dropout Edge ngẫu nhiên trên danh sách cạnh của đồ thị sinh học nhằm tăng tính bền vững của mô hình
        if self.training and p_edge > 0:
            edge_index, _ = dropout_adj(data.edge_list, p=p_edge,
                                            force_undirected=True,
                                            num_nodes=data.x.shape[0],
                                            training=True)
        else:
            edge_index = data.edge_list

        # Áp dụng Dropout Features trên đặc trưng omics đầu vào
        x = F.dropout(data.x[:, :], p=p_features, training=self.training)

        # --- LỚP THỨ NHẤT (Layer 1) ---
        x1 = torch.relu(self.fc(x))                       # Nhánh MLP học đặc trưng nút tự thân
        x2 = torch.relu(self.conv1(x, edge_index))        # Nhánh GCN tích lũy thông tin tương tác hàng xóm
        x3 = torch.cat((x1, x2), 1)                       # Ghép nối (Concatenate) đầu ra hai nhánh (kích thước nhân đôi)
        x4 = F.dropout(x3, p=p_features, training=self.training)

        # --- LỚP THỨ HAI (Layer 2 - Residual Block) ---
        x5 = torch.relu(self.fc1(x4))                     # Nhánh MLP lớp thứ 2
        x6 = torch.relu(self.conv2(x4, edge_index))       # Nhánh GCN lớp thứ 2
        x7 = x5 + x6                                      # Residual Connection (Cộng chập đặc trưng)
        x8 = F.dropout(x7, p=p_features, training=self.training)

        # --- LỚP ĐẦU RA (Output Layer - Dự đoán nhãn gen) ---
        x9 = self.fc2(x8)
        x10 = self.conv3(x8, edge_index)
        pre = x9 + x10                                    # Tổng hợp dự đoán cuối cùng (chưa qua sigmoid)

        return pre, x7  # Trả về điểm số logits dự đoán và vector nhúng trung gian x7 để làm đầu vào cho học đối lập

    # ==============================================================================
    # BASELINE MLP (Chỉ học đặc trưng nút mà không dùng thông tin đồ thị sinh học)
    # ==============================================================================
    def mlp(self,  data, p_edge, p_features):
        x = F.dropout(data.x, p=p_features, training=self.training)
        #x=data.x
        x_1 = torch.relu(self.fc(x))


        x_1 = F.dropout(x_1, p=p_features, training=self.training)

        x_1 = torch.relu(self.fc1(x_1))
        x_2 = F.dropout(x_1, p=p_features, training=self.training)

        pre = self.fc2(x_2)

        return pre, 0

    # ==============================================================================
    # BASELINE GCN (Chỉ học thông tin đồ thị thông thường, dễ bị over-smoothing)
    # ==============================================================================
    def gcn(self,  data, p_edge, p_features):
        #gcn

        x = F.dropout(data.x, p=p_features, training=self.training)
        edge_index = data.edge_list
        x_1 = torch.relu(self.conv1(x, edge_index))
        #x_1 = torch.relu(self.fc(x) + self.conv1(x, edge_index, edge_weight))

        x_1 = F.dropout(x_1, p=p_features, training=self.training)

        #x_2 = torch.relu(self.fc1(x_1) + self.conv2(x_1, edge_index, edge_weight))
        x_2 = torch.relu(self.conv2(x_1, edge_index))

        x_3 = F.dropout(x_2, p=p_features, training=self.training)
        pre = self.conv3(x_3, edge_index)
        #pre = self.fc2(x_3) + self.conv3(x_3, edge_index, edge_weight)

        return pre, x_2

    # ==============================================================================
    # HÀM TÍNH ĐỘ TƯƠNG ĐỒNG COSINE (COSINE SIMILARITY MATRIX GENERATOR)
    # ==============================================================================
    def sim(self, z1, z2):
        """
        Tính toán ma trận tương đồng Cosine giữa tất cả các cặp vector biểu diễn của gen.
        Sử dụng phép nhân ma trận (matrix multiplication) cực kỳ nhanh trên GPU.
        """
        z1 = F.normalize(z1)  # Chuẩn hóa L2 vector nhúng của View 1
        z2 = F.normalize(z2)  # Chuẩn hóa L2 vector nhúng của View 2
        return torch.mm(z1, z2.t())  # Nhân ma trận thu được ma trận tương đồng Cosine

    # ==============================================================================
    # HÀM TÍNH LOSS ĐỐI LẬP CHI TIẾT (SEMI-SUPERVISED GRAPH CONTRASTIVE LOSS)
    # ==============================================================================
    def semi_loss_sgcl(self, z1, z2, data, train_mask, p_train):
        """
        Giải thích thuật toán cho Thầy:
        Đây là phần đóng góp khoa học chính. 
        Mô hình chia các gen làm 3 nhóm trong tập huấn luyện:
          1. p_train_index: Nhóm gen đã biết gây ung thư (Nhãn = 1) -> Tập tích cực (Positive).
          2. f_train_index: Nhóm gen lành tính đã biết (Nhãn = 0) -> Tập tiêu cực (Negative).
          3. rall_train_index: Nhóm gen chưa có nhãn xác định (Unlabeled) ở ngoài tập huấn luyện.
        
        Mục tiêu:
          - Đẩy các gen gây ung thư (p_train_index) lại gần nhau giữa các View khác nhau.
          - Đẩy các gen lành tính (f_train_index) lại gần nhau.
          - Đẩy xa các gen có thuộc tính đối lập nhau và kéo giãn khoảng cách của các gen chưa biết nhãn.
        """
        # Định nghĩa hàm mũ để chuẩn bị tính toán phân phối xác suất đối lập (softmax-like)
        f = lambda x: torch.exp(x / self.tau)
        ff = lambda x: x / self.tau
        
        # Trích xuất chỉ số các gen tích cực (gen ung thư), tiêu cực (gen thường) và chưa dán nhãn
        p_train_index = torch.nonzero(torch.FloatTensor(p_train))[:, 0]
        f_train_index = torch.nonzero(torch.FloatTensor(np.logical_xor(train_mask, p_train.T)))[:, 0]
        rall_train_index = torch.nonzero(~torch.FloatTensor(train_mask).to(bool))[:, 0]

        # Giới hạn số lượng mẫu tiêu cực và không nhãn để tối ưu CPU và tránh tràn bộ nhớ
        if len(f_train_index) > 1000:
            perm = torch.randperm(len(f_train_index))[:1000]
            f_train_index = f_train_index[perm]
        if len(rall_train_index) > 1000:
            perm = torch.randperm(len(rall_train_index))[:1000]
            rall_train_index = rall_train_index[perm]

        # Tính ma trận tương đồng giữa 2 View đối với tập Gen ung thư
        a = self.sim(z1[p_train_index], z2[p_train_index])
        b = self.sim(z1[p_train_index], z1[p_train_index])

        # Tính ma trận tương đồng giữa 2 View đối với tập Gen lành tính
        c = self.sim(z1[f_train_index], z2[f_train_index])
        d = self.sim(z1[f_train_index], z1[f_train_index])

        # Phạt đối lập cho tập gen ung thư: Tăng độ tương đồng giữa các gen ung thư, 
        # đồng thời cực tiểu hóa độ tương đồng với tất cả các gen khác
        p_smi = 1 / (2 * len(p_train_index) - 1) * (ff(a).sum(1) + ff(b).sum(1)- ff(b).diag()) \
                - torch.log(f(self.sim(z1[p_train_index], z1)).sum(1) + f(self.sim(z1[p_train_index], z2)).sum(1) - f(b).diag())

        # Phạt đối lập tương tự cho tập gen lành tính đã biết
        f_smi = 1 / (2 * len(f_train_index) - 1) * (ff(c).sum(1) + ff(d).sum(1) - ff(d).diag())\
                - torch.log(f(self.sim(z1[f_train_index], z1)).sum(1) + f(self.sim(z1[f_train_index], z2)).sum(1) - f(d).diag())

        # Đối với các gen chưa biết nhãn (Unlabeled): Thực hiện so sánh đối lập tự giám sát (Self-supervised)
        # Giữa biểu diễn của chính nó ở View 1 và View 2
        npf_smi = f(self.sim(z1[rall_train_index], z2[rall_train_index])).diag()
        npf_smi_1 = f(self.sim(z1[rall_train_index], z2)).sum(1) + f(self.sim(z1[rall_train_index], z1)).sum(1) - f(
            self.sim(z1[rall_train_index], z1[rall_train_index])).diag()
            
        # Trả về vector chứa tất cả các thành phần loss của cả 3 nhóm để phục vụ tính trung bình cộng
        return -(torch.cat((torch.cat((p_smi, f_smi), 0), torch.log(npf_smi / npf_smi_1)), 0))

    # ==============================================================================
    # PHƯƠNG PHÁP BASELINE ĐA TÁC VỤ (MTGCN BASELINE IMPLEMENTATION)
    # Tích hợp Tác vụ Phân loại gen ung thư và Tác vụ Dự đoán liên kết cạnh đồ thị PPI
    # ==============================================================================
    def MTGCN(self,  data, p_edge, p_features, pb, E):
        """
        Tác vụ phụ: Dự đoán liên kết cạnh đồ thị. Mô hình sẽ cố gắng tối ưu hóa sao cho các nút gen có liên kết thực tế 
        (PPI) sẽ có vector ẩn z tương đồng nhau cao hơn, đồng thời cực tiểu hóa độ tương đồng của các cặp cạnh ngẫu nhiên không có liên kết
        (thực hiện thông qua Lấy mẫu âm tính - negative sampling).
        """
        if self.training and p_edge > 0:
            edge_index, _ = dropout_adj(data.edge_list, p=p_edge,
                                        force_undirected=True,
                                        num_nodes=data.x.size()[0],
                                        training=True)
        else:
            edge_index = data.edge_list

        x0 = F.dropout(data.x[:, :], p=p_features, training=self.training)
        x = torch.relu(self.conv1(x0, edge_index))
        x = F.dropout(x, p=p_features, training=self.training)
        x1 = torch.relu(self.conv2(x, edge_index))

        # Phân nhánh nhúng cho 2 tác vụ
        x = x1 + torch.relu(self.lin1(x0))
        z = x1 + torch.relu(self.lin2(x0))

        # 1. Tính Loss cho liên kết dương tính (Positive link loss)
        pos_loss = -torch.log(torch.sigmoid((z[E[0]] * z[E[1]]).sum(dim=1)) + 1e-15).mean()

        # Lấy mẫu âm tính ngẫu nhiên (Negative links) - Chỉ lấy 10% số cạnh để tối ưu CPU
        num_neg_samples = int(0.1 * data.edge_list.shape[1])
        neg_edge_index = negative_sampling(pb, data.x.shape[0], num_neg_samples)

        # 2. Tính Loss cho liên kết âm tính (Negative link loss)
        neg_loss = -torch.log(
            1 - torch.sigmoid((z[neg_edge_index[0]] * z[neg_edge_index[1]]).sum(dim=1)) + 1e-15).mean()

        # Tổng loss của tác vụ phụ (Link prediction task loss)
        r_loss = pos_loss + neg_loss

        # 3. Tiếp tục lan truyền cho tác vụ chính (Node classification task)
        x = F.dropout(x, p=p_features, training=self.training)
        x = self.conv3(x, edge_index)

        return x, r_loss, self.c1, self.c2