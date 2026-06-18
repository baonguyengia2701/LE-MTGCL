import numpy as np
import pandas as pd
import random
import torch
import torch.nn.functional as F

import time
from model_SGL import SGL
from sklearn import metrics
import pickle
import os
from utils import parse_args, create_train_dir, create_model_dir, write_hyper_params
from torch_geometric.utils import dropout_adj, dropout_adj, negative_sampling, remove_self_loops, add_self_loops

# ==============================================================================
# HÀM HUẤN LUYỆN (TRAIN FUNCTION) - Huấn luyện mô hình trong 1 Epoch
# ==============================================================================
def train(data, train_mask, p_train, used_model):
    """
    Tham số:
      - data: Đồ thị PyTorch Geometric chứa x (đặc trưng nút), edge_list (cấu trúc mạng PPI), y (nhãn gen).
      - train_mask: Mặt nạ Boolean xác định các gen được dùng để train ở fold hiện tại.
      - p_train: Tập các chỉ số gen dương tính (Cancer Driver Genes) được dùng cho học đối lập (SGCL).
      - used_model: Tên mô hình đang chạy (ví dụ: 'MTGCL', 'EMOGI', 'MTGCN', 'GCN', 'GAT', 'MLP').
    """
    model.train()  # Chuyển mô hình sang chế độ huấn luyện (kích hoạt Dropout, Batch Normalization)
    optimizer.zero_grad()  # Reset gradient về 0 trước khi tính gradient mới

    # --- THỦ TỤC HUẤN LUYỆN CHO TỪNG LOẠI MÔ HÌNH ---
    if used_model in ['MTGCL', 'MTGCL_GAT']:
        # Mô hình đề xuất MTGCL hoặc phiên bản Attention MTGCL_GAT
        pre = model(data)  # Lan truyền tiến (Forward pass) để lấy điểm dự đoán cho tất cả các gen
        output = pre[train_mask]  # Lấy kết quả dự đoán của các gen trong tập Train
        Y = data.y[train_mask]  # Lấy nhãn thực tế (1: Gây ung thư, 0: Bình thường) của tập Train
        
        # Tính Loss Học đối lập bán giám sát (Semi-supervised Graph Contrastive Learning Loss)
        gcl = model.sgcl_loss(data, train_mask, p_train)
        
        # Tính Loss Phân loại chính (Sử dụng Cross Entropy nhị phân có sigmoid tích hợp sẵn)
        loss = F.binary_cross_entropy_with_logits(output, Y)
        
        # Tổng Loss = Loss Phân loại + lambda * Loss Học đối lập đồ thị
        # lambda (args.λ) kiểm soát mức độ tác động của học đối lập đồ thị lên quá trình tối ưu
        loss = loss + args.λ * gcl

    elif used_model == 'LE_MTGCL':
        # Mô hình cải tiến LE-MTGCL (LightGCN-Enhanced Multi-Task Graph Contrastive Learning)
        pre, r_loss = model.LE_MTGCL(data, args.dropout_edge, args.dropout)
        output = pre[train_mask]
        Y = data.y[train_mask]
        
        # Tính Loss Học đối lập bán giám sát
        gcl = model.sgcl_loss(data, train_mask, p_train)
        
        # Tính Loss Phân loại chính
        loss = F.binary_cross_entropy_with_logits(output, Y)
        
        # Tổng Loss = Loss Phân loại + λ * Loss Học đối lập + 0.5 * Loss dự đoán liên kết
        loss = loss + args.λ * gcl + 0.5 * r_loss

    elif used_model == 'EMOGI':
        # Baseline EMOGI sử dụng Cross Entropy nhị phân có trọng số để phạt nặng lỗi dự đoán sai gen ung thư
        pre = model(data)
        output = pre[train_mask]
        Y = data.y[train_mask]
        # pos_weight=45.0 có nghĩa là phạt lỗi phân loại sai gen ung thư gấp 45 lần so với gen thường (do dữ liệu mất cân bằng)
        loss = F.binary_cross_entropy_with_logits(output, Y, pos_weight=torch.Tensor([45.0]).to(device))

    elif used_model == 'MTGCN':
        # Baseline học đa tác vụ GCN truyền thống
        # c1, c2 là các tham số tự học (learnable parameters) đại diện cho độ bất định của mỗi tác vụ
        pre, r_loss, c1, c2 = model.MTGCN(data, args.dropout_edge, args.dropout, pb, E)
        output = pre[train_mask]
        Y = data.y[train_mask]
        # Hàm loss đa tác vụ kết hợp tự động điều chỉnh trọng số thông qua c1 và c2
        loss = F.binary_cross_entropy_with_logits(output, Y) / (c1 * c1) + r_loss / (c2 * c2) + 2 * torch.log(c2 * c1)
        
    else:
        # Các mô hình baseline thông thường (GCN, GAT, MLP) chỉ sử dụng Cross Entropy nhị phân
        pre = model(data)
        output = pre[train_mask]
        Y = data.y[train_mask]
        loss = F.binary_cross_entropy_with_logits(output, Y)

    print(f'train loss {loss}')  # In loss của epoch hiện tại ra terminal để theo dõi
    loss.backward()  # Lan truyền ngược (Backpropagation) để tính toán gradient
    optimizer.step()  # Cập nhật trọng số của mô hình dựa trên gradient vừa tính


# ==============================================================================
# HÀM ĐÁNH GIÁ (TEST FUNCTION) - Đánh giá mô hình trên tập kiểm thử
# ==============================================================================
def test(data, test_mask, used_model):
    """
    Đánh giá mô hình trên tập kiểm thử (Test set).
    """
    model.eval()  # Chuyển mô hình sang chế độ đánh giá (tắt Dropout, khóa Batch Normalization)
    with torch.no_grad():  # Không tính toán gradient để tiết kiệm bộ nhớ và tăng tốc độ
        if used_model == 'MTGCN':
            pre, r_loss, c1, c2 = model.MTGCN(data, args.dropout_edge, args.dropout, pb, E)
        else:
            pre = model(data)
            
        output = pre[test_mask]  # Lấy dự đoán của mô hình trên tập Test
        Y = data.y[test_mask]  # Nhãn thực tế của tập Test
        
        # Tính toán các chỉ số chất lượng: AUC (diện tích dưới đường cong ROC) và AUPR (diện tích dưới đường cong Precision-Recall)
        auc, aupr = quality_index(output, Y)
    return auc, aupr, pre


# ==============================================================================
# HÀM ĐÁNH GIÁ VALIDATION (EVAL VAL FUNCTION) - Cho Early Stopping
# ==============================================================================
def eval_val(data, val_mask, used_model):
    model.eval()
    with torch.no_grad():
        if used_model == 'MTGCN':
            pre, r_loss, c1, c2 = model.MTGCN(data, args.dropout_edge, args.dropout, pb, E)
        elif used_model == 'LE_MTGCL':
            pre, r_loss = model.LE_MTGCL(data, args.dropout_edge, args.dropout)
        else:
            pre = model(data)
            
        output = pre[val_mask]
        Y = data.y[val_mask]
        loss = F.binary_cross_entropy_with_logits(output, Y)
    return loss.item()


# ==============================================================================
# HÀM PHÂN CHIA TRAIN/VAL CHO EARLY STOPPING
# ==============================================================================
def split_train_val(tr_mask, val_ratio=0.1, seed=42):
    # Lấy chỉ số các nút True trong tr_mask (numpy array)
    tr_indices = np.nonzero(tr_mask)[0]
    
    # Tráo ngẫu nhiên
    np.random.seed(seed)
    np.random.shuffle(tr_indices)
    
    val_size = int(len(tr_indices) * val_ratio)
    val_indices = tr_indices[:val_size]
    sub_train_indices = tr_indices[val_size:]
    
    # Tạo mask boolean mới dưới dạng numpy array
    sub_train_mask = np.zeros_like(tr_mask, dtype=bool)
    sub_train_mask[sub_train_indices] = True
    
    val_mask = np.zeros_like(tr_mask, dtype=bool)
    val_mask[val_indices] = True
    
    return sub_train_mask, val_mask


# ==============================================================================
# HÀM TÍNH TOÁN CHỈ SỐ CHẤT LƯỢNG (METRICS CALCULATION)
# ==============================================================================
def quality_index(output, Y):
    """
    Tính toán AUC (ROC-AUC) và AUPR (Precision-Recall AUC).
    Tại sao AUPR lại quan trọng nhất ở đây? Vì tập dữ liệu cực kỳ mất cân bằng (gen ung thư chỉ chiếm ~2%).
    AUC có thể bị thổi phồng bởi số lượng lớn mẫu âm tính thực tế (gen lành tính), trong khi AUPR tập trung vào độ chính xác
    của việc tìm ra các mẫu dương tính thực sự (gen ung thư).
    """
    pred = torch.sigmoid(output).cpu().detach().numpy()  # Đi qua hàm Sigmoid để chuyển điểm logits thành xác suất [0, 1]
    Yn = Y.cpu().numpy()

    # Tính toán AUPR (Area Under Precision-Recall Curve)
    precision, recall, _thresholds = metrics.precision_recall_curve(Yn, pred)
    aupr = metrics.auc(recall, precision)

    # Tính toán ROC-AUC (Area Under Receiver Operating Characteristic Curve)
    auc = metrics.roc_auc_score(Yn, pred)

    return auc, aupr


# ==============================================================================
# PHẦN KHỞI CHẠY VÀ CÀI ĐẶT THAM SỐ (INITIALIZATION & CONFIGURATION)
# ==============================================================================
args = parse_args()  # Đọc tham số truyền vào từ dòng lệnh hoặc file utils.py
device = torch.device(args.device if torch.cuda.is_available() else 'cpu')  # Dùng GPU nếu có, không thì dùng CPU

# Cài đặt seed ngẫu nhiên để đảm bảo tính tái lập (Reproducibility) của kết quả thực nghiệm
seed = args.seed
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)
torch.cuda.manual_seed_all(seed)

EPOCH = args.epochs  # Số lượng epoch huấn luyện (mặc định của tác giả là 1900)
cv_num = args.cv_runs  # Số lượng Fold trong Cross-validation (mặc định là 5-fold)
num = args.num  # Số lần lặp lại toàn bộ quá trình Cross-validation (mặc định là 10 lần độc lập để lấy trung bình thống kê)

# Khởi tạo các ma trận lưu trữ kết quả AUC và AUPR của từng lượt chạy
AUC = np.zeros(shape=(num, cv_num))
AUPR = np.zeros(shape=(num, cv_num))

# Tải dữ liệu đồ thị sinh học đa omics
cancer = args.cancer
if cancer in ['BRCA', 'LIHC', 'COAD', 'PRAD', 'UCEC']:
    # Đồ thị sinh học cho từng loại ung thư cụ thể
    data = torch.load('./data/data_paper/CPDB_' + cancer + '_cancer.pkl', map_location='cpu')
else:
    # Đồ thị sinh học Pan-cancer (toàn ung thư) mặc định (ví dụ CPDB, STRING, PathNet)
    data = torch.load('./data/data_paper/' + cancer + '_pan_cancer.pkl', map_location='cpu')

# ==============================================================================
# XỬ LÝ ĐẶC TRƯNG ĐỘT BIẾN SINH HỌC (MUTATION TYPE FEATURES VERIFICATION)
# ==============================================================================
mtf_type = args.mtf_type  # Tham số kiểm tra tầm quan trọng của từng nhóm đột biến cụ thể

if mtf_type:
    # Định nghĩa các nhóm đặc trưng đột biến sinh học
    # - Silent: Đột biến câm (không làm thay đổi axit amin của protein)
    # - Missense: Đột biến sai nghĩa (thay đổi axit amin, có thể làm thay đổi chức năng protein)
    # - LOF (Loss-of-Function): Đột biến mất chức năng (như dịch khung, đột biến vô nghĩa)
    # - Splicing: Đột biến tại vùng ghép nối exon/intron
    # - Polyphen2_score: Điểm số dự đoán mức độ phá hủy cấu trúc protein của đột biến
    # - Compound: Các đột biến phức hợp khác
    mtf = {
        'Silent': {'Silent/kb'},
        'Missense': {'TotMissense', 'Missense/kb', 'Missense/silent', 'Missense/benign', 'Missense/tot', 'MissenseEntr',
                     'HiMisFreq'},
        'LOF': {'TotLOF', 'LOF/kb', 'LOF/silent', 'LOF/benign', 'LOF/tot', 'FSEntr', 'HiFSFreq',
                'NonsenseEntr', 'HiNonsenseFreq'},
        'Splicing': {'TotSplicing', 'Splicing/silent', 'Splicing/benign', 'Splicing/tot', 'SplicEntr', 'HiSplicFreq'},
        'Polyphen2_score': {'Hifi/Lofi', 'Hifi/benign', 'avgPolyphen2', 'Mifi/kb', 'Damaging/kb',
                            'Damaging/benign', 'Damaging/Lofi', 'TotMifi'},
        'Compound': {'Compound/benign', 'Compound/kB', 'Nonstop/kb', 'Inframe/kb', 'Complex/kb'}
    }
    
    # Chuyển đặc trưng nút ban đầu thành bảng dữ liệu Pandas DataFrame để dễ lọc cột đặc trưng
    features = pd.DataFrame(data.x.numpy(), columns=data.features_name)
    
    # Lọc và ghép đặc trưng: Giữ lại 48 đặc trưng nền tảng ban đầu, 
    # và ghép thêm các đặc trưng thuộc nhóm đột biến đang muốn kiểm tra (ví dụ: chỉ giữ lại đột biến Missense để xem tác động của nó)
    data.x = torch.cat((data.x[:, :48], torch.tensor(features.loc[:, mtf[mtf_type]].values).type(torch.FloatTensor)),
                       dim=1)

# --- TẢI VÀ BỔ SUNG ĐẶC TRƯNG CENTRALITY TỪ MẠNG XÃ HỘI ---
if 'STRING' in cancer:
    net_name = 'STRING'
elif 'PathNet' in cancer:
    net_name = 'PathNet'
else:
    net_name = 'CPDB'

centrality_file = f'./data/centrality_cache/{net_name}_centrality.pt'
if os.path.exists(centrality_file):
    print(f"-> Loading centrality features from {centrality_file}")
    centrality_feats = torch.load(centrality_file, map_location='cpu')
    data.x = torch.cat((data.x, centrality_feats), dim=1)
    print(f"-> Centrality features appended. New input feature dimension: {data.x.shape[1]}")
else:
    print(f"-> Warning: Centrality cache file {centrality_file} not found. Running without centrality features.")

# Đưa toàn bộ đồ thị sinh học lên thiết bị tính toán (GPU hoặc CPU)
data = data.to(device)
k_sets = data.k_sets  # Tập hợp các chỉ số phân chia dữ liệu Train/Test cho từng fold và từng lượt chạy độc lập

# Thiết lập cho mô hình baseline MTGCN (nếu dùng)
if args.model == 'MTGCN':
    pb, _ = remove_self_loops(data.edge_list)
    pb, _ = add_self_loops(pb)
    E = data.edge_list

# ==============================================================================
# VÒNG LẶP HUẤN LUYỆN CHÍNH (MAIN TRAINING & VALIDATION LOOPS)
# ==============================================================================
if __name__ == '__main__':
    time_start = time.time()
    for i in range(num):  # Lặp qua 'num' lần chạy độc lập
        root_dir = './result/'
        num_path = create_train_dir(root_dir, i)

        for cv_run in range(cv_num):  # Lặp qua từng Fold trong Cross-validation (ví dụ 5-fold)
            print(f"Run {i}, Fold {cv_run}")
            epoch_list = []
            epoch_list_auc = []
            pre_all = []
            
            # p_train: gen dương tính dùng cho học đối lập đồ thị.
            # tr_mask, te_mask: mặt nạ phân chia gen huấn luyện và gen kiểm thử cho fold hiện tại.
            p_train, p_test, tr_mask, te_mask = k_sets[i][cv_run]
            p_train = p_train.squeeze()
            p_test = p_test.squeeze()
            tr_mask = tr_mask.squeeze()
            te_mask = te_mask.squeeze()
            cv_path = create_model_dir(num_path, cv_run)
            
            # Khởi tạo mô hình SGL (Semi-supervised Graph Contrastive Learning)
            # Truyền các siêu tham số: kích thước đặc trưng đầu vào (input_dim), số chiều ẩn (hidden_dim), số lớp ra (output_dim), 
            # và các tham số nhiễu đồ thị (pe1, pe2, pf1, pf2) phục vụ học đối lập.
            model = SGL(data, model_used=args.model, input_dim=data.x.shape[1], hidden_dim=args.hidden_dims[0], output_dim=args.hidden_dims[1],
                        drop_p=args.dropout, drop_edge_p=args.dropout_edge,
                        tau=args.tau, pe1=args.pe1, pe2=args.pe2, pf1=args.pf1, pf2=args.pf2).to(device)
            
            # Khởi tạo bộ tối ưu Adam với tỷ lệ học (lr) và hệ số phạt trọng số (weight decay / l2 regularization)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)

            # Phân chia train/val phục vụ Early Stopping
            sub_train_mask, val_mask = split_train_val(tr_mask, val_ratio=0.1, seed=seed)
            p_sub_train = p_train * sub_train_mask

            patience = 20
            best_val_loss = float('inf')
            patience_counter = 0
            best_model_state = None
            import copy

            # Huấn luyện mô hình qua các Epoch
            for epoch in range(0, EPOCH):
                train(data, sub_train_mask, p_sub_train, args.model)
                
                # Đánh giá validation loss ở mỗi epoch để tối ưu dừng sớm nhanh chóng trên CPU
                val_loss = eval_val(data, val_mask, args.model)
                print(f"Epoch {epoch} - Val Loss: {val_loss:.4f}")
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = copy.deepcopy(model.state_dict())
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping triggered at epoch {epoch}!")
                        break

            # Load lại mô hình tốt nhất trước khi đánh giá
            if best_model_state is not None:
                model.load_state_dict(best_model_state)

            # Lưu trọng số của mô hình đã huấn luyện xong xuống file Pickle (.pkl)
            torch.save(model, cv_path + 'model' + '_' + str(cv_run) + '.pkl')
            
            # Đánh giá hiệu năng mô hình trên tập kiểm thử (Test set) của Fold này
            auc, aupr, x = test(data, te_mask, args.model)
            print(f' test auc {auc}, test aupr {aupr}')
            
            # Lưu trữ kết quả
            AUC[i][cv_run] = auc
            AUPR[i][cv_run] = aupr

            # Lưu các giá trị dự đoán (xác suất gây ung thư của từng gen) vào file văn bản để phục vụ phân tích sau này
            pred = torch.sigmoid(x).cpu().detach().numpy()
            pd.DataFrame(pred).to_csv(cv_path + 'predict' + '_' + str(cv_run) + '.txt')

    # In ra các thông số thống kê hiệu năng trung bình cuối cùng
    print("Total execution time (s):", time.time() - time_start)
    print("Mean ROC-AUC:", AUC.mean())
    print("ROC-AUC Std:", AUC.mean(1).std())
    print("Mean AUPR (Most Important!):", AUPR.mean())
    print("AUPR Std:", AUPR.mean(1).std())

    # Lưu trữ vĩnh viễn các kết quả AUC và AUPR vào các file pickle
    with open('result/auc.pkl', 'wb') as fo:
        pickle.dump(AUC, fo)
    with open('result/au_pr.pkl', 'wb') as fo:
        pickle.dump(AUPR, fo)

    # Ghi lại toàn bộ các siêu tham số huấn luyện vào đĩa để đảm bảo tính minh bạch và dễ dàng so sánh
    write_hyper_params(vars(args), os.path.join('./result/', 'hyper_params.txt'))

