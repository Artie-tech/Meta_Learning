import os
import glob
import scipy.io
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.nn.utils import spectral_norm 

# ================= 配置区域 =================
INPUT_DIM = 20   
OUTPUT_DIM = 4   
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 卡尔曼滤波超参数 (关键) ---
# Q: 过程噪声协方差。代表参数 a 随时间变化的剧烈程度 (Random Walk)。
#    设大一点 (1e-3~1e-2) 可以快速适应突变；设小 (1e-5) 则非常平滑。
KF_PROCESS_NOISE_Q = 1e-3 

# R: 观测噪声协方差。代表传感器数据或模型拟合的噪声水平。
#    设大代表不信任单次测量，设小代表完全信任。
KF_MEASURE_NOISE_R =   0.1

# P0: 初始不确定性。
KF_INITIAL_COVARIANCE_P0 = 1000.0

# ================= 1. 模型定义 (需与训练代码一致) =================

class SimpleNN(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, output_dim=OUTPUT_DIM):
        super(SimpleNN, self).__init__()
        # 必须带 Spectral Norm
        self.fc1 = spectral_norm(nn.Linear(input_dim, 64))
        self.fc2 = spectral_norm(nn.Linear(64, 32))
        self.fc3 = spectral_norm(nn.Linear(32, output_dim))

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)

# ================= 2. 在线卡尔曼滤波器 (Online Kalman Filter) =================

class OnlineKalmanFilter:
    """
    针对 y_i = phi_i * a_i 的对角化卡尔曼滤波。
    相当于同时运行 4 个独立的标量 KF。
    """
    def __init__(self, num_dims, Q=1e-4, R=1.0, P0=1000.0):
        self.num_dims = num_dims
        self.Q = Q # Process Noise
        self.R = R # Measurement Noise
        
        # 状态向量 a (均值)
        # shape: (num_dims,)
        self.a_mean = np.ones(num_dims, dtype=np.float32) 
        
        # 状态协方差 P (不确定性)
        # shape: (num_dims,) -> 假设各维度独立，仅维护对角线元素
        self.P = np.full(num_dims, P0, dtype=np.float32)

    def predict(self):
        """
        时间更新 (Time Update / Prediction)
        a_{t|t-1} = a_{t-1|t-1} (假设是随机游走模型)
        P_{t|t-1} = P_{t-1|t-1} + Q
        """
        # 这一步增加了不确定性，允许参数发生漂移
        self.P = self.P + self.Q

    def update(self, phi, y_true):
        """
        测量更新 (Measurement Update / Correction)
        K = P * phi / (phi^2 * P + R)
        a = a + K * (y - phi * a)
        P = (1 - K * phi) * P
        """
        # 转为 numpy
        phi = np.array(phi)     # (4,)
        y_true = np.array(y_true) # (4,)
        
        # 1. 计算卡尔曼增益 K (Kalman Gain)
        # S = H P H^T + R. 这里 H 就是 diag(phi)。
        # S_diag = phi^2 * P + R
        S = (phi ** 2) * self.P + self.R
        
        # K = P * phi / S
        K = (self.P * phi) / (S + 1e-10)
        
        # 2. 计算预测误差 (Innovation)
        y_pred = phi * self.a_mean
        error = y_true - y_pred
        
        # 3. 更新状态均值 a
        self.a_mean = self.a_mean + K * error
        
        # 4. 更新协方差 P
        # P_new = (I - K H) P
        self.P = (1.0 - K * phi) * self.P
        
        return self.a_mean, self.P

    def get_prediction_with_uncertainty(self, phi):
        """
        返回预测均值和标准差 (Mean, Std)
        y = phi * a
        Var(y) = phi^2 * Var(a)  (忽略观测噪声 R，只看模型不确定性)
        """
        y_mean = phi * self.a_mean
        y_var = (phi ** 2) * self.P
        return y_mean, np.sqrt(y_var)

# ================= 3. 可视化类 (带不确定性带) =================

class Visualizer:
    def __init__(self, save_dir='figure/kf_results'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans'] 
        plt.rcParams['axes.unicode_minus'] = False

    def plot_kf_tracking(self, y_true, y_pred, y_std, a_history, task_name):
        num_joints = y_true.shape[1]
        time = np.arange(len(y_true))
        
        # --- 图1: 预测跟踪 + 置信区间 ---
        fig, axes = plt.subplots(num_joints, 1, figsize=(10, 3 * num_joints), sharex=True)
        if num_joints == 1: axes = [axes]
        
        for i in range(num_joints):
            ax = axes[i]
            # 真实值
            ax.plot(time, y_true[:, i], 'k-', lw=1.5, alpha=0.7, label='True Torque')
            # 预测均值
            ax.plot(time, y_pred[:, i], 'b--', lw=1.5, label='KF Prediction')
            
            # 绘制 2倍标准差 (95% 置信区间)
            lower = y_pred[:, i] - 2 * y_std[:, i]
            upper = y_pred[:, i] + 2 * y_std[:, i]
            ax.fill_between(time, lower, upper, color='b', alpha=0.2, label='95% Confidence')
            
            ax.set_ylabel(f'Joint {i+1} (Nm)')
            ax.grid(True, linestyle='--', alpha=0.5)
            if i == 0: ax.legend(loc='upper right')
            
            # 计算 RMSE
            rmse = np.sqrt(np.mean((y_true[:, i] - y_pred[:, i])**2))
            ax.set_title(f'Joint {i+1} RMSE: {rmse:.4f}')

        axes[-1].set_xlabel('Time Steps')
        plt.suptitle(f'Kalman Filter Adaptation: {task_name}\n(Q={KF_PROCESS_NOISE_Q}, R={KF_MEASURE_NOISE_R})', fontsize=12)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(self.save_dir, f'{task_name}_kf_tracking.png'), dpi=300)
        
        # --- 图2: 参数演变 ---
        plt.figure(figsize=(10, 5))
        a_arr = np.array(a_history)
        for i in range(num_joints):
            plt.plot(time, a_arr[:, i], label=f'a_joint_{i+1}')
        plt.title('Evolution of Parameter (a)')
        plt.xlabel('Time')
        plt.ylabel('Value of a')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(self.save_dir, f'{task_name}_kf_params.png'), dpi=300)
        print(f"Plots saved to {self.save_dir}")
        plt.show()

# ================= 4. 数据加载 =================

def load_mat_data(file_path):
    try:
        mat = scipy.io.loadmat(file_path, squeeze_me=True)
        def get_d(key):
            if key not in mat: raise ValueError(f"Missing {key}")
            d = np.array(mat[key], dtype=np.float32)
            if d.ndim == 1: d = d[:, np.newaxis]
            elif d.ndim == 2 and d.shape[0] < d.shape[1]: d = d.T
            return d

        X = np.column_stack((get_d('q'), get_d('q_dot'), get_d('MCG'), get_d('P1'), get_d('P2')))
        Y = get_d('tau_load')
        return torch.from_numpy(X), torch.from_numpy(Y)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

# ================= 5. 主流程 =================

def run_kf_inference(test_file, model_path="model/model_meta.pth", stats_path="model/normalization_stats.pth"):
    print(f"\n=== Running Kalman Filter Inference on {os.path.basename(test_file)} ===")
    
    # 1. 加载归一化参数
    if not os.path.exists(stats_path):
        print("Stats file missing.")
        return
    stats = torch.load(stats_path, map_location=DEVICE)
    X_mean, X_std = stats['X_mean'].to(DEVICE), stats['X_std'].to(DEVICE)
    Y_mean, Y_std = stats['Y_mean'].to(DEVICE), stats['Y_std'].to(DEVICE)
    
    # 2. 加载数据
    X_raw, Y_raw = load_mat_data(test_file)
    if X_raw is None: return
    
    # 归一化
    X_norm = (X_raw.to(DEVICE) - X_mean) / X_std
    Y_norm_true = (Y_raw.to(DEVICE) - Y_mean) / Y_std
    
    # 3. 加载模型
    model = SimpleNN().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    
    # 4. 初始化 KF
    kf = OnlineKalmanFilter(num_dims=OUTPUT_DIM, 
                            Q=KF_PROCESS_NOISE_Q, 
                            R=KF_MEASURE_NOISE_R, 
                            P0=KF_INITIAL_COVARIANCE_P0)
    
    y_preds = []
    y_stds = []
    a_history = []
    
    X_stream = X_norm.cpu().numpy()
    Y_stream = Y_norm_true.cpu().numpy()
    
    # 5. 在线循环
    with torch.no_grad():
        for t in range(len(X_stream)):
            # A. 特征提取
            x_t = torch.tensor(X_stream[t:t+1], device=DEVICE)
            phi_t = model(x_t).cpu().numpy().flatten()
            
            # B. 时间更新 (Predict Step)
            kf.predict()
            
            # C. 预测 (用于控制/可视化)
            y_mean_norm, y_std_norm = kf.get_prediction_with_uncertainty(phi_t)
            
            # 反归一化保存
            # 注意: Var(ay+b) = a^2 Var(y), 所以 Std(ay+b) = |a| Std(y)
            y_mean_phys = (y_mean_norm * Y_std.cpu().numpy()) + Y_mean.cpu().numpy()
            y_std_phys = y_std_norm * Y_std.cpu().numpy()
            
            y_preds.append(y_mean_phys)
            y_stds.append(y_std_phys)
            
            # D. 测量更新 (Update Step)
            # 来了真实标签 (Sensor Feedback)
            y_true_norm = Y_stream[t]
            a_new, _ = kf.update(phi_t, y_true_norm)
            
            a_history.append(a_new.copy())
            
    # 6. 绘图
    viz = Visualizer()
    task_name = os.path.basename(test_file).replace('.mat', '')
    viz.plot_kf_tracking(Y_raw.numpy(), np.array(y_preds), np.array(y_stds), a_history, task_name)

if __name__ == "__main__":
    files = glob.glob('./simulink_data/test_data/*.mat')
    if files:
        run_kf_inference(files[0])
    else:
        print("No data found.")