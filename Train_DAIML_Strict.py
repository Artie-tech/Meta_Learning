import argparse
import glob
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split

# ===================== Configuration =====================
DATA_DIR = "simulink_data"
MODEL_DIR = "model"
FIG_DIR = "figure"
STATS_PATH = os.path.join(MODEL_DIR, "normalization_stats.pth")

INPUT_DIM = 20  # q(4) + q_dot(4) + MCG(4) + P1(4) + P2(4)
OUTPUT_DIM = 4  # tau_load(4)
LATENT_DIM = 6
K_SHOT = 32
PHI_BATCH = 256
ALPHA = 0.01
GAMMA = 10.0
SN_LIMIT = 2.0
FREQ_H = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===================== Utilities =====================

def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)


def read_mat_variable(mat_contents, key):
    data = mat_contents[key]
    if data.ndim == 2 and data.shape[0] < data.shape[1]:
        data = data.T
    if data.ndim == 1:
        data = data[:, np.newaxis]
    return data.astype(np.float32)


def load_simulink_tasks(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*.mat")))
    tasks = []
    print(f"Loading {len(files)} Simulink tasks from {data_dir}...")
    for idx, file_path in enumerate(files):
        try:
            mat_contents = scipy.io.loadmat(file_path, squeeze_me=True)
            q = read_mat_variable(mat_contents, "q")
            q_dot = read_mat_variable(mat_contents, "q_dot")
            mcg = read_mat_variable(mat_contents, "MCG")
            p1 = read_mat_variable(mat_contents, "P1")
            p2 = read_mat_variable(mat_contents, "P2")
            tau = read_mat_variable(mat_contents, "tau_load")

            min_len = min(len(q), len(q_dot), len(mcg), len(p1), len(p2), len(tau))
            q = q[:min_len]
            q_dot = q_dot[:min_len]
            mcg = mcg[:min_len]
            p1 = p1[:min_len]
            p2 = p2[:min_len]
            tau = tau[:min_len]

            X = np.column_stack((q, q_dot, mcg, p1, p2))
            Y = tau

            tasks.append({
                "id": idx,
                "filename": os.path.basename(file_path),
                "X": torch.from_numpy(X),
                "Y": torch.from_numpy(Y),
            })
        except Exception as exc:
            print(f"Failed to load {file_path}: {exc}")
    return tasks


def normalize_tasks(tasks, stats=None):
    if stats is None:
        all_X = torch.cat([t["X"] for t in tasks], dim=0)
        all_Y = torch.cat([t["Y"] for t in tasks], dim=0)
        X_mean, X_std = all_X.mean(dim=0), all_X.std(dim=0) + 1e-8
        Y_mean, Y_std = all_Y.mean(dim=0), all_Y.std(dim=0) + 1e-8
    else:
        X_mean, X_std, Y_mean, Y_std = stats
    for t in tasks:
        t["X"] = (t["X"] - X_mean) / X_std
        t["Y"] = (t["Y"] - Y_mean) / Y_std
    stats_tuple = (X_mean, X_std, Y_mean, Y_std)
    return tasks, stats_tuple


def least_squares_a(phi_support, y_support, latent_dim):
    phi_T = phi_support.transpose(0, 1)
    reg_eye = torch.eye(latent_dim, device=phi_support.device) * 1e-4
    phi_sq = torch.mm(phi_T, phi_support)
    A_inv = torch.inverse(phi_sq + reg_eye)
    return torch.mm(torch.mm(A_inv, phi_T), y_support)


# ===================== Model Definitions =====================

class PhiNetwork(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, output_dim=LATENT_DIM):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 50)
        self.fc2 = nn.Linear(50, 60)
        self.fc3 = nn.Linear(60, 50)
        self.fc4 = nn.Linear(50, output_dim - 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        if x.dim() == 1:
            bias = torch.ones(1, device=x.device)
            return torch.cat([x, bias], dim=0)
        bias = torch.ones((x.shape[0], 1), device=x.device)
        return torch.cat([x, bias], dim=-1)


class MetaSimpleNN(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, output_dim=OUTPUT_DIM):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, output_dim)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


class HNetwork(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


# ===================== Training Loops =====================

def train_neural_fly_strict(tasks, num_epochs=1000):
    phi_net = PhiNetwork().to(DEVICE)
    h_net = HNetwork(input_dim=LATENT_DIM, num_classes=len(tasks)).to(DEVICE)
    optimizer_phi = optim.Adam(phi_net.parameters(), lr=5e-4)
    optimizer_h = optim.Adam(h_net.parameters(), lr=5e-4)
    criterion_f = nn.MSELoss()
    criterion_c = nn.CrossEntropyLoss()

    loss_f_history = []
    loss_c_history = []
    a_snapshots = [None] * len(tasks)

    print("Starting Neural-Fly strict training...")
    for epoch in range(num_epochs):
        task_order = np.random.permutation(len(tasks))
        running_f, running_c = 0.0, 0.0

        for task_idx in task_order:
            task = tasks[task_idx]
            X = task["X"].to(DEVICE)
            Y = task["Y"].to(DEVICE)
            total_samples = X.shape[0]
            if total_samples < K_SHOT + 10:
                continue

            perm = torch.randperm(total_samples)
            idx_support = perm[:K_SHOT]
            query_size = min(PHI_BATCH, total_samples - K_SHOT)
            idx_query = perm[K_SHOT : K_SHOT + query_size]

            X_support, Y_support = X[idx_support], Y[idx_support]
            X_query, Y_query = X[idx_query], Y[idx_query]
            task_labels = torch.full((len(X_query),), task_idx, dtype=torch.long, device=DEVICE)

            Phi_support = phi_net(X_support)
            a_matrix = least_squares_a(Phi_support, Y_support, LATENT_DIM)
            norm_a = torch.norm(a_matrix, p="fro")
            if norm_a > GAMMA:
                a_matrix = a_matrix / norm_a * GAMMA
            a_snapshots[task_idx] = a_matrix.detach().cpu().numpy().flatten()

            optimizer_phi.zero_grad()
            Phi_query = phi_net(X_query)
            outputs = torch.mm(Phi_query, a_matrix)
            loss_f = criterion_f(outputs, Y_query)

            logits_h = h_net(Phi_query.detach())
            loss_c = criterion_c(logits_h, task_labels)
            loss_phi = loss_f - ALPHA * loss_c
            loss_phi.backward()
            optimizer_phi.step()

            optimizer_h.zero_grad()
            if np.random.rand() <= 1.0 / FREQ_H:
                logits_h_h = h_net(Phi_query.detach())
                loss_h = criterion_c(logits_h_h, task_labels)
                loss_h.backward()
                optimizer_h.step()

            if SN_LIMIT > 0:
                with torch.no_grad():
                    for param in phi_net.parameters():
                        if param.ndim > 1:
                            spec = torch.linalg.norm(param, ord=2)
                            if spec > SN_LIMIT:
                                param.data.mul_(SN_LIMIT / spec)

            running_f += loss_f.item()
            running_c += loss_c.item()

        loss_f_history.append(running_f / len(task_order))
        loss_c_history.append(running_c / len(task_order))
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} | loss_f: {loss_f_history[-1]:.4f} | loss_c: {loss_c_history[-1]:.4f}")

    torch.save({
        "phi_state": phi_net.state_dict(),
        "h_state": h_net.state_dict(),
        "latent_dim": LATENT_DIM,
        "gamma": GAMMA,
    }, os.path.join(MODEL_DIR, "model_daiml_strict.pth"))
    print("Saved DAIML strict model to model/model_daiml_strict.pth")

    if len([a for a in a_snapshots if a is not None]) > 1:
        tsne = TSNE(n_components=2, perplexity=min(len(a_snapshots) - 1, 5), random_state=42)
        valid_indices = [i for i, a in enumerate(a_snapshots) if a is not None]
        embedding = tsne.fit_transform(np.stack([a_snapshots[i] for i in valid_indices]))
        plt.figure(figsize=(8, 6))
        for idx, point in zip(valid_indices, embedding):
            plt.scatter(point[0], point[1], label=tasks[idx]["filename"].replace(".mat", ""), s=100)
        plt.title("t-SNE of adaptation parameters (strict)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "tsne_daiml_strict.png"))

    plt.figure(figsize=(10, 5))
    plt.plot(loss_f_history, label="prediction")
    plt.plot(loss_c_history, label="adversarial")
    plt.title("DAIML Strict Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "train_loss_daiml_strict.png"))


def train_meta_proposed(tasks, num_epochs=1000):
    meta_model = MetaSimpleNN().to(DEVICE)
    h_net = HNetwork(input_dim=OUTPUT_DIM, num_classes=len(tasks)).to(DEVICE)
    optimizer_meta = optim.Adam(meta_model.parameters(), lr=1e-3)
    optimizer_h = optim.Adam(h_net.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    current_a_star = torch.zeros((len(tasks), OUTPUT_DIM), device=DEVICE)
    loss_history = []
    a_history = []

    print("Starting Meta (Proposed) training...")
    for epoch in range(num_epochs):
        meta_loss = torch.tensor(0.0, device=DEVICE)
        h_loss_total = torch.tensor(0.0, device=DEVICE)
        sampled = random.sample(list(range(len(tasks))), min(4, len(tasks)))

        for task_idx in sampled:
            task = tasks[task_idx]
            X = task["X"].to(DEVICE)
            Y = task["Y"].to(DEVICE)
            x_query, x_support, y_query, y_support = train_test_split(X, Y, test_size=0.2, shuffle=True)
            if x_support.shape[0] < 4 or x_query.shape[0] == 0:
                continue

            phi_support = meta_model(x_support)
            numerator = torch.sum(phi_support * y_support, dim=0)
            denominator = torch.sum(phi_support * phi_support, dim=0) + 1e-8
            a_instant = numerator / denominator

            with torch.no_grad():
                updated = current_a_star[task_idx] + 0.1 * (a_instant - current_a_star[task_idx])
                current_a_star[task_idx].copy_(updated)
            a_final = current_a_star[task_idx].clone().detach()
            a_history.append(a_final.cpu().numpy().tolist())

            phi_query = meta_model(x_query)
            preds = phi_query * a_final
            loss_value = criterion(preds, y_query)
            meta_loss += loss_value

            logits = h_net(phi_query.detach())
            labels = torch.full((len(phi_query),), task_idx, dtype=torch.long, device=DEVICE)
            class_loss = F.cross_entropy(logits, labels)
            h_loss_total += class_loss

        if meta_loss.item() == 0.0:
            continue

        optimizer_meta.zero_grad()
        meta_loss.backward()
        optimizer_meta.step()

        optimizer_h.zero_grad()
        h_loss_total.backward()
        optimizer_h.step()

        loss_history.append(meta_loss.item())
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} | meta_loss: {loss_history[-1]:.4f}")

    torch.save(meta_model.state_dict(), os.path.join(MODEL_DIR, "model_meta.pth"))
    print("Saved meta model to model/model_meta.pth")

    if a_history:
        a_history = np.array(a_history)
        if len(a_history) > 1:
            tsne = TSNE(n_components=2, perplexity=min(len(a_history) - 1, 5), random_state=42)
            embedding = tsne.fit_transform(a_history)
            plt.figure(figsize=(8, 6))
            plt.scatter(embedding[:, 0], embedding[:, 1], c="tab:blue")
            plt.title("t-SNE of a_star (meta)")
            plt.tight_layout()
            plt.savefig(os.path.join(FIG_DIR, "tsne_meta.png"))

    plt.figure()
    plt.plot(loss_history)
    plt.title("Meta training loss")
    plt.xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "train_loss_meta.png"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["strict", "meta", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()

    ensure_dirs()
    tasks = load_simulink_tasks(DATA_DIR)
    if not tasks:
        raise SystemExit("No Simulink files found; please populate simulink_data/.")

    stats = None
    if os.path.exists(STATS_PATH):
        saved = torch.load(STATS_PATH)
        stats = (saved["X_mean"], saved["X_std"], saved["Y_mean"], saved["Y_std"])
        tasks, _ = normalize_tasks(tasks, stats)
    else:
        tasks, stats = normalize_tasks(tasks)
        torch.save({
            "X_mean": stats[0],
            "X_std": stats[1],
            "Y_mean": stats[2],
            "Y_std": stats[3],
        }, STATS_PATH)

    if args.method in ("strict", "both"):
        train_neural_fly_strict(tasks, num_epochs=args.epochs)
    if args.method in ("meta", "both"):
        train_meta_proposed(tasks, num_epochs=args.epochs)


if __name__ == "__main__":
    main()
