import struct
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba


def load_weights(path):
    layers = []
    with open(path, "rb") as f:
        (num_layers,) = struct.unpack("i", f.read(4))
        for _ in range(num_layers):
            rows, cols = struct.unpack("ii", f.read(8))
            W = np.frombuffer(f.read(rows * cols * 4), dtype=np.float32)
            W = W.reshape((rows, cols), order="F")
            (bsize,) = struct.unpack("i", f.read(4))
            b = np.frombuffer(f.read(bsize * 4), dtype=np.float32).copy()
            layers.append((W, b))
    return layers


def load_mnist_images(path):
    with open(path, "rb") as f:
        _, num, rows, cols = struct.unpack(">iiii", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(num, rows * cols).T.astype(np.float32) / 255.0


def load_mnist_labels(path):
    with open(path, "rb") as f:
        _, num = struct.unpack(">ii", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels


def forward(layers, x):
    a = x
    for i, (W, b) in enumerate(layers):
        z = W @ a + b[:, None]
        if i == len(layers) - 1:
            z -= z.max(axis=0, keepdims=True)
            e = np.exp(z)
            a = e / e.sum(axis=0, keepdims=True)
        else:
            a = np.maximum(z, 0)
    return a


def cross_entropy_loss(probs, labels):
    """Compute mean cross-entropy loss. probs: (10, N), labels: (N,)"""
    n = probs.shape[1]
    log_probs = np.log(np.clip(probs, 1e-7, None))
    return -np.mean(log_probs[labels, np.arange(n)])


def main():
    images = load_mnist_images("data/t10k-images-idx3-ubyte")
    labels = load_mnist_labels("data/t10k-labels-idx1-ubyte")

    # Find all epoch weight files
    epoch_files = sorted(
        [f for f in os.listdir(".") if f.startswith("weights_epoch_") and f.endswith(".bin")],
        key=lambda f: int(f.split("_")[2].split(".")[0]),
    )
    num_epochs = len(epoch_files)
    if num_epochs == 0:
        print("No weights_epoch_*.bin files found. Run the C++ trainer first.")
        return

    # Load training loss from CSV
    train_losses = []
    if os.path.exists("train_loss.csv"):
        with open("train_loss.csv") as f:
            next(f)  # skip header
            for line in f:
                _, loss = line.strip().split(",")
                train_losses.append(float(loss))

    # Compute test loss per epoch
    test_losses = []
    for ef in epoch_files:
        layers = load_weights(ef)
        probs = forward(layers, images)
        test_losses.append(cross_entropy_loss(probs, labels))

    # --- Loss curve plot ---
    epochs = list(range(1, num_epochs + 1))
    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
    marker = "o" if num_epochs <= 30 else None
    if train_losses:
        ax_loss.plot(epochs[:len(train_losses)], train_losses, marker=marker, label="Training Loss", color="steelblue")
    ax_loss.plot(epochs, test_losses, marker=marker, label="Test Loss", color="tomato")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.set_title("Training vs Test Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)
    fig_loss.tight_layout()
    fig_loss.savefig("loss.png", dpi=150)
    print("Saved loss.png")

    # --- Results examples from final weights ---
    final_layers = load_weights(epoch_files[-1])
    final_probs = forward(final_layers, images)
    final_preds = final_probs.argmax(axis=0)
    acc = np.mean(final_preds == labels)

    correct_idx = np.where(final_preds == labels)[0]
    wrong_idx = np.where(final_preds != labels)[0]

    np.random.seed(99)
    correct_sample = np.random.choice(correct_idx, size=min(5, len(correct_idx)), replace=False)
    wrong_sample = np.random.choice(wrong_idx, size=min(5, len(wrong_idx)), replace=False)

    fig_res, axes_res = plt.subplots(2, 5, figsize=(12, 5))
    fig_res.suptitle(f"Final Model Results (Epoch {num_epochs}, Accuracy: {acc*100:.2f}%)", fontsize=14)

    for col, idx in enumerate(correct_sample):
        ax = axes_res[0, col]
        ax.imshow(images[:, idx].reshape(28, 28), cmap="gray")
        ax.set_title(f"True: {labels[idx]}  Pred: {final_preds[idx]}", color="green", fontsize=9)
        ax.axis("off")
    axes_res[0, 0].set_ylabel("Correct", fontsize=12)

    for col, idx in enumerate(wrong_sample):
        ax = axes_res[1, col]
        ax.imshow(images[:, idx].reshape(28, 28), cmap="gray")
        ax.set_title(f"True: {labels[idx]}  Pred: {final_preds[idx]}", color="red", fontsize=9)
        ax.axis("off")
    axes_res[1, 0].set_ylabel("Wrong", fontsize=12)

    fig_res.tight_layout()
    fig_res.savefig("results.png", dpi=150)
    print("Saved results.png")

    # --- Evolution plot (first 10 epochs only) ---
    evo_epochs = min(10, num_epochs)
    evo_files = epoch_files[:evo_epochs]

    # Use epoch 1 to pick 8 wrong and 2 right
    epoch1 = load_weights(evo_files[0])
    preds1 = forward(epoch1, images).argmax(axis=0)

    wrong = np.where(preds1 != labels)[0]
    correct = np.where(preds1 == labels)[0]

    np.random.seed(42)
    wrong_pick = np.random.choice(wrong, size=min(8, len(wrong)), replace=False)
    correct_pick = np.random.choice(correct, size=min(2, len(correct)), replace=False)
    selected = np.concatenate([wrong_pick, correct_pick])

    all_preds = np.zeros((evo_epochs, 10, len(selected)), dtype=np.float32)
    all_pred_labels = np.zeros((evo_epochs, len(selected)), dtype=int)

    for e, ef in enumerate(evo_files):
        layers = load_weights(ef)
        probs = forward(layers, images[:, selected])
        all_preds[e] = probs
        all_pred_labels[e] = probs.argmax(axis=0)

    n_images = len(selected)
    n_rows = evo_epochs + 1
    fig, axes = plt.subplots(n_rows, n_images, figsize=(2 * n_images, 1.6 * n_rows))
    fig.suptitle("Prediction Evolution (First 10 Epochs)", fontsize=16, y=0.99)

    for col in range(n_images):
        ax = axes[0, col]
        idx = selected[col]
        ax.imshow(images[:, idx].reshape(28, 28), cmap="gray")
        ax.set_title(f"True: {labels[idx]}", fontsize=9)
        ax.axis("off")

    for row in range(evo_epochs):
        for col in range(n_images):
            ax = axes[row + 1, col]
            probs = all_preds[row, :, col]
            pred = all_pred_labels[row, col]
            true = labels[selected[col]]
            is_correct = pred == true

            colors = []
            for d in range(10):
                if d == true:
                    colors.append("green")
                elif d == pred and not is_correct:
                    colors.append("red")
                else:
                    colors.append("lightgray")

            ax.bar(range(10), probs, color=colors, width=0.8)
            ax.set_ylim(0, 1)
            ax.set_xticks(range(10))
            ax.set_xticklabels([str(d) for d in range(10)], fontsize=5)
            ax.tick_params(axis="y", labelsize=5)

            if col == 0:
                ax.set_ylabel(f"E{row + 1}", fontsize=8, rotation=0, labelpad=15)

    plt.tight_layout()
    plt.savefig("evolution.png", dpi=150, bbox_inches="tight")
    print("Saved evolution.png")
    plt.show()


if __name__ == "__main__":
    main()
