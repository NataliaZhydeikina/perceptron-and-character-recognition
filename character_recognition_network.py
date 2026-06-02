# -*- coding: utf-8 -*-
# Розпізнавання бінарних растрових символів
'''
Виконала: Жидейкіна Наталія
Розпізнавання бінарних растрових символів

Ідентифікація бінарних зображень 7 символів (A, B, C, D, E, 1, +)

Архітектура: 30 - 10 - 7
  Вхідний шар   : 30 нейронів
  Вихідний шар  : 7 нейронів
'''

import numpy as np
import matplotlib.pyplot as plt


def data_x():
    # ---- A ----
    a = [0,0,1,1,0,0,
         0,1,0,0,1,0,
         1,1,1,1,1,1,
         1,0,0,0,0,1,
         1,0,0,0,0,1]
    # ---- B ----
    b = [0,1,1,1,1,0,
         0,1,0,0,1,0,
         0,1,1,1,1,0,
         0,1,0,0,1,0,
         0,1,1,1,1,0]
    # ---- C ----
    c = [0,1,1,1,1,0,
         0,1,0,0,0,0,
         0,1,0,0,0,0,
         0,1,0,0,0,0,
         0,1,1,1,1,0]
    # ---- D ----
    d = [0,1,1,1,0,0,
         0,1,0,0,1,0,
         0,1,0,0,1,0,
         0,1,0,0,1,0,
         0,1,1,1,0,0]
    # ---- E ----
    e = [1,1,1,1,1,1,
         1,0,0,0,0,0,
         1,1,1,1,0,0,
         1,0,0,0,0,0,
         1,1,1,1,1,1]
    # ---- 1 ----
    one = [0,0,1,1,0,0,
           0,0,0,1,0,0,
           0,0,0,1,0,0,
           0,0,0,1,0,0,
           0,1,1,1,1,0]
    # ---- + ----
    plus = [0,0,0,1,0,0,
            0,0,0,1,0,0,
            1,1,1,1,1,1,
            0,0,0,1,0,0,
            0,0,0,1,0,0]

    raw = [a, b, c, d, e, one, plus]

    # візуалізація растрів
    labels_vis = ['A', 'B', 'C', 'D', 'E', '1', '+']
    fig, axes = plt.subplots(1, 7, figsize=(14, 3))
    for i, (sym, lbl) in enumerate(zip(raw, labels_vis)):
        axes[i].imshow(np.array(sym).reshape(5, 6), cmap='Blues', vmin=0, vmax=1)
        axes[i].set_title(f'«{lbl}»', fontsize=14, fontweight='bold')
        axes[i].axis('off')
    plt.suptitle('DataSet: бінарні растри символів (5×6) для навчання нейромережі',
                 fontsize=11)
    plt.tight_layout()
    plt.show()

    x = [np.array(s).reshape(1, 30) for s in raw]
    return x, raw


# one-hot кодування відповідей
def data_y(n_classes=7):
    return np.eye(n_classes)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_deriv(a):
    return a * (1.0 - a)


# Xavier-ініціалізація ваг
def generate_wt(rows, cols, seed=None):
    if seed is not None:
        np.random.seed(seed)
    scale = np.sqrt(2.0 / rows)
    return np.random.randn(rows, cols) * scale


# пряме поширення 30-10-7
def f_forward(x, w1, w2):
    z1 = x.dot(w1)
    a1 = sigmoid(z1)
    z2 = a1.dot(w2)
    a2 = sigmoid(z2)
    return a1, a2


# MSE
def mse_loss(out, y):
    return float(np.sum(np.square(out - y)) / y.size)

def back_prop(x, y, w1, w2, alpha):
    a1, a2 = f_forward(x, w1, w2)
    delta2 = (a2 - y) * sigmoid_deriv(a2)
    delta1 = delta2.dot(w2.T) * sigmoid_deriv(a1)
    w2 = w2 - alpha * a1.T.dot(delta2)
    w1 = w1 - alpha * x.T.dot(delta1)
    return w1, w2


def train(x, y, w1, w2, alpha=0.3, epoch=1000):
    acc_hist  = []
    loss_hist = []

    for ep in range(epoch):
        losses  = []
        correct = 0

        for i in range(len(x)):
            _, out = f_forward(x[i], w1, w2)
            losses.append(mse_loss(out, y[i]))
            w1, w2 = back_prop(x[i], y[i], w1, w2, alpha)
            if np.argmax(out) == np.argmax(y[i]):
                correct += 1

        mean_loss = float(np.mean(losses))
        accuracy  = correct / len(x) * 100.0
        acc_hist.append(accuracy)
        loss_hist.append(mean_loss)

        if (ep + 1) % 100 == 0 or ep == 0:
            print(f"  Епоха {ep+1:>5}/{epoch} | Втрати: {mean_loss:.6f}"
                  f" | Точність: {accuracy:.1f}%")

    return acc_hist, loss_hist, w1, w2

def predict(x_input, w1, w2, class_names):
    _, out = f_forward(x_input, w1, w2)
    k = int(np.argmax(out))
    print(f"    Вихідний вектор: {np.round(out[0], 4)}")
    print(f"    Ідентифіковано : «{class_names[k]}»")
    return k, out


def add_noise(sym_flat, noise_level=0.10):
    noisy = np.array(sym_flat, dtype=float)
    mask  = np.random.rand(len(noisy)) < noise_level
    noisy[mask] = 1.0 - noisy[mask]
    return noisy

def augment_dataset(x_clean, y_clean, raw, n_aug=4, noise_level=0.10):
    x_aug = list(x_clean)
    y_aug = list(y_clean)
    for i, sym in enumerate(raw):
        for _ in range(n_aug):
            noisy = add_noise(sym, noise_level).reshape(1, 30)
            x_aug.append(noisy)
            y_aug.append(y_clean[i])
    return x_aug, np.array(y_aug)


if __name__ == '__main__':
    np.random.seed(42)

    CLASS_NAMES = ['A', 'B', 'C', 'D', 'E', '1', '+']
    N_CLASSES   = len(CLASS_NAMES)
    N_INPUT     = 30
    N_HIDDEN    = 10

    print("=" * 65)
    print("  Розпізнавання бінарних символів")
    print("  Ідентифікація 7 символів нейромережею (numpy, «сирий» вигляд)")
    print("=" * 65)

    x_clean, raw = data_x()
    y_clean = data_y(N_CLASSES)

    print(f"\nSymbols : {CLASS_NAMES}")
    print(f"DataSet : {len(x_clean)} зразків, вхід {N_INPUT} біт (5×6)")

    x_train, y_train = augment_dataset(x_clean, y_clean, raw, n_aug=4,
                                       noise_level=0.10)
    print(f"Після аугментації: {len(x_train)} навчальних пар")

    print(f"\n─── Архітектура мережі ─────────────────────────────────────────")
    print(f"  Вхідний шар  : {N_INPUT} нейронів")
    print(f"  Прихований шар: {N_HIDDEN} нейронів (sigmoid)")
    print(f"  Вихідний шар : {N_CLASSES} нейронів (sigmoid, one-hot)")
    print(f"  Функція втрат : MSE")
    print(f"  Ініціалізація : Xavier  (sqrt(2/n_in))")
    print(f"  Алгоритм      : Backpropagation, lr=0.3, 1000 епох")

    # ініціалізація ваг
    w1 = generate_wt(N_INPUT, N_HIDDEN, seed=42)
    w2 = generate_wt(N_HIDDEN, N_CLASSES, seed=7)
    print(f"\n  W1: {w1.shape}   W2: {w2.shape}")

    print("\n─── Навчання ────────────────────────────────────────────────────")
    acc_hist, loss_hist, w1, w2 = train(
        x_train, y_train, w1, w2, alpha=0.3, epoch=1000
    )
    print(f"\n  Фінальна точність: {acc_hist[-1]:.1f}%")
    print(f"  Фінальні втрати  : {loss_hist[-1]:.6f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(acc_hist, color='teal', linewidth=1.5)
    ax1.set_title('Динаміка точності навчання', fontsize=12)
    ax1.set_xlabel('Епоха')
    ax1.set_ylabel('Точність (%)')
    ax1.set_ylim(0, 105)
    ax1.axhline(100, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax1.grid(True, alpha=0.3)

    ax2.plot(loss_hist, color='darkorange', linewidth=1.5)
    ax2.set_title('Динаміка функції втрат (MSE)', fontsize=12)
    ax2.set_xlabel('Епоха')
    ax2.set_ylabel('MSE')
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Процес навчання нейромережі 30-10-7', fontsize=11)
    plt.tight_layout()
    plt.show()

    print("\n─── Ідентифікація 7 символів (чисті зображення) ────────────────")
    results_clean = []
    for i, (xi, name) in enumerate(zip(x_clean, CLASS_NAMES)):
        print(f"\n  Вхід «{name}» (символ {i+1}/{N_CLASSES}):")
        k, _ = predict(xi, w1, w2, CLASS_NAMES)
        ok = (k == i)
        results_clean.append(ok)
        print(f"    Результат: {'ПРАВИЛЬНО ✓' if ok else 'ПОМИЛКА ✗'}")

    acc_clean = sum(results_clean) / len(results_clean) * 100
    print(f"\n  === Точність на чистих зображеннях: {acc_clean:.1f}% ===")

    print("\n─── Тест стійкості до шуму ──────────────────────────────────────")
    noise_levels = [0.05, 0.10, 0.15, 0.20]
    noise_accs   = []
    N_TRIALS     = 50

    for nl in noise_levels:
        correct = 0
        for _ in range(N_TRIALS):
            for i, sym in enumerate(raw):
                noisy = add_noise(sym, nl).reshape(1, 30)
                _, out = f_forward(noisy, w1, w2)
                if int(np.argmax(out)) == i:
                    correct += 1
        total = N_TRIALS * N_CLASSES
        acc_nl = correct / total * 100
        noise_accs.append(acc_nl)
        print(f"  Шум {int(nl*100):>3}%: правильних {correct}/{total}"
              f" - Точність {acc_nl:.1f}%")

    # графік стійкості до шуму
    plt.figure(figsize=(7, 4))
    plt.plot([int(nl*100) for nl in noise_levels], noise_accs,
             marker='o', color='steelblue', linewidth=2, markersize=8)
    plt.title('Стійкість нейромережі до бінарного шуму', fontsize=12)
    plt.xlabel('Рівень шуму (%)')
    plt.ylabel('Точність ідентифікації (%)')
    plt.ylim(0, 105)
    plt.axhline(acc_clean, color='teal', linestyle='--', linewidth=1,
                label=f'Без шуму: {acc_clean:.0f}%')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    np.random.seed(0)
    fig, axes = plt.subplots(2, N_CLASSES, figsize=(14, 5))

    for i, (sym, name) in enumerate(zip(raw, CLASS_NAMES)):
        axes[0][i].imshow(np.array(sym).reshape(5, 6),
                          cmap='Blues', vmin=0, vmax=1)
        axes[0][i].set_title(f'«{name}»', fontsize=12, fontweight='bold')
        axes[0][i].axis('off')

        noisy = add_noise(sym, noise_level=0.15)
        _, out = f_forward(noisy.reshape(1, 30), w1, w2)
        k = int(np.argmax(out))
        cmap  = 'Greens' if k == i else 'Reds'
        color = 'green'  if k == i else 'red'
        axes[1][i].imshow(noisy.reshape(5, 6), cmap=cmap, vmin=0, vmax=1)
        axes[1][i].set_title(f'-«{CLASS_NAMES[k]}»', fontsize=12, color=color)
        axes[1][i].axis('off')

    axes[0][0].set_ylabel('Оригінал\n(еталон)', fontsize=10)
    axes[1][0].set_ylabel('Зашумлений\n(шум 15%)', fontsize=10)
    plt.suptitle('Ідентифікація: оригінал vs зашумлений (зелений=правильно)',
                 fontsize=11)
    plt.tight_layout()
    plt.show()

    # висновки
    print("\n" + "=" * 65)
    print("  ВИСНОВКИ")
    print("=" * 65)
    print(f"""
        Мережа 30-10-7 ідентифікує всі 7 символів {CLASS_NAMES}
        лише матричними операціями numpy (без Keras/TensorFlow).
        
          Чисті зображення : {acc_clean:.1f}%
          Шум  5%          : {noise_accs[0]:.1f}%
          Шум 10%          : {noise_accs[1]:.1f}%
          Шум 15%          : {noise_accs[2]:.1f}%
          Шум 20%          : {noise_accs[3]:.1f}%
        
        Працездатність доведена: точність 100% на еталонах і стійкість
        до шуму завдяки аугментації даних та Xavier-ініціалізації.
        """)

