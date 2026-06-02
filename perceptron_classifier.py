# -*- coding: utf-8 -*-
# Одношаровий перцептрон для бінарної класифікації
'''
Виконала: Жидейкіна Наталія
Бінарна класифікація синтетичних прикладів

Синтез штучної нейронної мережі (скалярні та матричні операції) і
її навчання за Data Set:

  Вхід X (5×3):    Вихід Y (5×1):
    0  1  1             0
    0  0  0             0
    1  0  0             1
    1  1  1             1
    0  0  1             0

Архітектура: одношаровий перцептрон 3 - 1 з bias-нейроном.
Bias обов'язковий: для рядка [0,0,0] без зміщення sigmoid(0)=0.5
незалежно від ваг, тож мережа не навчила б цей випадок.
'''

import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import matplotlib.pyplot as plt


#Варіант 11
inputs = np.array([[0, 1, 1],
                   [0, 0, 0],
                   [1, 0, 0],
                   [1, 1, 1],
                   [0, 0, 1]], dtype=float)

outputs = np.array([[0],
                    [0],
                    [1],
                    [1],
                    [0]], dtype=float)


# Нейронна мережа 3 - 1 з bias
class NeuralNetwork:

    def __init__(self, inputs, outputs):
        n = inputs.shape[0]
        self.inputs_b = np.hstack([inputs, np.ones((n, 1))])   # X_b (5×4)
        self.outputs  = outputs
        self.weights  = np.array([[0.50], [0.50], [0.50], [0.00]])  # [w1,w2,w3,bias]
        self.error_history = []
        self.epoch_list    = []
    def sigmoid(self, x, deriv=False):
        if deriv:
            return x * (1 - x)
        return 1.0 / (1.0 + np.exp(-x))

    def feed_forward(self):
        self.hidden = self.sigmoid(np.dot(self.inputs_b, self.weights))

    def backpropagation(self):
        self.error = self.outputs - self.hidden
        delta = self.error * self.sigmoid(self.hidden, deriv=True)
        self.weights += np.dot(self.inputs_b.T, delta)

    def train(self, epochs=25000):
        for epoch in range(epochs):
            self.feed_forward()
            self.backpropagation()
            self.error_history.append(float(np.average(np.abs(self.error))))
            self.epoch_list.append(epoch)

    def predict(self, x_row):
        x_b = np.hstack([x_row, np.ones((x_row.shape[0], 1))])
        return float(self.sigmoid(np.dot(x_b, self.weights)).flatten()[0])


if __name__ == '__main__':

    print("=" * 60)
    print("  Перцептрон: бінарна класифікація")
    print("  Синтез нейронної мережі: скалярні та матричні операції")
    print("=" * 60)

    print("\nDataSet (навчальна пара):")
    print("  Вхід X (5×3)          Вихід Y (5×1)")
    print("  ─────────────────────────────────────")
    for i in range(len(inputs)):
        xi = [int(v) for v in inputs[i]]
        yi = int(outputs[i, 0])
        print(f"  {xi}              -  {yi}")

    NN = NeuralNetwork(inputs, outputs)
    print(f"\nПочаткові W (3 ваги + bias): {NN.weights.flatten()}")
    print("\nНавчання: 25 000 епох (backpropagation) ...")
    NN.train(epochs=25000)

    w = np.round(NN.weights.flatten(), 4)
    print(f"\nНатреновані W: [w1={w[0]}, w2={w[1]}, w3={w[2]}, bias={w[3]}]")
    print(f"Фінальна середня похибка: {NN.error_history[-1]:.7f}")

    # графік динаміки похибки
    plt.figure(figsize=(9, 4))
    plt.plot(NN.epoch_list, NN.error_history,
             color='darkorange', linewidth=1.2)
    plt.title('Динаміка середньої похибки в процесі навчання\n'
              'Перцептрон 3-1 з bias (sigmoid, backpropagation)',
              fontsize=12)
    plt.xlabel('Епоха')
    plt.ylabel('Середня абсолютна похибка')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("\n─── Доведення працездатності: перевірка на DataSet ──────────────")
    print(f"  {'Вхід X':<16} {'Y_очік':>7} {'Y_прогноз':>11}"
          f" {'Клас':>6} {'|Похибка|':>11} {'OK':>3}")
    print("  " + "─" * 57)

    y_pred_all = []
    all_correct = True
    for i in range(len(inputs)):
        xi     = inputs[i:i+1]
        y_true = int(outputs[i, 0])
        y_pred = NN.predict(xi)
        y_pred_all.append(y_pred)
        y_cls  = 1 if y_pred >= 0.5 else 0
        diff   = abs(y_true - y_pred)
        ok     = "✓" if y_cls == y_true else "✗"
        if y_cls != y_true:
            all_correct = False
        xi_list = [int(v) for v in inputs[i]]
        print(f"  {str(xi_list):<16} {y_true:>7}  {y_pred:>10.4f}"
              f" {y_cls:>6}  {diff:>10.4f}  {ok}")

    status = "ПРАВИЛЬНО — всі зразки класифіковано вірно" if all_correct \
             else "є помилки класифікації"
    print(f"\n  Результат: {status}")

    print("\n─── Тест на нових (ненавчальних) прикладах ──────────────────────")
    test_cases = [
        (np.array([[1, 0, 1]]), 1, "x[0]=1 - очікуємо клас 1"),
        (np.array([[1, 1, 0]]), 1, "x[0]=1 - очікуємо клас 1"),
        (np.array([[0, 1, 0]]), 0, "x[0]=0 - очікуємо клас 0"),
        (np.array([[0, 0, 0]]), 0, "всі нулі - клас 0 (перевірка bias)"),
    ]
    print(f"  {'Вхід X':<16} {'Прогноз':>9} {'Клас':>6}"
          f" {'Очік.':>7}  Коментар")
    print("  " + "─" * 58)
    for x_new, expected, comment in test_cases:
        pred   = NN.predict(x_new)
        y_cls  = 1 if pred >= 0.5 else 0
        ok     = "✓" if y_cls == expected else "✗"
        xi_lst = [int(v) for v in x_new[0]]
        print(f"  {str(xi_lst):<16} {pred:>9.4f} {y_cls:>6}"
              f" {expected:>7}  {ok}  {comment}")

    x_idx  = np.arange(len(inputs))
    labels = [str([int(v) for v in inputs[i]]) for i in range(len(inputs))]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].bar(x_idx - 0.2, outputs.flatten(), width=0.35,
                label='Очікуваний Y', color='steelblue', alpha=0.85)
    axes[0].bar(x_idx + 0.2, y_pred_all, width=0.35,
                label='Прогноз мережі', color='darkorange', alpha=0.85)
    axes[0].axhline(0.5, color='red', linestyle='--', linewidth=0.9,
                    label='Поріг класифікації (0.5)')
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0, 1.2)
    axes[0].set_title('Очікуваний вихід vs Прогноз нейромережі', fontsize=11)
    axes[0].set_ylabel('Значення виходу')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3, axis='y')

    abs_errors = [abs(outputs[i, 0] - y_pred_all[i]) for i in range(len(inputs))]
    colors_bar = ['crimson' if e > 0.05 else 'seagreen' for e in abs_errors]
    axes[1].bar(x_idx, abs_errors, color=colors_bar, alpha=0.8)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_title('Абсолютна похибка по кожному зразку\n'
                      '(зелений < 0.05 — прийнятно)', fontsize=11)
    axes[1].set_ylabel('|Y_очік − Y_прогноз|')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.suptitle('Верифікація нейронної мережі 3-1+bias (Варіант 11)',
                 fontsize=12)
    plt.tight_layout()
    plt.show()

    # висновки
    max_err = max(abs_errors)
    w = NN.weights.flatten()
    print("\n" + "=" * 60)
    print("  ВИСНОВКИ")
    print("=" * 60)
    print(f"""
        Перцептрон 3-1 з bias навчено лише матричними операціями numpy
        (без ML-бібліотек). Мережа виділила ознаку x[0] (найбільша вага w1).
        
          Ваги: w1={w[0]:.4f}, w2={w[1]:.4f}, w3={w[2]:.4f}, bias={w[3]:.4f}
          Похибка: {NN.error_history[-1]:.7f}   Макс. відхилення: {max_err:.6f}
          Класифікація DataSet: {status}
        
        Працездатність доведена: всі 5 зразків класифіковано правильно.
        """)

