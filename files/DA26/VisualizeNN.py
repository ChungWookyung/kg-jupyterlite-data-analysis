# Neural Network Architecture & Weight Visualizer (Pyodide / Matplotlib pure)
# Based on the work by Milo Spencer-Harper, Oli Blum, and Jianzheng Liu;
# updated for Japanese lectures with zero external dependencies and safe bounds.

from math import atan2, cos, sin
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


POS_COLOR = "#e07a24"  # オレンジ：正の重み（＋）
NEG_COLOR = "#2b6cb0"  # 青：負の重み（−）
NEUTRAL_COLOR = "#64748b"  # グレー：構造のみ（学習前）


class DrawNN:
    """Visualize a fully-connected neural network structure and learned weights.

    Parameters
    ----------
    neural_network : sequence of int
        Number of neurons per layer from input to output, e.g. [4, 8, 4, 3].
    weights_list : list of ndarray, optional
        Weight matrices from sklearn MLPClassifier.coefs_. If None, draws
        structure only with uniform neutral lines.
    input_labels : list of str, optional
        Labels displayed beside the input layer neurons.
    output_labels : list of str, optional
        Labels displayed beside the output layer neurons.
    title : str, optional
        Custom figure title.
    """

    def __init__(
        self,
        neural_network,
        weights_list=None,
        input_labels=None,
        output_labels=None,
        title=None,
    ):
        self.neural_network = [int(n) for n in neural_network]
        self.weights_list = weights_list
        self.input_labels = input_labels
        self.output_labels = output_labels
        self.title = title

    def draw(self, ax=None, show=True):
        layers = self.neural_network
        n_layers = len(layers)
        widest = max(layers)

        # Adaptive spacing so small (4,2) and large (20,10) networks both fit cleanly
        x_step = 4.6
        y_step = min(1.8, 12.5 / max(widest, 1))
        radius = min(0.40, y_step * 0.36)

        created_fig = ax is None
        if created_fig:
            fig_h = max(5.2, min(8.2, 1.4 + widest * y_step * 0.55))
            fig, ax = plt.subplots(figsize=(10.8, fig_h))
        else:
            fig = ax.figure

        # Compute (x, y) coordinates for every neuron in every layer (left -> right)
        coords = []
        for li, count in enumerate(layers):
            x = li * x_step
            y_top = (count - 1) * y_step / 2.0
            layer_pts = [(x, y_top - ni * y_step) for ni in range(count)]
            coords.append(layer_pts)

        # Determine global max weight for clean visual scaling
        has_weights = self.weights_list is not None
        if has_weights:
            max_abs = max(
                (float(np.max(np.abs(w))) for w in self.weights_list if w.size > 0),
                default=1.0,
            )
            max_abs = max(max_abs, 1e-6)
        else:
            max_abs = 1.0

        # Draw edges first so circles sit cleanly on top
        show_weight_text = has_weights and widest <= 8
        for li in range(n_layers - 1):
            src_pts = coords[li]
            dst_pts = coords[li + 1]
            W = self.weights_list[li] if has_weights else None

            for i, (x1, y1) in enumerate(src_pts):
                for j, (x2, y2) in enumerate(dst_pts):
                    angle = atan2(y2 - y1, x2 - x1)
                    sx = x1 + radius * cos(angle)
                    sy = y1 + radius * sin(angle)
                    ex = x2 - radius * cos(angle)
                    ey = y2 - radius * sin(angle)

                    if has_weights:
                        w = float(W[i, j])
                        aw = abs(w)
                        norm_w = aw / max_abs
                        color = POS_COLOR if w >= 0 else NEG_COLOR
                        lw = 0.45 + 3.8 * (norm_w ** 1.1)
                        alpha = 0.22 + 0.73 * (norm_w ** 0.85)
                    else:
                        w = 0.0
                        aw = 0.0
                        color = NEUTRAL_COLOR
                        lw = 1.0
                        alpha = 0.45

                    ax.plot(
                        [sx, ex],
                        [sy, ey],
                        color=color,
                        linewidth=lw,
                        alpha=alpha,
                        zorder=1,
                    )

                    # Annotate only notably strong weights on compact networks
                    if show_weight_text and aw >= max(0.55, 0.55 * max_abs):
                        t = 0.28 + 0.44 * ((i + j) % 3) / 2.0
                        tx = sx + t * (ex - sx)
                        ty = sy + t * (ey - sy)
                        ax.text(
                            tx,
                            ty,
                            f"{w:+.2f}",
                            fontsize=7.5,
                            ha="center",
                            va="center",
                            color="#1e293b",
                            bbox=dict(
                                boxstyle="round,pad=0.14",
                                facecolor="white",
                                edgecolor="none",
                                alpha=0.82,
                            ),
                            zorder=3,
                        )

        # Draw neurons
        layer_fills = ["#dbeafe", "#fef3c7", "#dcfce7"]
        layer_edges = ["#1d4ed8", "#b45309", "#15803d"]
        for li, layer_pts in enumerate(coords):
            if li == 0:
                fc, ec = layer_fills[0], layer_edges[0]
            elif li == n_layers - 1:
                fc, ec = layer_fills[2], layer_edges[2]
            else:
                fc, ec = layer_fills[1], layer_edges[1]

            font_sz = 9.5 if radius >= 0.30 else 7.5
            for ni, (x, y) in enumerate(layer_pts):
                circle = plt.Circle(
                    (x, y),
                    radius=radius,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=1.6,
                    zorder=4,
                )
                ax.add_patch(circle)
                ax.text(
                    x,
                    y,
                    str(ni + 1),
                    fontsize=font_sz,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    color="#0f172a",
                    zorder=5,
                )

                if li == 0 and self.input_labels and ni < len(self.input_labels):
                    ax.text(
                        x - radius - 0.25,
                        y,
                        self.input_labels[ni],
                        fontsize=10,
                        ha="right",
                        va="center",
                        color="#1e293b",
                    )
                if (
                    li == n_layers - 1
                    and self.output_labels
                    and ni < len(self.output_labels)
                ):
                    ax.text(
                        x + radius + 0.25,
                        y,
                        self.output_labels[ni],
                        fontsize=10,
                        ha="left",
                        va="center",
                        color="#1e293b",
                    )

        # Layer column headers
        y_header = (widest - 1) * y_step / 2.0 + radius + 0.75
        for li, count in enumerate(layers):
            x = li * x_step
            if li == 0:
                label = f"入力層\n({count}個)"
            elif li == n_layers - 1:
                label = f"出力層\n({count}個)"
            else:
                label = f"隠れ層 {li}\n({count}個)"
            ax.text(
                x,
                y_header,
                label,
                fontsize=11,
                fontweight="bold",
                ha="center",
                va="bottom",
                color="#0f172a",
            )

        # Title and legend
        if self.title:
            title_text = self.title
        elif has_weights:
            title_text = f"学習済みニューラルネットワークの重み構造 {tuple(layers)}"
        else:
            title_text = f"ニューラルネットワークの構造 {tuple(layers)}"
        ax.set_title(title_text, fontsize=13.5, fontweight="bold", pad=14)

        if has_weights:
            legend_handles = [
                Line2D([0], [0], color=POS_COLOR, lw=3.2, label="正の重み（＋）：値が大きいほど出力を強める"),
                Line2D([0], [0], color=NEG_COLOR, lw=3.2, label="負の重み（−）：値が大きいほど出力を抑える"),
                Line2D([0], [0], color="#94a3b8", lw=0.8, label="細い・薄い線：影響が小さい重み（0に近い）"),
            ]
            ax.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.10),
                ncol=1,
                frameon=True,
                facecolor="white",
                edgecolor="#cbd5e1",
                fontsize=9.5,
            )

        x_pad_left = 3.2 if self.input_labels else 1.2
        x_pad_right = 2.8 if self.output_labels else 1.2
        y_lim_half = (widest - 1) * y_step / 2.0 + radius + 0.8
        ax.set_xlim(-x_pad_left, (n_layers - 1) * x_step + x_pad_right)
        ax.set_ylim(-y_lim_half, y_header + 1.15)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

        if created_fig:
            fig.tight_layout()
            if show:
                plt.show()
        return fig
