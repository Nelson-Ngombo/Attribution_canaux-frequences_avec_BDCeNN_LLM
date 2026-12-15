"""
Graph rendering engine. Produces dynamic interactive network visualizations
with color-coded edges (red = co-channel, orange = adjacent, gray = clear)
and colored nodes per assigned channel.

Uses Plotly as the primary backend. PyVis is available as an experimental
alternative but fails gracefully if unavailable or if rendering errors occur.
"""
from typing import Optional
import numpy as np
import plotly.graph_objects as go

from graph_model import InterferenceGraph


# Configuration des couleurs conformes au thème d'architecture
# Ni rouge ni orange : ces deux teintes sont réservées aux conflits
CHANNEL_PALETTE = [
    "#257de0", "#f2a600", "#6a4ce2", "#00b894", "#008a17",
    "#ee7fac", "#64748b", "#0e4f8a", "#a3b818", "#17a2b8",
    "#8c6d4f", "#b39ddb", "#7fb3f0", "#4d7c0f", "#c084fc",
    "#0f766e", "#d6b656", "#94a3b8", "#be7fb1", "#334155",
]

EDGE_COLOR_CLEAR = "#d5dce6"       # Gris : hors conflit
EDGE_COLOR_COCHANNEL = "#dc2626"   # Rouge : conflit co-canal strict (Eq. 4)
EDGE_COLOR_ADJACENT = "#ea7a0c"    # Orange : conflit adjacent strict (Eq. 5)


def channel_color(channel_index: int, dark: bool = False) -> str:
    """Attribue une couleur stable à chaque canal."""
    color = CHANNEL_PALETTE[channel_index % len(CHANNEL_PALETTE)]
    if not dark:
        return color
    # Même teinte, mélangée à 35 % de blanc pour ressortir sur le fond sombre
    return "#" + "".join(f"{int(int(color[k:k + 2], 16) * 0.65 + 255 * 0.35):02x}" for k in (1, 3, 5))


def _label_color(hex_color: str) -> str:
    """Noir ou blanc, selon la luminance du nœud."""
    r, g, b = (int(hex_color[k:k + 2], 16) for k in (1, 3, 5))
    return "#0f172a" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "#ffffff"


def render_topology_plotly(
    graph: InterferenceGraph,
    assignment: Optional[np.ndarray] = None,
    mode: str = "cci",
    show_only_conflicts: bool = False,
    show_labels: bool = True,
    title: str = "",
    label_mode: str = "cell",
    height: int = 620,
    dark: bool = False,
    grid: bool = False,
) -> go.Figure:
    """
    Dessine la topologie géographique du réseau avec Plotly.
    dark : fond sombre, avec des teintes éclaircies. grid : quadrillage du plan.
    label_mode : "cell" écrit le numéro de cellule dans le nœud, "channel" le canal.
    """
    try:
        topology = graph.topology
        positions = topology.positions
        N = graph.N
    except Exception:
        fig = go.Figure()
        fig.add_annotation(
            text="Réseau indisponible.",
            x=0.5, y=0.5, xref="paper", yref="paper",
            showarrow=False, font=dict(size=16, color="#c0392b"),
        )
        return fig

    # Dispatch des arêtes selon leur nature (Chantier A)
    edges_by_status = {"clear": [], "cochannel": [], "adjacent": []}

    for i in range(N):
        for j in range(i + 1, N):
            if graph.W[i, j] == 0:
                continue
            if assignment is None:
                status = "clear"
            else:
                try:
                    status = graph.get_edge_status(i, j, assignment, mode)
                    if status == "no_edge":
                        continue
                except Exception:
                    status = "clear"
            edges_by_status[status].append((i, j, graph.W[i, j]))

    if dark:
        from dashboard.plot_theme import FRAME, GRID, PLOT, SCREEN, TEXT
        clear_color, cochannel_color, adjacent_color = "#35695a", "#ff5a4a", "#ffa033"
        ring, frame, text, paper, plot = PLOT, FRAME, TEXT, SCREEN, PLOT
    else:
        clear_color, cochannel_color, adjacent_color = (EDGE_COLOR_CLEAR, EDGE_COLOR_COCHANNEL,
                                                        EDGE_COLOR_ADJACENT)
        ring, frame, text, paper, plot = "white", "#8c959f", "#4a525b", "rgba(0,0,0,0)", "white"

    edge_traces = []

    def _make_edge_trace(edges_list, color, name, width, dash=None):
        if not edges_list:
            return None
        xs, ys = [], []
        for (i, j, w) in edges_list:
            xs.extend([positions[i, 0], positions[j, 0], None])
            ys.extend([positions[i, 1], positions[j, 1], None])
        return go.Scatter(
            x=xs, y=ys,
            mode="lines",
            line=dict(width=width, color=color, dash=dash),
            hoverinfo="skip",
            name=name,
            showlegend=True,
        )

    if not show_only_conflicts:
        t = _make_edge_trace(edges_by_status["clear"], clear_color,
                              "Sans conflit" if assignment is not None else "Interférence",
                              width=1.0)
        if t: edge_traces.append(t)

    t = _make_edge_trace(edges_by_status["cochannel"], cochannel_color,
                          "Conflit co-canal", width=3.0)
    if t: edge_traces.append(t)

    if mode == "cci_aci":
        t = _make_edge_trace(edges_by_status["adjacent"], adjacent_color,
                              "Conflit adjacent", width=1.8, dash="dot")
        if t: edge_traces.append(t)

    # Tracé des nœuds : taille réduite sur les grands réseaux
    node_size = 24 if N <= 60 else 18
    node_traces = []
    if assignment is not None:
        unique_channels = sorted(set(int(c) for c in assignment))
        for ch in unique_channels:
            idx = [i for i in range(N) if int(assignment[i]) == ch]
            hover_texts = [
                f"Cellule {i}<br>Canal {ch}<br>Degré {int(np.sum(graph.W[i] > 0))}"
                for i in idx
            ]
            node_traces.append(go.Scatter(
                x=positions[idx, 0],
                y=positions[idx, 1],
                mode="markers+text" if show_labels else "markers",
                marker=dict(
                    size=node_size,
                    color=channel_color(ch, dark),
                    line=dict(width=2, color=ring),
                ),
                text=([str(ch if label_mode == "channel" else i) for i in idx]
                      if show_labels else None),
                textposition="middle center",
                textfont=dict(size=10, color=_label_color(channel_color(ch, dark))),
                hovertext=hover_texts,
                hoverinfo="text",
                name=f"Canal {ch}",
                showlegend=True,
            ))
    else:
        hover_texts = [
            f"Cellule {i}<br>Degré {int(np.sum(graph.W[i] > 0))}"
            for i in range(N)
        ]
        node_traces.append(go.Scatter(
            x=positions[:, 0],
            y=positions[:, 1],
            mode="markers+text" if show_labels else "markers",
            marker=dict(size=node_size, color="#7df0b2" if dark else "#1f4e7d",
                        line=dict(width=2, color=ring)),
            text=[str(i) for i in range(N)] if show_labels else None,
            textposition="middle center",
            textfont=dict(size=10, color="#0f172a" if dark else "white"),
            hovertext=hover_texts,
            hoverinfo="text",
            name="Cellules",
            showlegend=True,
        ))

    # Cadre de la zone, gradué comme un plan
    margin = 0.04 * topology.area
    axis = dict(range=[-margin, topology.area + margin], showgrid=grid, gridcolor=GRID if dark else "#e3e6ea", zeroline=False,
                showline=True, mirror=True, linecolor=frame, ticks="outside",
                tickcolor=frame, tickfont=dict(size=11, color=text))

    fig = go.Figure(data=edge_traces + node_traces)
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color="#1e293b")),
        showlegend=True,
        hovermode="closest",
        modebar=dict(orientation="v"),
        margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        # Même échelle sur les deux axes : la zone carrée reste carrée, au centre
        xaxis=dict(constrain="domain", **axis),
        yaxis=dict(scaleanchor="x", constrain="domain", **axis),
        separators=",\u202f",
        plot_bgcolor=plot, paper_bgcolor=paper,
        height=height,
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="left", x=0,
                    font=dict(size=12, color=text)),
    )
    return fig


def render_topology_pyvis_html(
    graph: InterferenceGraph,
    assignment: Optional[np.ndarray] = None,
    mode: str = "cci",
    show_only_conflicts: bool = False,
    height: str = "600px",
) -> str:
    """
    Dessine la topologie du réseau avec PyVis.
    """
    try:
        from pyvis.network import Network
    except ImportError:
        return (
            '<div style="padding: 2rem; text-align: center; color: #c0392b;">'
            'Le paquet pyvis n\'est pas installé.'
            '</div>'
        )

    try:
        net = Network(height=height, width="100%",
                      bgcolor="#ffffff", font_color="#000000", notebook=False)
        net.barnes_hut()

        N = graph.N
        for i in range(N):
            if assignment is not None:
                color = channel_color(int(assignment[i]))
                label = f"{i} (ch{int(assignment[i])})"
            else:
                color = "#87ceeb"
                label = str(i)
            net.add_node(i, label=label, color=color, size=20)

        for i in range(N):
            for j in range(i + 1, N):
                if graph.W[i, j] == 0:
                    continue
                if assignment is not None:
                    status = graph.get_edge_status(i, j, assignment, mode)
                    if status == "no_edge":
                        continue
                    if status == "cochannel":
                        color = EDGE_COLOR_COCHANNEL
                    elif status == "adjacent" and mode == "cci_aci":
                        color = EDGE_COLOR_ADJACENT
                    else:
                        if show_only_conflicts:
                            continue
                        color = EDGE_COLOR_CLEAR
                else:
                    color = EDGE_COLOR_CLEAR
                net.add_edge(i, j, color=color, width=float(graph.W[i, j]))

        try:
            return net.generate_html(notebook=False)
        except TypeError:
            return net.generate_html()
    except Exception as e:
        return (
            f'<div style="padding: 2rem; text-align: center; color: #c0392b;">'
            f'Échec du rendu PyVis : {e}'
            f'</div>'
        )