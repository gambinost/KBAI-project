import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from langchain_chroma import Chroma
from dotenv import load_dotenv
from src.embeddings import get_embeddings
from src.rag_config import SIMILARITY_THRESHOLD, VECTORSTORE_PATH

load_dotenv()

st.set_page_config(
    page_title="KBAI RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ──────────────────────────────────────────────────
st.markdown(
    """
<style>
    .stApp { background: linear-gradient(135deg, #0c0c1d 0%, #141428 50%, #0f1a30 100%); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c0c1d 0%, #141428 100%);
        border-right: 1px solid rgba(124,58,237,0.15);
    }
    [data-testid="stSidebar"] .sidebar-content { padding-top: 2rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
        font-size: 0.95rem;
        color: #6b7280;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(124,58,237,0.25), rgba(6,182,212,0.25));
        color: #f9fafb !important;
    }
    .stTabs [data-baseweb="tab-panel"] { padding-top: 1rem; }
    .stat-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        backdrop-filter: blur(20px);
        transition: all 0.3s ease;
    }
    .stat-card:hover {
        border-color: rgba(124,58,237,0.4);
        background: rgba(255,255,255,0.05);
        box-shadow: 0 0 30px rgba(124,58,237,0.08);
    }
    .stat-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #6b7280;
        margin-bottom: 6px;
    }
    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #06b6d4, #7c3aed, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .source-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(124,58,237,0.2), rgba(6,182,212,0.2));
        border: 1px solid rgba(124,58,237,0.3);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.75rem;
        color: #c4b5fd;
        margin: 2px;
    }
    .score-badge {
        display: inline-block;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 0.72rem;
        font-weight: 600;
        margin: 2px;
    }
    .score-high { background: rgba(34,197,94,0.2); border: 1px solid rgba(34,197,94,0.4); color: #86efac; }
    .score-mid  { background: rgba(234,179,8,0.2); border: 1px solid rgba(234,179,8,0.4); color: #fde047; }
    .score-low  { background: rgba(239,68,68,0.2); border: 1px solid rgba(239,68,68,0.4); color: #fca5a5; }
    .chunk-card {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 18px 20px;
        margin: 8px 0;
        border-left: 3px solid #7c3aed;
        transition: all 0.2s ease;
    }
    .chunk-card:hover { border-color: rgba(124,58,237,0.35); background: rgba(255,255,255,0.035); }
    .header-gradient {
        background: linear-gradient(135deg, #06b6d4, #7c3aed, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
    }
    .divider-gradient {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(124,58,237,0.3), transparent);
        border: none;
    }
    .msg-user {
        background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(6,182,212,0.1));
        border-radius: 16px 16px 4px 16px;
        padding: 14px 18px;
        margin: 8px 0;
        border: 1px solid rgba(124,58,237,0.2);
        color: #f9fafb;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    .msg-assistant {
        background: rgba(255,255,255,0.03);
        border-radius: 16px 16px 16px 4px;
        padding: 14px 18px;
        margin: 8px 0;
        border: 1px solid rgba(255,255,255,0.06);
        color: #f9fafb;
        white-space: normal;
        overflow-wrap: anywhere;
    }
    .msg-user *, .msg-assistant * {
        color: inherit;
    }
    .msg-user a, .msg-assistant a {
        color: #c4b5fd;
        text-decoration: underline;
    }
    .msg-user code, .msg-assistant code {
        color: #f9fafb;
        background: rgba(255,255,255,0.08);
        padding: 0 0.25rem;
        border-radius: 6px;
    }
    .msg-assistant p { margin: 0.35rem 0; }
    .msg-assistant h1, .msg-assistant h2, .msg-assistant h3, .msg-assistant h4 { margin: 0.7rem 0 0.35rem; }
    .msg-assistant ul, .msg-assistant ol { margin: 0.35rem 0 0.35rem 1.25rem; }
    .msg-assistant table { margin: 0.5rem 0; }
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(124,58,237,0.3); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(124,58,237,0.5); }
    .stChatInput textarea { border-radius: 12px !important; }
    .stExpander { border-radius: 12px !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ─── CACHED RESOURCES ─────────────────────────────────────────────
@st.cache_resource
def get_vectorstore():
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=VECTORSTORE_PATH,
        embedding_function=embeddings,
    )


@st.cache_resource
def get_embeddings_model():
    return get_embeddings()


@st.cache_data(show_spinner=False)
def _fetch_chrome_data():
    vs = get_vectorstore()
    data = vs._collection.get(include=["embeddings", "documents", "metadatas"])
    chunks = []
    for i in range(len(data["ids"])):
        meta = data["metadatas"][i] if data["metadatas"] else {}
        chunks.append(
            {
                "id": data["ids"][i],
                "text": data["documents"][i],
                "source": meta.get("source", "unknown") if meta else "unknown",
                "page": str(meta.get("page", "N/A")) if meta else "N/A",
            }
        )
    embeddings = (
        np.array(data["embeddings"])
        if data.get("embeddings") is not None and len(data["embeddings"]) > 0
        else np.array([])
    )
    return chunks, embeddings


@st.cache_data(show_spinner=False)
def get_all_chunks():
    chunks, _ = _fetch_chrome_data()
    return chunks


@st.cache_data(show_spinner=False)
def get_embeddings_matrix():
    _, embeddings = _fetch_chrome_data()
    return embeddings


@st.cache_data(show_spinner=False)
def compute_projection(_embeddings, method="tsne", n_components=2):
    if len(_embeddings) == 0:
        return np.array([])
    if method == "tsne":
        perp = min(30, max(2, len(_embeddings) - 1))
        reducer = TSNE(
            n_components=n_components,
            random_state=42,
            perplexity=perp,
            max_iter=1000,
            learning_rate="auto",
        )
    else:
        reducer = PCA(n_components=n_components, random_state=42)
    return reducer.fit_transform(_embeddings)


# ─── HELPER FUNCTIONS ─────────────────────────────────────────────
def score_class(score: float) -> str:
    if score >= 0.85:
        return "score-high"
    if score >= 0.70:
        return "score-mid"
    return "score-low"


def _compact_blank_lines(text: str) -> str:
    """Reduce excessive vertical whitespace in model output.

    Streamlit chat bubbles use `white-space: pre-wrap`, so multiple consecutive
    blank lines from PDF extraction/LLM formatting become huge gaps.

    We compact runs of 3+ newlines down to 2 newlines, but preserve code blocks.
    """

    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    parts = normalized.split("```")
    for i in range(0, len(parts), 2):
        # Outside code fences: collapse "many blank lines" -> a single blank line.
        parts[i] = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", parts[i])
        # Also trim trailing spaces on otherwise-empty lines.
        parts[i] = re.sub(r"[ \t]+\n", "\n", parts[i])

    return "```".join(parts).strip()


def ask_question(question: str):
    vs = get_vectorstore()
    docs_with_scores = vs.similarity_search_with_relevance_scores(question, k=5)
    filtered = [
        (doc, score) for doc, score in docs_with_scores if score >= SIMILARITY_THRESHOLD
    ]

    if not filtered:
        all_scored = [(doc, score) for doc, score in docs_with_scores]
        if all_scored:
            best_score = max(s for _, s in all_scored)
            return None, None, all_scored, best_score
        return None, None, [], 0.0

    from src.chain import llm, prompt_template, DISCLAIMER

    context = "\n\n".join(doc.page_content for doc, _ in filtered)
    messages = prompt_template.format_messages(context=context, question=question)
    answer = llm.invoke(messages).content + DISCLAIMER

    return answer, filtered, docs_with_scores, None


# ─── SIDEBAR ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="header-gradient">KBAI RAG</p>', unsafe_allow_html=True)
    st.markdown("---")

    chunks = get_all_chunks()
    sources = sorted(set(c["source"] for c in chunks))

    st.markdown("### Assets")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Chunks</div><div class="stat-value">{len(chunks)}</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Sources</div><div class="stat-value">{len(sources)}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Documents")
    for src in sources:
        count = sum(1 for c in chunks if c["source"] == src)
        short_name = src.rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
        st.markdown(
            f'<span class="source-badge">{short_name}</span> <small style="color:#6b7280">{count} chunks</small>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<small style="color:#6b7280">Model: Qwen3-32B<br>Embeddings: all-MiniLM-L6-v2<br>Threshold: 0.65</small>',
        unsafe_allow_html=True,
    )

# ─── MAIN CONTENT ──────────────────────────────────────────────────
st.markdown('<p class="header-gradient">RAG Assistant</p>', unsafe_allow_html=True)
st.markdown('<hr class="divider-gradient">', unsafe_allow_html=True)

tab_chat, tab_docs, tab_viz = st.tabs(["Chat", "Documents", "Embeddings"])

# ─── CHAT TAB ─────────────────────────────────────────────────────
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="msg-user">{msg["content"]}</div>', unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="msg-assistant">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    if prompt := st.chat_input("Ask about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.markdown(f'<div class="msg-user">{prompt}</div>', unsafe_allow_html=True)

        with st.spinner("Retrieving and reasoning..."):
            answer, filtered, all_scored, best_score = ask_question(prompt)

        if answer is None:
            if not all_scored:
                response = "No documents found in the knowledge base."
            else:
                response = (
                    f"No documents met the similarity threshold (0.65). "
                    f"Best match scored **{best_score:.2%}**. "
                    f"Try rephrasing your question."
                )
                with st.expander("Top results (below threshold)"):
                    for doc, score in all_scored:
                        src = doc.metadata.get("source", "unknown")
                        pg = doc.metadata.get("page", "?")
                        short = src.rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
                        st.markdown(
                            f'<div class="chunk-card">'
                            f'<span class="source-badge">{short}</span> '
                            f'<span class="score-badge {score_class(score)}">{score:.2%}</span> '
                            f'<small style="color:#6b7280">Page {pg}</small><br>'
                            f'<small style="color:#9ca3af">{doc.page_content[:300]}...</small>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )
            response = _compact_blank_lines(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.markdown(
                f'<div class="msg-assistant">{response}</div>', unsafe_allow_html=True
            )
        else:
            answer = _compact_blank_lines(answer)
            sources_html = " &nbsp;".join(
                f'<span class="source-badge">{doc.metadata.get("source", "unknown").rsplit(".", 1)[0].split("/")[-1].split(chr(92))[-1]}</span>'
                f'<span class="score-badge {score_class(score)}">{score:.2%}</span>'
                for doc, score in filtered
            )
            full = f"{answer}<br><hr class='divider-gradient'><small style='color:#6b7280'>Sources:</small> {sources_html}"
            st.session_state.messages.append({"role": "assistant", "content": full})
            st.markdown(
                f'<div class="msg-assistant">{full}</div>', unsafe_allow_html=True
            )

            with st.expander("Retrieved chunks"):
                for i, (doc, score) in enumerate(filtered, 1):
                    src = doc.metadata.get("source", "unknown")
                    pg = doc.metadata.get("page", "?")
                    short = src.rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
                    st.markdown(
                        f'<div class="chunk-card">'
                        f"<strong>#{i}</strong> "
                        f'<span class="source-badge">{short}</span> '
                        f'<span class="score-badge {score_class(score)}">{score:.2%}</span> '
                        f'<small style="color:#6b7280">Page {pg}</small><br>'
                        f'<small style="color:#9ca3af">{doc.page_content[:400]}</small>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    if st.session_state.messages:
        if st.button("Clear chat", key="clear_chat"):
            st.session_state.messages = []
            st.rerun()

# ─── DOCUMENTS TAB ────────────────────────────────────────────────
with tab_docs:
    chunks = get_all_chunks()
    sources = sorted(set(c["source"] for c in chunks))

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Total Chunks</div><div class="stat-value">{len(chunks)}</div></div>',
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Unique Sources</div><div class="stat-value">{len(sources)}</div></div>',
            unsafe_allow_html=True,
        )
    with col_c:
        avg = len(chunks) / max(len(sources), 1)
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Avg Chunks/Source</div><div class="stat-value">{avg:.0f}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        search = st.text_input(
            "Search", placeholder="Search chunk text...", label_visibility="collapsed"
        )
    with col2:
        src_opts = ["All"] + [
            s.rsplit(".", 1)[0].split("/")[-1].split("\\")[-1] for s in sources
        ]
        source_filter = st.selectbox("Source", src_opts, label_visibility="collapsed")
    with col3:
        pages = sorted(
            set(str(c["page"]) for c in chunks if c["page"] != "N/A"),
            key=lambda x: int(x) if x.isdigit() else 0,
        )
        page_filter = st.selectbox(
            "Page", ["All"] + pages, label_visibility="collapsed"
        )

    filtered = chunks
    if search:
        filtered = [c for c in filtered if search.lower() in c["text"].lower()]
    if source_filter != "All":
        filtered = [
            c
            for c in filtered
            if c["source"].rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
            == source_filter
        ]
    if page_filter != "All":
        filtered = [c for c in filtered if str(c["page"]) == page_filter]

    st.markdown(
        f"<small style='color:#6b7280'>Showing {len(filtered)} of {len(chunks)} chunks</small>",
        unsafe_allow_html=True,
    )

    for i, c in enumerate(filtered):
        short = c["source"].rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
        txt = c["text"][:350] + ("..." if len(c["text"]) > 350 else "")
        st.markdown(
            f'<div class="chunk-card">'
            f'<span class="source-badge">{short}</span> '
            f'<small style="color:#6b7280">Page {c["page"]}</small> '
            f'<small style="color:#4b5563">{len(c["text"])} chars</small><br>'
            f'<small style="color:#9ca3af">{txt}</small>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if i >= 49:
            st.info(
                f"Showing first 50 of {len(filtered)} results. Use filters to narrow down."
            )
            break

# ─── EMBEDDINGS TAB ───────────────────────────────────────────────
with tab_viz:
    embeddings = get_embeddings_matrix()
    chunks = get_all_chunks()

    if len(embeddings) == 0 or len(chunks) == 0:
        st.warning(
            "No embedding data available. Make sure the vector store has been created."
        )
    else:
        st.markdown(
            f"<small style='color:#6b7280'>{len(chunks)} chunks | {embeddings.shape[1]} dimensions</small>",
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            method = st.selectbox("Reduction", ["t-SNE", "PCA"], key="viz_method")
        with col2:
            color_by = st.selectbox("Color by", ["source", "page"], key="viz_color")
        with col3:
            viz_type = st.selectbox(
                "Chart", ["2D Scatter", "3D Scatter", "Density"], key="viz_type"
            )

        if st.button(
            "Generate Visualization", type="primary", use_container_width=True
        ):
            df = pd.DataFrame(chunks)

            if viz_type == "2D Scatter":
                coords = compute_projection(embeddings, method.lower(), 2)
                if len(coords) == 0:
                    st.error("Could not compute projection.")
                else:
                    df["x"] = coords[:, 0]
                    df["y"] = coords[:, 1]
                    df["preview"] = df["text"].str[:120] + "..."
                    df["short_src"] = df["source"].apply(
                        lambda s: s.rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
                    )

                    color_col = "short_src" if color_by == "source" else "page"
                    if color_by == "page":
                        df["page_num"] = (
                            pd.to_numeric(df["page"], errors="coerce")
                            .fillna(0)
                            .astype(int)
                        )
                        color_col = "page_num"

                    fig = px.scatter(
                        df,
                        x="x",
                        y="y",
                        color=color_col,
                        hover_data={
                            "preview": True,
                            "short_src": True,
                            "page": True,
                            "x": False,
                            "y": False,
                        },
                        title=f"{method} 2D Projection of Chunk Embeddings",
                        color_continuous_scale="Viridis",
                        opacity=0.75,
                    )
                    fig.update_traces(
                        marker=dict(size=7, line=dict(width=0.5, color="white"))
                    )
                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=650,
                        font=dict(family="Inter, system-ui, sans-serif", size=12),
                        xaxis_title=f"{method} Component 1",
                        yaxis_title=f"{method} Component 2",
                        legend=dict(font=dict(size=10), title_font=dict(size=11)),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            elif viz_type == "3D Scatter":
                n_comp = 3 if method == "t-SNE" else min(3, embeddings.shape[1])
                coords = compute_projection(embeddings, method.lower(), n_comp)
                if len(coords) == 0:
                    st.error("Could not compute projection.")
                else:
                    df["x"] = coords[:, 0]
                    df["y"] = coords[:, 1]
                    df["z"] = coords[:, 2]
                    df["preview"] = df["text"].str[:120] + "..."
                    df["short_src"] = df["source"].apply(
                        lambda s: s.rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
                    )

                    color_col = "short_src" if color_by == "source" else "page"
                    if color_by == "page":
                        df["page_num"] = (
                            pd.to_numeric(df["page"], errors="coerce")
                            .fillna(0)
                            .astype(int)
                        )
                        color_col = "page_num"

                    fig = px.scatter_3d(
                        df,
                        x="x",
                        y="y",
                        z="z",
                        color=color_col,
                        hover_data={
                            "preview": True,
                            "short_src": True,
                            "page": True,
                            "x": False,
                            "y": False,
                            "z": False,
                        },
                        title=f"{method} 3D Projection of Chunk Embeddings",
                        color_continuous_scale="Viridis",
                        opacity=0.7,
                    )
                    fig.update_traces(marker=dict(size=3))
                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        scene=dict(
                            xaxis_title=f"{method} 1",
                            yaxis_title=f"{method} 2",
                            zaxis_title=f"{method} 3",
                        ),
                        height=700,
                        font=dict(family="Inter, system-ui, sans-serif", size=12),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            elif viz_type == "Density":
                coords = compute_projection(embeddings, method.lower(), 2)
                if len(coords) == 0:
                    st.error("Could not compute projection.")
                else:
                    df["x"] = coords[:, 0]
                    df["y"] = coords[:, 1]
                    df["short_src"] = df["source"].apply(
                        lambda s: s.rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
                    )

                    fig = go.Figure()

                    fig.add_trace(
                        go.Histogram2dContour(
                            x=df["x"],
                            y=df["y"],
                            colorscale="Viridis",
                            reversescale=True,
                            contours=dict(showlines=True),
                            showscale=True,
                        )
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=df["x"],
                            y=df["y"],
                            mode="markers",
                            marker=dict(
                                size=4, opacity=0.5, color="rgba(255,255,255,0.6)"
                            ),
                            text=df["short_src"],
                            hovertemplate="<b>%{text}</b><br>X: %{x:.1f}<br>Y: %{y:.1f}<extra></extra>",
                        )
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        title=f"{method} Density Map of Chunk Embeddings",
                        height=650,
                        xaxis_title=f"{method} Component 1",
                        yaxis_title=f"{method} Component 2",
                        font=dict(family="Inter, system-ui, sans-serif", size=12),
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with st.expander("Source Distribution"):
            source_counts = pd.Series(
                [
                    c["source"].rsplit(".", 1)[0].split("/")[-1].split("\\")[-1]
                    for c in chunks
                ]
            ).value_counts()
            fig_bar = px.bar(
                x=source_counts.index,
                y=source_counts.values,
                labels={"x": "Source", "y": "Chunks"},
                color=source_counts.values,
                color_continuous_scale="Viridis",
            )
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=400,
                font=dict(family="Inter, system-ui, sans-serif"),
            )
            fig_bar.update_coloraxes(showscale=False)
            st.plotly_chart(fig_bar, use_container_width=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Chunks", len(chunks))
            with col2:
                st.metric("Unique Sources", len(set(c["source"] for c in chunks)))
            with col3:
                dim = embeddings.shape[1] if len(embeddings) > 0 else 0
                st.metric("Embedding Dim", dim)
