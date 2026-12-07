"""Demo interface: pick products (or load a real user's history) and see live top-10 recommendations.

Run locally from the repository root:   streamlit run app/Recommendations.py
Recommendations are computed live from small artifacts built from the frozen dataset (see src/serving/recommend.py).
Every request goes through the basic guardrails (src/guardrails/basic.py). Optional: item-text retrieval
(set ITEM_INDEX_DIR, see src/retrieval/item_index.py) next to the SASRec / Model 1 checkpoints.
"""
import sys
import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.guardrails.basic import RejectionLog  # noqa: E402
from src.serving.guarded import explain, guarded_table  # noqa: E402
from src.serving.recommend import Recommender  # noqa: E402

st.set_page_config(page_title='Skin care recommender', layout='wide')


@st.cache_resource
def load_recommender():
    artifacts = Path(os.environ.get('DEMO_ARTIFACTS', ROOT / 'app' / 'artifacts'))
    recommender = Recommender(artifacts)
    checkpoint = os.environ.get('SASREC_CHECKPOINT')
    checksum = os.environ.get('SASREC_CHECKPOINT_SHA256')
    if bool(checkpoint) != bool(checksum):
        raise ValueError('Set both SASREC_CHECKPOINT and SASREC_CHECKPOINT_SHA256')
    if checkpoint:
        from src.serving.sasrec import register_sasrec
        register_sasrec(recommender, checkpoint, checksum, artifacts)
    model1_checkpoint = os.environ.get('MODEL1_CHECKPOINT')
    model1_checksum = os.environ.get('MODEL1_CHECKPOINT_SHA256')
    if bool(model1_checkpoint) != bool(model1_checksum):
        raise ValueError('Set both MODEL1_CHECKPOINT and MODEL1_CHECKPOINT_SHA256')
    if model1_checkpoint:
        from src.serving.sasrec import register_model1
        register_model1(recommender, model1_checkpoint, model1_checksum, artifacts)
    return recommender


@st.cache_resource
def load_index():
    """Optional item-text retrieval index (MiniLM, 25,903 products). Returns (index, note)."""
    folder = os.environ.get('ITEM_INDEX_DIR')
    if not folder:
        return None, 'not loaded (set ITEM_INDEX_DIR)'
    try:
        from src.retrieval.item_index import ItemIndex
        return ItemIndex.load(folder), 'loaded'
    except Exception as error:      # a missing or unverified index must never stop the recommendation page
        return None, f'not loaded ({type(error).__name__}: {error})'


rec = load_recommender()
index, index_note = load_index()
if 'history' not in st.session_state:
    st.session_state.history = []
if 'rejections' not in st.session_state:
    st.session_state.rejections = RejectionLog()      # holds only request id, reason code and time


def add_item(item_idx):
    if item_idx not in st.session_state.history:
        st.session_state.history.append(int(item_idx))


def remove_item(item_idx):
    st.session_state.history = [i for i in st.session_state.history if i != item_idx]


def load_example():
    row = rec.examples.sample(1).iloc[0]
    st.session_state.history = [int(i) for i in row['train_items']]
    st.session_state.example_user = int(row['user_idx'])


st.title('Personalised skin-care recommendations')
st.caption('Team 5, Topic 22: Personalization and Recommendation Under Privacy Constraints. '
           'Scores are computed live from the frozen Amazon Reviews 2023 Skin Care dataset '
           '(56,017 users, 25,903 products).')

with st.sidebar:
    st.header('Settings')
    method = st.radio('Recommender', rec.methods, index=rec.methods.index('markov'),
                      help='popularity: most bought products. markov: common next purchases. '
                           'sasrec: a trained model using the order of your recent purchases. '
                           'model1: a student model trained with profile guidance.')
    k = st.slider('Number of recommendations', 3, 20, 10)
    st.button('Load a real example user', on_click=load_example)
    st.button('Clear my history', on_click=lambda: st.session_state.update(history=[]))
    with st.expander('What is loaded in this app'):
        for name in ('popularity', 'markov', 'sasrec', 'model1'):
            st.write(f"- **{name}**: {'loaded' if name in rec.methods else 'not loaded'}")
        st.write('- **guardrails**: on for every request')
        st.write(f'- **item-text retrieval**: {index_note}')
        st.caption('sasrec and model1 load when their checkpoint and SHA-256 variables are set. '
                   'The multi-agent controller is a design only and is not part of this app.')

left, right = st.columns([1, 1.4])
with left:
    st.subheader('1. Pick products you have bought')
    query = st.text_input('Search by name or brand', placeholder='for example: serum, CeraVe, sunscreen')
    for item_idx, row in rec.search(query, limit=8).iterrows():
        cols = st.columns([5, 1])
        cols[0].write(f"**{row['title'][:90]}**  \n{row['brand']} · {row['cat_l2']}")
        cols[1].button('Add', key=f'add_{item_idx}', on_click=add_item, args=(item_idx,))

    st.subheader('Your history (oldest to newest)')
    if not st.session_state.history:
        st.info('Nothing picked yet. Search above, or load a real example user in the sidebar.')
    for item_idx in st.session_state.history:
        cols = st.columns([5, 1])
        cols[0].write(rec.items.loc[item_idx, 'title'][:90])
        cols[1].button('Remove', key=f'rm_{item_idx}', on_click=remove_item, args=(item_idx,))

with right:
    st.subheader('2. Recommendations')
    history = st.session_state.history
    if not history:
        st.caption('With no history the system shows the most popular products (cold start).')
    table, info = guarded_table(rec, history, method if history else 'popularity', k, log=st.session_state.rejections)
    if not info['ok']:
        st.error(' '.join(explain(info['reason_codes'])))
    else:
        for line in explain(info['reason_codes']):
            if line.startswith('No history yet'):
                continue                                   # already shown above the table
            st.info(line)
    table = table.rename(columns={'cat_l2': 'category', 'price_num': 'price'})[['rank', 'title', 'brand', 'category', 'price']]
    table['price'] = table['price'].map(lambda p: f'${p:.2f}' if p == p else 'n/a')   # NaN means no price in the data
    st.dataframe(table, hide_index=True, width='stretch', column_config={
        'rank': st.column_config.NumberColumn('rank', width='small'),
        'title': st.column_config.TextColumn('title', width='medium'),
        'price': st.column_config.TextColumn('price', width='small'),
    })
    st.caption(f'Method: {method if history else "popularity"} · history length: {len(history)} · '
               f'request id: {info["request_id"][:8]}')
    with st.expander('Guardrail log (reason codes only)'):
        counts = st.session_state.rejections.counts()
        if counts:
            st.json(counts)
        else:
            st.caption('Nothing logged yet. The log never stores the history, product titles or any text.')

st.divider()
st.subheader('3. Search the catalog by description (item-text retrieval)')
if index is None:
    st.caption(f'Item-text retrieval is {index_note}. It searches the product text with a MiniLM encoder and '
               'supports price and category filters.')
else:
    rcols = st.columns([3, 1, 2])
    text = rcols[0].text_input('Describe what you want', placeholder='gentle moisturizer for dry skin', key='retrieval_text')
    price_max = rcols[1].number_input('Max price ($)', min_value=0.0, value=0.0, step=5.0,
                                      help='0 means no price limit. Products without a price are left out when a limit is set.')
    cats = ['(any)'] + index.categories(2)['cat_l2'].tolist()
    category = rcols[2].selectbox('Category', cats)
    filters = {}
    if price_max > 0:
        filters['price_max'] = float(price_max)
    if category != '(any)':
        filters['categories'] = category
    def closest_to_history():
        rows = [index.row_of[i] for i in history if i in index.row_of]
        if not rows:
            return None
        return index.search_vector(index.embeddings[rows].mean(axis=0), k=10, exclude_items=history, **filters)

    hits = None
    if text.strip():
        try:
            hits = index.search(text, k=10, exclude_items=history, **filters)
            st.caption('Closest products to your description.')
        except ImportError:
            st.warning('Text search needs sentence-transformers: pip install -r requirements-item-text.txt. '
                       'Showing products closest to your history instead, if there is one.')
            hits = closest_to_history()
        except Exception as error:      # for example the encoder cannot be downloaded
            st.warning(f'Text search failed ({type(error).__name__}). Showing products closest to your history instead, if there is one.')
            hits = closest_to_history()
    elif history:
        hits = closest_to_history()
        if hits is not None:
            st.caption('No description typed: showing products whose text is closest to your history.')
    if hits is None:
        st.caption('Type a description, or pick products above to see similar items.')
    elif hits.empty:
        st.warning('No product matches these filters.')
    else:
        view = hits.rename(columns={'cat_l2': 'category', 'price_num': 'price'})[['rank', 'title', 'brand', 'category', 'price', 'score']]
        view['price'] = view['price'].map(lambda p: f'${p:.2f}' if p == p else 'n/a')
        st.dataframe(view, hide_index=True, width='stretch')
