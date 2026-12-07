"""Standalone agent studio. Start with scripts/run_agent_studio.sh (port 8502)."""
import html
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import streamlit as st
from src.agents.runtime import load_resources
from src.agents.workflow import ChatEndpoint, AgentError, run_workflow

st.set_page_config(page_title='SkinScope • Agent Studio', page_icon='✦', layout='wide')
st.markdown('''<style>
.block-container{max-width:1200px;padding-top:2rem}
.hero{background:linear-gradient(115deg,#e6f6ef,#edf0ff);border:1px solid #d4e5df;border-radius:24px;padding:30px;margin-bottom:24px;color:#173b38}
.hero h1{font-size:2.7rem;margin:4px 0 8px;letter-spacing:-1px}.hero p{margin:0;max-width:740px}
.eyebrow{font-size:12px;font-weight:700;letter-spacing:2px;color:#526b65}
.step{border-radius:16px;padding:18px;background:#eef6f3;border:1px solid #d6e8df;min-height:130px;margin-bottom:12px;color:#193c37}
.step b{display:block;font-size:17px;margin-bottom:6px}.step span{font-size:14px}
.product{background:#fff;border:1px solid #d5e6de;border-top:5px solid #278a77;border-radius:16px;padding:22px;margin:12px 0;color:#193c37;min-height:240px}
.product h3{font-size:19px;margin:10px 0}.product .price{font-size:24px;font-weight:700;color:#216857}.product p{font-size:14px;overflow-wrap:anywhere}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="hero"><div class="eyebrow">TEAM 5 / RECOMMENDATION LAB</div>
<h1>SkinScope · Agent Studio</h1><p>Explore personalized products with Model 1 and three collaborating agents.
Follow the evidence, see each review, and keep control of your preferences.</p></div>''', unsafe_allow_html=True)
for col, title, body in zip(st.columns(3), ['01 · Understand & retrieve','02 · Recommend','03 · Review & refine'],
    ['Turn your request into preferences and a product shortlist.', 'Use Model 1 scores to select evidence-backed candidates.', 'Check the answer and allow one correction before publishing.']):
    col.markdown(f'<div class="step"><b>{title}</b><span>{body}</span></div>', unsafe_allow_html=True)

@st.cache_resource
def resources():
    return load_resources()

with st.sidebar:
    st.title('✦ SkinScope')
    st.caption('Separate experimental workspace')
    st.divider()
    st.write('**Ranking:** Model 1')
    st.text('Language model: ' + os.environ.get('AGENT_MODEL', 'Qwen/Qwen3.5-9B'))

try:
    rec, index = resources()
except Exception:
    st.warning('Connect the verified Model 1 artifacts to begin. The original app remains available separately.')
    with st.expander('Setup checklist', expanded=True):
        st.write('Configure DEMO_ARTIFACTS, MODEL1_CHECKPOINT and MODEL1_CHECKPOINT_SHA256 on the server. '
                 'Optional: AGENT_INDEX_DIR for the verified MiniLM index. Configure AGENT_BASE_URL and AGENT_MODEL for real agent calls.')
    st.stop()

def run_moisturizer_example():
    """Populate reproducible inputs; the normal workflow performs fresh agent calls."""
    st.session_state.update(studio_history=[int(x) for x in rec.examples.iloc[0]['train_items']][-50:],
        studio_request='Find a moisturizer under $25', studio_category='Any',
        studio_use_budget=True, studio_budget=25., studio_k=5, studio_run_example=True)

st.session_state.setdefault('studio_history', [])
with st.sidebar:
    st.write('**Retrieval:** ' + ('MiniLM vector search' if index is not None else 'Catalog text search'))
    if st.button('Use an example history'):
        if len(rec.examples):
            st.session_state.studio_history = [int(x) for x in rec.examples.iloc[0]['train_items']][-50:]
    if st.button('Clear history'):
        st.session_state.studio_history = []
    if st.button('Check Qwen connection'):
        try:
            ChatEndpoint.from_env().verify()
            st.success('Configured model is listed. Generate a result to test agent calls.')
        except Exception:
            st.error('Connection unavailable. Check the endpoint and server credentials.')
    st.caption('Three calls normally; at most five with revision and recheck.')

catalog_ids = [int(x) for x in rec.items.index]
history = st.multiselect('Your product history', catalog_ids, key='studio_history', max_selections=50,
    format_func=lambda i: f'{i} · {rec.items.loc[i, "title"]}')
request = st.text_input('What would you like to find?', value='Find a moisturizer under $25', max_chars=600, key='studio_request')
a,b,c = st.columns([2,1,1])
category = a.selectbox('Category', ['Any'] + sorted(str(x) for x in rec.items.cat_l2.dropna().unique()), key='studio_category')
use_budget = b.checkbox('Set a budget', value=True, key='studio_use_budget')
budget = b.number_input('Maximum catalog price ($)', min_value=0., value=25., step=1., key='studio_budget')
k = c.slider('Products to show', 1, 10, 5, key='studio_k')
consent = st.checkbox('Allow the configured LLM to receive this request and candidate catalog facts. Do not include personal information.', key='studio_consent')
st.caption('Catalog evidence covers titles, brands, categories and recorded prices. Ingredient and medical claims are not verified.')
endpoint_configured = bool(os.environ.get('AGENT_BASE_URL', '').strip())
if not endpoint_configured:
    st.warning('Qwen endpoint is not connected. Real catalog and Model 1 are loaded; the three-agent run needs an endpoint.')
fingerprint = json.dumps([history,request,category,use_budget,budget,k,consent])
if st.session_state.get('studio_fingerprint') != fingerprint:
    st.session_state.pop('studio_result',None)
st.button('Run moisturizer example', on_click=run_moisturizer_example,
    disabled=not consent or not endpoint_configured or not len(rec.examples),
    help='Loads example history, Any category and a $25 budget, then runs all agents live.')
run_example = st.session_state.pop('studio_run_example', False)
if st.button('Find my recommendations →', type='primary', disabled=not history or not consent or not endpoint_configured) or (run_example and consent and endpoint_configured):
    st.session_state.pop('studio_result',None)
    try:
        endpoint = ChatEndpoint.from_env()
        with st.status('Agents are working…',expanded=True) as status:
            endpoint.verify()
            result = run_workflow(rec, endpoint, list(history), request, k,
                budget if use_budget else None, None if category == 'Any' else category,
                on_event=lambda event: st.write(f"{event['role']} — {event['status']}"), retrieval_index=index)
            status.update(label='Review complete',state='error' if result.status=='error' else 'complete')
        st.session_state.studio_result = result
        st.session_state.studio_fingerprint = fingerprint
    except AgentError as error:
        st.error(str(error))
    except Exception:
        st.error('The workflow could not finish. Check the endpoint, index and model configuration. No recommendations were published.')

result = st.session_state.get('studio_result')
if result:
    st.divider()
    st.subheader('Your recommendation shortlist')
    st.write(result.message)
    m1,m2,m3 = st.columns(3)
    m1.metric('Products',len(result.products));m2.metric('LLM calls',result.calls)
    m3.metric('Revision', 'Used' if result.revised else 'Not used')
    cols = st.columns(2)
    for i, product in enumerate(result.products):
        e = lambda value: html.escape(str(value), quote=True)
        price = 'Price unavailable' if product['price'] is None else f"${product['price']:.2f}"
        cols[i%2].markdown(f'''<div class="product"><div class="eyebrow">CHOICE {i+1} · {e(product['category'])}</div>
<h3>{e(product['title'])}</h3><div class="price">{price}</div><p>{e(product['reason'])}</p>
<p>Source: {e(product['source'])}</p></div>''',unsafe_allow_html=True)
    st.caption('Prices are frozen catalog values. Reasons reproduce selected catalog facts; critic approval is not a medical guarantee.')
    trace,evidence = st.tabs(['Agent activity','Retrieved evidence'])
    with trace:
        for event in result.trace:
            with st.expander(f"{event['role']} · {event['status']}"):
                st.json(event)
    with evidence:
        st.dataframe(result.candidates,hide_index=True)
    st.download_button('Save demo trace',json.dumps({'status':result.status,'products':result.products,
        'calls':result.calls,'revised':result.revised,'trace':result.trace},indent=2),
        file_name='skinscope_trace.json',mime='application/json')
    st.caption('Review traces for personal text before sharing.')
