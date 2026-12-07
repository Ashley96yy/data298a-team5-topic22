"""Opt-in Model 1 + three LLM-role demo; existing Recommendations page is unchanged."""
import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.agents.workflow import AgentError, ChatEndpoint, run_workflow

st.set_page_config(page_title='Model 1 Agent Demo', layout='wide')
st.title('Model 1 + three-agent recommendations')
st.caption('Preference & Retrieval → Recommendation → Critic & Verification. '
           'Python controls the workflow; Qwen is separate from the trained Model 1 scorer.')
st.info('Evidence is limited to frozen catalog titles, brands, categories and prices. '
        'Ingredient, medical and current-price claims cannot be verified here. '
        'Retrieval uses catalog text filters, not a live DuckDB query or vector index.')


@st.cache_resource
def load_model1():
    from src.serving.recommend import Recommender
    from src.serving.sasrec import register_model1
    artifacts = Path(os.environ.get('DEMO_ARTIFACTS', ROOT / 'app/artifacts'))
    checkpoint = os.environ.get('MODEL1_CHECKPOINT')
    checksum = os.environ.get('MODEL1_CHECKPOINT_SHA256')
    if not checkpoint or not checksum:
        raise AgentError('Set MODEL1_CHECKPOINT and MODEL1_CHECKPOINT_SHA256 on the server.')
    rec = Recommender(artifacts)
    register_model1(rec, checkpoint, checksum, artifacts)
    return rec


try:
    rec = load_model1()
except Exception:
    st.warning('Model 1 is unavailable. Configure its checkpoint, checksum and verified demo artifacts on the server.')
    st.stop()

st.session_state.setdefault('history', [])
with st.sidebar:
    st.header('Agent demo')
    st.write('Ranking adapter: Model 1')
    st.text('LLM: ' + os.environ.get('AGENT_MODEL', 'Qwen/Qwen3.5-9B'))
    st.caption('Three calls normally; one revision plus a second Critic check means at most five calls.')
    if st.button('Load example history', key='agent_example'):
        row = rec.examples.sample(1).iloc[0]
        st.session_state.history = [int(i) for i in row['train_items']][-50:]
    if st.button('Clear history', key='agent_clear'):
        st.session_state.history = []
    st.caption('You can also choose products on the Recommendations page. History stays local to Model 1.')

history = list(st.session_state.history)
st.write(f'History: {len(history)} products')
with st.expander('Selected history'):
    if history:
        st.dataframe(rec.items.loc[history, ['title','brand','cat_l2']], hide_index=True)

with st.form('agent_request'):
    request = st.text_input('What are you looking for?', value='Find moisturizers under $25', max_chars=600)
    category = st.selectbox('Category', ['Any'] + sorted(str(c) for c in rec.items['cat_l2'].dropna().unique()))
    use_budget = st.checkbox('Apply a maximum catalog price')
    budget = st.number_input('Maximum price ($)', min_value=0.0, value=25.0, step=1.0)
    k = st.slider('Number of recommendations', 1, 10, 5)
    consent = st.checkbox('Send this request and candidate catalog facts to the configured LLM endpoint. '
                          'I will not enter personal information.')
    submitted = st.form_submit_button('Run three-agent workflow', disabled=not history)

fingerprint = json.dumps([history, request, category, use_budget, budget, k, consent])
if st.session_state.get('agent_fingerprint') != fingerprint:
    st.session_state.pop('agent_result', None)

if submitted:
    if not consent:
        st.warning('Confirm sending the request and catalog evidence before running.')
    else:
        try:
            endpoint = ChatEndpoint.from_env()
            with st.status('Checking LLM endpoint and running agents...', expanded=True) as progress:
                endpoint.verify()
                result = run_workflow(rec, endpoint, history, request, k,
                    budget if use_budget else None, None if category == 'Any' else category,
                    on_event=lambda e: st.write(f"{e['role']}: {e['status']}"))
                progress.update(label='Workflow finished', state='error' if result.status == 'error' else 'complete')
            st.session_state.agent_result = result
            st.session_state.agent_fingerprint = fingerprint
        except AgentError as error:
            st.error(str(error))
        except Exception:
            st.error('The demo could not complete. Check server configuration and artifacts; no result was published.')

result = st.session_state.get('agent_result')
if result:
    st.subheader('Result')
    st.write(result.message)
    st.caption(f'Actual LLM call attempts: {result.calls} | Revision used: {result.revised}')
    if result.products:
        # Plain text/dataframes: never interpret untrusted model or catalog strings as HTML.
        st.dataframe(result.products, hide_index=True)
        st.caption('Reasons show exact fields selected by the agent. Source IDs refer to the frozen local catalog, '
                   'not externally validated web citations. Critic acceptance is not a clinical or quality guarantee.')
    with st.expander('Agent call trace', expanded=True):
        st.json(result.trace)
    with st.expander('Retrieved evidence and Model 1 scores'):
        st.dataframe(result.candidates, hide_index=True)
    st.download_button('Download this demo trace',
        json.dumps({'status':result.status,'message':result.message,'calls':result.calls,
                    'revised':result.revised,'trace':result.trace,'products':result.products}, indent=2),
        file_name='agent_demo_trace.json', mime='application/json')
    st.caption('Trace may contain your request echoed by an agent. Keep it private unless reviewed for sharing.')
