import unittest
import os
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from streamlit.testing.v1 import AppTest
from tests.test_agent_workflow import Catalog, ScriptedLLM, PLAN, DRAFT, YES

class StudioTests(unittest.TestCase):
    def setUp(self):
        import streamlit as st
        st.cache_resource.clear()
        self.rec=Catalog()
        self.rec.examples=pd.DataFrame({'train_items':[[1]]})

    def test_unconfigured_setup_screen(self):
        with patch('src.agents.runtime.load_resources', side_effect=ValueError('private server details')):
            app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'agent_app/Studio.py')).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.warning)
        self.assertNotIn('private server details',str(app))

    def test_generate_and_clear_stale_result(self):
        llm=ScriptedLLM([PLAN,DRAFT,YES]);llm.verify=lambda: None
        with patch.dict(os.environ, {'AGENT_BASE_URL':'https://example.invalid/v1'}), patch('src.agents.runtime.load_resources',return_value=(self.rec,None)), patch('src.agents.workflow.ChatEndpoint.from_env',return_value=llm):
            app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'agent_app/Studio.py')).run()
            self.assertFalse(app.exception)
            app.multiselect[0].set_value([1]).run()
            app.checkbox[1].check().run()
            next(b for b in app.button if b.label.startswith('Find my')).click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state['studio_result'].status,'accepted')
            self.assertEqual(app.session_state['studio_result'].calls,3)
            app.text_input[0].set_value('cleanser').run()
            self.assertNotIn('studio_result',app.session_state)

    def test_one_click_example_runs_real_workflow_interface(self):
        llm=ScriptedLLM([PLAN,DRAFT,YES]);llm.verify=lambda: None
        with patch.dict(os.environ, {'AGENT_BASE_URL':'https://example.invalid/v1'}), patch('src.agents.runtime.load_resources',return_value=(self.rec,None)), patch('src.agents.workflow.ChatEndpoint.from_env',return_value=llm):
            app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'agent_app/Studio.py')).run()
            self.assertTrue(next(b for b in app.button if b.label=='Run moisturizer example').disabled)
            app.text_input[0].set_value('other request').run()
            app.checkbox[1].check().run()
            next(b for b in app.button if b.label=='Run moisturizer example').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text_input[0].value,'Find a moisturizer under $25')
            self.assertEqual(app.multiselect[0].value,[1])
            self.assertEqual(app.session_state['studio_result'].status,'accepted')
            self.assertEqual(app.session_state['studio_result'].calls,3)

    def test_missing_endpoint_disables_run_even_with_history_and_consent(self):
        with patch.dict(os.environ, {'AGENT_BASE_URL':''}), patch('src.agents.runtime.load_resources',return_value=(self.rec,None)), patch('src.agents.workflow.ChatEndpoint.from_env') as endpoint:
            app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'agent_app/Studio.py')).run()
            app.multiselect[0].set_value([1]).run()
            app.checkbox[1].check().run()
            self.assertTrue(next(b for b in app.button if b.label.startswith('Find my')).disabled)
            self.assertTrue(any('endpoint is not connected' in w.value for w in app.warning))
            endpoint.assert_not_called()
            self.assertFalse(app.exception)

if __name__=='__main__':unittest.main()
