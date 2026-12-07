import unittest
import pandas as pd
from src.agents.workflow import ChatEndpoint, AgentError, run_workflow, retrieve, validate_review


class Catalog:
    methods = ['model1']
    n_items = 5
    def __init__(self):
        self.items = pd.DataFrame([
            [1,'Seen cream','A','Face',12.], [2,'Moisturizer','B','Face',18.],
            [3,'Moisturizer','C','Face',35.], [4,'Moisturizer','D','Body',float('nan')],
            [5,'Cleanser','E','Face',9.]],
            columns=['item_idx','title','brand','cat_l2','price_num']).set_index('item_idx', drop=False)
        self.calls=[]
    def recommend(self, history, method, k):
        self.calls.append((history,method,k))
        out=self.items[~self.items.item_idx.isin(history)].copy()
        out['score']=[4.,3.,2.,1.][:len(out)]
        return out.reset_index(drop=True)


PLAN={'terms':['moisturizer'],'max_price':25,'category':None,'unsupported':[]}
DRAFT={'items':[{'item_idx':2,'evidence_fields':['brand','price']}]}
YES={'approved':True,'issues':[]}
NO={'approved':False,'issues':['Use a supported candidate.']}


class ScriptedLLM:
    """Test double only; production UI has no simulated mode."""
    def __init__(self, responses): self.responses=iter(responses);self.contexts=[]
    def __call__(self, role, instruction, context):
        self.contexts.append(context)
        response=next(self.responses)
        if isinstance(response, Exception):raise response
        return response


class WorkflowTests(unittest.TestCase):
    def test_vector_candidates_still_match_explicit_product_type(self):
        rows=retrieve(Catalog(),[1],PLAN,vector_scores={2:0.9,5:0.8})
        self.assertEqual([r['item_idx'] for r in rows],[2])

    def test_long_critic_feedback_can_request_revision(self):
        review={'approved':False,'issues':['Please remove the incompatible item. '*8]}
        self.assertEqual(validate_review(review),review)
        with self.assertRaises(AgentError):
            validate_review({'approved':False,'issues':['x'*1025]})

    def test_three_roles_and_model1_scores(self):
        rec=Catalog();llm=ScriptedLLM([PLAN,DRAFT,YES])
        r=run_workflow(rec,llm,[1],'moisturizer under $25')
        self.assertEqual(r.status,'accepted');self.assertEqual(r.calls,3)
        self.assertEqual([i['item_idx'] for i in r.candidates],[2])
        self.assertEqual(r.products[0]['reason'],'brand: B; price: 18.0')
        self.assertEqual(rec.calls[0][1],'model1')
        self.assertNotIn('history',llm.contexts[0]);self.assertNotIn('user_id',llm.contexts[0])
    def test_one_revision_and_critic_recheck(self):
        bad={'items':[{'item_idx':999,'evidence_fields':['price']}]}
        r=run_workflow(Catalog(),ScriptedLLM([PLAN,bad,NO,DRAFT,YES]),[1],'moisturizer')
        self.assertEqual(r.status,'accepted');self.assertEqual(r.calls,5);self.assertTrue(r.revised)
    def test_cannot_publish_invalid_revision_even_if_critic_approves(self):
        bad={'items':[{'item_idx':3,'evidence_fields':['price']}]}
        r=run_workflow(Catalog(),ScriptedLLM([PLAN,bad,YES,bad,YES]),[1],'moisturizer')
        self.assertEqual(r.status,'no_match');self.assertEqual(r.products,[]);self.assertEqual(r.calls,5)
    def test_unresolved_critic_fails_closed(self):
        r=run_workflow(Catalog(),ScriptedLLM([PLAN,DRAFT,NO,DRAFT,NO]),[1],'moisturizer')
        self.assertEqual(r.products,[]);self.assertEqual(r.status,'no_match')
    def test_ui_budget_cannot_be_relaxed(self):
        llm=ScriptedLLM([{**PLAN,'max_price':100}])
        r=run_workflow(Catalog(),llm,[1],'moisturizer',max_price=10)
        self.assertEqual(r.calls,1);self.assertEqual(r.candidates,[])
    def test_unknown_price_excluded_by_budget(self):
        r=run_workflow(Catalog(),ScriptedLLM([PLAN]),[1],'moisturizer',category='Body')
        self.assertEqual(r.candidates,[])
    def test_missing_history_no_calls(self):
        r=run_workflow(Catalog(),ScriptedLLM([]),[],'hello')
        self.assertEqual(r.calls,0);self.assertEqual(r.status,'no_match')
    def test_invalid_history_no_calls(self):
        r=run_workflow(Catalog(),ScriptedLLM([]),[999],'hello')
        self.assertEqual(r.calls,0);self.assertEqual(r.status,'error')
    def test_unsupported_preference_no_recommendations(self):
        r=run_workflow(Catalog(),ScriptedLLM([{**PLAN,'unsupported':['fragrance-free']}]),[1],'fragrance-free')
        self.assertEqual(r.calls,1);self.assertFalse(r.products)
    def test_timeout_no_false_success(self):
        r=run_workflow(Catalog(),ScriptedLLM([PLAN,TimeoutError('SECRET')]),[1],'moisturizer')
        self.assertEqual(r.status,'error');self.assertNotIn('SECRET',str(r));self.assertFalse(r.products)
    def test_bad_plan_schema(self):
        for plan in ({}, {**PLAN,'max_price':float('nan')}, {**PLAN,'terms':'anything'}):
            r=run_workflow(Catalog(),ScriptedLLM([plan]),[1],'moisturizer')
            self.assertEqual(r.status,'error')
    def test_unknown_fact_and_duplicate_ids_rejected(self):
        for items in ([{'item_idx':2,'evidence_fields':['ingredients']}],DRAFT['items']*2):
            bad={'items':items}
            r=run_workflow(Catalog(),ScriptedLLM([PLAN,bad,YES,bad,YES]),[1],'moisturizer')
            self.assertFalse(r.products)
    def test_critic_schema_rejected(self):
        r=run_workflow(Catalog(),ScriptedLLM([PLAN,DRAFT,{'approved':'true','issues':[]}]),[1],'moisturizer')
        self.assertEqual(r.status,'error')
    def test_seen_items_are_excluded(self):
        r=run_workflow(Catalog(),ScriptedLLM([PLAN]),[1,2],'moisturizer')
        self.assertFalse(r.candidates)
    def test_remote_plain_http_rejected(self):
        with self.assertRaises(AgentError):ChatEndpoint('http://example.com/v1','qwen')
        with self.assertRaises(AgentError):ChatEndpoint('https://user:password@example.com/v1','qwen')
        ChatEndpoint('http://127.0.0.1:8000/v1','qwen')

if __name__=='__main__':unittest.main()
