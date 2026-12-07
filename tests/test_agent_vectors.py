import unittest
import numpy as np
from src.retrieval.item_index import ItemIndex
from src.agents.vector_retrieval import validate_catalog
from src.agents.workflow import AgentError, run_workflow
from tests.test_agent_workflow import Catalog, ScriptedLLM, PLAN, DRAFT, YES

class Encoder:
    def encode(self, text, **kwargs):return np.array([[1.,0.]],dtype=np.float32)

class VectorTests(unittest.TestCase):
    def make_index(self, rec):
        items=rec.items.reset_index(drop=True).copy()
        items['category_path']='Skin Care > Face'
        items['cat_l3']='Creams';items['price_band']='fixture'
        return ItemIndex(np.array([[1.,0.]]*5),items,{'encoder':{'query_prefix':''}},encoder=Encoder())

    def test_vector_shortlist_model1_and_budget(self):
        rec=Catalog();index=self.make_index(rec)
        result=run_workflow(rec,ScriptedLLM([PLAN,DRAFT,YES]),[1],'moisturizer',max_price=25,retrieval_index=index)
        self.assertEqual(result.status,'accepted')
        self.assertTrue(all(r['price'] <=25 for r in result.candidates))
        self.assertTrue(all('retrieval_score' in r for r in result.candidates))
        self.assertEqual(rec.calls[0][1],'model1')

    def test_mismatched_catalog_rejected(self):
        rec=Catalog();index=self.make_index(rec)
        index.items.loc[0,'title']='Different dataset'
        with self.assertRaises(AgentError):validate_catalog(index,rec)

if __name__=='__main__':unittest.main()
