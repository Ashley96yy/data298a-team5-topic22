"""Server-side resources for the standalone demo."""
import os
from pathlib import Path
from src.agents.workflow import AgentError


def load_resources():
    from src.serving.recommend import Recommender
    from src.serving.sasrec import register_model1
    artifacts = os.environ.get('DEMO_ARTIFACTS')
    checkpoint = os.environ.get('MODEL1_CHECKPOINT')
    checksum = os.environ.get('MODEL1_CHECKPOINT_SHA256')
    if not all((artifacts, checkpoint, checksum)):
        raise AgentError('Model 1 artifacts, checkpoint and checksum must be configured.')
    rec = Recommender(Path(artifacts))
    register_model1(rec, checkpoint, checksum, artifacts)
    index = None
    if os.environ.get('AGENT_INDEX_DIR'):
        from src.retrieval.item_index import ItemIndex
        from src.agents.vector_retrieval import validate_catalog
        index = ItemIndex.load(os.environ['AGENT_INDEX_DIR'], verify=True)
        validate_catalog(index, rec)
    return rec, index
