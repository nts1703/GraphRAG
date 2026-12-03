import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RAG_LAB_Streamlit"))
from api_bridge import normalize_result, build_payload
from citations import highlight_source
from graph_view import parse_graph

def test_normalize():
    x = normalize_result({"answer":"Hello","sources":[{"chunk_id":"a","text":"Hugging Face","score":0.8}],"relations":[{"source":"A","target":"B","relation":"uses"}]},"graphrag")
    assert x["answer"] == "Hello"
    assert x["sources"][0]["chunk_id"] == "a"
    assert len(x["relations"]) == 1

def test_citations():
    rendered,label=highlight_source('<script>ABC</script> Hello world',"Hello world", "")
    assert "&lt;script&gt;" in rendered and "<mark" in rendered
    assert "backend" in label

def test_graph():
    nodes, edges=parse_graph({"relations":[{"source":"A","target":"B","relation":"uses"}]})
    assert len(nodes)==2 and len(edges)==1

def test_payload():
    x=build_payload("question", "graphrag", {}, "/api/query")
    assert x["question"]=="question" and "method" in x
