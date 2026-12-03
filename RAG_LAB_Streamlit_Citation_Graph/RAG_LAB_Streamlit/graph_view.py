"""Visualize only backend-provided or chunk-linked Neo4j graph facts."""
import os
import networkx as nx
import plotly.graph_objects as go


def parse_graph(result: dict) -> tuple[list[dict], list[dict]]:
    graph = result.get("graph", {})
    node_data, edge_data = [], []
    if isinstance(graph, dict):
        node_data = graph.get("nodes") or graph.get("entities") or []
        edge_data = graph.get("edges") or graph.get("links") or graph.get("relationships") or []
    if not edge_data:
        edge_data = result.get("relations", [])
    nodes = {}
    for item in node_data:
        if isinstance(item, str):
            item = {"id": item, "label": item}
        if not isinstance(item, dict):
            continue
        nid = str(item.get("id") or item.get("name") or item.get("label") or "").strip()
        if nid:
            nodes[nid] = {"id": nid, "label": str(item.get("label") or item.get("name") or nid), "type": str(item.get("type") or item.get("category") or "Entity")}
    edges = []
    for item in edge_data:
        if not isinstance(item, dict):
            continue
        src = str(item.get("source") or item.get("source_id") or item.get("head") or item.get("from") or "").strip()
        dst = str(item.get("target") or item.get("target_id") or item.get("tail") or item.get("to") or "").strip()
        if not src or not dst:
            continue
        for nid in (src, dst):
            nodes.setdefault(nid, {"id": nid, "label": nid, "type": "Entity"})
        edges.append({"source": src, "target": dst, "label": str(item.get("relation") or item.get("predicate") or item.get("type") or item.get("label") or "related")})
    return list(nodes.values()), edges


def fetch_neo4j_for_chunks(chunk_ids: list[str], limit: int = 80) -> tuple[list[dict], list[dict], str]:
    """Read only. Refuse to show unrelated global subgraph if no chunk IDs."""
    chunk_ids = [x for x in chunk_ids if x][:40]
    if not chunk_ids:
        return [], [], "Không có chunk_id để liên kết đồ thị với câu trả lời."
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER", "neo4j")
    passwd = os.getenv("NEO4J_PASSWORD")
    if not (uri and passwd):
        return [], [], "Chưa cấu hình NEO4J_URI/NEO4J_PASSWORD (đồ thị chỉ hiển thị nếu backend trả quan hệ)."
    from neo4j import GraphDatabase
    cypher = """
    MATCH (c:KGChunk)-[:MENTIONS]-(a:KGEntity)-[r:KG_RELATION]-(b:KGEntity)
    WHERE toString(coalesce(c.chunk_id, c.id)) IN $ids
    RETURN toString(coalesce(a.name,a.id,elementId(a))) AS source,
           toString(coalesce(b.name,b.id,elementId(b))) AS target,
           toString(coalesce(r.relation,r.predicate,r.description,type(r))) AS relation
    LIMIT $limit
    """
    try:
        with GraphDatabase.driver(uri, auth=(user, passwd), connection_timeout=5) as driver:
            with driver.session() as session:
                rows = [dict(r) for r in session.run(cypher, ids=chunk_ids, limit=int(limit))]
        n, e = parse_graph({"relations": rows})
        return n, e, "Quan hệ Neo4j liên kết với chunk nguồn; cần đối chiếu văn bản gốc khi xác minh."
    except Exception as exc:
        return [], [], f"Không truy vấn được Neo4j: {exc}"


def plot_graph(nodes: list[dict], edges: list[dict]):
    g = nx.Graph()
    for n in nodes[:150]:
        g.add_node(n["id"], label=n.get("label", n["id"]), kind=n.get("type", "Entity"))
    for edge in edges[:200]:
        if edge["source"] in g and edge["target"] in g:
            g.add_edge(edge["source"], edge["target"], relation=edge.get("label", ""))
    if not g.nodes:
        return None
    pos = nx.spring_layout(g, seed=42, iterations=80)
    ex, ey = [], []
    for a, b in g.edges():
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    edge_trace = go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#8390aa", width=1.4), hoverinfo="skip")
    x, y, labels, hover = [], [], [], []
    for nid, attrs in g.nodes(data=True):
        x.append(pos[nid][0]); y.append(pos[nid][1]); labels.append(str(attrs.get("label", nid))[:24]); hover.append(f"{attrs.get('label', nid)}<br>Loại: {attrs.get('kind', 'Entity')}")
    node_trace = go.Scatter(x=x, y=y, mode="markers+text", text=labels, textposition="top center", textfont=dict(size=10, color="#24354e"), hovertext=hover, hoverinfo="text", marker=dict(size=18, color="#6d5efc", line=dict(color="#ffffff", width=1.5)))
    fig = go.Figure([edge_trace, node_trace]); fig.update_layout(showlegend=False, margin=dict(l=10,r=10,b=10,t=10), height=480, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis=dict(visible=False), yaxis=dict(visible=False), dragmode="pan")
    return fig
