"""Generate the connected, unweighted examples. Run from the website root."""
import json
import networkx as nx
graphs = [
    ("karate","Karate Club",nx.karate_club_graph()),
    ("sbm","Community SBM",nx.stochastic_block_model([14,14,14],[[.4,.02,.01],[.02,.37,.025],[.01,.025,.42]],seed=42)),
    ("grid","Grid lattice",nx.grid_2d_graph(6,6)),
    ("tree","Binary tree",nx.balanced_tree(2,4)),
    ("small","Small-world ring",nx.connected_watts_strogatz_graph(36,4,.12,seed=42)),
    ("hub","Hub and spoke",nx.star_graph(18)),
    ("florence","Florentine Families",nx.florentine_families_graph()),
    ("random","Random graph",nx.gnp_random_graph(56,.11,seed=42)),
    ("scale","Scale-free",nx.barabasi_albert_graph(48,2,seed=42))]
out = []
for key,name,g in graphs:
    assert nx.is_connected(g)
    labels = list(g) if key=="florence" else [str(i) for i in range(len(g))]
    edges = sorted(sorted(pair) for pair in nx.convert_node_labels_to_integers(g).edges())
    out.append(dict(id=key,name=name,labels=labels,edges=edges))
print(json.dumps(out))
