use networky::{Centrality, Network, datasets};
use serde_json::json;

fn main() {
    let edges: Vec<(u32, u32)> = serde_json::from_reader(std::io::stdin()).unwrap();
    let g = Network::from_edges(400, edges).unwrap();
    let club = datasets::karate_club();
    println!(
        "{}",
        json!({
            "scores":[
                g.degree(),g.betweenness_hops().unwrap(),g.closeness(),
                g.eigenvector_with(1000,1e-6).unwrap(),g.pagerank_with(0.85,1000,1e-6).unwrap()
            ],
            "club":[club.degree(),club.betweenness_hops().unwrap(),club.closeness(),
                club.eigenvector().unwrap(),club.pagerank().unwrap(),club.harmonic_hops(),
                club.katz().unwrap(),club.core_number()]
        })
    );
}
