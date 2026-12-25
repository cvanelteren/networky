//! Same people and ties, different questions about the network.
use networky::NetworkBuilder;
use networky::Centrality;

#[derive(Clone)]
struct Tie {
    influence: f64,
    travel_minutes: u32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net = NetworkBuilder::from_nodes(vec!["Ada", "Bo", "Cleo"])?;
    net.add_edge_with(
        0,
        1,
        Tie {
            influence: 0.75,
            travel_minutes: 3,
        },
    )?;
    net.add_edge_with(
        1,
        2,
        Tie {
            influence: 0.25,
            travel_minutes: 2,
        },
    )?;
    net.add_edge_with(
        0,
        2,
        Tie {
            influence: 0.50,
            travel_minutes: 15,
        },
    )?;
    let g = net.build()?;

    println!("People           {:?}", g.nodes());
    println!("Degree           {:?}", g.degree());
    println!("Closeness        {:?}", g.closeness());
    println!("Influence        {:?}", g.strength_by(|tie| tie.influence)?);
    println!("By hops          {:?}", g.betweenness_hops()?);
    println!(
        "By travel time   {:?}",
        g.betweenness_by_distance(|tie| tie.travel_minutes)?
    );

    // Remove the slow route in one branch. The baseline keeps its three ties.
    let mut edited = g.edit();
    edited.remove_edge(0, 2)?;
    let branch = edited.build()?;
    println!("Branch degree    {:?}", branch.degree());
    assert_eq!(g.edge_count(), 3);
    Ok(())
}
