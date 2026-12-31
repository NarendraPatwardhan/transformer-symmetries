//! Verify exact acquired directed graph contexts, glossary completeness, edge
//! registry and acyclicity. This does not execute a network or infer new
//! causal relations. Latent-projected ADMGs are retained separately in scopes.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

type Vertex = String;
type Arrow = (Vertex, Vertex);

#[derive(Debug)]
struct DirectedGraph {
    vertices: BTreeSet<Vertex>,
    arrows: BTreeSet<Arrow>,
}

fn parse_graph(path: &Path) -> DirectedGraph {
    let source = fs::read_to_string(path).expect("graph source");
    let mut vertices = BTreeSet::new();
    let mut arrows = BTreeSet::new();
    for line in source.lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["vertices", names @ ..] => {
                assert!(vertices.is_empty() && !names.is_empty(), "vertex list");
                for name in names {
                    assert!(vertices.insert((*name).to_string()), "duplicate vertex");
                }
            }
            ["arrow", parent, child] => {
                assert!(parent != child, "self-loop");
                assert!(arrows.insert(((*parent).to_string(), (*child).to_string())), "duplicate arrow");
            }
            [] => {}
            [first, ..] if first.starts_with('#') => {}
            _ => panic!("unexpected directed-graph record: {line}"),
        }
    }
    for (parent, child) in &arrows {
        assert!(vertices.contains(parent) && vertices.contains(child), "nonexistent arrow endpoint");
    }
    // Kahn's algorithm independently checks a structural invariant, rather
    // than accepting a rendered visualization or a topological assertion.
    let mut indegree: BTreeMap<_, usize> = vertices.iter().map(|v| (v, 0)).collect();
    let mut children: BTreeMap<_, Vec<_>> = vertices.iter().map(|v| (v, vec![])).collect();
    for (parent, child) in &arrows {
        *indegree.get_mut(child).unwrap() += 1;
        children.get_mut(parent).unwrap().push(child);
    }
    let mut ready: VecDeque<_> = indegree.iter().filter(|(_, n)| **n == 0).map(|(v, _)| *v).collect();
    let mut visited = 0;
    while let Some(parent) = ready.pop_front() {
        visited += 1;
        for child in &children[parent] {
            let degree = indegree.get_mut(child).unwrap();
            *degree -= 1;
            if *degree == 0 { ready.push_back(child); }
        }
    }
    assert_eq!(visited, vertices.len(), "directed cycle");
    DirectedGraph { vertices, arrows }
}

fn rows(path: &Path) -> Vec<Vec<String>> {
    fs::read_to_string(path).expect("registry").lines().skip(1)
        .map(|line| line.split('\t').map(str::to_string).collect()).collect()
}

fn main() {
    let base = PathBuf::from(std::env::args().nth(1).expect("registry directory"));
    let contexts = rows(&base.join("CONTEXT_REGISTRY.tsv"));
    let nodes = rows(&base.join("NODE_REGISTRY.tsv"));
    let arrows = rows(&base.join("EDGE_REGISTRY.tsv"));
    let mut known_contexts = BTreeSet::new();
    let mut total_nodes = 0;
    let mut total_arrows = 0;
    for context in contexts {
        assert_eq!(context.len(), 6);
        let name = &context[0];
        assert!(known_contexts.insert(name.clone()), "duplicate context");
        let graph = parse_graph(&base.join(&context[1]));
        assert_eq!(context[3].parse::<usize>().unwrap(), graph.vertices.len());
        assert_eq!(context[4].parse::<usize>().unwrap(), graph.arrows.len());
        let mut glossary = BTreeSet::new();
        for row in nodes.iter().filter(|r| &r[0] == name) {
            assert_eq!(row.len(), 5);
            assert!(row[2..].iter().all(|v| !v.trim().is_empty()), "missing meaning or role");
            assert!(glossary.insert(row[1].clone()), "duplicate glossary entry");
        }
        assert_eq!(glossary, graph.vertices, "glossary coverage");
        let mut relations = BTreeSet::new();
        for row in arrows.iter().filter(|r| &r[0] == name) {
            assert_eq!(row.len(), 5);
            assert!(row[3..].iter().all(|v| !v.trim().is_empty()), "missing edge relationship");
            assert!(relations.insert((row[1].clone(), row[2].clone())), "duplicate edge description");
        }
        assert_eq!(relations, graph.arrows, "arrow glossary coverage");
        total_nodes += graph.vertices.len();
        total_arrows += graph.arrows.len();
        println!("{name}: {} vertices / {} directed arrows, exact descriptions and DAG verified", graph.vertices.len(), graph.arrows.len());
    }
    assert!(nodes.iter().chain(&arrows).all(|row| known_contexts.contains(&row[0])));
    assert_eq!(total_nodes, nodes.len());
    assert_eq!(total_arrows, arrows.len());
    println!("Verified {} contextual views, {total_nodes} contextual vertex registrations and {total_arrows} contextual arrow registrations; not a count of unique global causal variables.", known_contexts.len());
}
