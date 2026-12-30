//! Public, pure registry exporter. No runtime, owner, panel or evaluator
//! imports. Compiles the exact observed inquiry registry source with only
//! its public result-type alias.
mod research {
    pub type R<T> = Result<T, Box<dyn std::error::Error>>;
}
#[path="vendor/runtime/src/frozen_queries.rs"]
mod frozen_queries;
use std::fmt::Write as _;
fn quote(value: &str) -> String {
    format!("{value:?}")
}
fn main() -> Result<(),Box<dyn std::error::Error>> {
    let output=std::env::args_os().nth(1).ok_or("explicit output directory")?;
    let output=std::path::PathBuf::from(output);
    std::fs::create_dir(&output)?;
    let mut lean=String::from("import Std\n\nnamespace Model9Registry\n\nstructure Row where\n  name : String\n  vertex : String\n  metric : String\n  unit : String\n  slot : Nat\n  terms : List (String × Int)\n  deriving DecidableEq\n\ndef actual : List Row := [\n");
    let mut tsv=String::from("query\tcontrast\tvertex\tmetric\tunit\tslot\tterms\n");
    let contracts=frozen_queries::query_contracts()?;
    let row_count=contracts.iter().map(|q|q.contrasts.len()).sum::<usize>();
    assert_eq!(contracts.len(),5);
    assert_eq!(row_count,218);
    let mut written=0;
    for contract in contracts {
        std::fs::write(output.join(format!("{}.admg",contract.name)),&contract.graph)?;
        for contrast in contract.contrasts {
            let m=&contrast.measurement;
            let terms=contrast.terms.iter().map(|(arm,coefficient)|format!("({}, {})",quote(arm.name()),coefficient)).collect::<Vec<_>>().join(", ");
            written+=1;
            writeln!(lean,"  ⟨{}, {}, {}, {}, {}, [{}]⟩{}",quote(&contrast.name),quote(&m.vertex),quote(&m.coordinate.metric),quote(m.coordinate.unit),m.coordinate.slot,terms,if written<row_count{","}else{""})?;
            writeln!(tsv,"{}\t{}\t{}\t{}\t{}\t{}\t{}",contract.name,contrast.name,m.vertex,m.coordinate.metric,m.coordinate.unit,m.coordinate.slot,terms)?;
        }
    }
    lean.push_str("]\n\nend Model9Registry\n");
    std::fs::write(output.join("Model9RegistryData.lean"),lean)?;
    std::fs::write(output.join("registry.tsv"),tsv)?;
    Ok(())
}
