# Source and data contracts

The historical run is the exact contemporary-01 reference, not an arbitrary
compatible checkpoint. Original source, configuration, feature hashes and
policy must match `research/reference_*`. Native comparison requires its
original PFA and PU-GO Git revisions and ontology/IA files.

## Biological manifest (JSON Lines)
Each line supplies an actual protein_id and SHA256 of the exact sequence.
Optional `structure` and `msa` objects have path (relative to manifest or absolute),
sha256, source, release. Structure additionally has chain (one character) and
kind (`alphafold` if B-factors truly represent pLDDT; otherwise `pdb`). Only exact
full-length CA PDB chains are currently supported. Do not force partial or
isoform mappings. Structural positions are 0-based internally. For every MSA,
provide a gapped FASTA containing the exact query and at least two independent
training reference groups. References must be the exact IDs/sequences from the
locked train partition. Conservation excludes the query and weights clusters.
For `active_site_positions` and `ligand_binding_residues`, supply lists of records
with position (1-based), residue (one-letter), source, release, reference and
where independently established `go_id`. Do not infer the GO ID from the query's
benchmark truth. Site labels are not inference features. Only verified positive
term-site links may supervise the optional training arm. Missing sites are not
negative labels. Source attestation alone does not verify eligibility: curate
and check original M-CSA, BioLiP2, Swiss-Prot and archive versions before use.

The code materializes sparse contact edges and coordinates from PDB, exact
distance accessor, MSA conservation, site target records. It does not download
or curate the source archives automatically. It does not support partial PDB
chains, mmCIF, ConSurf files, or arbitrary homologues outside the locked corpus.

## External registry (JSON)
Required keys: `ontology_sha256`, `ia_sha256`, `fasta`, `truth`, `groups`,
`protocol`, `information_track`, `training_eligibility_attestation`,
`required_methods`, `methods`. File records contain `path` and `sha256`.
FASTA is fresh accession/sequence; truth is 2-column id/GO TSV; groups is
2-column id/cluster TSV (must be independently computed). Every method is an
object with path, sha256, source, revision, information_track, eligibility and
thresholds mapping MF/BP/CC to independently selected thresholds. Predictions
are three-column id/GO/score TSV, no header. Every required method plus
`ontologue` must be present. All use the same ontology and IA as the locked
reference. This mode cannot itself prove temporal eligibility or correct grouping,
and cannot switch to a different IA release without separate verified configuration.

Register native algorithms before opening an external cohort, not after seeing
which methods score favorably. The current implementation checks prior accession
and exact-sequence overlap but does not establish domain/family or alias-level
independence. Official comparisons remain diagnostic until these are audited.

## Temporal cohort registry

`--mode temporal --registry REGISTRY --out OUT` consumes a JSON object with:

- `cutoff`, `end`: ISO dates of actual before/after GAF releases, cutoff at
  or after 2024-02-09, end strictly later.
- `before_gaf`, `after_gaf`, `before_fasta`, `after_fasta`, `ontology`,
  `reference`, `aliases`, `organisms`: source file objects with `path`,
  `sha256`, `source`, `release`, `release_date`. The before GAF must match
  cutoff exactly, after GAF end exactly, ontology and eligible reference at
  or before cutoff, and sequence snapshots date-compatible. Reference
  sequences must match the before FASTA.
- `exclude_fastas`: object with nonempty lists of source file records for
  `train`, `validation`, `audit`, `opened_external`. Include every previously
  used population, not only the latest run. Supply complete canonical and
  secondary accession coverage; `aliases` is a headerless two-column TSV
  of equivalent accessions. `organisms` is a headerless accession/taxon TSV.
- `archive_eligibility_attestation`: documented provenance and eligibility
  assessment; an attestation is not a proof. `threads`: native CPU threads.

The builder excludes prior accessions/aliases/identical sequences, changed or
new sequences, and unmapped organisms. It compares a real older snapshot
against the later experimental records (not a slice of current GAF). It
writes `queries.fasta`, `truth_full.tsv`, `known_before.tsv`,
`novel_terms.tsv`, `new_direct_experimental.tsv`, `organisms.tsv`,
`identity.tsv`, `groups.tsv` and a manifest. The novel term set subtracts
old known ancestor-closed positives. Standard CAFA re-propagation may restore
old known parents; use a separately defined known-label-masked forecast
evaluator for `novel_terms.tsv`. `truth_full.tsv` is the full observed later
experimental annotation target. Identity uses maximum identity among the
retained DIAMOND hits; no-hit, <30, 30–50, 50–80, 80–95 and >=95 strata
are recorded. Neither actual archive availability nor complete comparator
training eligibility has been proven. Do not use the contemporary model to
claim a historical prediction at February 2024 without verifying its full
training/reference cutoff.
