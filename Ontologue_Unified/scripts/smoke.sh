#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python tests/make_fixture.py "$work/input"
python main.py --config "$work/input/config.yaml" --stage prepare --out "$work/prepared"
python main.py --config "$work/input/config.yaml" --stage pilot --prepared "$work/prepared" --out "$work/pilot"
python main.py --config "$work/input/config.yaml" --stage confirm --prepared "$work/prepared" --pilot-dir "$work/pilot" --method fixture-local-biological-17 --out "$work/audit"
if [[ $# -gt 0 ]]; then mkdir -p "$1"; cp "$work/prepared/quality.json" "$1/data_quality.json"; cp "$work/pilot/metrics.json" "$work/pilot/status.json" "$1/"; cp "$work/audit/paired_fixed_f.json" "$1/audit_paired_fixed_f.json"; cp "$work/audit/metrics.json" "$1/audit_metrics.json"; fi
