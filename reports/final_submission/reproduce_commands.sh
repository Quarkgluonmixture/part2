#!/usr/bin/env bash
set -euo pipefail

cd /home/jiaming/workspace/part2
# Training command (selected primary run, exact effective config snapshot)
./.venv/bin/python main.py train --config /home/jiaming/workspace/part2/outputs/dgx_fusion_early_final/effective_config.yaml --fold all
# Evaluation command (selected primary run)
./.venv/bin/python main.py evaluate --config /home/jiaming/workspace/part2/outputs/dgx_fusion_early_final/effective_config.yaml --checkpoint /home/jiaming/workspace/part2/outputs/dgx_fusion_early_final
# Rebuild submission package
./.venv/bin/python scripts/build_final_submission.py --output-dir /home/jiaming/workspace/part2/reports/final_submission --primary-run /home/jiaming/workspace/part2/outputs/dgx_fusion_early_final --primary-metrics-source auto --optimization-summary /home/jiaming/workspace/part2/outputs/stageD_candidate_summary.csv
