---
name: batch-image-eval
description: Evaluate batch image generation results against a fixed manifest and thresholded quality metrics using a deterministic scoring script.
---

# Batch Image Evaluation Skill

Use this skill when comparing workflow variants or model settings on a fixed test manifest.

## Procedure
1. Confirm the test manifest path (must be a JSON array of cases with numeric metric scores).
2. Run the bundled deterministic evaluation script (no LLM self-judgment):
   `python scripts/evaluate_batch.py --manifest <manifest.json>`
3. Read the JSON summary (`cases`, `passed`, `pass_rate`, `mean_score`, `failed_case_ids`).
4. Report failure concentration by metric dimension so the operator can tune templates or prompts.

## Output contract
The script returns a JSON object with integer `cases`, integer `passed`, float `pass_rate` in [0, 1], float `mean_score` and a list `failed_case_ids`.
