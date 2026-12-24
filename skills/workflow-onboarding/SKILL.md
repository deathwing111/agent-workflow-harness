---
name: workflow-onboarding
description: Standard procedure for converting a business image generation request into a validated, parameterized multimodal workflow plan.
---

# Workflow Onboarding SOP

Use this procedure when a business request needs to be translated into a reproducible generation workflow.

## Steps
1. Identify the target output category (`text2img`, `img2img`, `upscale`, `background`, `lora-style`).
2. Extract explicit constraints from the request: subject, style, batch size, resolution and LoRA requirement.
3. Map constraints to a versioned template before generating any parameters; do not invent unverified node names.
4. Validate the parameter contract (types, ranges, allowed categories) prior to execution.
5. Check whether batch size or write operations cross approval thresholds; request human confirmation when required.
6. Produce a compact execution summary containing the template id, batch size and trace reference.

## Acceptance criteria
- Every generated parameter comes from a registered template or validated user override.
- No workflow with invalid or out-of-range parameters reaches the execution stage.
