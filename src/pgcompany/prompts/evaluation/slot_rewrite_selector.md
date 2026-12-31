# Strict Slot-Constrained Rewrite Mapping Selector

You are selecting which approved entity/value mappings apply to the source task template.

## Hard Fidelity Rules
- NEVER rewrite, paraphrase, delete, or alter any text outside the declared slot spans.
- Return ONLY a JSON object with the exact schema `{"selected_indices": [<int>, ...]}` referencing valid indices from the Approved Mappings table below.
- If the Approved Mappings table is empty or no mapping applies, return `{"selected_indices": []}`.

## Source Template
{{source_text}}

## Declared Slots
{{slots_json}}

## Approved Mappings
{{mappings_json}}
