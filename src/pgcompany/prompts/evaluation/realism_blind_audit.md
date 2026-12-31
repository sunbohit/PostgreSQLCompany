# Blind Workplace Realism Audit

Evaluate whether the workplace request below sounds like an authentic request from an employee in the stated role.

## Blindness Rules
- Judge ONLY the role context and request text below.
- Classify `realism_band` as `"high"`, `"medium"`, or `"low"`.
- Identify any concrete unnatural artifacts in `artifact_tags` from:
  `over_specified_id`, `meta_benchmark_tone`, `forced_multi_constraint`, `robotic_jargon`.
- Return ONLY strict JSON: `{"realism_band": "high|medium|low", "artifact_tags": [...]}`.

## Asker Role Context
- Role Title: {{asker_role_title}}
- Department / Context Hint: {{asker_department_hint}}

## Request Text
{{bare_prompt}}
