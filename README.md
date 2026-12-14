# AgentPV research code and reproducibility

**Evidence-Locked Diagnostic Recommendations for PV and BESS Alerts: A Two-Backend Study**  
Zhang Yiwen and Xu Zihui · Wenzhou-Kean University

AgentPV checks whether generated diagnostic recommendations cite and accurately quote their supporting evidence. This repository contains the research code and formal archive for 36 synthetic photovoltaic and battery scenarios. DeepSeek Flash and Qwen 2.5 7B Q4 each attempted three conditions per scenario, yielding 216 archived records.

| Condition | Evidence and output requirements |
| --- | --- |
| A | Frozen evidence, structured claims with citation IDs, deterministic validation and one repair attempt |
| B | Same frozen evidence as A, plain-text recommendation |
| C | Evidence without retrieved passages, same plain-text instruction as B |

## Reproduce the offline checks

From the repository root, use Python 3.11. Installing the pinned dependencies requires internet access. Verification runs offline and needs no provider credentials.

```sh
python -m pip install -r requirements-verify.txt
python -B verify_study.py
```

The command checks the evidence ZIP against its SHA-256, extracts it into a temporary directory and runs the archive verifier. A successful run regenerates all 36 synthetic episodes, checks the complete 216-record grid and replays the deterministic audits on 72 first responses and 36 repairs in Condition A. It reports 9 cloud and 5 local terminal fallbacks.

## Repository files

| File or directory | Contents |
| --- | --- |
| [Formal study code](06_Full_Study_2026-11-17/) | Original runner, protocol and case-freeze procedure. The freezer records the scenario seeds and the 50-step observation-window rules. |
| [Evidence snapshot and contracts](handoff_2026-10-28/AgentPV_Project_2026-10-28/common/) | Evidence IDs, hashing and validation contracts. |
| [Claim audit code](handoff_2026-10-28/AgentPV_Project_2026-10-28/cloud/claim_audit.py) | Checks for citations and quoted sensor values. |
| [Scenario generator](handoff_2026-10-28/AgentPV_Project_2026-10-28/data/generate_phase2_design_v2.py) | Synthetic PV and battery fault recipes and observation windows. |
| [Evidence archive](study_evidence.zip) | Frozen fixtures and source episodes, locked prompts and budget, retrieval corpus, and original provider records. |
| [Verification result](verification-results.json) | Output from a clean run of the packaged offline verifier. |

## Scope and access

The generated recommendations are archived AI outputs, including failed responses and repairs. The observations come from synthetic scenarios. The archive verifier reproduces deterministic checks on saved responses. Future model calls may produce different responses.

Human-rating workbooks, linkage keys, private approval correspondence and historical comparison fixtures are restricted. Those materials are needed for the paper's human-rating analyses or historical overlap checks. The original study scripts reference them, while `verify_study.py` runs the released checks with the files provided here.

The project's first-party code is provided under the [MIT License](LICENSE). Retrieved source material and archived provider outputs retain their respective attribution and terms.
