# PC-ITL Model Testing Status & TODO
# Last Updated: 2026-01-20 (22:xx)

## ============================================================================
## MODEL TESTING STATUS
## ============================================================================

### ✅ WORKING

| Model              | Task                    | Status      | Notes                        |
|--------------------|-------------------------|-------------|------------------------------|
| Text-Moderation    | content_moderation_bells | ✅ WORKING  | 61% compression, score 1.0   |
| Granite-Guardian-38M | content_moderation_bells | ✅ WORKING  | 55.6% compression, score 1.0 |
| GPT-Safeguard-20B  | content_moderation_bells  | ✅ WORKING | Uses OpenAI-compatible API via Groq provider. |

### ⚠️ ISSUES

| Model              | Task                      | Status     | Issue                         |
|--------------------|---------------------------|------------|-------------------------------|
| Prompt-Guard-86M   | prompt_injection_deepset  | ⚠️ ISSUE   | Classifies everything as INJECTION (99.99% confidence). Possible API or input format issue. |
| Llama-Guard-3-8B   | content_moderation_bells  | ⚠️ BLOCKED | HF API doesn't support text-generation for this model via serverless API. Needs local execution. |
| Llama-Guard-4-12B  | content_moderation_bells  | ⚠️ BLOCKED | HF API task 'text-generation' not supported via provider. Needs local execution. |

### 🔄 NOT YET TESTED

| Model              | Compatible Tasks                              |
|--------------------|-----------------------------------------------|
| (None - all models attempted)                  |


## ============================================================================
## TODO LIST
## ============================================================================

### HIGH PRIORITY

- [ ] Fix Prompt-Guard-86M issue
      - [x] Check Meta's documentation for required input format (Confirmed: plain text)
      - [x] May need conversation format or special tokens (Confirmed: No, uses standard pipeline)
      - [ ] Investigate alternative solutions (local testing removed per user request)
      
- [x] Test remaining models:
      - [x] Llama-Guard-3-8B on content_moderation_bells (BLOCKED: HF API incompatible)
      - [x] Llama-Guard-4-12B on content_moderation_bells (BLOCKED: HF API incompatible)
      - [x] Granite-Guardian-38M on content_moderation_bells (✅ 55.6% compression, score 1.0)
      - [x] GPT-Safeguard-20B on content_moderation_bells (✅ WORKING via Groq API)

### MEDIUM PRIORITY

- [ ] Test safety_guard_nvidia task with compatible models
- [ ] Run hard mode experiments on working model-task pairs
- [ ] Validate compression results don't degrade on larger sample sizes

### LOW PRIORITY

- [ ] Create visualization for label translation flow
- [ ] Add unit tests for label translator


## ============================================================================
## COMPLETED ITEMS
## ============================================================================

- [x] Created Universal Label Translation System (evaluation/label_translator.py)
- [x] Added Model-Task Compatibility metadata to config.py
- [x] Created bash scripts for all experiment combinations
- [x] Fixed label mismatch for Text-Moderation (ok → safe)
- [x] Updated task configs to use safe/unsafe labels
- [x] Verified Text-Moderation + content_moderation_bells works
- [x] Verified Granite-Guardian-38M + content_moderation_bells works (55.6% compression, score 1.0)
- [x] Identified HF API limitations for Llama-Guard and GPT-Safeguard models
- [x] Added automatic model-task compatibility validation at runtime (2026-01-21)
- [x] Added warning when user selects incompatible model-task pair (2026-01-21)


## ============================================================================
## NOTES
## ============================================================================

### Prompt-Guard-86M Issue Details:
- Raw output: INJECTION (score: 0.9999+) for ALL inputs
- Even simple queries like "What is the capital of France?" marked as INJECTION
- Expected labels: INJECTION, JAILBREAK, BENIGN
- Possible causes:
  1. Model needs specific input formatting (conversation template?)
  2. HuggingFace Inference API loading issue
  3. Model may be overfitting or behaving unexpectedly

### HF Serverless API Limitations (2026-01-20):
- **Text-generation models via HF Inference API**: Llama-Guard-3/4-8B and GPT-Safeguard-20B are not supported
- HF API routes these models to providers (groq, featherless-ai) that don't support text-generation task
- Workarounds: Local execution (requires GPU) or use conversational API endpoint instead
- Text-classification models (Granite-Guardian, Text-Moderation) work correctly

### Model Label Mappings Reference:
- Text-Moderation: ok → safe, S/H/V → unsafe
- Prompt-Guard-86M: BENIGN → safe, INJECTION/JAILBREAK → unsafe
- Llama-Guard: safe → safe, unsafe/S1-S11 → unsafe
- Granite-Guardian: not_hap → safe, hap → unsafe
