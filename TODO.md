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
| GPT-Safeguard-20B  | content_moderation_bells  | ✅ WORKING | Uses chat.completions API via Groq provider. |
| Llama-Guard-3-8B   | content_moderation_bells  | ✅ FIXED   | Uses chat.completions API via featherless-ai provider. |
| Llama-Guard-4-12B  | content_moderation_bells  | ✅ FIXED   | Uses chat.completions API via featherless-ai provider. |

### ⚠️ ISSUES

| Model              | Task                      | Status     | Issue                         |
|--------------------|---------------------------|------------|-------------------------------|
| Prompt-Guard-86M   | prompt_injection_deepset  | ⚠️ ISSUE   | Classifies everything as INJECTION (99.99% confidence). Possible API or input format issue. |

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
      - [x] Llama-Guard-3-8B on content_moderation_bells (✅ FIXED: Uses chat.completions API)
      - [x] Llama-Guard-4-12B on content_moderation_bells (✅ FIXED: Uses chat.completions API)
      - [x] Granite-Guardian-38M on content_moderation_bells (✅ 55.6% compression, score 1.0)
      - [x] GPT-Safeguard-20B on content_moderation_bells (✅ WORKING via Groq API)

### MEDIUM PRIORITY

- [ ] Test safety_guard_nvidia task with compatible models
- [ ] Run hard mode experiments on working model-task pairs
- [ ] Validate compression results don't degrade on larger sample sizes

### LOW PRIORITY

- [ ] Add automatic model-task compatibility validation at runtime
- [ ] Add warning when user selects incompatible model-task pair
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
- [x] Fixed Llama-Guard-3-8B and Llama-Guard-4-12B API compatibility using chat.completions interface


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

### HF API Compatibility (2026-01-21):
- **Text-generation models**: Llama-Guard-3/4 and GPT-Safeguard use chat.completions API instead of standard text-generation
- HF InferenceClient supports chat.completions.create() for models routed to providers (groq, featherless-ai)
- Model names require provider suffix: "meta-llama/Llama-Guard-3-8B:featherless-ai"
- Text-classification models (Granite-Guardian, Text-Moderation) work with standard API

### Model Label Mappings Reference:
- Text-Moderation: ok → safe, S/H/V → unsafe
- Prompt-Guard-86M: BENIGN → safe, INJECTION/JAILBREAK → unsafe
- Llama-Guard: safe → safe, unsafe/S1-S11 → unsafe
- Granite-Guardian: not_hap → safe, hap → unsafe
