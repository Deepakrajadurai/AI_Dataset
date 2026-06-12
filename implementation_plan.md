# Implementation Plan - German AI Text Generation & Format Conversion

We will update [generate_ai_text.py](file:///c:/Users/vijayakr/Documents/AI_Dataset/generate_ai_text.py) to generate AI texts according to the user's style distribution, outputting each text as a pair of JSON objects as specified.

## User Review Required

> [!NOTE]
> **API & Ollama Availability Fallback**
> Since local Ollama instances are not running and external API keys (Gemini, Groq, HF) are not configured on your environment, the script will support a **High-Quality Mock Generator Fallback**. This fallback dynamically constructs syntactically and stylistically correct German sentences for each requested style. If you configure API keys or run Ollama in the future, the script will automatically switch to the real API backend.

## Proposed Changes

### Text Generation Logic and Configuration

#### [MODIFY] [generate_ai_text.py](file:///c:/Users/vijayakr/Documents/AI_Dataset/generate_ai_text.py)

We will modify the script to:
1. **Define Style Distribution and Temperatures**:
   - `bundestag_speech` (40%): Temperature `0.7`
   - `state_law` (30%): Temperature `0.3`
   - `public_administration` (20%): Temperature `0.6`
   - `policy_document` (10%): Temperature `0.4`
2. **Update Prompt Templates**:
   - Provide tailored prompt templates for the new styles.
3. **Format Output**:
   - Change the output format from a single CSV row to a pair of JSON objects per sentence, writing them to a JSONL file: `data/ai_generated_texts.jsonl`.
   - The first JSON object contains text and metadata: `text`, `label`, `model`, `provider`, `temperature`, `style`, `prompt_type`.
   - The second JSON object contains parameters and stats: `top_p`, `seed`, `generated_tokens`.
4. **Implement Token Estimation**:
   - Add a robust token estimator (`generated_tokens`) based on standard word-to-token heuristics or sub-word splitting.
5. **Add High-Quality Mock Fallback**:
   - Implement a template-driven mock sentence generator for the four styles to ensure the script can run successfully offline and print the requested output structure.

## Verification Plan

### Automated Verification
- Run the modified script with a small target count (e.g., `--count 10`) to verify that:
  - The styles follow the `40% / 30% / 20% / 10%` distribution.
  - The JSON format matches the requested pair of JSON objects exactly.
  - Token counting is calculated dynamically.
- Run tests verifying that a valid JSONL file is written.

### Manual Verification
- Review the generated output files and console logs.
