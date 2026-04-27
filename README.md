# FDA Warning Letter Responsibility Re-Reader

A decision-support tool for GMP practitioners reading FDA Warning Letters.

> *Disaggregates "Firm-only" attribution into linguistic signal across Firm / Individual / System layers — surfacing infrastructure failures that FDA's enforcement logic collapses into firm responsibility.*

**Live demo:** [link will appear after Streamlit Cloud deployment]

## What it does

FDA Warning Letters label 99.4% of violations as "Firm" responsibility — a structural feature of enforcement documents. This tool reads each violation through a linguistic classifier trained on annotated GMP regulatory language and surfaces violations where the *language* points elsewhere (System, Individual) even though the *FDA label* says Firm.

For practitioners drafting CAPA, this matters: when a violation is linguistically a System failure (water system, computer system, equipment), naming the infrastructure in the corrective action is more accurate — and more useful — than collapsing it under "firm responsibility."

## Key findings shown by the tool

- **32.5% disagreement** — the model reassigns 52 of 160 FDA-labeled violations
- **48 Firm → System reassignments** — infrastructure failures masked under firm responsibility
- **Mean confidence 0.48** — the linguistic boundary between Firm and System is genuinely ambiguous; the tool surfaces signal, not adjudication

## How to use

1. Select a Warning Letter from the sidebar
2. Pick a violation within that letter
3. Compare FDA's official label with the model's linguistic reading
4. Read the reassignment suggestion (if labels disagree) before drafting CAPA

## Data and methods

- **Corpus:** FDA Warning Letters, N = 50 letters, 160 violations (2016–2025)
- **Annotated training set:** 45 manually labeled violations (15 Firm / 15 Individual / 15 System) based on regulatory linguistics
- **Model:** TF-IDF (unigram + bigram) + Logistic Regression
- **Performance:** LOO-CV F1 = 0.725 (macro). Per-class F1: Individual 0.85, Firm 0.71, System 0.62

The low System F1 reflects a real linguistic phenomenon, not a bug: System and Firm responsibility share vocabulary in regulatory text. The tool exposes this ambiguity rather than hiding it.

## Limitations

- Only 1.9% of FDA violations exceed model confidence 0.6. All output is suggestion, not classification.
- The annotated training set is small (n=45) and reflects one annotator's reading of regulatory linguistics.
- The tool is a research prototype, not a validated GMP system.

## Citation

Kim, S. (2026). *FDA Warning Letter Responsibility Re-Reader.* GitHub repository. https://github.com/sorakim-lab/fda-wl-responsibility-rereader

Companion to: Kim, S. (2026). *Responsibility as Multi-Layer Signal: A Computational Framework for FDA Warning Letters.*

## Contact

Sora Kim — [sorakim-lab.github.io](https://sorakim-lab.github.io)
