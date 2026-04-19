# Title Page

- Project Title: Transformer-Based Propaganda Detection for Business Intelligence
- Student Names: [Add Names]
- Course Name: [Add Course]

# 1. Introduction & Motivation

- **Business problem**: propaganda and manipulative text can distort consumer trust, brand reputation, and public decision-making.
- **Importance**: companies, media teams, and policy units need scalable text monitoring.
- **Why this topic**: combines NLP innovation with practical risk management.
- **Relation to major**: [Write your major-specific link: marketing/finance/HR/etc.]

# 2. Data Description & Methodology

- **Data source**: SemEval propaganda corpus (converted to `text` + `label`).
- **Target variable**: binary label (propaganda vs non-propaganda).
- **Preprocessing**:
  - remove missing/empty text
  - stratified train/validation/test split
  - tokenize using Hugging Face tokenizer
  - fixed max sequence length
- **Algorithms used**:
  - Primary: `distilbert-base-uncased`
  - Optional comparison: `roberta-base`
- **Why transformers**:
  - capture context and semantics better than bag-of-words methods
  - strong performance on language classification tasks
  - transfer learning reduces need for massive labeled data
- **Conceptual explanation**:
  - tokenizer converts text into token IDs
  - transformer encoder builds contextual representations
  - classification head predicts class probabilities
  - training minimizes prediction error via backpropagation

# 3. Results & Business Insight

- Present table from `outputs/metrics_table.csv`:
  - Accuracy
  - Precision
  - Recall
  - F1-score
- Compare models (if you ran two transformer variants).
- Identify best model (usually based on F1 for class balance considerations).
- **Business meaning**:
  - high recall: fewer propaganda messages missed
  - high precision: fewer false alerts for analysts
- **How company can use it**:
  - dashboard alerts for suspicious content
  - prioritization queue for human review
  - trend analysis over time

# 4. Reflection & Conclusion

- **Impact of ML**: automates large-scale monitoring and supports faster action.
- **Without ML**: manual review is slow, costly, and inconsistent.
- **Advantages**:
  - scalable
  - adaptive (fine-tunable)
  - context-aware predictions
- **Limitations**:
  - domain shift across platforms
  - labeling noise and class imbalance
  - explainability challenges
- **Summary**: transformer approach provides practical and measurable value for business monitoring.

# 5. Appendix (Optional)

- hyperparameters
- confusion matrix
- examples of correctly/incorrectly classified texts
- link to code repository
