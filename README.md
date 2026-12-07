# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution


### 1. Methodology

#### 1.1 Overview

This project implements an Evidence-Guided Self-Improving Financial Analyst that automatically learns the numerical conventions of an equity research desk from historical feedback.

Instead of manually encoding desk-specific calculation rules, the system uses a validation-guided optimization loop to discover, evaluate, and refine the analyst's instructions.

The proposed approach combines several techniques:

- Program-Aided Language Models (PAL)
- Structured Error Analysis
- Stratified Error Sampling
- Positive Evidence Preservation
- Evidence-Based Rule Induction
- Validation-Guided Prompt Optimization
- Early Stopping and Budget Control
- In-Memory Evaluation Caching

Two instances of `deepseek-v4-flash` are used:

| Model | Temperature | Responsibility |
|---|---:|---|
| Analyst (`llm`) | 0.0 | Interpret financial questions and generate mathematical expressions |
| Optimizer (`llm_creative`) | 0.8 | Analyze numerical feedback and generate improved instructions |

#### 1.2 System Architecture

```mermaid
flowchart TD
    A[Initial Instructions] --> B[Baseline Check Evaluation]
    B --> C{Stopping Condition Met?}

    C -->|No| D[Evaluate Learn Set]
    D --> E[Structured Error Analysis]
    E --> F[Select Incorrect Examples]
    E --> G[Select Correct Examples]

    F --> H[Optimizer LLM]
    G --> H

    H --> I[Generate Candidate Instructions]
    I --> J{Valid and New Candidate?}

    J -->|Yes| K[Full Check Set Evaluation]
    J -->|No| M[Retain Best Instructions]

    K --> L{Higher Check Accuracy?}

    L -->|Yes| N[Accept Candidate]
    L -->|No| M

    N --> O[Record Optimization History]
    M --> O

    O --> C

    C -->|Yes| P[Return Best Instructions]
    P --> Q[Final Test Evaluation]

    subgraph PAL[Program-Aided Analyst]
        R[Financial Report and Question]
        R --> S[LLM Formula Generation]
        S --> T{Valid Formula?}
        T -->|Yes| U[Python Calculator]
        T -->|No| V[Fallback Numerical Answer]
        U --> W[Final Numerical Result]
        V --> W
    end
```

**Figure 1. Architecture of the evidence-guided self-improving analyst.**

The optimization loop begins by evaluating the initial instructions on the full check set. During each round, the current best instructions are evaluated on the learn set, and the results are classified into six financial question families. Up to 30 incorrect numerical examples and 12 correct examples are selected using a balanced sampling strategy. The optimizer receives the current instructions, question-family performance statistics, selected examples, and rejection feedback when applicable. It identifies mathematical conventions that explain the reference answers and generates a complete revised instruction set. Each valid candidate is evaluated on the full check set and accepted only if its accuracy strictly exceeds the current best accuracy. Learning results are cached whenever the instructions remain unchanged. The loop terminates after five rounds, upon reaching 100% validation accuracy, when no usable numerical mistakes remain, or when the computational budget prevents further optimization. For each question, the analyst generates a mathematical expression that is evaluated using the provided `calc()` function, reducing arithmetic errors while preserving numerical precision.

#### 1.3 Program-Aided Financial Reasoning

The original analyst directly generates numerical answers using an LLM. Although this approach is simple, it can introduce arithmetic errors even when the underlying financial reasoning is correct.

To address this limitation, the proposed analyst separates semantic reasoning from numerical computation.

The analyst returns a structured JSON response containing a mathematical expression and a fallback numerical answer.

```json
{
    "formula": "(150 - 100) / 100 * 100",
    "answer": 50.0
}
```

The expression is evaluated using the provided `calc()` function.

If the expression is invalid or produces a non-finite value, the system attempts to use the fallback numerical answer.

This design provides several advantages:

- Reduces arithmetic errors.
- Preserves numerical precision.
- Supports complex financial expressions.
- Separates formula selection from arithmetic execution.
- Maintains one LLM call per question.

The calculator improves numerical reliability without introducing any predefined desk-specific calculation rules.

#### 1.4 Structured Error Analysis

The questions are classified into six predefined families according to their wording:

| Question family | Description |
|---|---|
| Change | Changes between two financial values |
| Growth | Financial growth over a specified period |
| Share | Changes in a component's proportion of a total |
| By how much | Amount of increase or decrease |
| Average | Average values across specified years |
| Ratio | Relationship between two financial quantities |

An additional `other` category handles questions that do not match these patterns.

Classification identifies question families without specifying how their answers should be calculated.

Incorrect responses are grouped by question family. Representative mistakes are selected across different families, with priority given to substantial numerical discrepancies.

Unused sampling capacity is filled with additional mistakes.

Correct examples are also included to provide positive evidence and reduce the risk of modifying conventions that already produce correct answers.

#### 1.5 Evidence-Based Prompt Optimization

The optimizer receives the following information:

- Current best analyst instructions.
- Learning accuracy for each question family.
- Incorrect numerical examples.
- Correct numerical examples.
- Reference answers.
- Previous rejection feedback, when applicable.

The optimizer is instructed to investigate alternative mathematical interpretations and determine which conventions reproduce the reference answers.

It considers several aspects of financial reasoning, including:

- Formula selection.
- Starting and ending values.
- Denominator selection.
- Sign conventions.
- Percentage representation.
- Original financial units.
- Elapsed time periods.
- Numerical precision.

The optimizer must generate general mathematical rules that can be applied to unseen financial reports rather than memorize individual answers.

The resulting instructions are self-contained and can therefore be transferred directly to the final analyst.

#### 1.6 Candidate Acceptance and Regression Prevention

Each candidate instruction set is independently evaluated on the complete check set.

A candidate is accepted only when:

```python
candidate_check > best_check
```

Otherwise, the previous best instructions are retained.

This approach implements a validation-guided hill-climbing strategy.

The recorded best validation accuracy is therefore monotonically non-decreasing during optimization.

Duplicate candidates are skipped, and previously rejected candidates provide feedback for subsequent optimization rounds.

Learning results are cached when the best instructions remain unchanged, avoiding unnecessary repeated model calls.

#### 1.7 Stopping Conditions and Computational Budget

The optimization process stops when any of the following conditions is satisfied:

- The maximum of five optimization rounds is reached.
- The best check accuracy reaches 100%.
- No learning mistakes remain.
- No usable numerical mistakes remain.
- The remaining model-call budget is insufficient.
- The elapsed-time threshold is reached.

The implementation uses an internal budget of 1,400 model calls, below the official limit of 1,500 calls.

A 20-minute elapsed-time threshold is checked between optimization operations to reserve time for the final test evaluation.

---

### 2. Experimental Results

#### 2.1 Experimental Setup

The proposed system was evaluated on the public research desk, Harbour Equity Research.

| Dataset | Number of Questions | Purpose |
|---|---:|---|
| Learn Set | 80 | Error analysis and rule induction |
| Check Set | 100 | Candidate instruction validation |
| Test Set | 100 | Final held-out evaluation |

The experiment was executed using:

```bash
python3 hw5.py --desk public_desk --rounds 5
```

The original starter implementation achieved a test accuracy of 54.0% without performing any optimization.

#### 2.2 Optimization Performance

The proposed system successfully discovered the public desk's numerical conventions during the first optimization round.

```mermaid
xychart-beta
    title "Check Accuracy Across Optimization Rounds"
    x-axis ["Baseline", "Round 1"]
    y-axis "Accuracy (%)" 0 --> 100
    line [56, 100]
```

**Figure 2. Check accuracy across optimization rounds, based on `history.csv`.**

| Round | Learn Accuracy | Candidate Check Accuracy | Best Check Accuracy | Decision | Model Calls |
|---|---:|---:|---:|---|---:|
| 0 | N/A | 56.00% | 56.00% | Baseline | 100 |
| 1 | 56.25% | 100.00% | 100.00% | Accepted | 281 |

During the first optimization round, the analyst produced 35 incorrect learning responses, of which 34 were usable numerical mistakes.

The optimizer received 30 incorrect examples and 10 correct examples.

The generated candidate achieved 100% accuracy on the check set and was immediately accepted.

At the beginning of the second round, the early stopping mechanism was triggered because the best check accuracy had already reached 100%.

Consequently, only one optimization round was required.

#### 2.3 Final Test Performance

The final instructions were evaluated on the separate public test set.

```mermaid
xychart-beta
    title "Test Accuracy Comparison"
    x-axis ["Original Starter", "Basic Learning Loop", "Proposed Method"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [54, 65, 100]
```

**Figure 3. Test accuracy comparison across development stages.**

| Implementation | Test Accuracy | Correct Answers |
|---|---:|---:|
| Original Starter | 54.00% | 54/100 |
| Basic Self-Improving Loop | 65.00% | 65/100 |
| Evidence-Guided PAL Analyst | **100.00%** | **100/100** |

The proposed implementation achieved an improvement of 46 percentage points over the original starter and 35 percentage points over the basic self-improving loop.

These results represent different development versions rather than a controlled ablation study.

All 100 final test predictions satisfy the official numerical tolerance:

```python
tolerance = max(0.005 * abs(correct_answer), 0.01)
```

The results demonstrate that the automatically learned instructions generalize successfully to the held-out questions of the public research desk.

#### 2.4 Question-Family Performance

The following table presents the check accuracy before and after optimization.

| Question Family | Before Optimization | After Optimization | Improvement |
|---|---:|---:|---:|
| Change | 1/25 (4%) | 25/25 (100%) | +96 pp |
| Growth | 0/20 (0%) | 20/20 (100%) | +100 pp |
| Share | 20/20 (100%) | 20/20 (100%) | 0 pp |
| By how much | 15/15 (100%) | 15/15 (100%) | 0 pp |
| Average | 10/10 (100%) | 10/10 (100%) | 0 pp |
| Ratio | 10/10 (100%) | 10/10 (100%) | 0 pp |
| **Overall** | **56/100 (56%)** | **100/100 (100%)** | **+44 pp** |

```mermaid
xychart-beta
    title "Question-Family Accuracy Before and After Optimization"
    x-axis ["Change", "Growth", "Share", "Amount", "Average", "Ratio"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [4, 0, 100, 100, 100, 100]
    bar [100, 100, 100, 100, 100, 100]
```

**Figure 4. Question-family check accuracy before and after optimization. The first bar series represents initial accuracy, and the second represents optimized accuracy.**

The largest improvements occurred in the Change and Growth question families.

Before optimization, these two families accounted for all 44 incorrect answers in the check set.

After optimization, both families achieved perfect accuracy, while performance on the other four families remained unchanged.

This outcome is consistent with the intended purpose of evidence-based rule induction and positive evidence preservation, although the individual contribution of each component has not been independently measured.

#### 2.5 Computational Efficiency

The complete experiment achieved perfect public test accuracy while remaining substantially below the official computational limits.

| Metric | Actual Result | Official Limit |
|---|---:|---:|
| Optimization Rounds | 1 | 5 |
| Optimization Model Calls | 281 | 1,500 |
| Calls per Analyst Question | 1 | 5 |
| Optimization Time | 2.28 minutes | — |
| Total Runtime | 2.7 minutes | 30 minutes |
| Input Tokens During Optimization | 333,065 | — |
| Output Tokens During Optimization | 197,178 | — |
| Total Optimization Tokens | 530,243 | — |

The optimization process consumed only:

```text
281 / 1500 × 100 = 18.73%
```

of the available model-call budget.

The early stopping mechanism avoided four additional optimization rounds after perfect validation accuracy had been achieved.

In the worst case, assuming five complete optimization rounds with one candidate per round, the theoretical number of model calls during optimization is:

```text
Initial Check Evaluation:        100
Learn Evaluation:           5 × 80
Optimizer Calls:             5 × 1
Candidate Check Evaluation: 5 × 100

Total:                          1005
```

This remains below the official limit of 1,500 calls, even without considering savings from caching or early stopping.

---

### 3. Analysis of the Learned House Style

The complete automatically generated instructions are available in:

[`best_instructions.txt`](best_instructions.txt)

The optimizer successfully identified six calculation conventions from numerical feedback.

Let:

- `A` represent the starting-year financial value.
- `B` represent the ending-year financial value.
- `n` represent the elapsed number of years.

#### 3.1 Change: Total Percentage Change

The optimizer discovered that the public desk interprets change questions as total percentage changes rather than absolute monetary differences.

The learned formula is:

```math
Change = \frac{B-A}{A}\times100
```

For example, if a financial value increases from 200 to 250, the expected result is:

```math
\frac{250-200}{200}\times100=25
```

The result represents a 25% increase rather than an absolute increase of 50.

This distinction explains the substantial improvement in Change questions, from 4% to 100% check accuracy.

#### 3.2 Growth: Compound Annual Growth Rate

The optimizer identified that growth questions require the Compound Annual Growth Rate (CAGR), rather than the total percentage change over the entire period.

The learned formula is:

```math
CAGR=\left[\left(\frac{B}{A}\right)^{\frac{1}{n}}-1\right]\times100
```

For example, if a financial value increases from 100 to 121 over two years:

```math
CAGR=\left[\left(\frac{121}{100}\right)^{\frac{1}{2}}-1\right]\times100=10
```

The expected answer is an annual growth rate of 10%, rather than a total growth rate of 21%.

The optimizer also learned that the elapsed number of years must be calculated from the difference between the starting and ending years.

This convention was particularly important because the initial analyst failed all 20 Growth questions in the check set.

After optimization, the accuracy increased to 100%.

#### 3.3 Share: Percentage-Point Difference

For questions concerning changes in a component's share of a total, the learned convention is the difference between the two percentage shares.

```math
ShareChange=
\left(
\frac{Component_B}{Total_B}
-
\frac{Component_A}{Total_A}
\right)\times100
```

The result represents a percentage-point difference rather than a relative percentage change.

The optimized instructions also require the analyst to use the exact denominator specified in the question.

#### 3.4 By How Much: Absolute Amount Difference

For questions asking how much a financial value increased or decreased, the desk expects an amount expressed in the original units of the financial table.

For an increase:

```math
Increase=B-A
```

For a decrease:

```math
Decrease=A-B
```

The optimizer preserved this convention without introducing percentage normalization.

#### 3.5 Average: Arithmetic Mean

The desk calculates the arithmetic mean of the annual values explicitly mentioned in the question.

```math
Average=\frac{1}{n}\sum_{i=1}^{n}x_i
```

The original financial units are preserved.

The analyst should not introduce additional years or annualization unless requested by the question.

#### 3.6 Ratio: Decimal Quotient

For ratio questions, the desk expects a decimal quotient rather than a percentage.

```math
Ratio=\frac{Numerator}{Denominator}
```

The learned instructions also preserve the correct mathematical sign when negative values are involved.

#### 3.7 Summary of Learned Conventions

| Question Family | Learned Convention | Output Representation |
|---|---|---|
| Change | Total percentage change | Percentage number |
| Growth | Compound annual growth rate | Percentage number |
| Share | Difference between component shares | Percentage points |
| By how much | Directional amount difference | Original table units |
| Average | Arithmetic mean | Original table units |
| Ratio | Numerator divided by denominator | Decimal quotient |

The most significant discoveries were the percentage-based interpretation of Change questions and the annualized interpretation of Growth questions.

Importantly, none of these desk-specific formulas were manually included in the initial instructions or the question-classification function.

They were generated automatically by the optimizer during execution.

The optimizer also introduced additional financial table-reading guidance, including:

- Correct handling of accounting parentheses.
- Accurate identification of year columns.
- Preservation of original financial units.
- Correct interpretation of starting and ending years.
- Preservation of signs and denominators.

#### 3.8 Critical Analysis of the Learned Instructions

Although the generated instructions achieved perfect accuracy on the public test set, they contain a minor inconsistency regarding numerical precision.

The learned instructions recommend rounding certain final answers to four decimal places.

However, the analyst's fixed output instructions prohibit premature rounding, including final rounding.

The PAL implementation mitigates this inconsistency by rejecting formulas containing `round()` and prioritizing valid, unrounded calculator results.

For example, test question T010 produced:

| Value | Result |
|---|---:|
| Model Answer | 0.23365384615384616 |
| Reference Answer | 0.2337 |
| Absolute Error | Approximately 0.00004615 |
| Allowed Error | 0.01 |

Although the two numerical representations are not identical, the difference is substantially below the official tolerance.

The learned instructions also contain assumptions concerning zero denominators and non-positive values in CAGR calculations.

These assumptions did not cause errors in the observed experiment, but their applicability to other research desks has not been established.

This demonstrates that automatically learned instructions can still contain unnecessary constraints or assumptions even when validation accuracy is perfect.

---

### 4. Remaining Errors and Limitations

#### 4.1 Remaining Test Errors

The final public test evaluation achieved:

```text
Correct Answers:   100
Incorrect Answers:   0
Test Accuracy:    100%
```

Therefore, there is no genuine remaining test-set error to analyze.

Rather than fabricate an incorrect example, this section examines observed pre-optimization failures and potential limitations of the learned instructions.

#### 4.2 Analysis of Pre-Optimization Errors

Before optimization, the analyst answered only one of the 25 Change questions correctly and failed all 20 Growth questions in the check set.

These errors are consistent with ambiguity in the interpretation of financial question wording.

For example, a question asking for a financial change may reasonably refer to either:

```math
B-A
```

or:

```math
\frac{B-A}{A}\times100
```

Similarly, growth over a multi-year interval may refer to total percentage growth or compound annual growth.

Without knowledge of the desk's preferred conventions, both interpretations may be reasonable.

The optimizer addressed these ambiguities by examining numerical feedback and generating explicit mathematical rules.

After the first optimization round, all 45 Change and Growth questions were answered correctly.

This analysis is based on the observed aggregate performance because individual baseline check responses were not persisted in the optimization history.

#### 4.3 Potential Generalization Risks

Although the proposed system achieved perfect accuracy on Harbour Equity Research, several limitations remain.

**Numerical edge cases**

Financial reports may contain zero denominators, missing values, negative balances, or unusual accounting conventions. These cases can make certain mathematical expressions undefined or ambiguous.

**Incorrect value extraction**

The PAL calculator can eliminate many arithmetic errors, but it cannot guarantee that the LLM extracts the correct financial row or year column.

A mathematically valid expression may still contain incorrect source values.

**Insufficient learning evidence**

If a question family contains very few representative examples, the optimizer may infer an incomplete or incorrect general rule.

**Optimizer variability**

The optimizer uses a temperature of 0.8. Consequently, different executions may generate different candidate instructions.

The validation mechanism reduces this risk but cannot guarantee identical performance across repeated runs.

**Execution-time limitations**

The elapsed-time threshold is checked between optimization operations and cannot interrupt an already-running model request or scoring batch.

Unexpected API delays may therefore increase the total runtime.

#### 4.4 Generalization to an Unknown Research Desk

The primary objective of this implementation is not to memorize the public desk's numerical conventions, but to learn the conventions of any supplied research desk.

The implementation supports this objective through:

- Generic initial instructions.
- Automatic question-family classification.
- Numerical feedback-based rule induction.
- Independent candidate validation.
- Regression prevention.
- No manually encoded desk-specific formulas.
- No access to test answers during optimization.
- No loading of previously learned instruction files during execution.

When evaluated on a different research desk, the optimization process starts from the generic initial instructions and learns a new set of calculation conventions from the supplied learning data.

The achieved 100% public test accuracy provides evidence that the learning mechanism works successfully for Harbour Equity Research.

However, it does not guarantee perfect accuracy on the private research desk. Evaluation on a genuinely different desk remains necessary to establish cross-desk generalization.

---

### 5. Conclusion

This project demonstrates an evidence-guided approach to building a self-improving financial reasoning agent.

By combining structured error analysis, positive evidence preservation, program-aided computation, and validation-guided prompt optimization, the system automatically discovered the public research desk's financial calculation conventions without manually encoding them.

The proposed implementation achieved:

- **100% check accuracy.**
- **100% public test accuracy.**
- **46 percentage points of improvement over the original starter.**
- **Only one completed optimization round.**
- **281 optimization model calls.**
- **2.7 minutes of total execution time.**

The results demonstrate that feedback-driven prompt optimization can substantially improve financial reasoning accuracy while maintaining computational efficiency.

More importantly, the system illustrates how an AI agent can improve its behavior through numerical feedback, explicit rule induction, independent evaluation, and controlled acceptance of new knowledge.
