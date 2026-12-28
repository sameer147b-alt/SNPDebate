# 🧬 SNPDebate: Adversarial AI Swarm for Variant Interpretation

SNPDebate is a multi-agent AI system designed to intelligently interpret genomic variants (Variants of Uncertain Significance). It constructs an adversarial debate between two AI scientists—a **Proponent** arguing for pathogenicity and a **Skeptic** arguing for a benign outcome. 

Both agents ground their arguments in real-world clinical and population data pulled through MyVariant.info (ClinVar, gnomAD, and CADD). Finally, a deterministic Bayesian **Judge** evaluates the claims according to a simplified Tavtigian scoring framework.

## 🌟 Key Features

- **Adversarial Analysis**: Two advanced LLMs (Groq Llama-3.3-70b) debate the variant evidence, aggressively stress-testing assumptions.
- **Strict Evidence Grounding**: Each argument must be mapped to JSON keys that exist in the retrieved record, or it is discarded. This checks that the cited data exists, not that the reasoning about it is correct.
- **Tavtigian Bayesian Judge**: A specialized judge node verifies the JSON keys and mathematically scores the debate to compute a Probability of Pathogenicity. This is a simplified demonstration: every accepted argument counts as one point, with one argument per side, so the result can only fall between about 5% and 19%. It is not a clinical classification.
- **Live StateGraph Engine**: Built with LangGraph, SNPDebate streams the debate step by step. 
- **Biotech Command Center UX**: Features a premium dark-mode Streamlit dashboard with a custom `plotly` radar chart. The chart is illustrative: all of its axes are derived from the final probability, not measured separately.

## 🚀 Quickstart

1. Clone this repository
2. Install the rigid requirements:
```bash
pip install -r requirements.txt
```
3. Set your Groq API key in a `.env` file at the root of the project:
```bash
GROQ_API_KEY="gsk_"
```

### Option A: Complete Web GUI (Streamlit)
Launch the beautiful biotech interface:
```bash
streamlit run app.py
```

### Option B: Raw Terminal Execution
Execute the pipeline quickly in your terminal for automated scripting:
```bash
python run.py --variant-id rs80357065
```

## 🏗️ Architecture Stack

- **LangGraph**: Core state-machine execution flow.
- **Streamlit & Plotly**: Real-time rendering and interactive charts.
- **Groq & Llama-3**: Ultra-low latency generative logic via LangChain. 
- **MyVariant.info & NCBI**: Asynchronous upstream variant extraction.
