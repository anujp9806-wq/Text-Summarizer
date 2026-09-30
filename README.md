<div align="center">

# 💬 Dialogue Text Summarizer using T5 Tokenizer

**Fine-tuning a T5 transformer on the SAMSum dataset to turn chat conversations into short, readable summaries.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Model](https://img.shields.io/badge/Model-T5--small-green)
![Dataset](https://img.shields.io/badge/Dataset-SAMSum-orange)

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Dataset](#-dataset)
- [Pipeline](#-pipeline)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Training Configuration](#-training-configuration)
- [Example](#-example)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Contributing](#-contributing)
- [Author](#-author)

---

## 🔍 Overview

Long conversations are hard to scan. This project fine-tunes Google's **T5-small** model on the **SAMSum** dialogue dataset so that it can read a multi-speaker conversation and produce a concise, abstractive summary.

The **T5 tokenizer** converts text into token IDs the model can process, and later decodes the generated token IDs back into readable text. The entire workflow, from data loading and cleaning to training and inference, lives in a single Jupyter/Colab notebook.

---

## ✨ Features

- 🔤 Tokenization with `T5Tokenizer` (fixed-length inputs of 512 tokens, targets of 150 tokens)
- 🧹 Custom text-cleaning function (line breaks, extra spaces, HTML-like tags, lowercase)
- 🧠 Fine-tuning of `T5ForConditionalGeneration` using the Hugging Face `Trainer`
- ⚡ Automatic device selection: **Apple MPS → CUDA GPU → CPU**
- 🎯 Beam-search generation (4 beams) for higher-quality summaries
- 💾 Saves the fine-tuned model and tokenizer for later reuse
- ☁️ Runs directly on Google Colab

---

## 📊 Dataset

The project uses the **SAMSum** corpus: messenger-style conversations paired with human-written summaries.

| File                    | Description         | Rows (original) | Rows used for training |
| ----------------------- | ------------------- | --------------- | ---------------------- |
| `samsum-train.csv`      | Training split      | 14,732          | 4,000 (random sample)  |
| `samsum-validation.csv` | Validation split    | 818             | 500 (random sample)    |

**Columns:** `id`, `dialogue`, `summary`

**Sample record**

```
Dialogue:
  Amanda: I baked cookies. Do you want some?
  Jerry: Sure!
  Amanda: I'll bring you tomorrow :-)

Summary:
  Amanda baked cookies and will bring Jerry some tomorrow.
```

> Random sampling uses `random_state=42` so results are reproducible. The subsets keep training time manageable on a free Colab GPU.

---

## ⚙️ Pipeline

```
SAMSum CSV files
      ↓
Random sampling (4000 train / 500 validation)
      ↓
Text cleaning  (remove line breaks, extra spaces, HTML tags, lowercase)
      ↓
T5 Tokenizer   (dialogue → input_ids, summary → labels)
      ↓
Fine-tune T5-small with Hugging Face Trainer
      ↓
Save model + tokenizer  →  ./saved_summary_model
      ↓
summarize_dialogue()  →  beam-search generation  →  decoded summary
```

---

## 🛠 Tech Stack

| Category          | Technology                                  |
| ----------------- | ------------------------------------------- |
| Language          | Python                                      |
| Model             | T5-small (`t5-small`)                       |
| Framework         | PyTorch                                     |
| NLP Library       | Hugging Face Transformers                   |
| Data Handling     | Pandas, `re` (regex)                        |
| Environment       | Jupyter Notebook / Google Colab             |

---

## 📁 Project Structure

```
Text_Summarizer_using_tokenizer/
│
├── Text_summarizer.ipynb        # Full pipeline: preprocessing, training, inference
├── samsum-train.csv             # Training dataset
├── samsum-validation.csv        # Validation dataset
└── README.md                    # Project documentation
```

After running the notebook, these are also generated:

```
├── results/                     # Training checkpoints (saved every epoch)
└── saved_summary_model/         # Fine-tuned model + tokenizer files
```

---

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- A GPU is strongly recommended for training (a free Colab GPU works well)

### Steps

**1. Clone the repository**

```bash
git clone https://github.com/anujp9806-wq/Text_Summarizer_using_tokenizer.git
cd Text_Summarizer_using_tokenizer
```

**2. Install dependencies**

```bash
pip install pandas torch transformers sentencepiece accelerate jupyter
```

> `sentencepiece` is required by the T5 tokenizer, and `accelerate` is required by the Hugging Face `Trainer`.

---

## 💡 Usage

### Option 1: Google Colab (recommended)

1. Upload `Text_summarizer.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Switch the runtime to **GPU** (`Runtime → Change runtime type`).
3. Upload `samsum-train.csv` and `samsum-validation.csv` to the Colab file panel.
4. Run all cells (`Runtime → Run all`).

### Option 2: Local

```bash
jupyter notebook Text_summarizer.ipynb
```

Make sure both CSV files are in the same folder as the notebook, then run the cells in order.

### Using the trained model

The notebook defines a `summarize_dialogue()` helper that cleans, tokenizes, generates, and decodes in one call:

```python
def summarize_dialogue(dialogue):
    dialogue = clean_data(dialogue)

    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    targets = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )

    return tokenizer.decode(targets[0], skip_special_tokens=True)

print(summarize_dialogue("Amanda: I baked cookies. Do you want some?\nJerry: Sure!"))
```

### Loading the saved model later

```python
from transformers import T5Tokenizer, T5ForConditionalGeneration

tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
```

---

## 🏋️ Training Configuration

| Parameter                 | Value                    |
| ------------------------- | ------------------------ |
| Base model                | `t5-small`               |
| Epochs                    | 6                        |
| Train batch size          | 8                        |
| Eval batch size           | 8                        |
| Weight decay              | 0.01                     |
| Warmup steps              | 500                      |
| Evaluation / save strategy| Every epoch              |
| Max input length          | 512 tokens               |
| Max summary length        | 150 tokens               |
| Generation                | Beam search (4 beams)    |

**Training results (Colab GPU)**

| Metric                    | Value                    |
| ------------------------- | ------------------------ |
| Total steps               | 3,000                    |
| Average training loss     | ≈ 0.906                  |
| Training time             | ≈ 26 minutes             |
| Throughput                | ≈ 15.2 samples / second  |

---

## 🧪 Example

**Input** (a multi-speaker conversation about AI adoption, ethics, regulation, and explainability)

```
Reporter: In today's technology news, artificial intelligence continues to expand rapidly across industries...
Expert: AI systems are becoming more capable due to advances in deep learning...
Reporter: Governments and organizations are beginning to introduce regulations...
Expert: Looking ahead, collaboration between researchers, policymakers, and industry leaders will be crucial...
```

**Generated summary**

> ai adoption has significantly increased over the past few years. experts highlight the importance of responsible ai development, including data privacy, security and long-term societal impact.

---

## ⚠️ Limitations

- The model is fine-tuned on **short chat conversations**, so it works best on informal dialogue and less well on long news-style text.
- Inputs longer than **512 tokens are truncated**, so later parts of a long conversation may be ignored.
- Text is **lowercased** during preprocessing, so summaries come out in lowercase.
- Only a **subset** of the data (4,000 training samples) and the small T5 variant were used.
- No automatic evaluation metric (such as ROUGE) is included yet.

---

## 🔮 Future Improvements

- [ ] Train on the full SAMSum dataset
- [ ] Evaluate with ROUGE scores
- [ ] Try larger models (`t5-base`, BART, Pegasus)
- [ ] Build a web interface with FastAPI, Flask, or Streamlit
- [ ] Preserve original casing in summaries
- [ ] Handle long inputs with chunking

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 🙏 Acknowledgements

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [T5: Text-to-Text Transfer Transformer](https://arxiv.org/abs/1910.10683)
- [SAMSum Corpus](https://huggingface.co/datasets/samsum)

---

## 👤 Author

**Anuj P**
GitHub: [@anujp9806-wq](https://github.com/anujp9806-wq)

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
