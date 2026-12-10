# RAG Medical P2

## Project name

RAG on Medical Documents (Project 2)
LLM Final Projects 2026-2027, Prof. A. Moussaoui, UFAS1, Group 01

The system answers medical questions using only 50 public medical PDFs (20 WHO documents and 30 PubMed open access articles). It gives the document and page for each answer, refuses when the documents do not contain the answer and adds a "not medical advice" message to every answer. It runs locally with Ollama and has a Gradio web app.

## Group members

| Member | Role | Main files |
|---|---|---|
| Benahcene Mohamed Wassim | Coordinated the team and the whole system. Built the PDF ingestion, the index, dense retrieval and the full pipeline with the refusal gate, then ran all the experiments | config.py, ingest.py, index.py, retrieve.py, pipeline.py, tau_sweep.py, evaluate.py |
| Djerdali Mohamed Achraf | Collected and organized the 50 medical PDFs in five topics with their inventory, and tested the refusal threshold | pdf_inventory.csv, the PDFs, gen_test_tau.py |
| Aissaoui Anes Safouane | Wrote the answer generation part with the prompt, the LLM call, the citation check and the disclaimer, and set up the compared configurations | generate.py, experiment_configs.py |
| Boussoualim Yassine | Built the Gradio web app, added hybrid search with BM25 and reranking, and prepared the presentation | app.py, ui/ |

## Dependencies

All Python packages with exact versions are in requirements.txt

You also need
- Python 3.14.5
- Ollama (https://ollama.com) with the models llama3, mistral and qwen2.5:7b
- an NVIDIA GPU is recommended (we used an RTX 4060 8 GB) but it also works on CPU, just slower
- internet the first time, to download the PDFs, the Ollama models and the HuggingFace models BAAI/bge-m3 and BAAI/bge-reranker-v2-m3

## Installation instructions

1. Keep this folder layout, the code looks for the data two folders above src/config.py

```
PROJECT_01_RAG_Medical/
    03_CODE/        README.md, requirements.txt, src/, ui/
    05_DATASETS/    pdf_inventory.csv, pdfs/, processed/, eval/
    07_EXTRA/       chroma_db/, results/
```

2. Create a virtual environment and install the packages (from 03_CODE)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you have an NVIDIA GPU install the CUDA version of torch 2.14.1 first using the command from https://pytorch.org, otherwise pip installs the CPU version.

3. Install Ollama, start it and download the models

```powershell
ollama pull llama3
ollama pull mistral
ollama pull qwen2.5:7b
```

`mistral` is the same model as `mistral:7b` (Ollama ID 6577803aa9a0), the one used in the report.

4. Get the data. The download link is in 05_DATASETS/dataset_links.md. You can also download the PDFs with the script below. If some downloads fail they are listed in 07_EXTRA/results/download_failures.txt and you have to download them by hand into 05_DATASETS/pdfs/

All datasets and project files are also in this Google Drive folder: https://drive.google.com/drive/folders/1uPplOudrx6-7ODrzFuRcGMDiBjbhWrXe

```powershell
python src/download_pdfs.py
```

5. Build the chunks and the index. Skip this if processed/ and chroma_db/ are already there. Close the app before running index.py because Chroma locks its files on Windows

```powershell
python src/ingest.py
python src/index.py
```

ingest.py should give 2,122 pages and 4,442 chunks. index.py takes about 6 minutes on our GPU, use --rebuild to build it again.

## Commands to run

All commands are run from 03_CODE.

Start the web app then open the address shown in the terminal (usually http://127.0.0.1:7860)

```powershell
python src/app.py
```

In the app you can turn the refusal gate on or off and choose the retrieval mode. Our final configuration (C3) is "With refusal gate" and "Hybrid + rerank".

Ask one question from the terminal

```powershell
python src/pipeline.py "What is the WHO PEN target fasting blood glucose level?" --retrieval hybrid_rerank
```

Run the evaluation (configurations B0, B1, C1, C2, C3 are defined in src/experiment_configs.py)

```powershell
python src/evaluate.py --config B0 --split test
python src/evaluate.py --config B1 --split test --judge-model qwen2.5:7b
python src/evaluate.py --config C1 --split test --judge-model qwen2.5:7b
python src/evaluate.py --config C2 --split test --judge-model qwen2.5:7b
python src/evaluate.py --config C3 --split test --judge-model qwen2.5:7b
python src/evaluate.py --config C3 --split test --model mistral --judge-model qwen2.5:7b
```

Results are saved in 07_EXTRA/results/. Add --force to overwrite an old result and --limit 3 for a quick test. B0 refusals are not detected by the script so we read its answers by hand. The human ratings were done by two team members and are not in the code.

Other scripts

```powershell
python src/tau_sweep.py
python src/dev_retrieval_check.py
```

tau_sweep.py tests refusal thresholds from 0.30 to 0.70 and dev_retrieval_check.py checks on the dev set that the retrieved chunks contain the facts of the answer.

The main settings (chunk size, top-k, threshold 0.6, model, temperature, seed) are in src/config.py. To change the model without editing the file

```powershell
$env:LLM_MODEL = "mistral"
```

Without a GPU you can use a smaller model, the results will not be the same as the report

```powershell
ollama pull llama3.2:3b
$env:LLM_MODEL = "llama3.2:3b"
```

## Common problems

- Cannot reach Ollama: start the Ollama app or run ollama serve
- Model is not installed: run ollama pull with the model name
- Chroma collection 'medical' not found: run python src/index.py --rebuild
- chunks.jsonl not found: run python src/ingest.py
- database locked on Windows: close the app and any other script using 07_EXTRA/chroma_db
- the first question is slow: the models are loading, the next ones are faster

## Tools Used

See 07_EXTRA/TOOLS_USED.md

## Borrowed code

The prompt is based on the medical prompt from the project booklet and the rank fusion follows Cormack et al. (2009). The models (BGE-M3, bge-reranker-v2-m3, Llama 3, Mistral 7B, Qwen2.5) and the libraries in requirements.txt belong to their authors.

## Medical disclaimer

This is not medical advice. Consult a healthcare professional.

This is a student research prototype, not a clinical tool. It only knows 50 English documents and can still make mistakes, so always open the cited page and check it.
