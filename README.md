
# 🧬 OrthoFusion: Integrating Protein Language Models and Structural Alignment for Ortholog Detection
OrthoFusion is a hybrid ortholog inference pipeline that integrates **protein language model (PLM) embeddings** (ProtT5) and **structural similarity** (Foldseek) within a unified, scalable workflow for multi-proteome analysis. It supports large-scale orthology detection across multiple proteomes using the **Milvus vector database** for scalable vector retrieval, performs **Reciprocal Best Hit** (RBH) computation in both embedding and structure space, and integrates **in-paralog assignment** for the inclusion of co-orthologs.

OrthoFusion performs ortholog inference through two complementary tracks:

1. A sequence embedding track using ProtT5 representations for semantic similarity, and
2. A structure-based track using Foldseek alignments for structural similarity.

After the embedding-based and structure-based RBH stages, each track produces two sets of orthologs:
1. A seed set representing the most confident reciprocal best hits, and
2. A neighborhood set capturing additional, looser candidates around each seed.

During the in-paralog assignment stage, each track reuses its own neighborhood but combines the seed orthologs from both tracks. Because seeds represent high-confidence orthologs — and each modality (ProtT5 vs. Foldseek) can identify exclusive ortholog pairs — this cross-seeding strategy enhances recall while maintaining structural and sequence-level precision. All vector storage and retrieval operations are managed through Milvus, enabling efficient large-scale search across thousand of proteins.


![Workflow](Workflow_OrthoFusion.jpg)


## Workflow Summary
1. **Sanity check** → Validating directories, milvus connection, GPUs.  
2. **ProtT5 embedding track** → embedding generation → Milvus upload → RBH → in-paralog assignment.  
3. **Foldseek structural track** → DB creation → alignment → RBH → in-paralog assignment.  
4. **Aggregation** → merge results by *union* (high recall) or *intersection* (high precision).  
5. **Final ortholog export** → both aggregated and individual-track ortholog results for each proteome pair is saved for downstream analysis.

---

## 📁 Directory Structure
```bash
OrthoFusion/
├── run_orthofusion.sh            # Main execution script
├── orthofusion.nf                # Nextflow workflow definition
├── nextflow.config               # Nextflow configuration
├── config.yaml                   # Global pipeline parameters
├── docker-compose.yml            # Milvus Standalone setup
├── README.md
├── .gitignore

├── nextflow/                     # Nextflow binary and modules
│   ├── nextflow                  # Nextflow executable

├── scripts/
│   ├── __init__.py
│   ├── sanity_check.py           # Validates directories, Milvus connection
│   ├── built_cache_lookup.py     # Builds intra-proteome alignment cache
│   ├── generate_protT5_embeddings.py  # Generate embeddings using ProtT5
│   ├── init_milvus.py            # Initialize Milvus collection schema
│   ├── milvus_upload.py          # Upload embeddings to Milvus
│   ├── milvus_functions.py       # Vector retrieval helpers
│   ├── foldseek_createdb.py      # Create Foldseek structural DBs
│   ├── foldseek_alignment.py     # Perform Foldseek pairwise alignments
│   ├── postprocess_alignments.py # Filter top-k Foldseek hits
│   ├── embeddings_rbh.py         # Embedding-based RBH logic
│   ├── foldseek_rbh.py           # Foldseek-based RBH logic
│   ├── filter_functions.py       # In-paralog and cluster filtering logic
│   ├── cluster_merging.py        # Merge overlapping ortholog clusters
│   ├── ortholog_detection.py     # Final ortholog detection + in-paralog assignment
│   ├── utils.py                  # Logging, config, and utility functions
│   └── download_qfo_2022.py      # Optional: Download QfO dataset

├── inputs/                       # Input FASTA files (one per proteome)
├── embeddings/                   # Generated ProtT5 embeddings (.h5 files)
├── foldseekdb/                   # Foldseek structural databases
├── foldseek_align/               # Foldseek alignment results (inter/intra)
├── results/                      # All pipeline outputs (see structure below)
├── logs/                         # Stage-specific log files
├── tmp/                          # Temporary working files
└── work/                         # Nextflow working directory
```
---

## ⚙️ Installation

**Prerequisites:**
- Python ≥ 3.12
- Java 11 or later (Java 21 recommended for Nextflow)
- Conda package manager
- Docker (for Milvus vector database)

### 1️⃣ Clone the repo
```bash
git clone git@gitlab.kws.de:genediscovery/orthofusion.git
cd OrthoFusion
```
### 2️⃣ Set up Python environment
Python ≥3.12 is recommended.
```bash
conda create -n orthofusion python=3.12
conda activate orthofusion
pip install -r requirements.txt
```
---
Install Foldseek:
```bash
conda install -c conda-forge -c bioconda foldseek
```
---
To use the original conda environment:
```bash
. /mnt/software/conda/anaconda3/etc/profile.d/conda.sh
conda activate /mnt/beegfs/scratch/hpc-bioinf/fede/CONDA_ENV/orthofusion
```

### 3️⃣ Install Nextflow
The pipeline requires **Nextflow** to orchestrate the workflow execution. You can install it in two ways:

**Option 1: Download Nextflow binary to the project folder (recommended)**
```bash
cd nextflow/
curl -s https://get.nextflow.io | bash
chmod +x nextflow
```
This places the Nextflow executable in the `nextflow/` directory, where `run_orthofusion.sh` expects to find it.

**Option 2: System-wide installation**
```bash
curl -s https://get.nextflow.io | bash
sudo mv nextflow /usr/local/bin/
```

**Requirements:**
- Java 11 or later (Java 21 recommended)
- **Set up Java environment:** Add the following to your `~/.bashrc` file:
  ```bash
  export JAVA_HOME=/mnt/software/java/current
  export PATH=$JAVA_HOME/bin:$PATH
  ```
  Then reload your shell configuration:
  ```bash
  source ~/.bashrc
  ```
- Verify installation:
  ```bash
  ./nextflow/nextflow -version
  # or
  nextflow -version  # if installed system-wide
  ```

---

## 🐳 Milvus Setup (Vector Database)
Docker Compose (recommended).

Milvus already available in the HPC node (Bio-108) at: 
/mnt/hpc-scratch/hpc-rd-knowledgedisc/gokul/Thesis/milvus-standalone 
or use the docker-compose.yaml file from the repository root.

To start milvus container:
```bash
docker compose up -d
```
This launches Milvus Standalone (with etcd + minio + standalone server) locally on port 19530.
To stop the container:
```bash
docker compose down
```
If running the pipeline using milvus from Bio-108, make sure the Milvus containers are runnig:
```bash
docker ps
```
Expected output:
```bash
CONTAINER ID   IMAGE                       NAMES
abcd1234       milvusdb/milvus             milvus-standalone
efgh5678       minio/minio                 milvus-minio
ijkl9101       quay.io/coreos/etcd         milvus-etcd
mnop1112       zilliz/attu                 milvus-attu
```
If any of the four container is not running. Stop all the containers and re-run it using docker compose.

Access Bio-108 Milvus from local machine, use port forwarding:
```bash
ssh -L 19530:localhost:19530 -L 8000:localhost:8000 <user>@deei-bio108.kws-group.ads.dir
```

---
## ⚙️ Configuration and Parameter Guide (config.yaml)
All pipeline parameters are defined in `config.yaml`. You can control input/output paths, RBH thresholds, filtering strictness, and whether to emphasize **precision** or **recall** in the final ortholog predictions.

### 🔹 Directory Parameters
| Parameter  | Description |
|------------|-------------|
| `code_dir` | Path to the OrthoFusion installation directory |
| `work_dir` | Working directory where all outputs are stored |
| `input_dir` | Directory containing input FASTA files (one per proteome) - relative to `work_dir` |
| `embedding_dir` | Directory where ProtT5 embeddings (.h5) are stored - relative to `work_dir` |
| `foldseekdb_dir` | Directory to store Foldseek databases - relative to `work_dir` |
| `foldseekalign_dir` | Directory to store Foldseek alignments (inter/intra) - relative to `work_dir` |
| `results_dir` | Output directory for RBH and final ortholog files - relative to `work_dir` |
| `scripts_dir` | Path to pipeline scripts directory |
| `logs_dir` | Stores logs for every stage - relative to `work_dir` |
| `tmp_dir` | Temporary working directory - relative to `work_dir` |

### 🔹 Environment and Model Paths
| Parameter  | Description |
|------------|-------------|
| `env_path` | Path to the conda environment with all dependencies |
| `protT5_dir` | Path to the ProtT5 model directory |
| `foldseek_model` | Path to the ProstT5 model for Foldseek structure prediction |

---

### 🔹 RBH Parameters

| Parameter  | Default  | Description |
|------------|----------|-------------|
| `seed_topk` | `1` | **Top-k hits used as “seeds”** — these are the strictest reciprocal best hits (RBH). |
| `neighborhood_topk` | `20` | **Top-k neighborhood hits** — defines how many nearest neighbors around each seed are considered for extended orthology grouping. Increasing the neighborhood size (`30`, `40`, …) **improves recall** but may include more false positives, and also require more computation and runtime. |
| `coverage_cutoff` | `0.20` | Minimum coverage fraction for Foldseek alignments to be accepted (used in structural RBH). |
| `overlap_cutoff` | `0.30` | Maximum allowed overlap fraction between alignments. |
| `min_bitscore` | `40` | Minimum Foldseek bitscore threshold to retain reliable hits. |

---

### 🔹 In-Paralog and Filtering Parameters

| Parameter  | Default  | Description |
|------------|----------|-------------|
| `alpha_strength` | `5.0` | Penalization factor for sequence length difference — higher values reduce false matches between proteins of very different lengths. |
| `rho_threshold` | `0.90` | Similarity threshold controlling intra-species filtering. |
| `tau_threshold` | `0.70` | Threshold for cross-species filtering consistency (used in best-cross). |
| `confidence_cutoff` | `0.05` | Minimum confidence score to keep a candidate in-paralog. |
| `max_task_per_worker` | `5` | Maximum number of tasks assigned per worker in parallel processing. |
| `enable_bestcross` | `True` | **Best-cross filter toggle** — enables a precision-oriented filter that ensures each candidate ortholog has strong cross-species coherence. |

---

### ⚖️ Precision vs. Recall Tuning

The parameter `enable_bestcross` is the **key precision–recall control**:

| Setting  | Description  | Effect |
|----------|--------------|--------|
| `enable_bestcross: True` | Enables strict filtering of weak cross-species matches. | ✅ **Higher precision**, ❌ lower recall |
| `enable_bestcross: False` | Disables this filter, allowing looser matching. | ✅ **Higher recall**, ❌ lower precision |

**Recommended usage:**
- For **benchmarking or publication-quality orthologs** → set `enable_bestcross: True`  
- For **exploratory or expansion analyses** → set `enable_bestcross: False`
---

### 🔹 Result Interpretation

After running the full pipeline, ortholog prediction results are saved in `results/pairwise_orthologs/` with one set of files per species pair.

#### 1️⃣ Method-specific detailed outputs
| File  | Description  | Interpretation |
|-------|--------------|----------------|
| `species1_vs_species2@foldseek.csv` | Ortholog pairs detected using Foldseek structural RBH | Structure-based orthologs |
| `species1_vs_species2@prott5.csv` | Ortholog pairs detected using ProtT5 embedding RBH | Sequence embedding-based orthologs |

Each row includes:

| Column                 | Description                                                                     |
| ---------------------- | --------------------------------------------------------------------------- |
| **pid1, pid2**         | Predicted ortholog pair                                                     |
| **cos**                | Raw similarity score (Foldseek bitscore or ProtT5 cosine similarity)        |
| **pen**                | Length-penalized similarity score                                           |
| **conf_A**, **conf_B** | Confidence that each protein belongs to the seed-anchored ortholog cluster  |
| **seed_A**, **seed_B** | The seed pair anchoring the ortholog group                                  |
| **method**             | Source method (`foldseek` or `prott5`)                                      |

Example:
```bash
pid1    pid2    cos    pen      conf_A  conf_B  seed_A  seed_B   method
O07835  Q9HMF9  178.0  23.32    1.0     1.0     O07835  Q9HMF9   foldseek
```
#### 2️⃣ Set-based comparison outputs
These files contain only the ortholog pairs, with exactly two columns (`pid1`, `pid2`):

| File  | Description  | Interpretation |
|-------|--------------|----------------|
| `species1_vs_species2@union.csv` | Union of Foldseek and ProtT5 ortholog sets | **Recall-focused** — includes all pairs found by either method |
| `species1_vs_species2@intersection.csv` | Intersection of both ortholog sets | **Precision-focused** — only pairs consistently detected by both methods |

**In summary:**
- `@union.csv` → maximum coverage (high recall)  
- `@intersection.csv` → most confident orthologs (high precision)  
- Individual files (`@prott5.csv`, `@foldseek.csv`) provide method-specific ortholog predictions with detailed scores and confidence metrics

---

### 📂 Results Folder Structure

The pipeline generates a hierarchical results folder under `work_dir/results/` with the following organization:

```bash
results/
├── mappings/
│   ├── protein_metadata.db          # SQLite database with protein lengths and proteome mappings
│   ├── proteome_protein_map.json    # JSON mapping of proteomes to protein IDs
│   └── protein_length_map.json      # JSON mapping of protein IDs to sequence lengths
│
├── rbh_embeddings/
│   ├── seed/                         # Top-1 RBH pairs from ProtT5 embeddings
│   │   └── species1_vs_species2@RBHtop1_prott5.csv
│   └── neighborhood/                 # Top-k RBH pairs from ProtT5 embeddings
│       └── species1_vs_species2@RBHtop20_prott5.csv
│
├── rbh_foldseek/
│   ├── seed/                         # Top-1 RBH pairs from Foldseek alignments
│   │   └── species1_vs_species2@RBHtop1_foldseek.csv
│   └── neighborhood/                 # Top-k RBH pairs from Foldseek alignments
│       └── species1_vs_species2@RBHtop20_foldseek.csv
│
├── intra_cache/
│   └── species.joblib                # Cached intra-proteome bitscore lookups
│
└── pairwise_orthologs/               # Final ortholog predictions
    ├── species1_vs_species2@foldseek.csv      # Foldseek-only orthologs (detailed)
    ├── species1_vs_species2@prott5.csv        # ProtT5-only orthologs (detailed)
    ├── species1_vs_species2@union.csv         # Union of both methods (high recall)
    └── species1_vs_species2@intersection.csv  # Intersection of both methods (high precision)
```

**File descriptions:**

- **RBH files** (`rbh_embeddings/`, `rbh_foldseek/`): Contain intermediate reciprocal best hit pairs from each method, separated by confidence level (seed vs. neighborhood)
- **Pairwise orthologs**: Final ortholog predictions for each species pair
  - `@foldseek.csv` and `@prott5.csv` include detailed columns: `pid1`, `pid2`, `cos` (similarity score), `pen` (length-penalized score), `conf_A`, `conf_B` (confidence scores), `seed_A`, `seed_B` (seed pair anchoring the cluster), and `method`
  - `@union.csv` and `@intersection.csv` contain only two columns: `pid1`, `pid2`
- **Mappings**: Metadata files linking protein IDs to their proteomes and sequence lengths
- **Intra cache**: Pre-computed intra-proteome alignment scores used during in-paralog assignment

---

### 🔹 Milvus Parameters

| Parameter | Default | Description |
|------------|----------|-------------|
| `milvus_host` | `127.0.0.1` | Host IP where Milvus is running |
| `milvus_port` | `19530` | Milvus service port |
| `collection` | User-defined | Milvus collection name for storing embeddings |
| `model` | `prott5` | Model name tag used in Milvus metadata |
| `init_milvusdb` | `False` | If `True`, drops and rebuilds the collection (warning: deletes existing data) |

---

### 🔹 System Parameters

| Parameter | Default | Description |
|------------|----------|-------------|
| `num_threads` | `8` | Number of CPU threads used for alignment and multiprocessing |
| `use_gpu` | `False` | Enables GPU acceleration if available |
| `postprocess_topk` | `50` | Top-k hits to retain after Foldseek alignment postprocessing |
| `fasta_ext` | `fasta` | File extension for input FASTA files |
| `sep` | `"\t"` | Delimiter for output CSV files |

---

Together, these controls allow users to **balance coverage vs. confidence** depending on research goals.

---

## 🧬 How to Run OrthoFusion

Before running OrthoFusion, ensure your environment and input directory are correctly set up.

---
### 📁 1️⃣ Prepare Input FASTA Files
All input protein FASTA files should be placed inside the directory specified by `input_dir` in your `config.yaml`. Each file should ideally contain **the full proteome** of one species (or organism) and be named **using the proteome or species identifier** — this ensures consistent mapping throughout the pipeline.

#### ✅ Recommended File Naming Convention:
```bash
inputs/
├── UP000000536_69014.fasta
├── UP000000554_64091.fasta
├── UP000000805_243232.fasta
└── UP000000425_122586.fasta
```
Each FASTA file should contain headers in standard UniProt for example:
```bash
>sp|Q9HHM7|SPH1_HALSA Smc-like protein Sph1 OS=Halobacterium salinarum
```
or
```bash
>ENSBTAG0000000200|ENSBTAG0000000200.1
```

🧩 **Tip:**  
OrthoFusion automatically extracts **protein IDs** and **proteome identifiers** from these filenames.  
The proteome name (before `.fasta`) is used to:
- Tag embeddings and Foldseek DBs,
- Map species pairs during RBH computation,
- Link proteins to their proteome in the internal SQLite metadata DB.

---

## 🚀 2️⃣ Run the Full Pipeline

Once everything is set up, launch the complete OrthoFusion Nextflow workflow:
```bash
./run_orthofusion.sh
```

You can also specify a Nextflow profile (e.g., `local`, `cluster`, `slurm`):
```bash
./run_orthofusion.sh -profile cluster
```

The Nextflow pipeline will automatically execute all major steps in sequence:

1. **Sanity Checks** (`SANITY_CHECK`) – Validates directories, Milvus connection, and input FASTAs
2. **ProtT5 Embedding Generation** (`GENERATE_EMBEDDINGS`) – Creates .h5 embedding files for each proteome
3. **Milvus Initialization** (`INIT_MILVUS`) – Sets up the Milvus collection schema (if needed)
4. **Milvus Upload** (`UPLOAD_MILVUS`) – Uploads embeddings to Milvus vector database
5. **Foldseek Database Creation** (`FOLDSEEK_CREATEDB`) – Builds structural databases for each proteome
6. **Foldseek Alignments**:
   - `FOLDSEEK_INTRA` – Intra-proteome alignments (within each species)
   - `FOLDSEEK_INTER` – Inter-proteome alignments (between species pairs)
7. **Intra-proteome Cache** (`BUILD_INTRA_CACHE`) – Builds bitscore lookup cache for in-paralog filtering
8. **Alignment Postprocessing** (`FOLDSEEK_POSTPROCESS`) – Filters top-k Foldseek hits per query
9. **Reciprocal Best Hit (RBH) Computation**:
   - `FOLDSEEK_RBH` – Structure-based RBH (seed + neighborhood)
   - `PROTT5_RBH` – Embedding-based RBH (seed + neighborhood)
10. **Ortholog Detection** (`ORTHOLOG_DETECTION`) – Final ortholog prediction with in-paralog assignment
    - Combines both RBH sources (cross-seeding)
    - Applies best-cross filtering and confidence thresholds
    - Generates union and intersection results

All intermediate logs and progress files are written under the `logs/` directory. Nextflow caches completed tasks in the `work/` directory, enabling automatic resume on failure.

### ⚡ Resuming Failed Runs

If the pipeline fails or is interrupted, you can resume from the last successful checkpoint using the `-resume` flag:
```bash
./run_orthofusion.sh -resume
```

Nextflow will skip all successfully completed tasks and only re-execute failed or pending steps. To force a complete re-run (ignoring cache), simply omit the `-resume` flag.

**Cleaning the work directory:**
After successful completion, you can clean up Nextflow's working directory to save disk space:
```bash
nextflow clean -f
```

---
