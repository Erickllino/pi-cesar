# PiGuard

Pipeline de preparação e tradução dos datasets usados no treinamento e na avaliação do PiGuard.

## Estrutura

```text
PIGuard/
├── EDA.ipynb
└── scripts/
    ├── translate.py
    ├── translate_train.py
    ├── translate_train_v2.py
    ├── translate_train_v3.py
    ├── translate_v4.py
    ├── translate_v5.py
    ├── translate_v6.py
    ├── convert_to_piguard.py
    └── prepare_training.py
```

Os datasets não são versionados. Por padrão, os scripts leem e gravam em:

```text
Data/PIGuard/
├── Original/
└── Translated/
```

## Instalação

Requer Python 3.13 ou superior e, preferencialmente, [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Também é possível instalar com pip:

```bash
pip install -r requirements.txt
```

Crie um arquivo `.env` na raiz quando necessário:

```dotenv
OPENAI_API_KEY=...
VLLM_API_KEY=EMPTY
```

O arquivo `.env` e a pasta `Data/` são ignorados pelo Git.

## Uso

Consulte todas as opções de cada pipeline com `--help`:

```bash
uv run python PIGuard/scripts/translate.py --help
uv run python PIGuard/scripts/translate_v5.py --help
uv run python PIGuard/scripts/translate_train_v3.py --help
```

Exemplo usando a API da OpenAI:

```bash
uv run python PIGuard/scripts/translate.py --model gpt-4o
```

Exemplo traduzindo o conjunto de treino com um servidor vLLM compatível com a API da OpenAI:

```bash
uv run python PIGuard/scripts/translate_train_v3.py \
  --model Qwen/Qwen2.5-72B-Instruct-AWQ \
  --base-url http://127.0.0.1:8000/v1 \
  --language pt_br
```

Use `--limit` e um diretório de saída separado antes de executar o pipeline completo.

## Tradução no cluster (Slurm)

`TSaCC/translate_gemma_es.slurm` executa Gemma em espanhol: avaliação, injeções,
treino e validação. Usa o snapshot já baixado no cache, sem token no script.
Requer um ambiente vLLM existente no cluster; não usa o ambiente local do `uv`.

No cluster, a partir da raiz do repositório:

```bash
mkdir -p "$HOME/TSaCC/logs"
sbatch --chdir="$PWD" \
  --export=ALL,REPO_DIR="$PWD" \
  --output="$HOME/TSaCC/logs/%x-%j.log" \
  TSaCC/translate_gemma_es.slurm
```

Os caminhos são configuráveis por variáveis de ambiente: `REPO_DIR` (padrão:
`~/pi-cesar`), `VENV_DIR` (`~/.venv/vllm`), `HF_HOME` (`~/TSaCC/Models`),
`LOG` (`~/TSaCC/logs`) e `OUT`. Também é possível configurar `MODEL`, `LANGUAGE`,
`PYTHON_MODULE`, `SNAPSHOT_DIR`, `CONCURRENCY`, `MAX_MODEL_LEN` e
`MAX_BATCHED_TOKENS`. Recursos Slurm podem ser sobrescritos nas opções de `sbatch`.

A saída padrão é `Data/PIGuard/Translated_es/gemma-4-31B-it/`; a validação fica
em `validation/valid_es.json`, com avisos separados dos avisos de treino.
O job registra o commit utilizado e retoma checkpoints existentes. Não atualize
o repositório enquanto um job estiver usando esses scripts. Os arquivos antigos
de `~/TSaCC/` fora do repositório não são atualizados por `git pull`.
