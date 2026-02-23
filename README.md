# rr-validation — Buscar rostos nas fotos

Recebe **uma pasta com os rostos** (referência) e **uma pasta com as fotos para buscar**. Identifica nas fotos quem está nos rostos e salva só as fotos com match em uma pasta de saída.

## Requisitos

- **Python 3.12** (obrigatório). DeepFace usa TensorFlow, que não suporta Python 3.14+.
- No macOS: `brew install python@3.12` (se ainda não tiver).

## Instalação

**Opção 1 — Script automático (recomendado):**

```bash
./setup_venv.sh
source .venv/bin/activate        # Bash/Zsh
# Fish: source .venv/bin/activate.fish
```

**Opção 2 — Manual:**

```bash
# Remover venv antigo se foi criado com Python 3.14
rm -rf .venv

# Criar ambiente com Python 3.12 (macOS Homebrew)
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate        # Bash/Zsh
# Fish: source .venv/bin/activate.fish

pip install -r requirements.txt
```

**Dependências** (em `requirements.txt`): `deepface`, `opencv-python-headless`, `tqdm`, `numpy`, `tf-keras`. O pacote `tf-keras` é necessário para TensorFlow 2.20+ com o detector RetinaFace/DeepFace.

## Uso

Com o ambiente ativado:

```bash
python run.py --rostos ./pasta_rostos --buscar ./fotos_para_buscar --output ./fotos_encontradas
```

### Onde passar cada pasta

| Argumento   | Descrição |
|------------|-----------|
| **`--rostos`**  | Pasta com as fotos dos rostos de referência (as pessoas que você quer encontrar). |
| **`--buscar`**  | Pasta com as fotos onde o programa vai buscar esses rostos (ex.: fotos dos corredores). |
| **`--output`**  | Pasta onde serão salvas **só** as fotos em que algum rosto foi reconhecido. |

### Exemplo

```bash
python run.py \
  --rostos ./rostos_referencia \
  --buscar ./fotos_corredores \
  --output ./corredores_identificados \
  --workers 4
```

## Opções extras

| Argumento     | Padrão    | Descrição |
|---------------|-----------|-----------|
| `--workers`   | 4         | Número de fotos processadas em paralelo. |
| `--threshold` | 0.6       | Limiar de similaridade: menor = mais rigoroso. |
| `--model`     | VGG-Face  | Modelo de reconhecimento. |
| `--detector`  | opencv    | Detector de faces. |

## Saída esperada

```
Total de fotos a buscar: 150
Rostos de referência: 5 imagens (7 rostos)
Processando 1/150 ...
Match (1): 12/150 -> salvo (foto12.jpeg)
Processando 2/150 ...
...
Concluído. Matches: 23. Fotos salvas em /caminho/para/fotos_encontradas
```

- **Total de fotos a buscar:** quantidade de imagens na pasta `--buscar`.
- **Rostos de referência:** quantas imagens em `--rostos` e quantos rostos no total.
- **Processando i/N:** progresso.
- **Match (m):** m-ésima foto com rosto reconhecido; a foto é copiada na hora para `--output`.

## Formato das pastas

- **Rostos e buscar:** imagens com extensão `.jpg`, `.jpeg`, `.png`, `.bmp` ou `.webp`.
- **Output:** criada automaticamente; fotos copiadas com nome único.

## Resolução de problemas

| Problema | Solução |
|----------|---------|
| `Cannot install -r requirements.txt` / conflito com TensorFlow | Use **Python 3.12**. Recrie o venv com `/opt/homebrew/bin/python3.12 -m venv .venv` e rode `pip install -r requirements.txt` de novo. |
| `'case' builtin not inside of switch block` ao dar `source .venv/bin/activate` | Você está no **Fish shell**. Use `source .venv/bin/activate.fish`. |
| `ModuleNotFoundError: No module named 'tf_keras'` | Instale: `pip install tf-keras`. O `requirements.txt` já inclui esse pacote; se o erro persistir, rode `pip install -r requirements.txt` de novo. |
