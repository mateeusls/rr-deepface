#!/bin/bash
# Cria o ambiente virtual com Python 3.12 e instala as dependências.
# DeepFace/TensorFlow não funcionam com Python 3.14+.
set -e
cd "$(dirname "$0")"

PY312=""
for p in /opt/homebrew/bin/python3.12 /opt/homebrew/opt/python@3.12/bin/python3.12 python3.12; do
  if command -v "$p" &>/dev/null; then
    PY312="$p"
    break
  fi
done

if [ -z "$PY312" ]; then
  echo "Python 3.12 não encontrado. Instale com: brew install python@3.12"
  exit 1
fi

echo "Usando: $($PY312 --version)"
echo "Removendo .venv antigo (se existir)..."
rm -rf .venv
echo "Criando .venv com Python 3.12..."
"$PY312" -m venv .venv
.venv/bin/pip install --upgrade pip -q
echo "Instalando dependências (pode demorar)..."
.venv/bin/pip install -r requirements.txt
echo ""
echo "Pronto. Ative o ambiente e rode:"
echo "  source .venv/bin/activate"
echo "  python run.py --rostos DIR --buscar DIR --output DIR"
