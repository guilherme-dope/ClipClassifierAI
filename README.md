# 🎬 PyShortVideo — Classificador e Gerador de Metadados para Vídeos Curtos

> ⚠️ **Projeto em desenvolvimento ativo.** Os scripts funcionam, mas ainda há pontas soltas, caminhos fixos no código e funcionalidades sendo ajustadas. Use com cautela e revise as configurações antes de rodar em produção.

Conjunto de scripts em Python para automatizar parte do fluxo de produção de vídeos curtos (shorts/reels): identificar vídeos que já possuem marcação de @ (texto na tela ou falado no áudio) e, para os que não possuem, gerar título e descrição automaticamente usando modelos de IA locais (Whisper + Ollama).

---

## 📦 Visão geral

O projeto é dividido em dois scripts independentes, pensados para rodar em sequência:

| Script | Função |
|---|---|
| `pyshorter.py` | Classifica vídeos em **com @tag** ou **sem @tag**, analisando frames (OCR) e áudio (transcrição) |
| `namer.py` | Gera título e descrição automáticos para os vídeos sem @tag, usando IA local via Ollama |

```
Vídeos brutos
     │
     ▼
[ pyshorter.py ]  →  videotagged/   (já tem @, não precisa de metadado novo)
     │            →  notagged/      (segue para o próximo passo)
     ▼
[ namer.py ]      →  video_001/, video_002/... com metadata.txt gerado por IA
```

---

## 🧠 Script 1 — `pyshorter.py` (Classificador)

Analisa cada vídeo da pasta de entrada e verifica se há alguma menção de `@usuario` — seja escrita na tela (detectada via OCR) ou falada no áudio (detectada via transcrição, incluindo a palavra "arroba").

### Como funciona
1. Extrai frames igualmente espaçados do vídeo (`NUM_FRAMES`, padrão: 6).
2. Usa **EasyOCR** para procurar padrões `@palavra` nos frames.
3. Se nada for encontrado nos frames, transcreve o áudio com **Whisper** e procura `@palavra` ou a palavra "arroba" no texto.
4. Copia o vídeo para `videotagged/` (se encontrou @) ou `notagged/` (se não encontrou).
5. Gera um `log_classificacao.txt` com o resultado de cada vídeo.

### Dependências
```bash
pip install opencv-python whisper easyocr tqdm
```
> Requer GPU (CUDA) para performance razoável do EasyOCR e do Whisper — o script está configurado com `gpu=True` e `fp16=True`.

### Configuração
Edite as variáveis no topo do arquivo:
```python
INPUT_FOLDER  = r"C:\caminho\para\seus\videos"
OUTPUT_BASE   = r"C:\caminho\para\saida"
WHISPER_MODEL = "small"   # tiny | small | medium | large
NUM_FRAMES    = 6
```

### Execução
```bash
python pyshorter.py
```

---

## 🤖 Script 2 — `namer.py` (Gerador de Metadados)

Pega os vídeos da pasta `notagged/` (saída do script 1) e gera automaticamente **título** e **descrição** em português, usando um modelo de linguagem local via [Ollama](https://ollama.com).

### Como funciona
1. Transcreve o áudio do vídeo com **Whisper**.
2. **Se houver fala relevante** (mais de 20 caracteres transcritos): usa o modelo de texto (`llama3`) para gerar título/descrição com base no que foi dito.
3. **Se não houver áudio/fala**: extrai frames-chave do vídeo e usa um modelo de visão (`llava-llama3`) como fallback, gerando o conteúdo a partir das imagens.
4. Salva cada vídeo em uma subpasta própria (`video_001/`, `video_002/`...) junto com um `metadata.txt` contendo título, descrição, transcrição e nome do arquivo original.
5. Gera um log geral (`log_namer.txt`) com o status de cada vídeo processado.

### Personas por canal
O script suporta diferentes "personas" de canal, que mudam o tom e as hashtags geradas:
```python
CHANNEL_TYPE = "frutinhas"   # ou "lifestyle"
```
Novas personas podem ser adicionadas no dicionário `CHANNEL_PERSONAS`.

### Dependências
```bash
pip install opencv-python whisper requests tqdm
```
Além disso, é necessário ter o **Ollama** instalado e rodando localmente, com os modelos baixados:
```bash
ollama pull llama3
ollama pull llava-llama3
ollama serve
```

### Configuração
Edite as variáveis no topo do arquivo:
```python
INPUT_FOLDER  = r"C:\caminho\para\notagged"
OUTPUT_FOLDER = r"C:\caminho\para\saida\named"
CHANNEL_TYPE  = "frutinhas"
TEXT_MODEL    = "llama3"
VISION_MODEL  = "llava-llama3"
WHISPER_MODEL = "small"
NUM_FRAMES    = 3
DEBUG         = True
```

### Execução
```bash
python namer.py
```

---

## 📁 Estrutura de saída esperada

```
videos_classificados/
├── videotagged/
├── notagged/
└── log_classificacao.txt

videos_finais/
├── named/
│   ├── video_001/
│   │   ├── <video_original>.mp4
│   │   └── metadata.txt
│   ├── video_002/
│   │   └── ...
└── log_namer.txt
```

---

## 🛠️ Requisitos gerais

- Python 3.9+
- GPU com suporte CUDA (recomendado, especialmente para o script 1)
- [Ollama](https://ollama.com) instalado e rodando (para o script 2)
- Modelos Whisper e EasyOCR baixados automaticamente no primeiro uso

---

## 🚧 Status do projeto / Roadmap

Este projeto está em fase inicial de desenvolvimento. Itens conhecidos a melhorar:

- [ ] Remover caminhos absolutos fixos (`C:\Users\guimo\...`) e usar argumentos de linha de comando ou arquivo `.env`/`config`
- [ ] Unificar os dois scripts em um único pipeline (ou CLI com subcomandos)
- [ ] Adicionar tratamento de erros mais robusto (vídeos corrompidos, falha de GPU, timeout do Ollama)
- [ ] Testes automatizados
- [ ] Suporte a mais idiomas além de pt-BR
- [ ] Empacotar dependências em `requirements.txt`
