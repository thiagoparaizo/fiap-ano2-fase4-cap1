# CardioIA – Fase 4, Capítulo 1 — Plano de Implementação (Visão Computacional / CNN)

**Status:** Documento de planejamento — pronto para implementação por agente de codificação.
**Projeto:** CardioIA (continuação das Fases 2 e 3 já entregues)
**Aluno:** Thiago Paraizo da Silva — RM566159 | 2TIAOA-2026
**Restrição crítica:** ~2 horas disponíveis. Priorizar entrega funcional sobre sofisticação. Não usar datasets grandes, não treinar por muitas épocas, não criar infraestrutura desnecessária.

---

## 0. Diretriz geral para o agente de codificação

Implementar exatamente o que está especificado abaixo, na ordem da seção 12 (cronograma). Em qualquer ponto de ambiguidade não coberto aqui, escolher sempre a opção mais rápida de implementar que ainda atenda ao critério de avaliação correspondente. Não pedir confirmação ao usuário para decisões já tomadas neste documento (dataset, arquitetura, hiperparâmetros) — elas já foram decididas para economizar tempo.

---

## 1. Objetivo da fase

Construir um protótipo de Assistente Cardiológico Virtual baseado em Visão Computacional que:
1. Realize pré-processamento de um dataset de imagens médicas (raio-X de tórax).
2. Treine e avalie duas abordagens de CNN: uma do zero e uma com Transfer Learning.
3. Apresente os resultados de forma acessível (notebook interativo).

---

## 2. Decisões técnicas já tomadas (não reabrir discussão)

| Decisão | Escolha | Justificativa |
|---|---|---|
| Dataset | **Chest X-Ray Images (Pneumonia)** — Kaggle: `paultimothymooney/chest-xray-pneumonia` | O dataset NIH citado no enunciado (`nih-chest-xrays/data`) tem ~45 GB e é inviável em 2h. O dataset escolhido é binário (NORMAL/PNEUMONIA), ~1,2 GB, já vem organizado em pastas `train/val/test`, e mantém o tema de saúde torácica/cardiopulmonar do CardioIA. |
| Classificação | Binária: `NORMAL` vs `PNEUMONIA` | Simplifica métricas e arquitetura, reduz tempo de treino. |
| Ambiente | Google Colab, runtime com GPU (T4) | Acelera treino da CNN. |
| Frameworks | TensorFlow/Keras, scikit-learn, matplotlib, seaborn, Pillow | Padrão de mercado, bem documentado, rápido de implementar. |
| Tamanho de imagem | 150×150 px, RGB | Pequeno o suficiente para treinar rápido, grande o suficiente para manter padrões visuais relevantes. |
| Subconjunto de dados | Reduzido (ver seção 5) | O dataset completo tem ~5.800 imagens; usar um subconjunto balanceado de ~2.000–3.000 imagens para treino acelera drasticamente sem comprometer a demonstração pedagógica. |
| Re-split treino/val/teste | Sim, com `train_test_split` estratificado | O `val/` original do dataset tem apenas 16 imagens (insuficiente). Combinar `train/` + `val/` original e refazer split 70/15/15 estratificado. |
| CNN do zero | Arquitetura simples (ver seção 7.2) | Suficiente para mostrar o conceito sem treino longo. |
| Transfer Learning | **VGG16** pré-treinada (ImageNet), base congelada | Citada explicitamente no enunciado; congelar a base evita treino longo. |
| Épocas | 5 para CNN do zero, 5 para Transfer Learning | Suficiente para convergência básica em poucos minutos. |
| Protótipo de apresentação | **Widget interativo dentro do próprio notebook Colab** (`ipywidgets.FileUpload`) | O enunciado aceita "notebook interativo" como opção válida — evita gastar tempo subindo um app Flask separado. Flask é tratado como item opcional (seção 7.11), só se sobrar tempo. |
| Trabalho em equipe | Entrega individual | O ponto extra de 1,0 por trabalho em grupo (2–5 integrantes) não se aplica; não tentar simular grupo. Mencionar isso no relatório de forma transparente, sem inventar integrantes. |

---

## 3. Estrutura do repositório

Criar um **novo repositório/pasta** (não misturar com a Fase 2), seguindo o padrão já usado nas fases anteriores:

```
fiap-ano2-fase4-cap1/
│
├── README.md
├── .gitignore
│
├── docs/
│   └── screenshots/                    ← prints das métricas, matriz de confusão, widget rodando
│
├── parte1-preprocessamento/
│   ├── 01_preprocessing.ipynb
│   └── relatorio-parte1.md
│
└── parte2-cnn-classificacao/
    ├── 02_cnn_transfer_learning.ipynb
    └── relatorio-parte2.md
```

Não criar pasta `data/` versionada — o dataset é baixado em tempo de execução no Colab (ver `.gitignore`, seção 10).

---

## 4. Dataset — como obter

### 4.1 Setup da API do Kaggle (uma vez, no início do notebook 1)

```python
!pip install -q kaggle kagglehub

import kagglehub

# Download via kagglehub (não exige kaggle.json manual no Colab)
dataset_path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
print("Dataset baixado em:", dataset_path)
```

### 4.2 Estrutura esperada após download

```
chest_xray/
├── train/
│   ├── NORMAL/      (~1341 imagens)
│   └── PNEUMONIA/   (~3875 imagens)
├── val/
│   ├── NORMAL/      (8 imagens)
│   └── PNEUMONIA/   (8 imagens)
└── test/
    ├── NORMAL/      (~234 imagens)
    └── PNEUMONIA/   (~390 imagens)
```

### 4.3 Estratégia de reorganização (ver seção 5.6)

Unificar `train/` + `val/` originais em um único pool, manter `test/` original separado como teste final, e dali extrair treino/validação com split estratificado.

---

## 5. Notebook 1 — Pré-processamento (`parte1-preprocessamento/01_preprocessing.ipynb`)

Plano célula a célula:

### 5.1 Instalação e imports
```python
!pip install -q kagglehub tensorflow scikit-learn matplotlib seaborn pillow
import os, glob, shutil, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
```

### 5.2 Download do dataset
Usar o snippet da seção 4.1.

### 5.3 Exploração inicial
- Contar imagens por classe em `train/` e `val/` originais.
- Exibir um grid (matplotlib `subplots`, 2×4) com exemplos de `NORMAL` e `PNEUMONIA`.
- Imprimir resolução original de algumas imagens (elas variam — justifica o redimensionamento).

### 5.4 Definição de constantes
```python
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
SEED = 42
SUBSET_PER_CLASS = 1200   # ~2400 imagens no total, balanceado
```

### 5.5 Amostragem balanceada (reduzir dataset para acelerar)
- Listar todos os caminhos de `train/NORMAL`, `train/PNEUMONIA`, `val/NORMAL`, `val/PNEUMONIA`.
- Embaralhar com `random.seed(SEED)`.
- Selecionar `SUBSET_PER_CLASS` imagens de cada classe (se a classe tiver menos, usar todas).
- Justificar no relatório: amostragem reduz tempo de treino preservando proporção balanceada 50/50.

### 5.6 Split treino/validação/teste estratificado
- Usar `train_test_split(stratify=labels)` em duas etapas:
  - 70% treino / 30% temporário
  - Do temporário: 50% validação / 50% teste (→ 70/15/15 final)
- Resultado: três listas de `(caminho_arquivo, label)`.
- O `test/` original do dataset **não** é usado diretamente (haveria desbalanceamento com o subset); o teste final vem do mesmo pool reamostrado para manter consistência metodológica.

### 5.7 Pipeline de pré-processamento
Função `load_and_preprocess(path)`:
```python
def load_and_preprocess(path, img_size=IMG_SIZE):
    img = Image.open(path).convert("RGB")
    img = img.resize(img_size)
    arr = np.array(img, dtype=np.float32) / 255.0   # normalização [0,1]
    return arr
```
Aplicar em lote (`np.array([load_and_preprocess(p) for p in paths])`) para treino/val/teste, gerando `X_train, y_train, X_val, y_val, X_test, y_test`.

### 5.8 Data Augmentation (somente treino)
```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True,
    width_shift_range=0.05,
    height_shift_range=0.05
)
train_datagen.fit(X_train)
```
Justificar no relatório: aumenta a variabilidade do treino sem precisar de mais imagens reais, reduzindo overfitting.

### 5.9 Visualização de amostras pré-processadas
Grid mostrando 8 imagens já redimensionadas/normalizadas com seus rótulos.

### 5.10 Persistência para o Notebook 2
Salvar os arrays processados em `.npy` (ou usar `np.savez`) para reaproveitar sem reprocessar tudo:
```python
np.savez_compressed(
    "/content/cardio_dataset.npz",
    X_train=X_train, y_train=y_train,
    X_val=X_val, y_val=y_val,
    X_test=X_test, y_test=y_test
)
```
No Notebook 2, basta recarregar com `np.load`.

### 5.11 Resumo final
Imprimir contagem final de imagens por split e por classe (tabela simples com `pandas`).

---

## 6. Relatório Parte 1 (`relatorio-parte1.md`)

Template a preencher pelo agente após rodar o notebook (substituir valores reais nos `[...]`):

```markdown
# Relatório – Parte 1: Pré-processamento e Organização das Imagens

**Projeto:** CardioIA – Fase 4, Capítulo 1
**Aluno:** Thiago Paraizo da Silva – RM566159 | 2TIAOA-2026

## 1. Dataset
Dataset: Chest X-Ray Images (Pneumonia), Kaggle (paultimothymooney/chest-xray-pneumonia).
Justificativa da escolha em vez do dataset NIH sugerido no enunciado: [...]

## 2. Pipeline de pré-processamento
- Redimensionamento: todas as imagens convertidas para 150×150 px.
- Normalização: valores de pixel escalados para [0, 1].
- Conversão de formato: todas as imagens convertidas para RGB (3 canais).
- Amostragem balanceada: [...] imagens por classe selecionadas para acelerar o treino.

## 3. Divisão dos dados
| Split | Imagens | Normal | Pneumonia |
|---|---|---|---|
| Treino | [...] | [...] | [...] |
| Validação | [...] | [...] | [...] |
| Teste | [...] | [...] | [...] |

Estratégia: split estratificado 70/15/15 com `sklearn.train_test_split`, garantindo a mesma proporção de classes em cada subconjunto.

## 4. Data Augmentation
Aplicado apenas no conjunto de treino: rotação (±10°), zoom (10%), flip horizontal, deslocamento (5%). Objetivo: reduzir overfitting sem necessidade de mais dados reais.

## 5. Considerações finais
[...]
```

---

## 7. Notebook 2 — CNN + Transfer Learning + Avaliação + Protótipo (`parte2-cnn-classificacao/02_cnn_transfer_learning.ipynb`)

### 7.1 Setup e carregamento
```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

data = np.load("/content/cardio_dataset.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val     = data["X_val"], data["y_val"]
X_test, y_test   = data["X_test"], data["y_test"]
```
> Se o arquivo `.npz` não estiver disponível (notebooks rodados em sessões separadas), reexecutar as células 4.1–5.10 do Notebook 1 dentro deste notebook antes de prosseguir.

### 7.2 Modelo A — CNN do zero
```python
def build_cnn_scratch(input_shape=(150,150,3)):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(64, (3,3), activation="relu"),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(128, (3,3), activation="relu"),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

cnn_scratch = build_cnn_scratch()
cnn_scratch.summary()
```

### 7.3 Treino do Modelo A
```python
history_scratch = cnn_scratch.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=BATCH_SIZE
)
```

### 7.4 Avaliação do Modelo A
```python
y_pred_scratch = (cnn_scratch.predict(X_test) > 0.5).astype(int).flatten()

print(classification_report(y_test, y_pred_scratch, target_names=["NORMAL","PNEUMONIA"]))

cm = confusion_matrix(y_test, y_pred_scratch)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["NORMAL","PNEUMONIA"], yticklabels=["NORMAL","PNEUMONIA"])
plt.title("Matriz de Confusão – CNN do Zero")
plt.show()
```
Também plotar curvas de `accuracy`/`loss` de treino vs validação (`history_scratch.history`).

### 7.5 Modelo B — Transfer Learning com VGG16
```python
base_model = VGG16(weights="imagenet", include_top=False, input_shape=(150,150,3))
base_model.trainable = False   # congela a base

transfer_model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid")
])
transfer_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
transfer_model.summary()
```

### 7.6 Treino do Modelo B
```python
history_transfer = transfer_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=BATCH_SIZE
)
```

### 7.7 Avaliação do Modelo B
Mesmas métricas e matriz de confusão da seção 7.4, aplicadas a `transfer_model`.

### 7.8 Comparação final (tabela)
```python
def get_metrics(y_true, y_pred):
    return {
        "Acurácia": accuracy_score(y_true, y_pred),
        "Precisão": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred)
    }

import pandas as pd
y_pred_transfer = (transfer_model.predict(X_test) > 0.5).astype(int).flatten()

comparison = pd.DataFrame({
    "CNN do Zero": get_metrics(y_test, y_pred_scratch),
    "Transfer Learning (VGG16)": get_metrics(y_test, y_pred_transfer)
}).T
print(comparison)
```

### 7.9 Salvamento dos modelos
```python
cnn_scratch.save("/content/cnn_scratch.keras")
transfer_model.save("/content/cnn_transfer_vgg16.keras")
```
(Não versionar os `.keras` no Git — ver `.gitignore`, seção 10.)

### 7.10 Protótipo interativo (entregável de apresentação dos resultados)
```python
import ipywidgets as widgets
from IPython.display import display, HTML
from PIL import Image
import io

upload = widgets.FileUpload(accept="image/*", multiple=False)
output = widgets.Output()

def on_upload_change(change):
    output.clear_output()
    with output:
        for filename, file_info in upload.value.items():
            img = Image.open(io.BytesIO(file_info["content"])).convert("RGB").resize(IMG_SIZE)
            arr = np.array(img, dtype=np.float32) / 255.0
            arr = np.expand_dims(arr, axis=0)

            pred_scratch  = transfer_model.predict(arr)[0][0]   # usar o melhor modelo
            label = "PNEUMONIA" if pred_scratch > 0.5 else "NORMAL"
            confidence = pred_scratch if pred_scratch > 0.5 else 1 - pred_scratch
            color = "red" if label == "PNEUMONIA" else "green"

            plt.imshow(img)
            plt.axis("off")
            plt.show()
            display(HTML(f"<h2 style='color:{color}'>Diagnóstico sugerido: {label} ({confidence*100:.1f}% confiança)</h2>"))

upload.observe(on_upload_change, names="value")
display(widgets.VBox([widgets.Label("Faça upload de uma imagem de raio-X de tórax:"), upload, output]))
```
> Usar o modelo com melhor F1-Score (definido na tabela da seção 7.8) para a predição no widget.

### 7.11 [OPCIONAL — só se sobrar tempo] Mini app Flask
Se restar tempo após concluir tudo acima, criar `parte2-cnn-classificacao/app.py`:
```python
from flask import Flask, request, render_template_string
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
model = tf.keras.models.load_model("cnn_transfer_vgg16.keras")
IMG_SIZE = (150, 150)

HTML = """
<h1>CardioIA – Classificador de Raio-X</h1>
<form method="post" enctype="multipart/form-data">
  <input type="file" name="image">
  <input type="submit" value="Classificar">
</form>
{% if result %}<h2>{{ result }}</h2>{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        file = request.files["image"]
        img = Image.open(file).convert("RGB").resize(IMG_SIZE)
        arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
        pred = model.predict(arr)[0][0]
        label = "PNEUMONIA" if pred > 0.5 else "NORMAL"
        result = f"Diagnóstico sugerido: {label} ({(pred if pred>0.5 else 1-pred)*100:.1f}% confiança)"
    return render_template_string(HTML, result=result)

if __name__ == "__main__":
    app.run(debug=True)
```
Esse item é dispensável para a nota — o widget do notebook (7.10) já cumpre o critério "protótipo de apresentação dos resultados".

---

## 8. Relatório Parte 2 (`relatorio-parte2.md`)

Template a preencher pelo agente após rodar o notebook (substituir `[...]` pelos valores reais obtidos):

```markdown
# Relatório – Parte 2: Classificação de Imagens Médicas com CNN

**Projeto:** CardioIA – Fase 4, Capítulo 1
**Aluno:** Thiago Paraizo da Silva – RM566159 | 2TIAOA-2026

## 1. Arquiteturas testadas

### 1.1 CNN do zero
3 blocos convolucionais (32 → 64 → 128 filtros) com MaxPooling, seguidos de camada densa de 128 neurônios com Dropout de 50% e saída sigmoide binária. Treinada por 5 épocas.

### 1.2 Transfer Learning – VGG16
Base VGG16 pré-treinada em ImageNet, congelada (`trainable=False`), seguida de GlobalAveragePooling2D, camada densa de 128 neurônios com Dropout de 50% e saída sigmoide. Treinada por 5 épocas.

## 2. Resultados comparativos

| Métrica | CNN do Zero | Transfer Learning (VGG16) |
|---|---|---|
| Acurácia | [...] | [...] |
| Precisão | [...] | [...] |
| Recall | [...] | [...] |
| F1-Score | [...] | [...] |

## 3. Matrizes de confusão
[Inserir screenshots de docs/screenshots/]

## 4. Interpretação dos resultados
[...]

## 5. Protótipo de apresentação
Resultados apresentados via widget interativo no Google Colab (`ipywidgets.FileUpload`), permitindo upload de uma imagem de raio-X e exibição do diagnóstico sugerido com nível de confiança, em tempo real, sem necessidade de infraestrutura adicional.

## 6. Considerações sobre trabalho em equipe
Esta entrega foi realizada individualmente; o critério de pontuação extra por trabalho em grupo (2 a 5 integrantes) não se aplica a este caso.

## 7. Limitações e trabalhos futuros
- Dataset reduzido para fins de prototipagem rápida; resultados em produção exigiriam o conjunto completo.
- Fine-tuning das últimas camadas da VGG16 poderia melhorar a acurácia, mas foi omitido por restrição de tempo.

## 8. Referências
- Kaggle. *Chest X-Ray Images (Pneumonia)*. https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Simonyan, K., Zisserman, A. *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG16), 2014.
- TensorFlow/Keras Documentation. https://www.tensorflow.org/api_docs
```

---

## 9. README.md — atualização

Seguir o mesmo modelo FIAP já usado nas Fases 2/3, ajustando:
- Título: `CardioIA – Fase 4, Capítulo 1` / `Visão Computacional aplicada a Imagens Médicas`
- Seção de descrição explicando o pipeline de pré-processamento + CNN + Transfer Learning + protótipo interativo
- Estrutura de diretórios (seção 3 deste documento)
- Seção "Como executar" com link para abrir os notebooks no Google Colab (`Open in Colab` badge, se possível usar a URL `https://colab.research.google.com/github/thiagoparaizo/<repo>/blob/main/parte1-preprocessamento/01_preprocessing.ipynb`)
- Tabela de métricas finais (preencher após execução)
- Seção de screenshots (matriz de confusão, widget interativo rodando, métricas no terminal/notebook)
- Manter rodapé de licença e tabela de equipe idêntica às fases anteriores

---

## 10. `.gitignore` — entradas adicionais para esta fase

Adicionar ao `.gitignore` já existente do projeto (não recriar do zero, apenas estender):

```gitignore
# ── Datasets e modelos (Fase 4 – Visão Computacional) ──
chest_xray/
*.npz
*.h5
*.keras
*.weights
kaggle.json

# ── Jupyter / Colab ──
.ipynb_checkpoints/
*.ipynb_checkpoints/

# ── Cache de modelos pré-treinados ──
~/.keras/
.cache/
```

---

## 11. Checklist de entregáveis (mapeado aos critérios de avaliação — 10 pontos)

| Critério | Pontos | Entregável correspondente | Seção deste plano |
|---|---|---|---|
| Pipeline de pré-processamento implementado | 3 | `01_preprocessing.ipynb` + `relatorio-parte1.md` | 5, 6 |
| Treinamento e avaliação de CNN do zero | 2 | Seções 7.2–7.4 do notebook 2 | 7.2–7.4 |
| Implementação de Transfer Learning funcional | 2 | Seções 7.5–7.7 do notebook 2 | 7.5–7.7 |
| Apresentação dos resultados em protótipo simples | 2 | Widget interativo (7.10) | 7.10 |
| Documentação clara | 1 | `README.md` + os dois relatórios | 6, 8, 9 |
| *(Bônus, fora dos 10 pts)* Trabalho em equipe (2–5 integrantes) | +1 | Não aplicável (entrega individual) | 8 (seção 6 do relatório) |

---

## 12. Ordem de execução recomendada (cronograma para ~2h)

| Tempo | Atividade |
|---|---|
| 0:00 – 0:10 | Criar estrutura de pastas, `.gitignore`, esqueleto do `README.md` |
| 0:10 – 0:40 | Implementar e rodar Notebook 1 (download dataset, pré-processamento, split, augmentation, salvar `.npz`) |
| 0:40 – 0:50 | Escrever `relatorio-parte1.md` com valores reais obtidos |
| 0:50 – 1:20 | Implementar e treinar Modelo A (CNN do zero) + avaliação |
| 1:20 – 1:45 | Implementar e treinar Modelo B (Transfer Learning VGG16) + avaliação + tabela comparativa |
| 1:45 – 1:55 | Implementar widget interativo (protótipo) e testar com 1–2 imagens |
| 1:55 – 2:05 | Escrever `relatorio-parte2.md` com métricas reais, tirar prints (matriz de confusão, widget rodando) |
| 2:05 – 2:15 | Finalizar `README.md` com screenshots e link Colab, revisar `.gitignore`, commit final |

> Se o tempo apertar, cortar primeiro o item 7.11 (Flask opcional) e, em último caso, reduzir épocas para 3 e o subset para ~1.000 imagens por classe — nunca cortar a comparação entre os dois modelos (é o critério de maior peso combinado: 2+2 = 4 pontos).

---

## 13. Riscos e mitigações

| Risco | Mitigação |
|---|---|
| GPU do Colab lenta/indisponível | Reduzir `SUBSET_PER_CLASS` para 600–800 e/ou usar `IMG_SIZE=(96,96)` |
| Download do dataset demorado | `kagglehub` já faz cache; se falhar, usar dataset alternativo menor: `tawsifurrahman/covid19-radiography-database` (também binário/torácico) |
| `ipywidgets` não renderiza no Colab | Adicionar `from google.colab import output; output.enable_custom_widget_manager()` no início do notebook |
| VGG16 download lento (pesos ImageNet ~528 MB) | Já é cacheado pelo Keras após o primeiro download; iniciar esse download o quanto antes no fluxo (idealmente em paralelo com o pré-processamento) |

---

## 14. Observação final para o agente de codificação

Este documento é a única fonte de verdade para a implementação. Não é necessário voltar a perguntar ao usuário sobre dataset, arquitetura, hiperparâmetros ou formato do protótipo — todas essas decisões já estão na seção 2. Ao concluir, gerar os arquivos reais (notebooks `.ipynb`, relatórios `.md` com valores reais preenchidos, `README.md` atualizado, `.gitignore` estendido) prontos para commit no repositório `fiap-ano2-fase4-cap1`.
