# FIAP - Faculdade de Informática e Administração Paulista

<p align="center">
<a href= "https://www.fiap.com.br/"><img src="https://avatars.githubusercontent.com/u/70102670?s=200&v=4" alt="FIAP - Faculdade de Informática e Administração Paulista" border="0" width=40% height=40%></a>
</p>

<br>

# CardioIA – Fase 4, Capítulo 1
## Visão Computacional aplicada a Imagens Médicas (Classificação de Pneumonia)

## Nome do grupo
CardioIA Team

## 👨‍🎓 Integrantes:
- <a href="https://www.linkedin.com/in/thiagoparaizo/?originalSubdomain=br">Thiago Paraizo da Silva</a>

## 👩‍🏫 Professores:
### Tutor(a)
-
### Coordenador(a)
- <a href="https://www.linkedin.com/company/inova-fusca">Andre Godoy Chiovato</a>

---

Este repositório contém a implementação do Assistente Cardiológico Virtual / Pneumonia Detector do CardioIA, focado na classificação binária de imagens de raio-X de tórax (`NORMAL` vs `PNEUMONIA`) utilizando abordagens de Deep Learning (Convolução do Zero e Transfer Learning).

---

## 1. Estrutura do Repositório

```
fiap-ano2-fase4-cap1/
│
├── README.md                           ← Este arquivo de documentação principal
├── .gitignore                          ← Filtro de arquivos a serem ignorados pelo Git
├── PLANO_FASE4_CAP1.md                ← Planejamento inicial
│
├── docs/
│   └── screenshots/                    ← Gráficos de treinamento e matrizes de confusão
│       ├── sample_grid.png
│       ├── cnn_scratch_history.png
│       ├── cnn_scratch_cm.png
│       ├── cnn_transfer_history.png
│       └── cnn_transfer_cm.png
│
├── parte1-preprocessamento/
│   ├── 01_preprocessing.ipynb          ← Notebook do pipeline de dados
│   └── relatorio-parte1.md             ← Relatório de pré-processamento
│
└── parte2-cnn-classificacao/
    ├── 02_cnn_transfer_learning.ipynb  ← Notebook de modelagem, avaliação e widget
    └── relatorio-parte2.md             ← Relatório comparativo dos modelos
```

---

## 2. Relatórios Técnicos e Documentação

- 📄 **Parte 1 — Pré-processamento e Organização:** Justificativas do dataset, etapas do pipeline de preparação e estatísticas de splits estão disponíveis no [Relatório da Parte 1](parte1-preprocessamento/relatorio-parte1.md).
- 📄 **Parte 2 — Treinamento, Avaliação e Comparação:** Detalhes das arquiteturas, matrizes de confusão e interpretação dos resultados estão disponíveis no [Relatório da Parte 2](parte2-cnn-classificacao/relatorio-parte2.md).

---

## 3. Como Executar

### Opção A: Executar no Google Colab (Recomendado)
Para carregar e rodar os notebooks diretamente no ambiente com GPU rápida:
1. Abra os links abaixo no Google Colab:
   - **Notebook 1:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thiagoparaizo/fiap-ano2-fase4-cap1/blob/main/parte1-preprocessamento/01_preprocessing.ipynb)
   - **Notebook 2:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thiagoparaizo/fiap-ano2-fase4-cap1/blob/main/parte2-cnn-classificacao/02_cnn_transfer_learning.ipynb)
2. Defina o tipo de ambiente para usar **GPU T4** (Ambiente de Execução > Alterar tipo de ambiente de execução > Acelerador de hardware: GPU T4).
3. Execute todas as células em ordem (`Ctrl + F9`).

### Opção B: Executar Localmente
1. Instale as dependências listadas no `requirements.txt` ou execute:
   ```bash
   pip install kagglehub tensorflow scikit-learn matplotlib seaborn pillow ipywidgets pandas
   ```
2. Inicie o Jupyter Notebook ou JupyterLab e abra os arquivos na ordem indicada.

---

## 4. Resultados Comparativos de Métricas

Os modelos foram treinados por 5 épocas em uma amostra balanceada e estratificada de 2400 imagens. Os resultados obtidos no conjunto de teste são:

| Métrica | CNN do Zero | Transfer Learning (VGG16) |
| :--- | :---: | :---: |
| **Acurácia** | 0.9639 | 0.9444 |
| **Precisão** | 0.9514 | 0.9819 |
| **Recall** | 0.9778 | 0.9056 |
| **F1-Score** | 0.9644 | 0.9422 |

### Matrizes de Confusão

- **CNN do Zero:**
  ![Matriz de Confusão - CNN do Zero](docs/screenshots/cnn_scratch_cm.png)

- **Transfer Learning (VGG16):**
  ![Matriz de Confusão - VGG16](docs/screenshots/cnn_transfer_cm.png)

---

## 5. Protótipo Interativo
No final do **Notebook 2**, é disponibilizado um widget funcional (`ipywidgets.FileUpload`). O usuário faz upload de um raio-X de tórax e o modelo prediz e retorna a imagem com a classe diagnosticada e a confiança.

---

## 6. Equipe
| Nome | RM | Turma |
|---|---|---|
| Thiago Paraizo da Silva | RM566159 | 2TIAOA-2026 |

## Licença

<img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1"><img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1"><p xmlns:cc="http://creativecommons.org/ns#" xmlns:dct="http://purl.org/dc/terms/"><a property="dct:title" rel="cc:attributionURL" href="https://github.com/agodoi/template">MODELO GIT FIAP</a> por <a rel="cc:attributionURL dct:creator" property="cc:attributionName" href="https://fiap.com.br">Fiap</a> está licenciado sobre <a href="http://creativecommons.org/licenses/by/4.0/?ref=chooser-v1" target="_blank" rel="license noopener noreferrer" style="display:inline-block;">Attribution 4.0 International</a>.</p>
